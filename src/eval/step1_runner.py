"""USRP n78 Step 1 training and joint PBCH-432 NMSE / PBCH BLER (MIB CRC) evaluation runner."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from src.baselines.estimators import (
    Empirical2DLMMSELowerBound,
    HInitPluginLMMSE2DEstimator,
    LS2DLinearEstimator,
    LSChannelEstimator,
    MultiShiftEstimatorWrapper,
    NominalMismatchedLMMSE2DEstimator,
    OAIFilt8FIREstimator,
    OracleLMMSEEstimator,
    PluginLMMSE1DEstimator,
)
from src.eval.runner import (
    EarlyStopping,
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.models.ammse import AMMSEModel
from src.models.losses import pbch_masked_nmse_loss
from src.standard.pbch import (
    BCH_MIB_BITS,
    NUM_PBCH_DATA_RES,
    bch_payload_generate,
    equalize_pbch_siso,
    extract_pbch_re_multi_pci,
    pbch_decode_multi_pci,
    pbch_encode_multi_pci,
)
from src.standard.ssb import vec_grid


def build_ls2d_preinterpolator(
    grid_mode: str = "pbch_symbols",
    boundary_mode: str = "hold",
    device: str | torch.device = "cuda:0",
) -> MultiShiftEstimatorWrapper:
    """Create a multi-PCI ``LS + 2D Linear`` pre-interpolator mapping ``r_p (144) -> H_init (NM)``."""
    dev_str = str(device)
    return MultiShiftEstimatorWrapper(
        lambda spec: LS2DLinearEstimator(spec, boundary_mode=boundary_mode, use_q14=False),
        grid_mode=grid_mode,
        device=dev_str,
        needs_sigma2=False,
    )


def _eval_ammse_step1_val(
    model: AMMSEModel,
    h_init_val: torch.Tensor,
    h_val: torch.Tensor,
    pci_val: torch.Tensor,
    grid_mode: str,
    batch_size: int = 1024,
) -> tuple[float, float]:
    """Evaluate validation PBCH-432 masked NMSE loss and dB."""
    model.eval()
    n_total = h_init_val.shape[0]
    loss_sum = 0.0
    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            h_hat = model(h_init_val[start:end])
            loss_b = pbch_masked_nmse_loss(
                h_hat, h_val[start:end], pci_val[start:end], grid_mode=grid_mode
            )
            loss_sum += float(loss_b.item()) * (end - start)
    val_loss = loss_sum / max(n_total, 1)
    val_nmse_db = 10.0 * math.log10(max(val_loss, 1e-12))
    return float(val_loss), float(val_nmse_db)


def train_ammse_ls2d_step1(
    H_train: torch.Tensor,
    pci_train: torch.Tensor,
    H_val: torch.Tensor,
    pci_val: torch.Tensor,
    snr_db: float,
    model_cfg: dict[str, Any] | None = None,
    grid_mode: str = "pbch_symbols",
    device: str | torch.device = "cuda:0",
    seed: int = 42,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train a fixed ``global_token`` A-MMSE linear filter W in C^{NM x NM} on LS-2D H_init.

    Uses ``PBCH-432`` masked NMSE loss over mixed-PCI batches (``v = PCI % 4``).
    """
    dev = torch.device(device)
    cfg = {} if model_cfg is None else dict(model_cfg)
    snr_f = float(snr_db)
    snr_tag = int(round(snr_f * 100))

    r_p_train, h_train, _ = generate_noisy_pilots_multi_pci(
        H_train,
        pci=pci_train,
        snr_db=snr_f,
        seed=int(seed) + snr_tag,
        grid_mode=grid_mode,
        device=dev,
    )
    r_p_val, h_val, _ = generate_noisy_pilots_multi_pci(
        H_val,
        pci=pci_val,
        snr_db=snr_f,
        seed=int(seed) + 100000 + snr_tag,
        grid_mode=grid_mode,
        device=dev,
    )

    pci_train_dev = pci_train.to(device=dev, dtype=torch.long)
    pci_val_dev = pci_val.to(device=dev, dtype=torch.long)

    ls2d = build_ls2d_preinterpolator(grid_mode=grid_mode, boundary_mode="hold", device=dev)
    with torch.no_grad():
        h_init_train = ls2d.estimate(r_p_train, pci=pci_train_dev)
        h_init_val = ls2d.estimate(r_p_val, pci=pci_val_dev)

    n_subcarriers = int(H_train.shape[1])
    n_symbols = int(H_train.shape[2])
    nm = n_subcarriers * n_symbols

    torch.manual_seed(int(seed))
    model = AMMSEModel(
        num_pilots=nm,
        n_subcarriers=n_subcarriers,
        n_symbols=n_symbols,
        num_heads_1=int(cfg.get("num_heads_1", 24)),
        num_heads_2=int(cfg.get("num_heads_2", n_symbols)),
        d_ffn_mult=int(cfg.get("d_ffn_mult", 2)),
        num_layers_1=int(cfg.get("num_layers_1", 1)),
        num_layers_2=int(cfg.get("num_layers_2", 1)),
        dropout=0.0,
        filter_mode="global_token",
        encoder_type=str(cfg.get("encoder_type", "transformer")),
        d_token_mix=int(cfg.get("d_token_mix", 128)),
    ).to(dev)

    lr = float(cfg.get("lr", 4e-4))
    batch_size = int(cfg.get("batch_size", 12000))
    max_epochs = int(epochs_override if epochs_override is not None else cfg.get("epochs", 1000))
    patience = int(cfg.get("patience", 150))
    eval_every = max(1, int(cfg.get("eval_every", 10 if max_epochs >= 100 else 1)))
    use_bf16 = bool(cfg.get("use_bf16", True)) and dev.type == "cuda"
    scheduler_type = str(cfg.get("scheduler", "cosine")).lower()

    optimizer = Adam(model.parameters(), lr=lr)
    if scheduler_type == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer, T_max=max(max_epochs, 1), eta_min=float(cfg.get("eta_min", 2e-5))
        )
    else:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(cfg.get("lr_factor", 0.7)),
            patience=int(cfg.get("lr_patience", 4)),
        )
    stopper = EarlyStopping(patience=max(1, patience // eval_every))

    n_train = h_init_train.shape[0]
    perm_gen = torch.Generator(device=dev).manual_seed(int(seed) + 17)

    history: list[dict[str, float]] = []
    for epoch in range(max_epochs):
        model.train()
        if batch_size >= n_train:
            optimizer.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    W = model.generate_filter(h_init_train[:1])
                h_hat = h_init_train @ W[0].T
            else:
                h_hat = model(h_init_train)
            loss = pbch_masked_nmse_loss(h_hat, h_train, pci_train_dev, grid_mode=grid_mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss = float(loss.item())
        else:
            perm = torch.randperm(n_train, generator=perm_gen, device=dev)
            train_loss_sum = 0.0
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        W = model.generate_filter(h_init_train[idx[:1]])
                    h_hat = h_init_train[idx] @ W[0].T
                else:
                    h_hat = model(h_init_train[idx])
                loss = pbch_masked_nmse_loss(
                    h_hat, h_train[idx], pci_train_dev[idx], grid_mode=grid_mode
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss_sum += float(loss.item()) * int(idx.shape[0])
            train_loss = train_loss_sum / max(n_train, 1)

        if scheduler_type == "cosine":
            scheduler.step()

        if (epoch + 1) % eval_every == 0 or epoch == max_epochs - 1:
            val_loss, val_nmse_db = _eval_ammse_step1_val(
                model,
                h_init_val,
                h_val,
                pci_val_dev,
                grid_mode=grid_mode,
                batch_size=max(min(batch_size, 4096), 512),
            )
            if scheduler_type != "cosine":
                scheduler.step(val_loss)
            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                    "val_nmse_pbch_db": float(val_nmse_db),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                }
            )
            if stopper.step(val_loss, model, epoch):
                break

    stopper.restore_best(model)
    model.eval()
    W_ammse = model.export_linear_filter().detach().cpu()
    return {
        "model": model,
        "W_ammse": W_ammse,
        "history": history,
        "best_val_loss": float(stopper.best_loss),
        "best_val_nmse_pbch_db": float(10.0 * math.log10(max(stopper.best_loss, 1e-12))),
        "best_epoch": int(stopper.best_epoch),
    }


def evaluate_step1_nmse_and_bler(
    H_train: torch.Tensor,
    pci_train: torch.Tensor,
    H_test: torch.Tensor,
    pci_test: torch.Tensor,
    snr_list: Sequence[float],
    ammse_filters: dict[float, torch.Tensor] | None = None,
    grid_mode: str = "pbch_symbols",
    list_size: int = 8,
    l_max: int = 8,
    decode_batch_size: int = 512,
    device: str | torch.device = "cuda:0",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate all classical baselines, A-MMSE, and references on PBCH-432 NMSE & MIB CRC BLER."""
    dev = torch.device(device)
    H_train_dev = H_train.to(device=dev, dtype=torch.complex64)
    h_train_vec = vec_grid(H_train_dev)
    pci_train_dev = pci_train.to(device=dev, dtype=torch.long)

    H_test_dev = H_test.to(device=dev, dtype=torch.complex64)
    h_test_vec = vec_grid(H_test_dev)
    pci_test_dev = pci_test.to(device=dev, dtype=torch.long)
    n_test = int(H_test_dev.shape[0])

    # Pre-generate deterministic TX MIB payloads and encoded PBCH QPSK symbols [B_test, 432]
    tx_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77777)
    mib_bits = torch.randint(0, 2, (n_test, BCH_MIB_BITS), generator=tx_gen, dtype=torch.int64).to(dev)
    payload_bits = bch_payload_generate(mib_bits, sfn=0, n_hf=0, ssb_index=0, l_max=l_max)
    x_pbch = pbch_encode_multi_pci(
        payload_bits, pci=pci_test_dev, ssb_index=0, l_max=l_max, device=dev
    )
    h_true_d = extract_pbch_re_multi_pci(h_test_vec, pci=pci_test_dev, grid_mode=grid_mode)

    # Fit train-only classical estimators
    ls1d_multi = MultiShiftEstimatorWrapper(
        lambda s: LSChannelEstimator(s, boundary_mode="hold", use_q14=False),
        grid_mode=grid_mode,
        device=str(dev),
        needs_sigma2=False,
    )
    ls2d_multi = build_ls2d_preinterpolator(grid_mode=grid_mode, boundary_mode="hold", device=dev)
    oai_multi = MultiShiftEstimatorWrapper(
        lambda s: OAIFilt8FIREstimator(s, use_q14=True),
        grid_mode=grid_mode,
        device=str(dev),
        needs_sigma2=False,
    )
    lmmse1d_multi = MultiShiftEstimatorWrapper(
        lambda s: PluginLMMSE1DEstimator().fit(H_train_dev, s),
        grid_mode=grid_mode,
        device=str(dev),
        needs_sigma2=True,
    )
    nom2d_multi = MultiShiftEstimatorWrapper(
        lambda s: NominalMismatchedLMMSE2DEstimator(s),
        grid_mode=grid_mode,
        device=str(dev),
        needs_sigma2=True,
    )
    train_plugin_2d_rp = Empirical2DLMMSELowerBound(grid_mode=grid_mode).fit(h_train_vec)
    test_oracle_2d_rp = Empirical2DLMMSELowerBound(grid_mode=grid_mode).fit(h_test_vec)

    rows: list[dict[str, Any]] = []
    for snr_db in snr_list:
        snr_f = float(snr_db)
        snr_tag = int(round(snr_f * 100))

        # Fit closed-form v-agnostic 2D-LMMSE on H_init at this SNR (analytical benchmark for A-MMSE)
        r_p_train_snr, _, _ = generate_noisy_pilots_multi_pci(
            H_train_dev,
            pci=pci_train_dev,
            snr_db=snr_f,
            seed=int(seed) + snr_tag,
            grid_mode=grid_mode,
            device=dev,
        )
        with torch.no_grad():
            h_init_train_snr = ls2d_multi.estimate(r_p_train_snr, pci=pci_train_dev)
            hinit_plugin_2d = HInitPluginLMMSE2DEstimator(reg=1e-6).fit(
                h_init_train_snr, h_train_vec
            )

        # Generate test pilots and independent PBCH data AWGN
        r_p_test, _, sigma2 = generate_noisy_pilots_multi_pci(
            H_test_dev,
            pci=pci_test_dev,
            snr_db=snr_f,
            seed=int(seed) + 300000 + snr_tag,
            grid_mode=grid_mode,
            device=dev,
        )
        data_gen = torch.Generator(device=dev).manual_seed(int(seed) + 500000 + snr_tag)
        std = math.sqrt(sigma2 / 2.0)
        z_d = torch.complex(
            torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
            torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
        )
        y_d = h_true_d * x_pbch + z_d

        with torch.no_grad():
            h_init_test = ls2d_multi.estimate(r_p_test, pci=pci_test_dev)

            preds: dict[str, torch.Tensor] = {
                "LS + 1D Linear": ls1d_multi.estimate(r_p_test, pci=pci_test_dev),
                "LS + 2D Linear": h_init_test,
                "LS + FIR (OAI filt8)": oai_multi.estimate(r_p_test, pci=pci_test_dev),
                "1D-LMMSE": lmmse1d_multi.estimate(r_p_test, pci=pci_test_dev, sigma2=sigma2),
                "Nominal-Mismatched 2D-LMMSE": nom2d_multi.estimate(
                    r_p_test, pci=pci_test_dev, sigma2=sigma2
                ),
                "Sample 2D-LMMSE (on H_init)": hinit_plugin_2d.estimate(h_init_test),
                "Sample 2D-LMMSE (on r_p)": train_plugin_2d_rp.estimate(
                    r_p_test, sigma2=sigma2, pci=pci_test_dev
                ),
            }

            if ammse_filters and snr_f in ammse_filters:
                W_ammse = ammse_filters[snr_f].to(dev)
                preds["A-MMSE (LS-2D + global_token)"] = AMMSEModel.apply_linear_filter(
                    W_ammse, h_init_test
                )

            preds["Empirical 2D-LMMSE [Ref]"] = test_oracle_2d_rp.estimate(
                r_p_test, sigma2=sigma2, pci=pci_test_dev
            )
            preds["Oracle LMMSE (Per-Frame Rank-1) [Ref]"] = (
                OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(
                    h_test_vec,
                    r_p_test,
                    pci=pci_test_dev,
                    sigma2=sigma2,
                    grid_mode=grid_mode,
                )
            )
            preds["Perfect CSI [Ref]"] = h_test_vec

            for method_name, h_pred in preds.items():
                if method_name == "Perfect CSI [Ref]":
                    nmse_full_db = float("-inf")
                    nmse_pbch_db = float("-inf")
                else:
                    nmse_m = evaluate_predictions_multi_pci(
                        h_pred, h_test_vec, pci=pci_test_dev, grid_mode=grid_mode
                    )
                    nmse_full_db = float(nmse_m["nmse_full_db"])
                    nmse_pbch_db = float(nmse_m["nmse_pbch_db"])

                h_est_d = extract_pbch_re_multi_pci(h_pred, pci=pci_test_dev, grid_mode=grid_mode)
                eq_syms, no_eff = equalize_pbch_siso(y_d, h_est_d, sigma2=sigma2)
                dec = pbch_decode_multi_pci(
                    eq_syms,
                    no_eff,
                    pci=pci_test_dev,
                    ssb_index=0,
                    l_max=l_max,
                    list_size=list_size,
                    batch_size=decode_batch_size,
                )
                bler = float(dec["block_error"].float().mean().item())
                crc_pass_rate = float(dec["crc_ok"].float().mean().item())
                mib_exact = float((dec["mib"] == mib_bits).all(dim=-1).float().mean().item())
                evm_pct = float(dec["evm_percent"].mean().item())
                n_errors = int(dec["block_error"].sum().item())

                rows.append(
                    {
                        "snr_db": snr_f,
                        "method": method_name,
                        "nmse_pbch_db": nmse_pbch_db,
                        "nmse_full_db": nmse_full_db,
                        "bler": bler,
                        "crc_pass_rate": crc_pass_rate,
                        "mib_exact_match": mib_exact,
                        "evm_pct": evm_pct,
                        "n_errors": n_errors,
                        "n_trials": n_test,
                    }
                )

    return rows
