"""GPU-resident training, early stopping, and SNR sweep evaluation runners."""

from __future__ import annotations

import copy
from typing import Any, Sequence
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.baselines.estimators import (
    Empirical2DLMMSELowerBound,
    LSChannelEstimator,
    MultiShiftEstimatorWrapper,
    NominalMismatchedLMMSE2DEstimator,
    OAIFilt8FIREstimator,
    OracleLMMSEEstimator,
    PluginLMMSE1DEstimator,
    PluginLMMSE2DEstimator,
)
from src.eval.metrics import compute_nmse, compute_nmse_db, evaluate_predictions
from src.models.ammse import AMMSEModel
from src.models.losses import build_loss
from src.models.ra_ammse import RAModule
from src.standard.ssb import SSBGridSpec, vec_grid


class EarlyStopping:
    """Stop training when validation loss stops improving and restore best weights."""

    def __init__(self, patience: int = 15, min_delta: float = 0.0) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_loss: float = float("inf")
        self.best_epoch: int = -1
        self.best_state: dict[str, torch.Tensor] | None = None
        self.counter: int = 0

    def step(self, val_loss: float, model: torch.nn.Module, epoch: int) -> bool:
        """Update state with current val_loss; return True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = float(val_loss)
            self.best_epoch = int(epoch)
            self.best_state = copy.deepcopy(model.state_dict())
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model: torch.nn.Module) -> None:
        """Restore the best recorded model weights."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def generate_noisy_pilots(
    H_grid: torch.Tensor,
    spec: SSBGridSpec,
    snr_db: float,
    seed: int,
    device: str | torch.device = "cuda:0",
    batch_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Generate one deterministic noisy pilot realization per frame on target device."""
    dev = torch.device(device)
    spec_dev = SSBGridSpec(
        pci=spec.pci,
        grid_mode=spec.grid_mode,
        i_ssb=spec.i_ssb,
        n_hf=spec.n_hf,
        device=str(dev),
    )
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    n_frames = H_grid.shape[0]
    r_p_chunks = []
    sigma2 = 10.0 ** (-float(snr_db) / 10.0)
    with torch.no_grad():
        for start in range(0, n_frames, batch_size):
            end = min(start + batch_size, n_frames)
            H_chunk = H_grid[start:end].to(device=dev, dtype=torch.complex64)
            _, r_p_chunk, sigma2 = spec_dev.transmit_pilots(
                H_chunk, snr_db=float(snr_db), generator=gen
            )
            r_p_chunks.append(r_p_chunk)
        r_p = torch.cat(r_p_chunks, dim=0)
        h_vec = vec_grid(H_grid.to(device=dev, dtype=torch.complex64))
    return r_p, h_vec, float(sigma2)


def _eval_model_loss_and_nmse(
    model: torch.nn.Module,
    r_p_val: torch.Tensor,
    h_val: torch.Tensor,
    loss_fn: Any,
    batch_size: int = 1024,
) -> tuple[float, float]:
    """Evaluate validation loss and NMSE (dB) without gradient tracking."""
    model.eval()
    preds = []
    total_loss = 0.0
    n_total = r_p_val.shape[0]
    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            r_b = r_p_val[start:end]
            h_b = h_val[start:end]
            h_hat = model(r_b)
            loss_b = loss_fn(h_hat, h_b)
            total_loss += float(loss_b.item()) * (end - start)
            preds.append(h_hat)
    h_pred_all = torch.cat(preds, dim=0)
    val_loss = total_loss / max(n_total, 1)
    val_nmse_db = compute_nmse_db(h_pred_all, h_val)
    return float(val_loss), float(val_nmse_db)


def train_ammse(
    cfg: dict[str, Any],
    H_train: torch.Tensor,
    H_val: torch.Tensor,
    spec: SSBGridSpec,
    snr_db: float,
    device: str | torch.device = "cuda:0",
    loss_type: str | None = None,
    filter_mode: str | None = None,
    seed: int | None = None,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train AMMSEModel in VRAM with Adam, ReduceLROnPlateau, and EarlyStopping."""
    dev = torch.device(device)
    model_cfg = cfg["model"]
    base_seed = int(cfg.get("seed", 42) if seed is None else seed)

    r_p_train, h_train, _ = generate_noisy_pilots(
        H_train, spec, snr_db=snr_db, seed=base_seed + int(round(snr_db * 100)), device=dev
    )
    r_p_val, h_val, _ = generate_noisy_pilots(
        H_val, spec, snr_db=snr_db, seed=base_seed + 100000 + int(round(snr_db * 100)), device=dev
    )

    f_mode = filter_mode or model_cfg.get("filter_mode", "global_token")
    l_type = loss_type or model_cfg.get("loss_type", "mse")
    loss_fn = build_loss(loss_type=l_type, huber_delta=float(model_cfg.get("huber_delta", 1.0)))

    torch.manual_seed(base_seed)
    model = AMMSEModel(
        num_pilots=spec.num_pilots,
        n_subcarriers=spec.n_subcarriers,
        n_symbols=spec.n_symbols,
        num_heads_1=int(model_cfg.get("num_heads_1", 60)),
        num_heads_2=int(model_cfg.get("num_heads_2", spec.n_symbols)),
        d_ffn_mult=int(model_cfg.get("d_ffn_mult", 4)),
        num_layers_1=int(model_cfg.get("num_layers_1", 1)),
        num_layers_2=int(model_cfg.get("num_layers_2", 1)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        filter_mode=f_mode,
    ).to(dev)

    optimizer = Adam(model.parameters(), lr=float(model_cfg.get("lr", 3e-4)))
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.7, patience=4)
    stopper = EarlyStopping(patience=int(model_cfg.get("patience", 15)))

    batch_size = int(model_cfg.get("batch_size", 256))
    max_epochs = int(epochs_override if epochs_override is not None else model_cfg.get("epochs", 120))
    n_train = r_p_train.shape[0]
    perm_gen = torch.Generator(device=dev)
    perm_gen.manual_seed(base_seed + 7)

    history: list[dict[str, float]] = []
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n_train, generator=perm_gen, device=dev)
        train_loss_sum = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            r_b = r_p_train[idx]
            h_b = h_train[idx]
            optimizer.zero_grad(set_to_none=True)
            h_hat = model(r_b)
            loss = loss_fn(h_hat, h_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * idx.shape[0]

        train_loss = train_loss_sum / max(n_train, 1)
        val_loss, val_nmse_db = _eval_model_loss_and_nmse(
            model, r_p_val, h_val, loss_fn, batch_size=max(batch_size, 512)
        )
        scheduler.step(val_loss)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_nmse_db": float(val_nmse_db),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if stopper.step(val_loss, model, epoch):
            break

    stopper.restore_best(model)
    model.eval()
    W_ammse = (
        model.export_linear_filter()
        if f_mode in {"global_token", "trainable_shared"}
        else None
    )
    return {
        "model": model,
        "W_ammse": W_ammse,
        "history": history,
        "best_val_loss": stopper.best_loss,
        "best_epoch": stopper.best_epoch,
    }


def train_ra_ammse(
    cfg: dict[str, Any],
    W_ammse: torch.Tensor,
    ranks: Sequence[int],
    H_train: torch.Tensor,
    H_val: torch.Tensor,
    spec: SSBGridSpec,
    snr_db: float,
    device: str | torch.device = "cuda:0",
    loss_type: str | None = None,
    seed: int | None = None,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train RAModule low-rank cascade on frozen W_ammse and export SVD factors (A, B)."""
    dev = torch.device(device)
    model_cfg = cfg["model"]
    base_seed = int(cfg.get("seed", 42) if seed is None else seed)

    r_p_train, h_train, _ = generate_noisy_pilots(
        H_train, spec, snr_db=snr_db, seed=base_seed + int(round(snr_db * 100)), device=dev
    )
    r_p_val, h_val, _ = generate_noisy_pilots(
        H_val, spec, snr_db=snr_db, seed=base_seed + 100000 + int(round(snr_db * 100)), device=dev
    )

    l_type = loss_type or model_cfg.get("loss_type", "mse")
    loss_fn = build_loss(loss_type=l_type, huber_delta=float(model_cfg.get("huber_delta", 1.0)))

    torch.manual_seed(base_seed)
    ra_model = RAModule(W_ammse=W_ammse.to(dev), ranks=list(ranks)).to(dev)

    optimizer = Adam(ra_model.parameters(), lr=float(model_cfg.get("lr", 3e-4)))
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.7, patience=4)
    stopper = EarlyStopping(patience=int(model_cfg.get("patience", 15)))

    batch_size = int(model_cfg.get("batch_size", 256))
    max_epochs = int(epochs_override if epochs_override is not None else model_cfg.get("epochs", 120))
    n_train = r_p_train.shape[0]
    perm_gen = torch.Generator(device=dev)
    perm_gen.manual_seed(base_seed + 13)

    history: list[dict[str, float]] = []
    for epoch in range(max_epochs):
        ra_model.train()
        perm = torch.randperm(n_train, generator=perm_gen, device=dev)
        train_loss_sum = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            r_b = r_p_train[idx]
            h_b = h_train[idx]
            optimizer.zero_grad(set_to_none=True)
            h_hat = ra_model(r_b)
            loss = loss_fn(h_hat, h_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ra_model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * idx.shape[0]

        train_loss = train_loss_sum / max(n_train, 1)
        val_loss, val_nmse_db = _eval_model_loss_and_nmse(
            ra_model, r_p_val, h_val, loss_fn, batch_size=max(batch_size, 512)
        )
        scheduler.step(val_loss)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_nmse_db": float(val_nmse_db),
            }
        )
        if stopper.step(val_loss, ra_model, epoch):
            break

    stopper.restore_best(ra_model)
    ra_model.eval()
    A, B, svd_err = ra_model.export_low_rank_factors(tol=1e-4)
    return {
        "ra_model": ra_model,
        "A": A,
        "B": B,
        "svd_err": float(svd_err),
        "history": history,
        "best_val_loss": stopper.best_loss,
        "best_epoch": stopper.best_epoch,
    }


def evaluate_snr_sweep(
    H_train: torch.Tensor,
    H_test: torch.Tensor,
    spec: SSBGridSpec,
    snr_list: Sequence[float],
    ammse_filters: dict[float, torch.Tensor] | None = None,
    ra_factors: dict[float, dict[int, tuple[torch.Tensor, torch.Tensor]]] | None = None,
    device: str | torch.device = "cuda:0",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate LS, 1D/2D-LMMSE, A-MMSE, RA-A-MMSE, and Oracle [Ref] across SNRs."""
    dev = torch.device(device)
    spec_dev = SSBGridSpec(
        pci=spec.pci,
        grid_mode=spec.grid_mode,
        i_ssb=spec.i_ssb,
        n_hf=spec.n_hf,
        device=str(dev),
    )

    H_train_dev = H_train.to(device=dev, dtype=torch.complex64)
    h_train_vec = vec_grid(H_train_dev)
    H_test_dev = H_test.to(device=dev, dtype=torch.complex64)
    h_test_vec = vec_grid(H_test_dev)

    ls_est = LSChannelEstimator(spec_dev)
    fir_est = OAIFilt8FIREstimator(spec_dev)
    plugin_2d = PluginLMMSE2DEstimator()
    plugin_2d.fit(h_train_vec, spec_dev.pilot_flat_indices)
    nominal_2d = NominalMismatchedLMMSE2DEstimator(spec=spec_dev)
    plugin_1d = PluginLMMSE1DEstimator()
    plugin_1d.fit(H_train_dev, spec_dev)

    rows: list[dict[str, Any]] = []
    for snr_db in snr_list:
        snr_f = float(snr_db)
        r_p_test, _, sigma2 = generate_noisy_pilots(
            H_test_dev,
            spec_dev,
            snr_db=snr_f,
            seed=int(seed) + 200000 + int(round(snr_f * 100)),
            device=dev,
        )

        with torch.no_grad():
            preds: dict[str, torch.Tensor] = {
                "LS": ls_est.estimate(r_p_test),
                "LS + FIR (OAI filt8)": fir_est.estimate(r_p_test),
                "1D-LMMSE": plugin_1d.estimate(r_p_test, sigma2),
                "Nominal-Mismatched 2D-LMMSE": nominal_2d.estimate(r_p_test, sigma2),
                "Sample Plug-in 2D-LMMSE": plugin_2d.estimate(r_p_test, sigma2),
            }
            if ammse_filters and snr_f in ammse_filters:
                W = ammse_filters[snr_f].to(dev)
                preds["A-MMSE"] = AMMSEModel.apply_linear_filter(W, r_p_test)
            if ra_factors and snr_f in ra_factors:
                for rank, (A, B) in ra_factors[snr_f].items():
                    preds[f"RA-A-MMSE (r={rank})"] = RAModule.apply_ra_filter(
                        A.to(dev), B.to(dev), r_p_test
                    )
            preds["Test-Pop Oracle LMMSE [Ref]"] = OracleLMMSEEstimator.estimate_test_population_oracle(
                h_test_vec, r_p_test, spec_dev.pilot_flat_indices, sigma2
            )
            preds["Per-Frame Oracle LMMSE [Ref]"] = OracleLMMSEEstimator.estimate_per_frame_oracle(
                h_test_vec, r_p_test, spec_dev.pilot_flat_indices, sigma2
            )

            for method_name, h_pred in preds.items():
                metrics = evaluate_predictions(h_pred, h_test_vec, spec_dev.pbch_flat_indices)
                rows.append(
                    {
                        "snr_db": snr_f,
                        "method": method_name,
                        "nmse_full": metrics["nmse_full"],
                        "nmse_full_db": metrics["nmse_full_db"],
                        "nmse_pbch": metrics["nmse_pbch"],
                        "nmse_pbch_db": metrics["nmse_pbch_db"],
                    }
                )
    return rows


def generate_noisy_pilots_multi_pci(
    H_grid: torch.Tensor,
    pci: torch.Tensor,
    snr_db: float,
    seed: int = 42,
    grid_mode: str = "pbch_symbols",
    device: str | torch.device = "cuda:0",
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Generate deterministic de-rotated noisy pilots ``r_p = h_p + z_bar`` for mixed PCIs.

    Because QPSK DM-RS sequences are unit-modulus and ``z ~ CN(0, sigma2 I)`` is circularly
    symmetric, ``D_p^H (h_p * x_p + z_p)`` is statistically identical to ``h_p + z_bar``.
    Pilots are extracted per sample according to ``v = pci[b] % 4``.
    """
    dev = torch.device(device)
    H_dev = H_grid.to(device=dev, dtype=torch.complex64)
    h_vec = vec_grid(H_dev)
    pci_v = (pci.to(device=dev, dtype=torch.long).reshape(-1)) % 4
    B = int(H_dev.shape[0])
    if pci_v.shape[0] != B:
        raise ValueError(f"pci length ({pci_v.shape[0]}) must match H_grid batch size B={B}.")

    specs = {v: SSBGridSpec(pci=v, grid_mode=grid_mode, device=str(dev)) for v in range(4)}
    h_p = torch.empty((B, SSBGridSpec.NUM_PILOTS), dtype=torch.complex64, device=dev)
    for v in range(4):
        mask = pci_v == v
        if bool(torch.any(mask)):
            h_p[mask] = h_vec[mask][:, specs[v].pilot_flat_indices]

    sigma2 = 10.0 ** (-float(snr_db) / 10.0)
    std = (sigma2 / 2.0) ** 0.5
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    z_re = torch.randn(h_p.shape, device=dev, dtype=torch.float32, generator=gen) * std
    z_im = torch.randn(h_p.shape, device=dev, dtype=torch.float32, generator=gen) * std
    r_p = h_p + torch.complex(z_re, z_im)
    return r_p, h_vec, float(sigma2)


def evaluate_predictions_multi_pci(
    h_pred: torch.Tensor,
    h_true: torch.Tensor,
    pci: torch.Tensor,
    grid_mode: str = "pbch_symbols",
) -> dict[str, float]:
    """Compute full-grid and exact per-PCI PBCH (432 RE) NMSE metrics for mixed-PCI batches."""
    import math

    nmse_full = compute_nmse(h_pred, h_true)
    pci_v = (pci.to(device=h_true.device, dtype=torch.long).reshape(-1)) % 4
    specs = {
        v: SSBGridSpec(pci=v, grid_mode=grid_mode, device=str(h_true.device))
        for v in range(4)
    }

    pbch_ratios = torch.empty((h_true.shape[0],), dtype=torch.float64, device=h_true.device)
    for v in range(4):
        mask = pci_v == v
        if not bool(torch.any(mask)):
            continue
        p_idx = specs[v].pbch_flat_indices
        diff_v = (h_pred[mask][:, p_idx] - h_true[mask][:, p_idx]).to(torch.complex128)
        true_v = h_true[mask][:, p_idx].to(torch.complex128)
        num = torch.sum(diff_v.real ** 2 + diff_v.imag ** 2, dim=-1)
        den = torch.sum(true_v.real ** 2 + true_v.imag ** 2, dim=-1).clamp_min(1e-12)
        pbch_ratios[mask] = num / den

    nmse_pbch = float(torch.mean(pbch_ratios).item())
    return {
        "nmse_full": float(nmse_full),
        "nmse_full_db": 10.0 * math.log10(max(float(nmse_full), 1e-12)),
        "nmse_pbch": float(nmse_pbch),
        "nmse_pbch_db": 10.0 * math.log10(max(float(nmse_pbch), 1e-12)),
    }


def evaluate_scenario_estimators(
    H_test: torch.Tensor,
    pci_test: torch.Tensor,
    snr_list: Sequence[float],
    grid_mode: str = "pbch_symbols",
    H_cov_ref: torch.Tensor | None = None,
    include_nominal_2d: bool = False,
    extra_estimators: dict[str, Any] | None = None,
    device: str | torch.device = "cuda:0",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate reusable classical estimators across SNRs on fixed- or mixed-PCI scenarios.

    Evaluates by default:
      - ``LS + 1D Linear`` (comb-4 linear interpolation, boundary hold)
      - ``LS + FIR (OAI filt8)`` (Q14 fixed-weight 8-tap FIR)
      - ``Empirical 2D-LMMSE [Lower Bound]`` (ensemble covariance sliced per ``v = PCI % 4``)

    Optional ``extra_estimators`` maps ``method_name -> callable(r_p, pci, sigma2) -> h_pred``.
    """
    dev = torch.device(device)
    H_test_dev = H_test.to(device=dev, dtype=torch.complex64)
    h_test_vec = vec_grid(H_test_dev)
    pci_dev = pci_test.to(device=dev, dtype=torch.long)

    ls_multi = MultiShiftEstimatorWrapper(
        lambda s: LSChannelEstimator(s, boundary_mode="hold", use_q14=False),
        grid_mode=grid_mode,
        device=str(dev),
        needs_sigma2=False,
    )
    fir_multi = MultiShiftEstimatorWrapper(
        lambda s: OAIFilt8FIREstimator(s, use_q14=True),
        grid_mode=grid_mode,
        device=str(dev),
        needs_sigma2=False,
    )
    emp_lmmse = Empirical2DLMMSELowerBound(grid_mode=grid_mode).fit(
        h_test_vec if H_cov_ref is None else vec_grid(H_cov_ref.to(device=dev, dtype=torch.complex64))
    )
    nom_multi = (
        MultiShiftEstimatorWrapper(
            lambda s: NominalMismatchedLMMSE2DEstimator(s),
            grid_mode=grid_mode,
            device=str(dev),
            needs_sigma2=True,
        )
        if include_nominal_2d
        else None
    )

    rows: list[dict[str, Any]] = []
    for snr_db in snr_list:
        snr_f = float(snr_db)
        r_p, _, sigma2 = generate_noisy_pilots_multi_pci(
            H_test_dev,
            pci=pci_dev,
            snr_db=snr_f,
            seed=int(seed) + 300000 + int(round(snr_f * 100)),
            grid_mode=grid_mode,
            device=dev,
        )

        with torch.no_grad():
            preds: dict[str, torch.Tensor] = {
                "LS + 1D Linear": ls_multi.estimate(r_p, pci=pci_dev),
                "LS + FIR (OAI filt8)": fir_multi.estimate(r_p, pci=pci_dev),
            }
            if nom_multi is not None:
                preds["Nominal-Mismatched 2D-LMMSE"] = nom_multi.estimate(
                    r_p, pci=pci_dev, sigma2=sigma2
                )
            if extra_estimators:
                for name, fn in extra_estimators.items():
                    preds[name] = fn(r_p, pci_dev, sigma2)
            preds["Empirical 2D-LMMSE [Lower Bound]"] = emp_lmmse.estimate(
                r_p, sigma2=sigma2, pci=pci_dev
            )

            for method_name, h_pred in preds.items():
                metrics = evaluate_predictions_multi_pci(
                    h_pred, h_test_vec, pci=pci_dev, grid_mode=grid_mode
                )
                rows.append(
                    {
                        "snr_db": snr_f,
                        "method": method_name,
                        "nmse_full": metrics["nmse_full"],
                        "nmse_full_db": metrics["nmse_full_db"],
                        "nmse_pbch": metrics["nmse_pbch"],
                        "nmse_pbch_db": metrics["nmse_pbch_db"],
                    }
                )
    return rows
