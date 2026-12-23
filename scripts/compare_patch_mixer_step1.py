"""Head-to-head GPU comparison: PatchMixerAMMSE (12x3 vs 12x1, no pos_emb) vs Transformer A-MMSE on USRP Step 1."""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.data.scenarios import generate_scenario_dataset
from src.eval.runner import (
    EarlyStopping,
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.eval.step1_runner import build_ls2d_preinterpolator
from src.models.ammse import AMMSEModel, PatchMixerAMMSE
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
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything


def train_patch_mixer_snr(
    h_init_tr: torch.Tensor,
    h_tr: torch.Tensor,
    pci_tr: torch.Tensor,
    h_init_va: torch.Tensor,
    h_va: torch.Tensor,
    pci_va: torch.Tensor,
    patch_size: tuple[int, int],
    d_model: int = 128,
    d_token_mix: int = 64,
    d_channel_mix: int = 256,
    num_layers: int = 2,
    lr: float = 1e-3,
    eta_min: float = 2e-5,
    epochs: int = 1000,
    eval_every: int = 10,
    patience: int = 200,
    seed: int = 42,
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = PatchMixerAMMSE(
        n_subcarriers=240,
        n_symbols=3,
        patch_size=patch_size,
        d_model=d_model,
        d_token_mix=d_token_mix,
        d_channel_mix=d_channel_mix,
        num_layers=num_layers,
        dropout=0.0,
        filter_mode="global_token",
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = Adam(model.parameters(), lr=lr)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=eta_min)
    stopper = EarlyStopping(patience=max(1, patience // eval_every))

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            W = model.generate_filter(h_init_tr[:1])
        h_hat = h_init_tr @ W[0].T
        loss = pbch_masked_nmse_loss(h_hat, h_tr, pci_tr, grid_mode="pbch_symbols")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                W_val = model.generate_filter(h_init_va[:1])
                v_loss = pbch_masked_nmse_loss(
                    h_init_va @ W_val[0].T, h_va, pci_va, grid_mode="pbch_symbols"
                ).item()
            if stopper.step(v_loss, model, ep):
                break

    elapsed = time.perf_counter() - t0
    stopper.restore_best(model)
    model.eval()
    W_best = model.export_linear_filter().detach().cpu()
    return {
        "W": W_best,
        "best_epoch": int(stopper.best_epoch),
        "best_val_nmse_db": float(10.0 * math.log10(max(stopper.best_loss, 1e-12))),
        "elapsed_s": float(elapsed),
        "n_params": int(n_params),
        "num_tokens": int(model.num_tokens),
    }


def main() -> None:
    seed = 42
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)

    scenarios = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
    snr_list = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0]
    patch_configs = [
        ("PatchMixer-12x3", (12, 3)),
        ("PatchMixer-12x1", (12, 1)),
    ]

    all_rows: list[dict[str, Any]] = []
    ls2d = build_ls2d_preinterpolator(grid_mode="pbch_symbols", boundary_mode="hold", device=dev)

    for scenario in scenarios:
        print(f"\n==================== {scenario} ====================")
        ds_path = Path(f"data/processed/{scenario}_20000t_seed42.pt")
        if ds_path.exists():
            ds = torch.load(ds_path, map_location="cpu", weights_only=False)
        else:
            print(f"[Data] Generating {scenario} (20000 trajectories, seed={seed})...")
            t_gen = time.perf_counter()
            ds = generate_scenario_dataset(
                scenario=scenario,
                num_trajectories=20000,
                frames_per_traj=1,
                apply_impairments=True,
                stratify_pci=True,
                num_param_buckets=40,
                seed=seed,
                device=dev_str,
            )
            ds_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ds, ds_path)
            print(f"[Data] Saved {ds_path} ({time.perf_counter() - t_gen:.1f}s)")
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)

        H_tr, pci_tr = sp.train["H"], sp.train["pci"].to(dev)
        H_va, pci_va = sp.val["H"], sp.val["pci"].to(dev)
        H_te, pci_te = sp.test["H"], sp.test["pci"].to(dev)
        n_test = int(H_te.shape[0])

        # Load existing Transformer A-MMSE filters if available
        tf_ckpt_path = Path(f"models/step1_{scenario}_ammse_ls2d.pt")
        if tf_ckpt_path.exists():
            tf_ckpt = torch.load(tf_ckpt_path, map_location="cpu", weights_only=False)
            tf_filters: dict[float, torch.Tensor] | None = {float(k): v for k, v in tf_ckpt["filters"].items()}
        else:
            print(f"[Info] {tf_ckpt_path} not found; skipping Transformer-AMMSE comparison.")
            tf_filters = None

        # Pre-generate deterministic PBCH TX symbols
        tx_gen = torch.Generator(device="cpu").manual_seed(seed + 77777)
        mib_bits = torch.randint(0, 2, (n_test, BCH_MIB_BITS), generator=tx_gen, dtype=torch.int64).to(dev)
        payload_bits = bch_payload_generate(mib_bits, sfn=0, n_hf=0, ssb_index=0, l_max=8)
        x_pbch = pbch_encode_multi_pci(payload_bits, pci=pci_te, ssb_index=0, l_max=8, device=dev)
        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))
        h_true_d = extract_pbch_re_multi_pci(h_te_vec, pci=pci_te, grid_mode="pbch_symbols")

        for snr_db in snr_list:
            snr_tag = int(round(snr_db * 100))
            rp_tr, h_tr, _ = generate_noisy_pilots_multi_pci(H_tr, pci_tr, snr_db, seed=seed + snr_tag, device=dev)
            rp_va, h_va, _ = generate_noisy_pilots_multi_pci(H_va, pci_va, snr_db, seed=seed + 100000 + snr_tag, device=dev)
            rp_te, _, sigma2 = generate_noisy_pilots_multi_pci(H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev)

            with torch.no_grad():
                hi_tr = ls2d.estimate(rp_tr, pci_tr)
                hi_va = ls2d.estimate(rp_va, pci_va)
                hi_te = ls2d.estimate(rp_te, pci_te)

            data_gen = torch.Generator(device=dev).manual_seed(seed + 500000 + snr_tag)
            std = math.sqrt(sigma2 / 2.0)
            z_d = torch.complex(
                torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
                torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
            )
            y_d = h_true_d * x_pbch + z_d

            candidates: list[tuple[str, torch.Tensor, float, int, int]] = []
            if tf_filters is not None and snr_db in tf_filters:
                candidates.append(("Transformer-AMMSE", tf_filters[snr_db], float("nan"), 1440, 0))
            for name, psize in patch_configs:
                res = train_patch_mixer_snr(
                    hi_tr, h_tr, pci_tr, hi_va, h_va, pci_va,
                    patch_size=psize, seed=seed, device=dev,
                )
                candidates.append((name, res["W"], res["elapsed_s"], res["num_tokens"], res["n_params"]))

            line_parts = [f"SNR={snr_db:5.1f} dB"]
            for name, W_cpu, elapsed_s, n_tok, n_par in candidates:
                with torch.no_grad():
                    h_pred = AMMSEModel.apply_linear_filter(W_cpu.to(dev), hi_te)
                    m = evaluate_predictions_multi_pci(h_pred, h_te_vec, pci_te, grid_mode="pbch_symbols")
                    h_est_d = extract_pbch_re_multi_pci(h_pred, pci_te, grid_mode="pbch_symbols")
                    eq_syms, no_eff = equalize_pbch_siso(y_d, h_est_d, sigma2=sigma2)
                    dec = pbch_decode_multi_pci(eq_syms, no_eff, pci=pci_te, ssb_index=0, l_max=8, list_size=8)
                    bler = float(dec["block_error"].float().mean().item())

                all_rows.append(
                    {
                        "scenario": scenario,
                        "snr_db": snr_db,
                        "method": name,
                        "num_tokens": n_tok,
                        "train_params": n_par,
                        "train_time_s": round(elapsed_s, 2) if math.isfinite(elapsed_s) else None,
                        "nmse_pbch_db": round(float(m["nmse_pbch_db"]), 4),
                        "bler": round(bler, 6),
                    }
                )
                t_str = f"/{elapsed_s:4.1f}s" if math.isfinite(elapsed_s) else ""
                line_parts.append(f"{name}: {m['nmse_pbch_db']:6.2f} dB ({bler*100:5.2f}%{t_str})")
            print(" | ".join(line_parts))

    out_csv = Path("reports/step1_patch_mixer_12x3_vs_12x1.csv")
    out_json = Path("reports/step1_patch_mixer_12x3_vs_12x1.json")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\n[Done] Saved {out_csv} and {out_json}")


if __name__ == "__main__":
    main()
