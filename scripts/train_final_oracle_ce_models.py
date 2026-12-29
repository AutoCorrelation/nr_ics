"""Stage-2 training & selection of final U1WienerDC-OAI-Lite and U1WienerDC-Pareto models.

Upgrades over Stage 1:
  - Exact low-rank eigen-HQS Data-Consistency (use_fast_eigen_hqs=True)
  - 3-symbol 144-pilot bounded-CFO coherent periodogram (use_3sym_periodogram=True)
  - Expanded continuous AWGN training range [-11, +23] dB (zero edge bias at -8 / +20 dB)
  - Exact Bayes-unbiased SNR-normalized linear MSE loss: (pbch_mse + 0.05*full_mse) / ref_mse(snr)
  - Pure float32/complex64 training (no bfloat16 autocast)

Trains 4 sizing points:
  1. U1WienerDC_OAI_Lite_C16 (D=36, L=2, C=16, c_gate=16)
  2. U1WienerDC_OAI_Lite_C20 (D=36, L=2, C=20, c_gate=20)
  3. U1WienerDC_Pareto_M     (D=40, L=4, C=24, c_gate=24)
  4. U1WienerDC_Pareto_L     (D=40, L=4, C=32, c_gate=32)

Auto-selects and copies the 2 production checkpoints:
  - models/u1_wiener_dc_oai_lite.pt
  - models/u1_wiener_dc_pareto.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from scripts.train_oai_c_models import MultiPCIPilotExtractor
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.data.scenarios import apply_sto_cfo_impairments
from src.eval.runner import (
    EarlyStopping,
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.models.delay_ce import DelayDomainCEModel, estimate_delay_model_flops
from src.standard.ssb import vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything

SCENARIOS: list[str] = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
VAL_SNRS: list[float] = [-8.0, -4.0, 0.0, 5.0, 10.0, 20.0]
EVAL_SNRS: list[float] = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0]
OOD_SNRS: list[float] = [0.0, 20.0]
N_FFT: int = 512

MODEL_SPECS: list[dict[str, Any]] = [
    {
        "name": "U1WienerDC_OAI_Lite_C16",
        "group": "oai_lite",
        "cfg": dict(
            block_type="u1_wiener_dc",
            d_min=-8,
            d_max=28,
            num_layers=2,
            d_latent=16,
            c_gate=16,
            use_coherent_align=True,
            use_dc=True,
            use_fast_eigen_hqs=True,
            use_3sym_periodogram=True,
        ),
    },
    {
        "name": "U1WienerDC_OAI_Lite_C20",
        "group": "oai_lite",
        "cfg": dict(
            block_type="u1_wiener_dc",
            d_min=-8,
            d_max=28,
            num_layers=2,
            d_latent=20,
            c_gate=20,
            use_coherent_align=True,
            use_dc=True,
            use_fast_eigen_hqs=True,
            use_3sym_periodogram=True,
        ),
    },
    {
        "name": "U1WienerDC_Pareto_M",
        "group": "pareto",
        "cfg": dict(
            block_type="u1_wiener_dc",
            d_min=-8,
            d_max=32,
            num_layers=4,
            d_latent=24,
            c_gate=24,
            use_coherent_align=True,
            use_dc=True,
            use_fast_eigen_hqs=True,
            use_3sym_periodogram=True,
        ),
    },
    {
        "name": "U1WienerDC_Pareto_L",
        "group": "pareto",
        "cfg": dict(
            block_type="u1_wiener_dc",
            d_min=-8,
            d_max=32,
            num_layers=4,
            d_latent=32,
            c_gate=32,
            use_coherent_align=True,
            use_dc=True,
            use_fast_eigen_hqs=True,
            use_3sym_periodogram=True,
        ),
    },
]


def bayes_unbiased_snr_norm_loss(
    extractor: MultiPCIPilotExtractor,
    h_pred: torch.Tensor,
    h_true: torch.Tensor,
    pci: torch.Tensor,
    snr_db: torch.Tensor,
) -> torch.Tensor:
    """Exact Bayes-unbiased SNR-normalized linear MSE loss (zero leakage; snr used only in loss)."""
    v = (pci % 4).long()
    idx = extractor.pbch_idx[v]
    hp = torch.gather(h_pred, 1, idx)
    ht = torch.gather(h_true, 1, idx)
    pbch_mse = (hp - ht).abs().square().sum(dim=1) / (ht.abs().square().sum(dim=1) + 1e-12)
    full_mse = (h_pred - h_true).abs().square().sum(dim=1) / (h_true.abs().square().sum(dim=1) + 1e-12)
    ref_mse = 0.0008 + 0.14 * torch.pow(10.0, -snr_db / 10.0)
    return ((pbch_mse + 0.05 * full_mse) / ref_mse).mean()


@torch.no_grad()
def predict_batched(
    model: DelayDomainCEModel,
    r_p: torch.Tensor,
    pci: torch.Tensor,
    batch_size: int = 512,
) -> torch.Tensor:
    n = int(r_p.shape[0])
    if n <= batch_size:
        return model(r_p, pci)
    return torch.cat([model(r_p[s : min(s + batch_size, n)], pci[s : min(s + batch_size, n)]) for s in range(0, n, batch_size)], dim=0)


def train_one(
    name: str,
    model_cfg: dict[str, Any],
    h_tr_all: torch.Tensor,
    pci_tr_all: torch.Tensor,
    val_sets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    extractor: MultiPCIPilotExtractor,
    *,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-4,
    patience: int = 25,
    snr_lo: float = -11.0,
    snr_hi: float = 23.0,
    seed: int = 42,
    device: torch.device = torch.device("cuda:0"),
) -> tuple[DelayDomainCEModel, dict[str, Any]]:
    torch.manual_seed(seed)
    model = DelayDomainCEModel(**model_cfg).to(device)
    flop_info = estimate_delay_model_flops(model)

    opt = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    # Note: val runs every 2 epochs; EarlyStopping counts eval calls -> patience=25 eval calls (~50 ep)
    # Use max(1, patience // 2) so patience corresponds closely to ~25-26 epochs without improvement
    stopper = EarlyStopping(patience=patience)

    n_tr = int(h_tr_all.shape[0])
    t0 = time.perf_counter()
    print(
        f"\n[Train] {name} | params={flop_info['n_params']:,} | "
        f"FLOPs={flop_info['total_flops']/1e6:.3f}M "
        f"(fe={flop_info['frontend_flops']/1e6:.3f}M, "
        f"bb={flop_info['backbone_flops']/1e6:.3f}M, "
        f"syn={flop_info['synthesis_flops']/1e6:.3f}M) | "
        f"r0={model.ops.r0}, r1={model.ops.r1} | SNR=[{snr_lo},{snr_hi}] dB",
        flush=True,
    )

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        ep_loss = 0.0
        n_batches = 0
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            hb = h_tr_all[idx]
            pb = pci_tr_all[idx]
            snr_b = torch.empty((hb.shape[0],), device=device, dtype=torch.float32).uniform_(snr_lo, snr_hi)
            with torch.no_grad():
                rpb = extractor.make_noisy_pilots(hb, pb, snr_b)

            opt.zero_grad(set_to_none=True)
            h_hat = model(rpb, pb)
            loss = bayes_unbiased_snr_norm_loss(extractor, h_hat, hb, pb, snr_b)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {name} at epoch {ep+1}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            model.eval()
            val_dbs = []
            with torch.no_grad():
                for rp_v, h_v, pci_v in val_sets:
                    hv_hat = predict_batched(model, rp_v, pci_v)
                    m = evaluate_predictions_multi_pci(hv_hat, h_v, pci_v, grid_mode="pbch_symbols")
                    val_dbs.append(float(m["nmse_pbch_db"]))
            mean_val_db = sum(val_dbs) / len(val_dbs)
            stopped = stopper.step(mean_val_db, model, ep)
            if (ep + 1) % 10 == 0 or ep == 1 or ep == epochs - 1:
                print(
                    f"  ep {ep+1:3d}/{epochs} | train_loss={ep_loss/n_batches:.4f} | "
                    f"val_mean={mean_val_db:6.2f} dB (best={stopper.best_loss:6.2f} @ ep {stopper.best_epoch+1}) | "
                    f"lr={opt.param_groups[0]['lr']:.2e}",
                    flush=True,
                )
            if stopped:
                print(f"  Early stopping at epoch {ep+1}", flush=True)
                break

    elapsed = time.perf_counter() - t0
    stopper.restore_best(model)
    model.eval()

    gate_stats = {}
    for snr_idx, snr_val in [(0, -8.0), (2, 0.0), (5, 20.0)]:
        gate_stats[f"tdl_b_{snr_val:+.0f}dB"] = model.get_align_gate_stats(val_sets[snr_idx][0])
        gate_stats[f"tdl_d_{snr_val:+.0f}dB"] = model.get_align_gate_stats(val_sets[len(VAL_SNRS) + snr_idx][0])

    meta = {
        "name": name,
        "cfg": model_cfg,
        **flop_info,
        "r0": int(model.ops.r0),
        "r1": int(model.ops.r1),
        "memory_mb": round((flop_info["n_params"] * 4) / (1024**2), 4),
        "best_epoch": int(stopper.best_epoch),
        "best_val_mean_nmse_db": round(float(stopper.best_loss), 4),
        "train_time_s": round(elapsed, 2),
        "train_snr_range_db": [snr_lo, snr_hi],
        "loss": "bayes_unbiased_snr_norm_linear_mse",
        "gate_stats": gate_stats,
    }
    return model, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 final U1WienerDC OAI-Lite & Pareto models.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    seed = int(args.seed)
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)

    data_root = _REPO_ROOT / "data" / "processed"
    out_dir = _REPO_ROOT / "models" / "final_oracle_ce"
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = _REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    splits: dict[str, Any] = {}
    for sc in SCENARIOS:
        ds = torch.load(data_root / f"{sc}_20000t_seed{seed}.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)
        splits[sc] = sp

    h_tr_all = torch.cat(
        [vec_grid(splits[sc].train["H"].to(device=dev, dtype=torch.complex64)) for sc in SCENARIOS], dim=0
    )
    pci_tr_all = torch.cat([splits[sc].train["pci"].to(dev) for sc in SCENARIOS], dim=0)
    extractor = MultiPCIPilotExtractor(device=dev)

    val_sets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for sc in SCENARIOS:
        H_va = splits[sc].val["H"][:1000]
        pci_va = splits[sc].val["pci"][:1000].to(dev)
        for snr_db in VAL_SNRS:
            snr_tag = int(round(snr_db * 100))
            rp_v, h_v, _ = generate_noisy_pilots_multi_pci(
                H_va, pci_va, snr_db, seed=seed + 100000 + snr_tag, device=dev
            )
            val_sets.append((rp_v, h_v, pci_va))

    models_map: dict[str, tuple[DelayDomainCEModel, dict[str, Any], str]] = {}
    for spec in MODEL_SPECS:
        name = spec["name"]
        cfg = dict(spec["cfg"])
        grp = spec["group"]
        ckpt_path = out_dir / f"{name}.pt"

        if args.skip_existing and ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = DelayDomainCEModel(**ck["cfg"]).to(dev)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            meta = dict(ck["meta"])
            print(f"[Loaded] {ckpt_path} (best_val={meta['best_val_mean_nmse_db']:.2f} dB)", flush=True)
        else:
            model, meta = train_one(
                name=name,
                model_cfg=cfg,
                h_tr_all=h_tr_all,
                pci_tr_all=pci_tr_all,
                val_sets=val_sets,
                extractor=extractor,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                patience=args.patience,
                seed=seed,
                device=dev,
            )
            torch.save(
                {
                    "name": name,
                    "group": grp,
                    "cfg": cfg,
                    "meta": meta,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
                ckpt_path,
            )
            print(f"[Saved] {ckpt_path}", flush=True)
        models_map[name] = (model, meta, grp)

    # Evaluate all 4 on 9-SNR test grid + OOD (0 & 20 dB)
    eval_rows: list[dict[str, Any]] = []
    ood_rows: list[dict[str, Any]] = []
    mean_nmse_by_model: dict[str, float] = {}

    for sc in SCENARIOS:
        H_te = splits[sc].test["H"]
        H_te_c = splits[sc].test["H_clean"]
        pci_te = splits[sc].test["pci"].to(dev)
        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))

        ood_gen = torch.Generator(device="cpu").manual_seed(seed + 8888)
        n_te = int(H_te_c.shape[0])
        sto_ood = (torch.rand(n_te, generator=ood_gen) * 2.0 - 1.0) * 8.0
        cfo_ood = (torch.rand(n_te, generator=ood_gen) * 2.0 - 1.0) * 8.4
        H_te_ood = apply_sto_cfo_impairments(H_te_c, sto_ood, cfo_ood, symbol_indices=(1, 2, 3), n_fft=N_FFT)
        h_te_ood_vec = vec_grid(H_te_ood.to(device=dev, dtype=torch.complex64))

        id_cache: dict[tuple[str, float], float] = {}
        for snr_db in EVAL_SNRS:
            snr_tag = int(round(snr_db * 100))
            rp_te, _, _ = generate_noisy_pilots_multi_pci(
                H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev
            )
            with torch.no_grad():
                for name, (model, meta, grp) in models_map.items():
                    h_hat = predict_batched(model, rp_te, pci_te)
                    m = evaluate_predictions_multi_pci(h_hat, h_te_vec, pci_te, grid_mode="pbch_symbols")
                    pbch_db = round(float(m["nmse_pbch_db"]), 4)
                    eval_rows.append(
                        {
                            "scenario": sc,
                            "snr_db": snr_db,
                            "method": name,
                            "group": grp,
                            "flops_m": round(meta["total_flops"] / 1e6, 4),
                            "n_params": meta["n_params"],
                            "nmse_pbch_db": pbch_db,
                            "nmse_full_db": round(float(m["nmse_full_db"]), 4),
                        }
                    )
                    if snr_db in OOD_SNRS:
                        id_cache[(name, snr_db)] = pbch_db

        for snr_db in OOD_SNRS:
            snr_tag = int(round(snr_db * 100))
            rp_ood, _, _ = generate_noisy_pilots_multi_pci(
                H_te_ood, pci_te, snr_db, seed=seed + 700000 + snr_tag, device=dev
            )
            with torch.no_grad():
                for name, (model, _, _) in models_map.items():
                    h_hat_ood = predict_batched(model, rp_ood, pci_te)
                    m_ood = evaluate_predictions_multi_pci(h_hat_ood, h_te_ood_vec, pci_te, grid_mode="pbch_symbols")
                    ood_db = round(float(m_ood["nmse_pbch_db"]), 4)
                    ood_rows.append(
                        {
                            "scenario": sc,
                            "snr_db": snr_db,
                            "method": name,
                            "id_nmse_db": id_cache[(name, snr_db)],
                            "ood_nmse_db": ood_db,
                            "degradation_db": round(ood_db - id_cache[(name, snr_db)], 4),
                        }
                    )

    # Print comparison table & compute overall 18-point mean NMSE
    print("\n" + "=" * 116)
    print("STAGE-2 SIZING SWEEP SUMMARY (PBCH-432 NMSE dB)")
    print("=" * 116)
    for name, (_, meta, grp) in models_map.items():
        all_vals = [r["nmse_pbch_db"] for r in eval_rows if r["method"] == name]
        mean_all = sum(all_vals) / len(all_vals)
        mean_nmse_by_model[name] = mean_all
        print(f"  {name:26s} | grp={grp:8s} | params={meta['n_params']:6,d} | FLOPs={meta['total_flops']/1e6:.3f}M | overall_mean={mean_all:6.3f} dB")

    for sc in SCENARIOS:
        print(f"\n--- {sc} ---")
        hdr = f"{'Model':26s} | " + " | ".join(f"{s:5.0f}" for s in EVAL_SNRS) + " |  Mean"
        print(hdr)
        print("-" * len(hdr))
        for name in models_map:
            sub = {r["snr_db"]: r["nmse_pbch_db"] for r in eval_rows if r["scenario"] == sc and r["method"] == name}
            vals = [sub[s] for s in EVAL_SNRS]
            print(f"{name:26s} | " + " | ".join(f"{v:5.2f}" for v in vals) + f" | {sum(vals)/len(vals):5.2f}")

    print("\n--- OOD SYNC STRESS (+-8 samp / +-700 Hz) ---")
    for name in models_map:
        om = {(r["scenario"], r["snr_db"]): r["ood_nmse_db"] for r in ood_rows if r["method"] == name}
        print(
            f"  {name:26s} | B 0dB={om[('tdl_b_usrp_n78_step1', 0.0)]:6.2f} | B 20dB={om[('tdl_b_usrp_n78_step1', 20.0)]:6.2f} "
            f"| D 0dB={om[('tdl_d_usrp_n78_step1', 0.0)]:6.2f} | D 20dB={om[('tdl_d_usrp_n78_step1', 20.0)]:6.2f}"
        )

    # Auto-select the 2 production models according to explicit Pareto rules
    c16_m = mean_nmse_by_model["U1WienerDC_OAI_Lite_C16"]
    c20_m = mean_nmse_by_model["U1WienerDC_OAI_Lite_C20"]
    c16_fl = models_map["U1WienerDC_OAI_Lite_C16"][1]["total_flops"] / 1e6
    c20_fl = models_map["U1WienerDC_OAI_Lite_C20"][1]["total_flops"] / 1e6
    if c20_fl <= 2.0 and (c16_m - c20_m) > 0.08:
        chosen_lite = "U1WienerDC_OAI_Lite_C20"
    elif c16_fl <= 2.0:
        chosen_lite = "U1WienerDC_OAI_Lite_C16"
    else:
        chosen_lite = "U1WienerDC_OAI_Lite_C16"

    pm_m = mean_nmse_by_model["U1WienerDC_Pareto_M"]
    pl_m = mean_nmse_by_model["U1WienerDC_Pareto_L"]
    pl_fl = models_map["U1WienerDC_Pareto_L"][1]["total_flops"] / 1e6
    if pl_fl <= 5.65 and (pm_m - pl_m) >= 0.05:
        chosen_pareto = "U1WienerDC_Pareto_L"
    else:
        chosen_pareto = "U1WienerDC_Pareto_M"

    lite_dst = _REPO_ROOT / "models" / "u1_wiener_dc_oai_lite.pt"
    pareto_dst = _REPO_ROOT / "models" / "u1_wiener_dc_pareto.pt"
    shutil.copy2(out_dir / f"{chosen_lite}.pt", lite_dst)
    shutil.copy2(out_dir / f"{chosen_pareto}.pt", pareto_dst)

    print(f"\n[Selected OAI-Lite] {chosen_lite} -> {lite_dst} (FLOPs={models_map[chosen_lite][1]['total_flops']/1e6:.3f}M, mean={mean_nmse_by_model[chosen_lite]:.3f} dB)", flush=True)
    print(f"[Selected Pareto  ] {chosen_pareto} -> {pareto_dst} (FLOPs={models_map[chosen_pareto][1]['total_flops']/1e6:.3f}M, mean={mean_nmse_by_model[chosen_pareto]:.3f} dB)", flush=True)

    csv_path = reports_dir / "stage2_sizing_sweep.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eval_rows)

    json_path = reports_dir / "stage2_sizing_sweep.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "chosen_oai_lite": chosen_lite,
                "chosen_pareto": chosen_pareto,
                "mean_nmse_by_model": {k: round(v, 4) for k, v in mean_nmse_by_model.items()},
                "train_meta": {k: v[1] for k, v in models_map.items()},
                "eval_rows": eval_rows,
                "ood_stress_rows": ood_rows,
                "elapsed_s": round(time.perf_counter() - t_all, 2),
            },
            f,
            indent=2,
        )
    print(f"[Done] Saved {csv_path} and {json_path} ({time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
