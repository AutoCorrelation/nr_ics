"""Stage-1 fair benchmark: discover a channel-estimation block structure catching/beating Oracle LMMSE.

Trains 4 candidate delay-subspace block structures + 2 ablations under the exact same
unified Multi-SNR (-8..+20 dB, TDL-B + TDL-D) setup, 12k/4k/4k Zero-Leakage trajectory
splits, CRN test seeds, and per-sample log-PBCH-NMSE loss as ``scripts/train_oai_c_models.py``.

Evaluates all 6 candidates, 3 saved neural baselines, and 4 theoretical Oracle lower bounds
across 9 SNRs [-8, -6, -4, -2, 0, 2, 5, 10, 20] dB, plus OOD sync stress (0 & 20 dB,
STO +-8 samples / CFO +-700 Hz), FLOPs, params, and single-thread CPU latency (us).

Outputs:
  - models/stage1_discovery/<exp_name>.pt
  - reports/oracle_block_discovery.csv
  - reports/oracle_block_discovery.json
"""

from __future__ import annotations

import argparse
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from scripts.run_step1_assumption_diagnostics import (
    apply_per_v_filter,
    apply_sto_cfo_conditional_lmmse,
)
from scripts.train_oai_c_models import MultiPCIPilotExtractor
from src.baselines.estimators import Empirical2DLMMSELowerBound, OracleLMMSEEstimator
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.data.scenarios import apply_sto_cfo_impairments
from src.eval.complexity import benchmark_cpu_latency_us
from src.eval.low_snr_sim import CheckpointMixerEstimator
from src.eval.runner import (
    EarlyStopping,
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.models.delay_ce import DelayDomainCEModel, estimate_delay_model_flops
from src.standard.ssb import SSBGridSpec, unvec_grid, vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything

SCENARIOS: list[str] = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
VAL_SNRS: list[float] = [-8.0, -4.0, 0.0, 5.0, 10.0, 20.0]
EVAL_SNRS: list[float] = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0]
OOD_SNRS: list[float] = [0.0, 20.0]
N_FFT: int = 512

CANDIDATE_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "B1_u1_wiener_dc",
        "cfg": dict(
            block_type="u1_wiener_dc",
            d_min=-8,
            d_max=32,
            num_layers=4,
            d_latent=32,
            c_gate=32,
            use_coherent_align=True,
            use_dc=True,
        ),
    },
    {
        "name": "B2_delay_attn_dc",
        "cfg": dict(
            block_type="delay_attn_dc",
            d_min=-8,
            d_max=32,
            num_layers=4,
            d_latent=32,
            c_gate=32,
            num_heads=4,
            use_coherent_align=True,
            use_dc=True,
        ),
    },
    {
        "name": "B3_dyn_wiener_3x3_dc",
        "cfg": dict(
            block_type="dyn_wiener_3x3_dc",
            d_min=-8,
            d_max=32,
            num_layers=4,
            c_hyper=64,
            use_coherent_align=True,
            use_dc=True,
        ),
    },
    {
        "name": "B4_dual_domain_df_dc",
        "cfg": dict(
            block_type="dual_domain_df_dc",
            d_min=-8,
            d_max=32,
            num_layers=3,
            d_latent=32,
            c_gate=32,
            c_freq=16,
            use_coherent_align=True,
            use_dc=True,
        ),
    },
    {
        "name": "Abl_B1_no_align",
        "cfg": dict(
            block_type="u1_wiener_dc",
            d_min=-10,
            d_max=38,
            num_layers=4,
            d_latent=32,
            c_gate=32,
            use_coherent_align=False,
            use_dc=True,
        ),
    },
    {
        "name": "Abl_B1_no_dc",
        "cfg": dict(
            block_type="u1_wiener_dc",
            d_min=-8,
            d_max=32,
            num_layers=4,
            d_latent=32,
            c_gate=32,
            use_coherent_align=True,
            use_dc=False,
        ),
    },
]

SAVED_BASELINES: list[tuple[str, str, str]] = [
    ("Saved_phase_equiv_hybrid", "models/oai_c_phase_equiv_hybrid_lrelu02.pt", "neural_saved_unified"),
    ("Saved_spectral_delay_12x3", "models/oai_c_spectral_delay_12x3_lrelu02.pt", "neural_saved_unified"),
    ("Saved_lite_gated_low_snr", "models/low_snr_complex_12x3_lite_gated.pt", "neural_saved_low_snr"),
]


@torch.no_grad()
def compute_region_metrics(h_pred: torch.Tensor, h_true: torch.Tensor) -> dict[str, float]:
    Hp = unvec_grid(h_pred, 240, 3)
    Ht = unvec_grid(h_true, 240, 3)
    err = (Hp - Ht).abs().square()
    pwr = Ht.abs().square()
    k_mod = torch.arange(240, device=h_pred.device) % 12
    rb_edge = (k_mod == 0) | (k_mod == 11)

    def _db(e: torch.Tensor, p: torch.Tensor) -> float:
        return round(float(10.0 * math.log10(max((e.sum() / (p.sum() + 1e-12)).item(), 1e-12))), 4)

    edge_db = _db(err[:, rb_edge, :], pwr[:, rb_edge, :])
    int_db = _db(err[:, ~rb_edge, :], pwr[:, ~rb_edge, :])
    sss_db = _db(err[:, 48:192, 1], pwr[:, 48:192, 1])
    return {
        "nmse_rb_edge_db": edge_db,
        "nmse_rb_interior_db": int_db,
        "rb_edge_gap_db": round(edge_db - int_db, 4),
        "nmse_sss_hole_db": sss_db,
    }


def train_candidate(
    name: str,
    model_cfg: dict[str, Any],
    h_tr_all: torch.Tensor,
    pci_tr_all: torch.Tensor,
    val_sets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    extractor: MultiPCIPilotExtractor,
    *,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    patience: int = 20,
    seed: int = 42,
    device: torch.device = torch.device("cuda:0"),
) -> tuple[DelayDomainCEModel, dict[str, Any]]:
    """Train one candidate model strictly in float32 (no bf16 autocast)."""
    torch.manual_seed(seed)
    model = DelayDomainCEModel(**model_cfg).to(device)
    flop_info = estimate_delay_model_flops(model)

    opt = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    stopper = EarlyStopping(patience=patience)

    n_tr = int(h_tr_all.shape[0])
    t0 = time.perf_counter()
    print(
        f"\n[Train] {name} | params={flop_info['n_params']:,} | "
        f"FLOPs={flop_info['total_flops']/1e6:.3f}M "
        f"(fe={flop_info['frontend_flops']/1e6:.3f}M, "
        f"bb={flop_info['backbone_flops']/1e6:.3f}M, "
        f"syn={flop_info['synthesis_flops']/1e6:.3f}M)",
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
            snr_b = torch.empty((hb.shape[0],), device=device, dtype=torch.float32).uniform_(-8.0, 20.0)
            with torch.no_grad():
                rpb = extractor.make_noisy_pilots(hb, pb, snr_b)

            opt.zero_grad(set_to_none=True)
            h_hat = model(rpb, pb)
            loss = extractor.log_pbch_nmse_loss(h_hat, hb, pb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {name} at epoch {ep+1}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            model.eval()
            val_db_list: list[float] = []
            with torch.no_grad():
                for rp_v, h_v, pci_v in val_sets:
                    preds = []
                    for s in range(0, rp_v.shape[0], 512):
                        e = min(s + 512, rp_v.shape[0])
                        preds.append(model(rp_v[s:e], pci_v[s:e]))
                    hv_hat = torch.cat(preds, dim=0)
                    m = evaluate_predictions_multi_pci(hv_hat, h_v, pci_v, grid_mode="pbch_symbols")
                    val_db_list.append(float(m["nmse_pbch_db"]))
            mean_val_db = sum(val_db_list) / len(val_db_list)
            stopped = stopper.step(mean_val_db, model, ep)
            if (ep + 1) % 10 == 0 or ep == 1 or ep == epochs - 1:
                print(
                    f"  ep {ep+1:3d}/{epochs} | train_log={ep_loss/n_batches:+.4f} | "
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

    # Gate diagnostic across val SNRs -8, 0, 20 dB
    gate_stats = {}
    for snr_idx, snr_val in [(0, -8.0), (2, 0.0), (5, 20.0)]:
        rp_b = val_sets[snr_idx][0]
        rp_d = val_sets[len(VAL_SNRS) + snr_idx][0]
        gate_stats[f"tdl_b_{snr_val:+.0f}dB"] = model.get_align_gate_stats(rp_b)
        gate_stats[f"tdl_d_{snr_val:+.0f}dB"] = model.get_align_gate_stats(rp_d)

    meta = {
        "name": name,
        "cfg": model_cfg,
        **flop_info,
        "memory_mb": round((flop_info["n_params"] * 4) / (1024**2), 4),
        "best_epoch": int(stopper.best_epoch),
        "best_val_mean_nmse_db": round(float(stopper.best_loss), 4),
        "train_time_s": round(elapsed, 2),
        "gate_stats": gate_stats,
    }
    return model, meta


@torch.no_grad()
def predict_batched_delay(
    model: DelayDomainCEModel,
    r_p: torch.Tensor,
    pci: torch.Tensor,
    batch_size: int = 512,
) -> torch.Tensor:
    n = int(r_p.shape[0])
    if n <= batch_size:
        return model(r_p, pci)
    parts = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        parts.append(model(r_p[s:e], pci[s:e]))
    return torch.cat(parts, dim=0)


def profile_delay_cpu_latency(
    model_gpu: DelayDomainCEModel,
    model_cfg: dict[str, Any],
    sample_rp_cpu: torch.Tensor,
    sample_pci_cpu: torch.Tensor,
    warmup: int = 20,
    iters: int = 100,
) -> dict[str, float]:
    model_cpu = DelayDomainCEModel(**model_cfg).to("cpu").eval()
    model_cpu.load_state_dict({k: v.detach().cpu() for k, v in model_gpu.state_dict().items()})
    rp0 = sample_rp_cpu.to(torch.complex64).contiguous()
    pci0 = sample_pci_cpu.to(torch.long).contiguous()
    with torch.no_grad():
        lat = benchmark_cpu_latency_us(
            lambda: model_cpu(rp0, pci0),
            warmup=warmup,
            iters=iters,
            num_threads=1,
            slot_duration_us=500.0,
        )
    return {
        "cpu_mean_us": round(lat["mean_us"], 2),
        "cpu_median_us": round(lat["median_us"], 2),
        "cpu_p95_us": round(lat["p95_us"], 2),
        "slot_budget_pct": round(lat["slot_budget_pct"], 2),
    }


def _print_summary_table(
    rows: list[dict[str, Any]],
    ood_rows: list[dict[str, Any]],
    complexity: dict[str, dict[str, Any]],
    scenarios: list[str],
) -> None:
    key_snrs = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0]
    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])

    print("\n" + "=" * 120)
    print("COMPLEXITY SUMMARY (CPU 1-Thread PyTorch Eager Latency vs 500 us Slot Budget)")
    print("=" * 120)
    print(f"{'Method':28s} | {'Params':>9s} | {'FLOPs(M)':>8s} | {'Mem(MB)':>7s} | {'CPU us':>8s} | {'p95 us':>8s}")
    print("-" * 120)
    for m in methods:
        c = complexity.get(m)
        if not c:
            continue
        p_s = f"{c['n_params']:,}" if c.get("n_params") else "-"
        f_s = f"{c['flops_m']:.3f}" if c.get("flops_m") is not None else "-"
        mb_s = f"{c['memory_mb']:.3f}" if c.get("memory_mb") is not None else "-"
        cu_s = f"{c['cpu_mean_us']:.1f}" if c.get("cpu_mean_us") is not None else "-"
        p95_s = f"{c['cpu_p95_us']:.1f}" if c.get("cpu_p95_us") is not None else "-"
        print(f"{m:28s} | {p_s:>9s} | {f_s:>8s} | {mb_s:>7s} | {cu_s:>8s} | {p95_s:>8s}")

    for sc in scenarios:
        print("\n" + "=" * 120)
        print(f"PBCH-432 NMSE (dB) — {sc}")
        print("=" * 120)
        hdr = f"{'Method':28s} | " + " | ".join(f"{s:5.0f}" for s in key_snrs) + " |  Mean"
        print(hdr)
        print("-" * len(hdr))
        for m in methods:
            sub = {r["snr_db"]: r["nmse_pbch_db"] for r in rows if r["scenario"] == sc and r["method"] == m}
            if not sub:
                continue
            vals = [sub[s] for s in key_snrs]
            mean_v = sum(vals) / len(vals)
            print(f"{m:28s} | " + " | ".join(f"{v:5.2f}" for v in vals) + f" | {mean_v:5.2f}")

    print("\n" + "=" * 120)
    print("OOD SYNC STRESS (+-8 samp / +-700 Hz) — PBCH-432 NMSE (dB)")
    print("=" * 120)
    print(f"{'Method':28s} | {'B 0dB':>7s} | {'B 20dB':>7s} | {'D 0dB':>7s} | {'D 20dB':>7s}")
    print("-" * 72)
    for m in methods:
        om = {(r["scenario"], r["snr_db"]): r for r in ood_rows if r["method"] == m}
        if not om:
            continue

        def _f(sc: str, s: float) -> str:
            r = om.get((sc, s))
            return f"{r['ood_nmse_db']:7.2f}" if r else "      -"

        print(
            f"{m:28s} | {_f('tdl_b_usrp_n78_step1', 0.0)} | {_f('tdl_b_usrp_n78_step1', 20.0)} | "
            f"{_f('tdl_d_usrp_n78_step1', 0.0)} | {_f('tdl_d_usrp_n78_step1', 20.0)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 delay-subspace block structure discovery benchmark.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of candidate names to run.")
    parser.add_argument("--skip-existing", action="store_true", help="Load checkpoint if already saved.")
    parser.add_argument("--skip-cpu-bench", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    seed = int(args.seed)
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)

    data_root = _REPO_ROOT / "data" / "processed"
    ckpt_dir = _REPO_ROOT / "models" / "stage1_discovery"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = _REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    splits: dict[str, Any] = {}
    for sc in SCENARIOS:
        ds = torch.load(data_root / f"{sc}_20000t_seed{seed}.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)
        splits[sc] = sp

    # Combined 24,000-sample training set on GPU (TDL-B + TDL-D)
    h_tr_all = torch.cat(
        [vec_grid(splits[sc].train["H"].to(device=dev, dtype=torch.complex64)) for sc in SCENARIOS], dim=0
    )
    pci_tr_all = torch.cat([splits[sc].train["pci"].to(dev) for sc in SCENARIOS], dim=0)
    extractor = MultiPCIPilotExtractor(device=dev)

    # Fixed validation sets: 6 SNRs x 2 scenarios (1000 samples each)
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

    # Select candidates
    selected = CANDIDATE_CONFIGS
    if args.only:
        only_set = set(args.only)
        selected = [c for c in CANDIDATE_CONFIGS if c["name"] in only_set]
        if not selected:
            raise ValueError(f"No matching candidates for --only {args.only}")

    # Train (or load) candidate models
    candidate_models: dict[str, tuple[DelayDomainCEModel, dict[str, Any]]] = {}
    complexity_map: dict[str, dict[str, Any]] = {}
    sample_rp_cpu = torch.complex(torch.randn(1, 144), torch.randn(1, 144))
    sample_pci_cpu = torch.tensor([0], dtype=torch.long)

    for entry in selected:
        name = entry["name"]
        cfg = dict(entry["cfg"])
        ckpt_path = ckpt_dir / f"{name}.pt"
        if args.skip_existing and ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = DelayDomainCEModel(**ck["cfg"]).to(dev)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            meta = dict(ck["meta"])
            print(f"[Loaded] {ckpt_path} (best_val={meta['best_val_mean_nmse_db']:.2f} dB)", flush=True)
        else:
            model, meta = train_candidate(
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
                    "cfg": cfg,
                    "meta": meta,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
                ckpt_path,
            )
            print(f"[Saved] {ckpt_path}", flush=True)

        lat_info = (
            {}
            if args.skip_cpu_bench
            else profile_delay_cpu_latency(model, cfg, sample_rp_cpu, sample_pci_cpu)
        )
        complexity_map[name] = {
            "category": "candidate_delay_ce",
            "n_params": meta["n_params"],
            "flops_per_ssb": meta["total_flops"],
            "flops_m": round(meta["total_flops"] / 1e6, 4),
            "frontend_flops": meta["frontend_flops"],
            "backbone_flops": meta["backbone_flops"],
            "synthesis_flops": meta["synthesis_flops"],
            "memory_mb": meta["memory_mb"],
            **lat_info,
        }
        candidate_models[name] = (model, meta)

    # Load saved neural baseline checkpoints
    saved_estimators: list[CheckpointMixerEstimator] = []
    for b_name, rel_path, cat in SAVED_BASELINES:
        p = _REPO_ROOT / rel_path
        if not p.exists():
            print(f"[Warn] Missing saved baseline: {p}", flush=True)
            continue
        est = CheckpointMixerEstimator(
            name=b_name,
            checkpoint_path=p,
            category="neural_saved",
            grid_mode="pbch_symbols",
            device=dev,
        )
        prof = est.profile_complexity(
            sample_rp_cpu,
            sample_pci_cpu,
            sigma2=1.0,
            warmup=20,
            iters=100,
            slot_duration_us=500.0,
            skip_cpu_bench=args.skip_cpu_bench,
        )
        complexity_map[b_name] = {
            "category": cat,
            "n_params": prof["params"],
            "flops_per_ssb": prof["flops_per_ssb"],
            "flops_m": prof["flops_m"],
            "memory_mb": prof["memory_mb"],
            "cpu_mean_us": prof["cpu_mean_us"],
            "cpu_median_us": prof["cpu_median_us"],
            "cpu_p95_us": prof["cpu_p95_us"],
            "slot_budget_pct": prof["slot_budget_pct"],
        }
        saved_estimators.append(est)

    # Full 9-SNR evaluation + 4 Oracle lower bounds + OOD sync stress (0 & 20 dB)
    eval_rows: list[dict[str, Any]] = []
    ood_rows: list[dict[str, Any]] = []

    for sc in SCENARIOS:
        print(f"\n==================== EVAL (9 SNR + OOD): {sc} ====================", flush=True)
        H_te = splits[sc].test["H"]
        H_te_clean = splits[sc].test["H_clean"]
        pci_te = splits[sc].test["pci"].to(dev)
        sto_te = splits[sc].test["sto_samples"].to(dev)
        cfo_te = splits[sc].test["cfo_deg_per_sym"].to(dev)
        ds_te = splits[sc].test["delay_spread_s"].to(dev)

        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))
        hc_te_vec = vec_grid(H_te_clean.to(device=dev, dtype=torch.complex64))

        # Oracle covariance models (fitted on true test ensemble -> theoretical lower bounds ONLY)
        lb_pop = Empirical2DLMMSELowerBound("pbch_symbols").fit(h_te_vec)
        lb_base = Empirical2DLMMSELowerBound("pbch_symbols").fit(hc_te_vec)
        uniq_ds = torch.unique(ds_te)
        lb_buckets = {
            float(u.item()): Empirical2DLMMSELowerBound("pbch_symbols").fit(hc_te_vec[ds_te == u])
            for u in uniq_ds
        }

        # Exact OOD test channel matching add_oracle_bounds_to_ablation.py
        ood_gen = torch.Generator(device="cpu").manual_seed(seed + 8888)
        n_te = int(H_te_clean.shape[0])
        sto_ood = (torch.rand(n_te, generator=ood_gen) * 2.0 - 1.0) * 8.0
        cfo_ood = (torch.rand(n_te, generator=ood_gen) * 2.0 - 1.0) * 8.4
        H_te_ood = apply_sto_cfo_impairments(H_te_clean, sto_ood, cfo_ood, symbol_indices=(1, 2, 3), n_fft=N_FFT)
        h_te_ood_vec = vec_grid(H_te_ood.to(device=dev, dtype=torch.complex64))
        sto_ood_d = sto_ood.to(dev)
        cfo_ood_d = cfo_ood.to(dev)

        id_cache_for_ood: dict[tuple[str, float], float] = {}

        for snr_db in EVAL_SNRS:
            snr_tag = int(round(snr_db * 100))
            rp_te, _, sigma2 = generate_noisy_pilots_multi_pci(
                H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev
            )

            preds: list[tuple[str, str, torch.Tensor]] = []
            with torch.no_grad():
                # 4 theoretical Oracle lower bounds
                W_pop = {v: lb_pop.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2) for v in range(4)}
                W_base = {v: lb_base.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2) for v in range(4)}
                p_pop = apply_per_v_filter(W_pop, rp_te, pci_te)
                p_cond = apply_sto_cfo_conditional_lmmse(W_base, rp_te, pci_te, sto_te, cfo_te)

                p_bkt = torch.empty_like(h_te_vec)
                for u in uniq_ds:
                    m = ds_te == u
                    lb_u = lb_buckets[float(u.item())]
                    W_u = {v: lb_u.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2) for v in range(4)}
                    p_bkt[m] = apply_sto_cfo_conditional_lmmse(W_u, rp_te[m], pci_te[m], sto_te[m], cfo_te[m])

                p_pf = OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(
                    h_te_vec, rp_te, pci=pci_te, sigma2=sigma2, grid_mode="pbch_symbols"
                )
                preds.extend([
                    ("Oracle_TestPop2D", "oracle_bound", p_pop),
                    ("Oracle_STO_CFO_Cond", "oracle_bound", p_cond),
                    ("Oracle_Bucket_STO_CFO", "oracle_bound", p_bkt),
                    ("Oracle_PerFrame_Rank1", "oracle_bound", p_pf),
                ])

                # Saved neural baselines
                for est in saved_estimators:
                    cat = complexity_map[est.name]["category"]
                    preds.append((est.name, cat, est.estimate(rp_te, pci_te, sigma2)))

                # Stage-1 candidates
                for name, (model, _) in candidate_models.items():
                    preds.append((name, "candidate_delay_ce", predict_batched_delay(model, rp_te, pci_te)))

                for m_name, cat, h_hat in preds:
                    m = evaluate_predictions_multi_pci(h_hat, h_te_vec, pci_te, grid_mode="pbch_symbols")
                    reg = compute_region_metrics(h_hat, h_te_vec)
                    pbch_db = round(float(m["nmse_pbch_db"]), 4)
                    eval_rows.append(
                        {
                            "scenario": sc,
                            "snr_db": snr_db,
                            "method": m_name,
                            "category": cat,
                            "nmse_pbch_db": pbch_db,
                            "nmse_full_db": round(float(m["nmse_full_db"]), 4),
                            **reg,
                        }
                    )
                    if snr_db in OOD_SNRS:
                        id_cache_for_ood[(m_name, snr_db)] = pbch_db

            print(
                f"  SNR={snr_db:5.1f} dB | Cond={id_cache_for_ood.get(('Oracle_STO_CFO_Cond', snr_db), eval_rows[-1]['nmse_pbch_db']) if snr_db in OOD_SNRS else [r['nmse_pbch_db'] for r in eval_rows if r['scenario']==sc and r['snr_db']==snr_db and r['method']=='Oracle_STO_CFO_Cond'][0]:6.2f} dB "
                f"| B1={[r['nmse_pbch_db'] for r in eval_rows if r['scenario']==sc and r['snr_db']==snr_db and r['method']=='B1_u1_wiener_dc'][0] if 'B1_u1_wiener_dc' in candidate_models else float('nan'):6.2f} "
                f"| Hyb={[r['nmse_pbch_db'] for r in eval_rows if r['scenario']==sc and r['snr_db']==snr_db and r['method']=='Saved_phase_equiv_hybrid'][0]:6.2f}",
                flush=True,
            )

        # OOD sync stress (0 & 20 dB)
        for snr_db in OOD_SNRS:
            snr_tag = int(round(snr_db * 100))
            rp_ood, _, sigma2_ood = generate_noisy_pilots_multi_pci(
                H_te_ood, pci_te, snr_db, seed=seed + 700000 + snr_tag, device=dev
            )
            with torch.no_grad():
                W_pop_ood = {
                    v: Empirical2DLMMSELowerBound("pbch_symbols")
                    .fit(h_te_ood_vec)
                    .get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2_ood)
                    for v in range(4)
                }
                W_base_ood = {v: lb_base.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2_ood) for v in range(4)}
                p_cond_ood = apply_sto_cfo_conditional_lmmse(W_base_ood, rp_ood, pci_te, sto_ood_d, cfo_ood_d)
                p_pop_ood = apply_per_v_filter(W_pop_ood, rp_ood, pci_te)
                p_pf_ood = OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(
                    h_te_ood_vec, rp_ood, pci=pci_te, sigma2=sigma2_ood, grid_mode="pbch_symbols"
                )
                ood_preds: list[tuple[str, torch.Tensor]] = [
                    ("Oracle_TestPop2D", p_pop_ood),
                    ("Oracle_STO_CFO_Cond", p_cond_ood),
                    ("Oracle_PerFrame_Rank1", p_pf_ood),
                ]
                for est in saved_estimators:
                    ood_preds.append((est.name, est.estimate(rp_ood, pci_te, sigma2_ood)))
                for name, (model, _) in candidate_models.items():
                    ood_preds.append((name, predict_batched_delay(model, rp_ood, pci_te)))

                for m_name, h_hat_ood in ood_preds:
                    m_ood = evaluate_predictions_multi_pci(h_hat_ood, h_te_ood_vec, pci_te, grid_mode="pbch_symbols")
                    ood_db = round(float(m_ood["nmse_pbch_db"]), 4)
                    id_db = id_cache_for_ood[(m_name, snr_db)]
                    ood_rows.append(
                        {
                            "scenario": sc,
                            "snr_db": snr_db,
                            "method": m_name,
                            "id_nmse_db": id_db,
                            "ood_nmse_db": ood_db,
                            "degradation_db": round(ood_db - id_db, 4),
                        }
                    )

    # Save CSV & JSON reports
    csv_path = reports_dir / "oracle_block_discovery.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eval_rows)

    json_path = reports_dir / "oracle_block_discovery.json"
    payload = {
        "seed": seed,
        "train_config": {
            "scenarios": SCENARIOS,
            "train_snr_range_db": [-8.0, 20.0],
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": 1e-4,
            "patience": args.patience,
            "precision": "float32 (no bf16 autocast)",
            "loss": "per-sample log(NMSE_pbch + 1e-5)",
        },
        "complexity": complexity_map,
        "train_meta": {name: meta for name, (_, meta) in candidate_models.items()},
        "eval_rows": eval_rows,
        "ood_stress_rows": ood_rows,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    _print_summary_table(eval_rows, ood_rows, complexity_map, SCENARIOS)
    print(f"\n[Done] Saved {csv_path} and {json_path} ({time.perf_counter() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
