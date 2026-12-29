"""Fair end-to-end evaluation suite for final U1WienerDC-OAI-Lite & U1WienerDC-Pareto models.

Runs:
  (A) Full 9-SNR Unified Benchmark [-8, -6, -4, -2, 0, 2, 5, 10, 20] dB on TDL-B & TDL-D:
      - Classical: LS+FIR(OAI filt8), LS+2D Linear, 1D-LMMSE, Sample 2D-LMMSE (on r_p)
      - Saved Neural: Lite-Gated (-8..2 dB), Spectral-Delay-12x3, PhaseEquiv-Hybrid
      - Final Models: U1WienerDC-OAI-Lite, U1WienerDC-Pareto
      - Theoretical Bounds: Oracle_TestPop2D, Oracle_STO_CFO_Cond, Oracle_Bucket_STO_CFO,
                            Oracle_PerFrame_Rank1, Perfect CSI [Ref]
      - Metrics: PBCH-432 NMSE, Full-720 NMSE, RB-Edge/Interior/Gap, SSS-Hole,
                 Polar SCL-8 CRC/BLER (-8..5 dB), EVM (%), OOD Sync Stress (0 & 20 dB),
                 Params, FLOPs, FP32 Mem (MB), CPU 1T Latency (us)
  (B) Low-SNR v1 Window Benchmark [-7, -6, -5, -4, -3, -2, -1, 0, 2] dB via run_low_snr_benchmark

Outputs:
  - reports/final_oracle_ce_9snr_eval.csv & .json
  - reports/final_oracle_ce_low_snr_eval.csv & .json
  - reports/figures/oracle_ce_nmse_bler_curves.png
  - reports/figures/oracle_ce_pareto_frontier.png
"""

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.run_step1_assumption_diagnostics import (
    apply_per_v_filter,
    apply_sto_cfo_conditional_lmmse,
)
from src.baselines.estimators import Empirical2DLMMSELowerBound, OracleLMMSEEstimator
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.data.scenarios import apply_sto_cfo_impairments
from src.eval.low_snr_sim import (
    BaseChannelEstimator,
    CheckpointMixerEstimator,
    DelayCECheckpointEstimator,
    PerFrameOracleRefEstimator,
    PerfectCSIRefEstimator,
    _update_lmmse_bank_for_sigma2,
    build_classical_estimators,
    run_low_snr_benchmark,
)
from src.eval.runner import (
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.standard.pbch import (
    BCH_MIB_BITS,
    NUM_PBCH_DATA_RES,
    bch_payload_generate,
    equalize_pbch_siso,
    extract_pbch_re_multi_pci,
    pbch_decode_multi_pci,
    pbch_encode_multi_pci,
)
from src.standard.ssb import SSBGridSpec, unvec_grid, vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything

SCENARIOS: list[str] = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
EVAL_SNRS_9: list[float] = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0]
BLER_MAX_SNR: float = 5.0
LOW_SNRS_V1: list[float] = [-7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 2.0]
OOD_SNRS: list[float] = [0.0, 20.0]
N_FFT: int = 512


@torch.no_grad()
def _region_metrics(h_pred: torch.Tensor, h_true: torch.Tensor) -> dict[str, float]:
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


def _save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_nmse_bler(rows_9: list[dict[str, Any]], out_path: Path) -> None:
    styles: dict[str, dict[str, Any]] = {
        "LS + FIR (OAI filt8)": dict(color="#A0A0A0", ls=":", marker="x", ms=4.5, lw=1.3),
        "Sample 2D-LMMSE (on r_p)": dict(color="#555555", ls="-.", marker="v", ms=4.5, lw=1.6),
        "Saved_spectral_delay_12x3": dict(color="#2CA02C", ls="--", marker="^", ms=4.5, lw=1.5),
        "Saved_phase_equiv_hybrid": dict(color="#1F77B4", ls="--", marker="s", ms=4.5, lw=1.6),
        "U1WienerDC-OAI-Lite": dict(color="#FF7F0E", ls="-", marker="o", ms=5.5, lw=2.2, zorder=6),
        "U1WienerDC-Pareto": dict(color="#D62728", ls="-", marker="*", ms=8.5, lw=2.5, zorder=7),
        "Oracle_TestPop2D": dict(color="#8C564B", ls=":", lw=1.8),
        "Oracle_STO_CFO_Cond": dict(color="#111111", ls="--", lw=1.9, zorder=5),
        "Oracle_Bucket_STO_CFO": dict(color="#9467BD", ls=":", lw=1.8),
        "Oracle_PerFrame_Rank1": dict(color="#008B8B", ls="-.", lw=1.6),
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0), dpi=200)
    titles = {
        "tdl_b_usrp_n78_step1": "TDL-B (NLOS, STO ±4 samp / CFO ±350 Hz)",
        "tdl_d_usrp_n78_step1": "TDL-D (LOS, STO ±4 samp / CFO ±350 Hz)",
    }

    for col, sc in enumerate(SCENARIOS):
        ax_n = axes[0, col]
        ax_b = axes[1, col]
        for m, st in styles.items():
            sub = sorted((r for r in rows_9 if r["scenario"] == sc and r["method"] == m), key=lambda x: x["snr_db"])
            if not sub:
                continue
            xs = [r["snr_db"] for r in sub]
            ys = [r["nmse_pbch_db"] for r in sub]
            ax_n.plot(xs, ys, label=m, **st)

            bs = [(r["snr_db"], r["bler"] * 100.0) for r in sub if r["bler"] is not None]
            if bs:
                ax_b.plot([p[0] for p in bs], [p[1] for p in bs], label=m, **st)

        ax_b.axhline(1.0, color="#C00020", ls=":", lw=1.2, label="Target BLER = 1%")
        ax_b.set_yscale("log")
        ax_b.set_ylim(0.02, 110.0)
        ax_n.set_title(f"({'ab'[col]}) {titles[sc]} — PBCH-432 NMSE", fontweight="bold")
        ax_n.set_xlabel("SNR (dB)")
        ax_n.set_ylabel("PBCH-432 NMSE (dB) [Lower is Better]")
        ax_n.set_xticks([-8, -6, -4, -2, 0, 2, 5, 10, 20])
        ax_n.grid(True, ls="--", alpha=0.35)

        ax_b.set_title(f"({'cd'[col]}) {titles[sc]} — PBCH Polar SCL-8 BLER", fontweight="bold")
        ax_b.set_xlabel("SNR (dB)")
        ax_b.set_ylabel("BLER (%) [20 ms Single-Burst]")
        ax_b.set_xticks([-8, -6, -4, -2, 0, 2, 5])
        ax_b.grid(True, which="both", ls="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.3, bbox_to_anchor=(0.5, 0.006), framealpha=0.95)
    fig.suptitle(
        "U1WienerDC (Delay-Subspace + Low-Rank HQS DC) vs Oracle LMMSE Bounds & Baselines",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.085, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}", flush=True)


def _plot_pareto(
    rows_9: list[dict[str, Any]],
    complexity_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    comp = {r["method"]: r for r in complexity_rows if r.get("flops_m") is not None and r["flops_m"] > 0}
    practical = [
        ("LS + FIR (OAI filt8)", "#A0A0A0", "x", 75),
        ("1D-LMMSE", "#8C564B", "v", 80),
        ("Sample 2D-LMMSE (on r_p)", "#555555", "o", 90),
        ("Saved_spectral_delay_12x3", "#2CA02C", "^", 105),
        ("Saved_phase_equiv_hybrid", "#1F77B4", "s", 110),
        ("U1WienerDC-OAI-Lite", "#FF7F0E", "D", 145),
        ("U1WienerDC-Pareto", "#D62728", "*", 230),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=200)
    sc_titles = {"tdl_b_usrp_n78_step1": "TDL-B (NLOS)", "tdl_d_usrp_n78_step1": "TDL-D (LOS)"}

    for ax, sc in zip(axes, SCENARIOS):
        # Compute 9-SNR mean NMSE per method
        def _mean_nmse(m: str) -> float:
            vals = [r["nmse_pbch_db"] for r in rows_9 if r["scenario"] == sc and r["method"] == m and r["nmse_pbch_db"] is not None]
            return float(sum(vals) / len(vals))

        for bname, col, ls in [
            ("Oracle_TestPop2D", "#8C564B", ":"),
            ("Oracle_STO_CFO_Cond", "#111111", "--"),
            ("Oracle_Bucket_STO_CFO", "#9467BD", "-."),
        ]:
            v = _mean_nmse(bname)
            ax.axhline(v, color=col, ls=ls, lw=1.6, label=f"{bname} ({v:.2f} dB)")

        # Curated non-overlapping label positions per method
        label_offsets: dict[str, tuple[float, float, str]] = {
            "LS + FIR (OAI filt8)": (10, -4, "left"),
            "1D-LMMSE": (9, 4, "left"),
            "Sample 2D-LMMSE (on r_p)": (-8, 12, "right"),
            "Saved_spectral_delay_12x3": (8, 10, "left"),
            "Saved_phase_equiv_hybrid": (0, 14, "center"),
            "U1WienerDC-OAI-Lite": (-10, -18, "right"),
            "U1WienerDC-Pareto": (10, -18, "left"),
        }
        pts = []
        for m, col, mk, sz in practical:
            if m not in comp:
                continue
            fl = float(comp[m]["flops_m"])
            y = _mean_nmse(m)
            pts.append((fl, y, m))
            ax.scatter(fl, y, s=sz, color=col, marker=mk, zorder=6, edgecolor="black" if mk not in ("x",) else None, linewidths=0.7)
            ox, oy, ha = label_offsets.get(m, (8, 6, "left"))
            if sc == "tdl_b_usrp_n78_step1" and m == "Saved_spectral_delay_12x3":
                ox, oy, ha = (-10, 26, "right")
            if sc == "tdl_b_usrp_n78_step1" and m == "Saved_phase_equiv_hybrid":
                ox, oy, ha = (6, 22, "right")
            if sc == "tdl_d_usrp_n78_step1" and m == "Saved_spectral_delay_12x3":
                ox, oy, ha = (-6, 18, "right")
            if sc == "tdl_d_usrp_n78_step1" and m == "Saved_phase_equiv_hybrid":
                ox, oy, ha = (4, 18, "right")
            short = m.replace("Saved_", "").replace(" (on r_p)", "")
            ax.annotate(
                f"{short}\n({fl:.2f}M, {y:.2f} dB)",
                (fl, y),
                textcoords="offset points",
                xytext=(ox, oy),
                ha=ha,
                fontsize=7.3,
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6, "alpha": 0.7}
                if abs(ox) >= 8 or abs(oy) >= 12
                else None,
                zorder=7,
            )

        ax.set_xscale("log")
        ax.set_xlim(0.002, 70.0)
        if sc == "tdl_b_usrp_n78_step1":
            ax.set_ylim(-15.75, -3.0)
        else:
            ax.set_ylim(-18.85, -3.0)
        ax.set_title(f"{sc_titles[sc]} — FLOPs vs 9-SNR Mean PBCH-432 NMSE", fontweight="bold")
        ax.set_xlabel("End-to-End FLOPs / SSB (MFLOPs, log scale) [Lower is Better]")
        ax.set_ylabel("Mean PBCH-432 NMSE (-8..20 dB) [Lower is Better]")
        ax.grid(True, which="both", ls="--", alpha=0.35)
        ax.legend(fontsize=7.8, loc="upper right")

    fig.suptitle("FLOPs vs NMSE Pareto Frontier: U1WienerDC-OAI-Lite & U1WienerDC-Pareto", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    seed = 42
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)

    data_root = _REPO_ROOT / "data" / "processed"
    reports_dir = _REPO_ROOT / "reports"
    fig_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    splits: dict[str, Any] = {}
    for sc in SCENARIOS:
        ds = torch.load(data_root / f"{sc}_20000t_seed{seed}.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)
        splits[sc] = sp

    # Build saved & final neural estimators once
    est_saved_lite = CheckpointMixerEstimator(
        "Saved_lite_gated_low_snr", _REPO_ROOT / "models" / "low_snr_complex_12x3_lite_gated.pt", category="neural_saved", device=dev
    )
    est_saved_spec = CheckpointMixerEstimator(
        "Saved_spectral_delay_12x3", _REPO_ROOT / "models" / "oai_c_spectral_delay_12x3_lrelu02.pt", category="neural_saved", device=dev
    )
    est_saved_hyb = CheckpointMixerEstimator(
        "Saved_phase_equiv_hybrid", _REPO_ROOT / "models" / "oai_c_phase_equiv_hybrid_lrelu02.pt", category="neural_saved", device=dev
    )
    est_dce_lite = DelayCECheckpointEstimator(
        "U1WienerDC-OAI-Lite", _REPO_ROOT / "models" / "u1_wiener_dc_oai_lite.pt", category="neural_low_snr", device=dev
    )
    est_dce_pareto = DelayCECheckpointEstimator(
        "U1WienerDC-Pareto", _REPO_ROOT / "models" / "u1_wiener_dc_pareto.pt", category="neural_low_snr", device=dev
    )
    neural_ests: list[BaseChannelEstimator] = [
        est_saved_lite,
        est_saved_spec,
        est_saved_hyb,
        est_dce_lite,
        est_dce_pareto,
    ]

    # Profile complexity once (using TDL-B classical filters as representative geometry)
    sample_rp = torch.complex(torch.randn(1, 144), torch.randn(1, 144))
    sample_pci = torch.tensor([0], dtype=torch.long)
    classical_prof, _, _ = build_classical_estimators(splits["tdl_b_usrp_n78_step1"].train["H"], device=dev)
    complexity_rows = [
        e.profile_complexity(sample_rp, sample_pci, sigma2=1.0, warmup=20, iters=100, slot_duration_us=500.0)
        for e in [*classical_prof, *neural_ests, PerFrameOracleRefEstimator(), PerfectCSIRefEstimator()]
    ]

    # ------------------------------------------------------------------
    # (A) Full 9-SNR Unified Evaluation + Polar SCL-8 BLER + OOD Stress
    # ------------------------------------------------------------------
    rows_9: list[dict[str, Any]] = []
    ood_rows: list[dict[str, Any]] = []

    for sc in SCENARIOS:
        print(f"\n==================== FINAL 9-SNR EVAL: {sc} ====================", flush=True)
        sp = splits[sc]
        classical_ests, _, _ = build_classical_estimators(sp.train["H"], device=dev)
        H_te = sp.test["H"]
        H_te_c = sp.test["H_clean"]
        pci_te = sp.test["pci"].to(dev)
        sto_te = sp.test["sto_samples"].to(dev)
        cfo_te = sp.test["cfo_deg_per_sym"].to(dev)
        ds_te = sp.test["delay_spread_s"].to(dev)
        n_test = int(H_te.shape[0])

        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))
        hc_te_vec = vec_grid(H_te_c.to(device=dev, dtype=torch.complex64))

        # Oracle bounds fitted on true test ensemble (theoretical lower bounds ONLY)
        lb_pop = Empirical2DLMMSELowerBound("pbch_symbols").fit(h_te_vec)
        lb_base = Empirical2DLMMSELowerBound("pbch_symbols").fit(hc_te_vec)
        uniq_ds = torch.unique(ds_te)
        lb_buckets = {float(u.item()): Empirical2DLMMSELowerBound("pbch_symbols").fit(hc_te_vec[ds_te == u]) for u in uniq_ds}

        # Deterministic TX PBCH bits matching step1_runner & low_snr_sim
        tx_gen = torch.Generator(device="cpu").manual_seed(seed + 77777)
        mib_bits = torch.randint(0, 2, (n_test, BCH_MIB_BITS), generator=tx_gen, dtype=torch.int64).to(dev)
        payload_bits = bch_payload_generate(mib_bits, sfn=0, n_hf=0, ssb_index=0, l_max=8)
        x_pbch = pbch_encode_multi_pci(payload_bits, pci=pci_te, ssb_index=0, l_max=8, device=dev)
        h_true_d = extract_pbch_re_multi_pci(h_te_vec, pci=pci_te, grid_mode="pbch_symbols")

        # OOD channel (exact match with add_oracle_bounds_to_ablation.py)
        ood_gen = torch.Generator(device="cpu").manual_seed(seed + 8888)
        sto_ood = (torch.rand(n_test, generator=ood_gen) * 2.0 - 1.0) * 8.0
        cfo_ood = (torch.rand(n_test, generator=ood_gen) * 2.0 - 1.0) * 8.4
        H_te_ood = apply_sto_cfo_impairments(H_te_c, sto_ood, cfo_ood, symbol_indices=(1, 2, 3), n_fft=N_FFT)
        h_te_ood_vec = vec_grid(H_te_ood.to(device=dev, dtype=torch.complex64))
        lb_pop_ood = Empirical2DLMMSELowerBound("pbch_symbols").fit(h_te_ood_vec)
        sto_ood_d, cfo_ood_d = sto_ood.to(dev), cfo_ood.to(dev)

        id_cache: dict[tuple[str, float], float] = {}

        for snr_db in EVAL_SNRS_9:
            snr_tag = int(round(snr_db * 100))
            rp_te, _, sigma2 = generate_noisy_pilots_multi_pci(
                H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev
            )
            y_d: torch.Tensor | None = None
            if snr_db <= BLER_MAX_SNR:
                data_gen = torch.Generator(device=dev).manual_seed(seed + 500000 + snr_tag)
                std = math.sqrt(sigma2 / 2.0)
                z_d = torch.complex(
                    torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
                    torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
                )
                y_d = h_true_d * x_pbch + z_d

            with torch.no_grad():
                W_pop = {v: lb_pop.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2) for v in range(4)}
                W_base = {v: lb_base.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2) for v in range(4)}
                p_pop = apply_per_v_filter(W_pop, rp_te, pci_te)
                p_cond = apply_sto_cfo_conditional_lmmse(W_base, rp_te, pci_te, sto_te, cfo_te)
                p_bkt = torch.empty_like(h_te_vec)
                for u in uniq_ds:
                    mask = ds_te == u
                    W_u = {v: lb_buckets[float(u.item())].get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2) for v in range(4)}
                    p_bkt[mask] = apply_sto_cfo_conditional_lmmse(W_u, rp_te[mask], pci_te[mask], sto_te[mask], cfo_te[mask])
                p_pf = OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(h_te_vec, rp_te, pci_te, sigma2)

                preds: list[tuple[str, str, torch.Tensor]] = []
                for est in classical_ests:
                    _update_lmmse_bank_for_sigma2(est, sigma2)
                    preds.append((est.name, est.category, est.estimate(rp_te, pci_te, sigma2)))
                for est in neural_ests:
                    preds.append((est.name, est.category, est.estimate(rp_te, pci_te, sigma2)))
                preds.extend([
                    ("Oracle_TestPop2D", "oracle_bound", p_pop),
                    ("Oracle_STO_CFO_Cond", "oracle_bound", p_cond),
                    ("Oracle_Bucket_STO_CFO", "oracle_bound", p_bkt),
                    ("Oracle_PerFrame_Rank1", "oracle_bound", p_pf),
                    ("Perfect CSI [Ref]", "reference", h_te_vec),
                ])

                summary_line = [f"SNR={snr_db:5.1f}"]
                for m_name, cat, h_hat in preds:
                    if m_name == "Perfect CSI [Ref]":
                        pbch_db, full_db = None, None
                        reg = {"nmse_rb_edge_db": None, "nmse_rb_interior_db": None, "rb_edge_gap_db": None, "nmse_sss_hole_db": None}
                    else:
                        m = evaluate_predictions_multi_pci(h_hat, h_te_vec, pci_te, grid_mode="pbch_symbols")
                        pbch_db = round(float(m["nmse_pbch_db"]), 4)
                        full_db = round(float(m["nmse_full_db"]), 4)
                        reg = _region_metrics(h_hat, h_te_vec)

                    bler, crc_ok, evm_pct = None, None, None
                    if y_d is not None:
                        h_est_d = extract_pbch_re_multi_pci(h_hat, pci_te, grid_mode="pbch_symbols")
                        eq_syms, no_eff = equalize_pbch_siso(y_d, h_est_d, sigma2=sigma2)
                        dec = pbch_decode_multi_pci(eq_syms, no_eff, pci=pci_te, ssb_index=0, l_max=8, list_size=8, batch_size=512)
                        bler = round(float(dec["block_error"].float().mean().item()), 6)
                        crc_ok = round(float(dec["crc_ok"].float().mean().item()), 6)
                        evm_pct = round(float(dec["evm_percent"].mean().item()), 4)

                    rows_9.append(
                        {
                            "scenario": sc,
                            "snr_db": snr_db,
                            "method": m_name,
                            "category": cat,
                            "nmse_pbch_db": pbch_db,
                            "nmse_full_db": full_db,
                            "crc_pass_rate": crc_ok,
                            "bler": bler,
                            "evm_pct": evm_pct,
                            **reg,
                        }
                    )
                    if snr_db in OOD_SNRS and pbch_db is not None:
                        id_cache[(m_name, snr_db)] = pbch_db
                    if m_name in ("U1WienerDC-OAI-Lite", "U1WienerDC-Pareto", "Oracle_STO_CFO_Cond", "Saved_phase_equiv_hybrid"):
                        b_s = f"({bler*100:.2f}%)" if bler is not None else ""
                        summary_line.append(f"{m_name.replace('U1WienerDC-','').replace('Saved_','')}:{pbch_db:6.2f}{b_s}")
                print(" | ".join(summary_line), flush=True)

        # OOD sync stress
        for snr_db in OOD_SNRS:
            snr_tag = int(round(snr_db * 100))
            rp_ood, _, sigma2_ood = generate_noisy_pilots_multi_pci(
                H_te_ood, pci_te, snr_db, seed=seed + 700000 + snr_tag, device=dev
            )
            with torch.no_grad():
                W_pop_o = {v: lb_pop_ood.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2_ood) for v in range(4)}
                W_base_o = {v: lb_base.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2_ood) for v in range(4)}
                ood_preds: list[tuple[str, torch.Tensor]] = []
                for est in classical_ests:
                    _update_lmmse_bank_for_sigma2(est, sigma2_ood)
                    ood_preds.append((est.name, est.estimate(rp_ood, pci_te, sigma2_ood)))
                for est in neural_ests:
                    ood_preds.append((est.name, est.estimate(rp_ood, pci_te, sigma2_ood)))
                ood_preds.extend([
                    ("Oracle_TestPop2D", apply_per_v_filter(W_pop_o, rp_ood, pci_te)),
                    ("Oracle_STO_CFO_Cond", apply_sto_cfo_conditional_lmmse(W_base_o, rp_ood, pci_te, sto_ood_d, cfo_ood_d)),
                    ("Oracle_PerFrame_Rank1", OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(h_te_ood_vec, rp_ood, pci_te, sigma2_ood)),
                ])
                for m_name, h_hat_o in ood_preds:
                    ood_db = round(float(evaluate_predictions_multi_pci(h_hat_o, h_te_ood_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"]), 4)
                    id_db = id_cache[(m_name, snr_db)]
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

    # ------------------------------------------------------------------
    # (B) Low-SNR v1 Window Evaluation via run_low_snr_benchmark
    # ------------------------------------------------------------------
    low_rows: list[dict[str, Any]] = []
    low_summaries: dict[str, Any] = {}
    for sc in SCENARIOS:
        print(f"\n==================== LOW-SNR v1 BENCHMARK: {sc} ====================", flush=True)
        sp = splits[sc]
        classical_ests, _, _ = build_classical_estimators(sp.train["H"], device=dev)
        res = run_low_snr_benchmark(
            estimators=[
                *classical_ests,
                est_saved_lite,
                est_saved_spec,
                est_saved_hyb,
                est_dce_lite,
                est_dce_pareto,
                PerFrameOracleRefEstimator(),
                PerfectCSIRefEstimator(),
            ],
            H_test=sp.test["H"],
            pci_test=sp.test["pci"],
            snr_list=LOW_SNRS_V1,
            l_max=8,
            list_size=8,
            decode_batch_size=512,
            primary_snr_range=(-6.0, -2.0),
            bler_target=0.01,
            grid_mode="pbch_symbols",
            device=dev,
            seed=seed,
            scenario_name=sc,
        )
        low_rows.extend(res["rows"])
        low_summaries[sc] = res["primary_window_summary"]
        for s in res["primary_window_summary"]:
            print(
                f"  {s['method']:28s} | win_NMSE={str(s['mean_nmse_pbch_db_window']):>8s} | "
                f"CRC@-6={str(s['crc_pass_pct_at_neg6']):>6s}% | CRC@-4={str(s['crc_pass_pct_at_neg4']):>6s}% | "
                f"minSNR<=1%={s['min_snr_db_bler_le_1pct']}",
                flush=True,
            )

    # Save reports & figures
    _save_csv(rows_9, reports_dir / "final_oracle_ce_9snr_eval.csv")
    with open(reports_dir / "final_oracle_ce_9snr_eval.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed,
                "complexity": complexity_rows,
                "eval_rows": rows_9,
                "ood_stress_rows": ood_rows,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            f,
            indent=2,
        )

    _save_csv(low_rows, reports_dir / "final_oracle_ce_low_snr_eval.csv")
    with open(reports_dir / "final_oracle_ce_low_snr_eval.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed,
                "snr_db_list": LOW_SNRS_V1,
                "primary_target_snr_db": [-6.0, -2.0],
                "complexity": complexity_rows,
                "primary_window_summary": low_summaries,
                "eval_rows": low_rows,
            },
            f,
            indent=2,
        )

    _plot_nmse_bler(rows_9, fig_dir / "oracle_ce_nmse_bler_curves.png")
    _plot_pareto(rows_9, complexity_rows, fig_dir / "oracle_ce_pareto_frontier.png")

    print(f"\n[Done] Final evaluation suite completed in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
