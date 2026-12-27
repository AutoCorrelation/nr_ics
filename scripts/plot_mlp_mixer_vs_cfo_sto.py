"""Evaluate saved CFO/STO mixers on OOD sync stress and generate unified comparison figure.

Inputs (read-only):
  - results/step1_assumption_diagnostics/diagnostics_summary.csv
  - reports/step1_per_frame_oracle_lmmse.csv
  - reports/step1_patch_mixer_12x3_vs_12x1.csv
  - reports/benchmark_mixing_architectures.csv
  - reports/oai_c_unified_lrelu02_eval.csv
  - results/axis_redesign_ablation/ablation_summary.csv
  - results/axis_redesign_ablation/ablation_summary.json
  - models/oai_c_spectral_delay_12x3_lrelu02.pt
  - models/oai_c_phase_equiv_hybrid_lrelu02.pt

Outputs:
  - reports/ood_sync_stress_cfo_sto_mixers.json
  - reports/figures/mlp_mixer_vs_cfo_sto_specialized.png
"""

from __future__ import annotations

import csv
import json
import sys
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

from src.data.dataset import split_by_trajectory
from src.data.scenarios import apply_sto_cfo_impairments
from src.eval.runner import (
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.eval.step1_runner import build_ls2d_preinterpolator
from src.models.mixers import PerSamplePatchMixerNet
from src.standard.ssb import unvec_grid, vec_grid


def load_csv_series(
    path: Path,
    scenario: str,
    key_col: str,
    key_val: str,
    val_col: str = "nmse_pbch_db",
) -> dict[float, float]:
    out: dict[float, float] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["scenario"] == scenario and row[key_col] == key_val:
                out[float(row["snr_db"])] = float(row[val_col])
    return out


def to_sorted_xy(series: dict[float, float], snr_filter: list[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    keys = sorted(series.keys()) if snr_filter is None else [s for s in snr_filter if s in series]
    return np.array(keys, dtype=float), np.array([series[k] for k in keys], dtype=float)


@torch.no_grad()
def evaluate_saved_mixers_ood(out_json: Path, seed: int = 42) -> list[dict[str, Any]]:
    """Run exact OOD sync stress test (±8 samp / ±700 Hz) on saved unified CFO/STO checkpoints."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ls2d = build_ls2d_preinterpolator(device=dev)

    ckpts = {
        "spectral_delay_12x3_lrelu02": Path("models/oai_c_spectral_delay_12x3_lrelu02.pt"),
        "phase_equiv_hybrid_lrelu02": Path("models/oai_c_phase_equiv_hybrid_lrelu02.pt"),
    }
    models: dict[str, PerSamplePatchMixerNet] = {}
    for name, path in ckpts.items():
        ck = torch.load(path, map_location=dev, weights_only=False)
        model = PerSamplePatchMixerNet(**ck["config"]).to(dev)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        models[name] = model

    results: list[dict[str, Any]] = []
    scenarios = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
    snrs = [0.0, 20.0]

    for sc in scenarios:
        ds = torch.load(f"data/processed/{sc}_20000t_seed42.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        H_te = sp.test["H"]
        H_te_clean = sp.test["H_clean"]
        pci_te = sp.test["pci"].to(dev)
        n_te = int(H_te_clean.shape[0])
        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))

        ood_gen = torch.Generator(device="cpu").manual_seed(seed + 8888)
        sto_ood = (torch.rand(n_te, generator=ood_gen) * 2.0 - 1.0) * 8.0
        cfo_ood = (torch.rand(n_te, generator=ood_gen) * 2.0 - 1.0) * 8.4  # ±700 Hz @ 30 kHz SCS
        H_te_ood = apply_sto_cfo_impairments(H_te_clean, sto_ood, cfo_ood, symbol_indices=(1, 2, 3), n_fft=512)
        h_te_ood_vec = vec_grid(H_te_ood.to(device=dev, dtype=torch.complex64))

        for snr_db in snrs:
            snr_tag = int(round(snr_db * 100))
            rp_id, _, _ = generate_noisy_pilots_multi_pci(
                H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev
            )
            ood_seed = seed + 700000 + (0 if snr_db == 0.0 else snr_tag)
            rp_ood, _, _ = generate_noisy_pilots_multi_pci(
                H_te_ood, pci_te, snr_db, seed=ood_seed, device=dev
            )

            hi_id = ls2d.estimate(rp_id, pci_te)
            hi_ood = ls2d.estimate(rp_ood, pci_te)
            base_id = unvec_grid(hi_id, 240, 3)
            x_id = torch.stack([base_id.real, base_id.imag], dim=1)
            base_ood = unvec_grid(hi_ood, 240, 3)
            x_ood = torch.stack([base_ood.real, base_ood.imag], dim=1)

            for name, model in models.items():
                p_id = torch.cat(
                    [model(x_id[s : s + 512], base_id[s : s + 512], r_p=rp_id[s : s + 512]) for s in range(0, n_te, 512)],
                    dim=0,
                )
                p_ood = torch.cat(
                    [model(x_ood[s : s + 512], base_ood[s : s + 512], r_p=rp_ood[s : s + 512]) for s in range(0, n_te, 512)],
                    dim=0,
                )
                id_db = float(
                    evaluate_predictions_multi_pci(p_id, h_te_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"]
                )
                ood_db = float(
                    evaluate_predictions_multi_pci(p_ood, h_te_ood_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"]
                )
                row = {
                    "scenario": sc,
                    "snr_db": snr_db,
                    "method": name,
                    "id_nmse_db": round(id_db, 4),
                    "ood_nmse_db": round(ood_db, 4),
                    "degradation_db": round(ood_db - id_db, 4),
                }
                results.append(row)
                print(
                    f"[OOD] {sc} SNR={snr_db:4.1f} dB {name:28s}: "
                    f"ID={id_db:6.2f} -> OOD={ood_db:6.2f} (Δ={ood_db - id_db:+5.2f} dB)"
                )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "seed": seed,
                "id_impairments": "±4 samples STO / ±350 Hz (±4.2 deg/sym) CFO",
                "ood_impairments": "±8 samples STO / ±700 Hz (±8.4 deg/sym) CFO",
                "ood_gen_seed": seed + 8888,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Saved] {out_json}")
    return results


def make_comparison_figure(ood_ckpt_rows: list[dict[str, Any]], out_fig: Path) -> None:
    diag_csv = Path("results/step1_assumption_diagnostics/diagnostics_summary.csv")
    oracle_csv = Path("reports/step1_per_frame_oracle_lmmse.csv")
    pm_csv = Path("reports/step1_patch_mixer_12x3_vs_12x1.csv")
    bench_csv = Path("reports/benchmark_mixing_architectures.csv")
    uni_csv = Path("reports/oai_c_unified_lrelu02_eval.csv")
    abl_csv = Path("results/axis_redesign_ablation/ablation_summary.csv")
    abl_json = Path("results/axis_redesign_ablation/ablation_summary.json")

    abl_data = json.loads(abl_json.read_text(encoding="utf-8"))
    ood_abl_0db = {
        (r["scenario"], r["method"]): r for r in abl_data["ood_stress_0db"]
    }
    ood_ckpt_idx = {
        (r["scenario"], r["snr_db"], r["method"]): r for r in ood_ckpt_rows
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.0,
            "legend.fontsize": 8.2,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0), dpi=200)
    snrs_5 = [-8.0, 0.0, 5.0, 10.0, 20.0]

    # ------------------------------------------------------------------
    # Panels (a) & (b): NMSE vs SNR on TDL-B (NLOS) & TDL-D (LOS)
    # ------------------------------------------------------------------
    panel_specs = [
        (axes[0, 0], "tdl_b_usrp_n78_step1", "(a) TDL-B (NLOS) — PBCH-432 NMSE vs SNR"),
        (axes[0, 1], "tdl_d_usrp_n78_step1", "(b) TDL-D (LOS) — PBCH-432 NMSE vs SNR"),
    ]

    for ax, sc, title in panel_specs:
        lmmse_s = load_csv_series(diag_csv, sc, "method", "In-Domain 2D-LMMSE")
        weff_s = load_csv_series(pm_csv, sc, "method", "PatchMixer-12x3")
        p12x1_s = load_csv_series(bench_csv, sc, "arch", "patch_12x1")
        sdel_s = load_csv_series(bench_csv, sc, "arch", "spectral_delay_12x3")
        ovcp_s = load_csv_series(bench_csv, sc, "arch", "overlap_complex_12x3")
        pehy_s = load_csv_series(bench_csv, sc, "arch", "phase_equiv_hybrid")
        cond_s = load_csv_series(diag_csv, sc, "method", "Scenario + STO/CFO Cond Oracle")
        orac_s = load_csv_series(oracle_csv, sc, "method", "Oracle LMMSE (Per-Frame Rank-1)")

        curves = [
            ("Empirical 2D-LMMSE (In-Domain)", lmmse_s, dict(color="#444444", ls=":", marker="o", ms=5.0, lw=1.7, zorder=3)),
            ("PatchMixer-AMMSE 12×3 (Static W_eff, 0.83M)", weff_s, dict(color="#1F77B4", ls="--", marker="s", ms=5.0, lw=1.8, zorder=4)),
            ("PatchMixer-12×1 (Real Mixer Baseline, 30.2M)", p12x1_s, dict(color="#7F7F7F", ls="-", marker="^", ms=5.2, lw=1.6, zorder=3)),
            ("Spectral-Delay-12×3 (Delay-FFT, 8.6M)", sdel_s, dict(color="#2CA02C", ls="-.", marker="P", ms=5.8, lw=1.8, zorder=4)),
            ("Overlap-Complex-12×3 (Complex+Overlap, 29.9M)", ovcp_s, dict(color="#FF7F0E", ls="-", marker="v", ms=5.2, lw=1.8, zorder=4)),
            ("PhaseEquiv-Hybrid (CFO/STO-Spec, 28.6M)", pehy_s, dict(color="#C00020", ls="-", marker="*", ms=9.5, lw=2.5, zorder=6)),
            ("STO/CFO-Cond Oracle [Ref]", cond_s, dict(color="#008B8B", ls="--", lw=1.7, zorder=5)),
            ("Oracle LMMSE (Per-Frame Rank-1) [Lower Bound]", orac_s, dict(color="#8E44AD", ls=":", marker="D", ms=4.6, lw=2.0, zorder=5)),
        ]

        for label, s, kw in curves:
            xs, ys = to_sorted_xy(s, snrs_5)
            ax.plot(xs, ys, label=label, **kw)

        # Dynamic 20 dB gain callout
        y_pe = pehy_s[20.0]
        y_12 = p12x1_s[20.0]
        y_wf = weff_s[20.0]
        gain_12 = y_12 - y_pe
        gain_wf = y_wf - y_pe
        ax.annotate(
            f"20 dB gain vs:\n• 12×1: +{gain_12:.2f} dB\n• W_eff: +{gain_wf:.2f} dB",
            xy=(20.0, y_pe),
            xytext=(12.2, y_pe - 7.8 if sc == "tdl_b_usrp_n78_step1" else y_pe - 7.6),
            fontsize=8.0,
            fontweight="bold",
            color="#900018",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFF5F6", ec="#C00020", lw=0.9, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#C00020", lw=1.2, connectionstyle="arc3,rad=0.12"),
            zorder=7,
        )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("PBCH-432 NMSE (dB)  [Lower is Better]")
        ax.set_xticks(snrs_5)
        ax.set_xlim(-9.0, 21.3)
        ax.set_ylim(-44.0, -3.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        if sc == "tdl_b_usrp_n78_step1":
            ax.legend(loc="lower left", framealpha=0.94, fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel (c): Compute-Accuracy Pareto Frontier @ SNR = 20 dB (TDL-D)
    # ------------------------------------------------------------------
    ax_p = axes[1, 0]
    sc_d = "tdl_d_usrp_n78_step1"

    def _get(path: Path, kcol: str, kval: str) -> float:
        return load_csv_series(path, sc_d, kcol, kval)[20.0]

    pareto_pts = [
        ("Empirical 2D-LMMSE", 0.828, _get(diag_csv, "method", "In-Domain 2D-LMMSE"),
         dict(color="#444444", marker="o", s=95), (0.0, -16), "center", "#333333"),
        ("PatchMixer-AMMSE 12×3\n(Static W_eff)", 0.828, _get(pm_csv, "method", "PatchMixer-12x3"),
         dict(color="#1F77B4", marker="s", s=95), (10, 20), "left", "#1B5E99"),
        ("Coarse Derot + W_eff", 0.846, _get(abl_csv, "method", "Coarse Derot + AMMSE (W_eff)"),
         dict(color="#00A0DC", marker="D", s=85), (14, 1), "left", "#007BA8"),
        ("Coarse Derot +\nComplex-12×3-Lite (L=2)", 2.576, _get(abl_csv, "method", "Coarse Derot + Complex-12x3-Lite"),
         dict(color="#17BECF", marker="P", s=115), (0, -24), "center", "#0E8794"),
        ("Spectral-Delay-12×3", 8.616, _get(bench_csv, "arch", "spectral_delay_12x3"),
         dict(color="#2CA02C", marker="P", s=110), (0, 20), "center", "#1F7A1F"),
        ("Direct-12×1 (L=2)", 20.999, _get(abl_csv, "method", "Direct-12x1 (Baseline)"),
         dict(color="#9E9E9E", marker="^", s=95), (-14, -18), "right", "#555555"),
        ("PatchMixer-12×1 (L=3)", 30.228, _get(bench_csv, "arch", "patch_12x1"),
         dict(color="#6B6B6B", marker="^", s=105), (0, 22), "center", "#4A4A4A"),
        ("Overlap-Complex-12×3", 29.937, _get(bench_csv, "arch", "overlap_complex_12x3"),
         dict(color="#FF7F0E", marker="v", s=105), (-16, 1), "right", "#CC6000"),
        ("PhaseEquiv-Hybrid\n(Per-SNR)", 28.631, _get(bench_csv, "arch", "phase_equiv_hybrid"),
         dict(color="#C00020", marker="*", s=185), (-18, -1), "right", "#900018"),
        ("PhaseEquiv-Hybrid\n(Unified 1-Model)", 28.631, _get(uni_csv, "method", "phase_equiv_hybrid_lrelu02"),
         dict(color="#8B0000", marker="*", s=220), (-20, -20), "right", "#6B0000"),
    ]

    for label, x, y, skw, (dx, dy), ha, tcol in pareto_pts:
        ax_p.scatter([x], [y], edgecolors="white", linewidths=0.7, zorder=5, **skw)
        # Keep display label compact with exact value
        compact = label.replace("\n", " ") if "Unified" not in label and "Per-SNR" not in label and "Static" not in label and "Lite" not in label else label
        ax_p.annotate(
            f"{compact}\n({y:.2f} dB)",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=tcol,
            arrowprops=dict(arrowstyle="-", color=tcol, lw=0.7, alpha=0.65),
            zorder=6,
        )

    cond_20 = _get(diag_csv, "method", "Scenario + STO/CFO Cond Oracle")
    orac_20 = _get(oracle_csv, "method", "Oracle LMMSE (Per-Frame Rank-1)")
    ax_p.axhline(cond_20, color="#008B8B", ls="--", lw=1.7, zorder=2, label=f"STO/CFO-Cond Oracle [Ref] ({cond_20:.2f} dB)")
    ax_p.text(
        0.58,
        cond_20 - 0.14,
        f"STO/CFO-Cond Oracle [Ref]: {cond_20:.2f} dB",
        fontsize=7.9,
        color="#006666",
        fontweight="bold",
        va="top",
        ha="left",
    )
    ax_p.text(
        0.58,
        -31.02,
        f"↓ Per-Frame Rank-1 Oracle LMMSE [Lower Bound]: {orac_20:.2f} dB (off-scale below)",
        fontsize=7.9,
        color="#6C3483",
        fontweight="bold",
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F5EEF8", ec="#8E44AD", lw=0.8),
    )

    ax_p.set_xscale("log")
    ax_p.set_xlim(0.50, 56.0)
    ax_p.set_ylim(-31.20, -27.00)
    ax_p.set_xlabel("Inference Compute per SSB (MFLOPs, log scale)  [Lower is Better]")
    ax_p.set_ylabel("PBCH-432 NMSE @ 20 dB (dB)  [Lower is Better]")
    ax_p.set_title("(c) TDL-D (LOS) @ 20 dB — Compute–Accuracy Pareto Frontier", fontweight="bold")
    ax_p.grid(True, which="both", linestyle="--", alpha=0.33)

    # ------------------------------------------------------------------
    # Panel (d): OOD Sync Stress Test @ 0 dB (TDL-D LOS)
    # ------------------------------------------------------------------
    ax_o = axes[1, 1]
    ood_entries = [
        ("In-Domain\n2D-LMMSE", ood_abl_0db[(sc_d, "In-Domain 2D-LMMSE")]),
        ("Direct-12×1\n(Baseline)", ood_abl_0db[(sc_d, "Direct-12x1 (Baseline)")]),
        ("Spectral-Delay\n(Uni, No Derot)", ood_ckpt_idx[(sc_d, 0.0, "spectral_delay_12x3_lrelu02")]),
        ("Coarse Derot\n+ W_eff (0.85M)", ood_abl_0db[(sc_d, "Coarse Derot + AMMSE (W_eff)")]),
        ("Coarse Derot +\nCplx-Lite (2.58M)", ood_abl_0db[(sc_d, "Coarse Derot + Complex-12x3-Lite")]),
        ("PhaseEquiv\n(Uni, Gated SO(2))", ood_ckpt_idx[(sc_d, 0.0, "phase_equiv_hybrid_lrelu02")]),
    ]

    x = np.arange(len(ood_entries))
    bw = 0.36
    id_vals = [e[1]["id_nmse_db"] for e in ood_entries]
    ood_vals = [e[1]["ood_nmse_db"] for e in ood_entries]
    deltas = [e[1]["degradation_db"] for e in ood_entries]

    # Plot bars going downward from 0 dB (more negative = better)
    bars_id = ax_o.bar(x - bw / 2, id_vals, width=bw, color="#2E75B6", edgecolor="white", linewidth=0.6,
                       label="In-Dist (±4 samp / ±350 Hz)")
    bars_ood = ax_o.bar(x + bw / 2, ood_vals, width=bw, color="#D9534F", edgecolor="white", linewidth=0.6,
                        label="OOD (±8 samp / ±700 Hz)")

    for i, (vi, vo, dlt) in enumerate(zip(id_vals, ood_vals, deltas)):
        d_col = "#B00020" if dlt > 2.0 else "#1B7A2B"
        y_pos = min(vi, vo) - 0.30
        if -15.85 <= y_pos <= -15.00 or y_pos < -15.85:
            # Avoid colliding with the STO/CFO-Cond Oracle dashed line (~ -15.91 dB)
            y_pos = min(y_pos, -16.15)
        ax_o.text(
            x[i],
            y_pos,
            f"Δ {dlt:+.2f} dB",
            ha="center",
            va="top",
            fontsize=7.5,
            fontweight="bold",
            color=d_col,
        )
        # Value labels inside/above bottom of bars
        ax_o.text(x[i] - bw / 2, vi + 0.25, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.6, color="white", fontweight="bold")
        ax_o.text(x[i] + bw / 2, vo + 0.25, f"{vo:.1f}", ha="center", va="bottom", fontsize=6.6, color="white", fontweight="bold")

    cond_0 = load_csv_series(diag_csv, sc_d, "method", "Scenario + STO/CFO Cond Oracle")[0.0]
    orac_0 = load_csv_series(oracle_csv, sc_d, "method", "Oracle LMMSE (Per-Frame Rank-1)")[0.0]
    ax_o.axhline(cond_0, color="#008B8B", ls="--", lw=1.7, label=f"STO/CFO-Cond Oracle ({cond_0:.2f} dB)")
    ax_o.text(
        len(ood_entries) - 0.48,
        -18.18,
        f"↓ Per-Frame Rank-1 Oracle [Lower Bound]: {orac_0:.2f} dB (off-scale below)",
        fontsize=7.6,
        color="#6C3483",
        fontweight="bold",
        va="bottom",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F5EEF8", ec="#8E44AD", lw=0.8),
    )

    ax_o.set_xticks(x)
    ax_o.set_xticklabels([e[0] for e in ood_entries], fontsize=7.4)
    ax_o.set_ylabel("PBCH-432 NMSE @ 0 dB (dB)  [Longer Bar = Better]")
    ax_o.set_title("(d) TDL-D (LOS) @ 0 dB — OOD Sync Stress (±8 samp / ±700 Hz)", fontweight="bold")
    ax_o.set_ylim(-18.5, 0.0)
    ax_o.grid(True, axis="y", linestyle="--", alpha=0.33)
    ax_o.legend(loc="upper right", fontsize=7.5, framealpha=0.93, ncol=1)

    fig.suptitle(
        "Baseline MLP-Mixer vs. CFO/STO-Specialized MLP-Mixer Architectures (5G NR SSB, USRP n78 Step 1)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.0, 1, 0.962])
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_fig}")


def main() -> None:
    ood_json = Path("reports/ood_sync_stress_cfo_sto_mixers.json")
    out_fig = Path("reports/figures/mlp_mixer_vs_cfo_sto_specialized.png")
    ood_rows = evaluate_saved_mixers_ood(ood_json, seed=42)
    make_comparison_figure(ood_rows, out_fig)


if __name__ == "__main__":
    main()
