"""Generate publication-quality figures for the Fair Model Comparison Benchmark.

Reads:
  - reports/fair_model_benchmark_9snr.json
  - reports/fair_model_benchmark_low_snr.json
  - reports/fair_model_benchmark_summary.json

Outputs:
  - reports/figures/fair_benchmark_nmse_bler.png
  - reports/figures/fair_benchmark_pareto_flops.png
  - reports/figures/fair_benchmark_ood_regions.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = _REPO_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

SCENARIOS = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
SC_TITLES = {
    "tdl_b_usrp_n78_step1": "TDL-B (NLOS, STO ±4 samp / CFO ±350 Hz)",
    "tdl_d_usrp_n78_step1": "TDL-D (LOS, STO ±4 samp / CFO ±350 Hz)",
}

# Distinct, colorblind-friendly palette grouped by architecture family
MODEL_STYLES: dict[str, dict[str, Any]] = {
    # Classical
    "LS + FIR (OAI filt8)": dict(color="#A0A0A0", ls=":", marker="x", ms=4.5, lw=1.2, zorder=2),
    "1D-LMMSE": dict(color="#7F7F7F", ls=":", marker="+", ms=5.0, lw=1.3, zorder=2),
    "Sample 2D-LMMSE (on r_p)": dict(color="#4D4D4D", ls="-.", marker="v", ms=4.2, lw=1.5, zorder=3),
    # Delay-domain U1WienerDC
    "U1WienerDC-OAI-Lite": dict(color="#FF7F0E", ls="-", marker="o", ms=5.0, lw=2.1, zorder=8),
    "U1WienerDC-Pareto": dict(color="#D62728", ls="-", marker="*", ms=8.5, lw=2.4, zorder=9),
    # Vision Transformers
    "ViT-Blind": dict(color="#BCBD22", ls="--", marker="^", ms=4.5, lw=1.5, zorder=4),
    "CE-ViT-Blind": dict(color="#8C6D31", ls="-", marker="^", ms=5.2, lw=1.8, zorder=5),
    # MLP-Mixer family
    "PatchMixer-12x3+Pos": dict(color="#17BECF", ls="--", marker="D", ms=4.0, lw=1.4, zorder=4),
    "Complex12x3LiteGated": dict(color="#2CA02C", ls="-", marker="P", ms=5.0, lw=1.6, zorder=5),
    "Spectral-Delay-12x3": dict(color="#1F77B4", ls="--", marker="s", ms=4.2, lw=1.5, zorder=5),
    "PhaseEquiv-Hybrid": dict(color="#004C99", ls="-", marker="s", ms=4.8, lw=1.9, zorder=6),
    # A-MMSE family
    "AMMSE-Transformer-Blind": dict(color="#E377C2", ls="--", marker="d", ms=4.5, lw=1.5, zorder=4),
    "PatchMixerAMMSE-Blind": dict(color="#C5B0D5", ls=":", marker="p", ms=4.8, lw=1.5, zorder=4),
    "AMMSE-Transformer-PerSample": dict(color="#9467BD", ls="-", marker="h", ms=5.2, lw=1.7, zorder=5),
    "AMMSE-Transformer-PerSNR": dict(color="#6A0DAD", ls="-.", marker="d", ms=4.8, lw=1.6, zorder=5),
    # Oracle theoretical lower bounds
    "Oracle_TestPop2D": dict(color="#8C564B", ls=":", lw=1.7, zorder=3),
    "Oracle_STO_CFO_Cond": dict(color="#111111", ls="--", lw=1.9, zorder=7),
    "Oracle_Bucket_STO_CFO": dict(color="#5555AA", ls=":", lw=1.6, zorder=3),
    "Oracle_PerFrame_Rank1": dict(color="#008B8B", ls="-.", lw=1.5, zorder=3),
}


def short_label(name: str) -> str:
    return {
        "LS + FIR (OAI filt8)": "LS+FIR (OAI)",
        "Sample 2D-LMMSE (on r_p)": "2D-LMMSE [KnownSNR]",
        "1D-LMMSE": "1D-LMMSE [KnownSNR]",
        "U1WienerDC-OAI-Lite": "U1WienerDC-Lite",
        "U1WienerDC-Pareto": "U1WienerDC-Pareto",
        "ViT-Blind": "ViT-Blind",
        "CE-ViT-Blind": "CE-ViT-Blind",
        "PatchMixer-12x3+Pos": "PatchMixer-12x3",
        "Complex12x3LiteGated": "Complex12x3-Lite",
        "Spectral-Delay-12x3": "Spectral-Delay",
        "PhaseEquiv-Hybrid": "PhaseEquiv-Hybrid",
        "AMMSE-Transformer-Blind": "A-MMSE-Tr (Blind)",
        "PatchMixerAMMSE-Blind": "A-MMSE-PM (Blind)",
        "AMMSE-Transformer-PerSample": "A-MMSE-Tr (PerSamp)",
        "AMMSE-Transformer-PerSNR": "A-MMSE-Tr [KnownSNR]",
        "Oracle_TestPop2D": "Oracle_TestPop2D",
        "Oracle_STO_CFO_Cond": "Oracle_STO_CFO",
        "Oracle_Bucket_STO_CFO": "Oracle_Bucket",
        "Oracle_PerFrame_Rank1": "Oracle_Rank1",
    }.get(name, name)


def plot_nmse_bler(rows_9: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), dpi=200)
    plot_order = [
        "LS + FIR (OAI filt8)",
        "1D-LMMSE",
        "Sample 2D-LMMSE (on r_p)",
        "AMMSE-Transformer-Blind",
        "PatchMixerAMMSE-Blind",
        "AMMSE-Transformer-PerSNR",
        "AMMSE-Transformer-PerSample",
        "ViT-Blind",
        "CE-ViT-Blind",
        "PatchMixer-12x3+Pos",
        "Complex12x3LiteGated",
        "Spectral-Delay-12x3",
        "PhaseEquiv-Hybrid",
        "U1WienerDC-OAI-Lite",
        "U1WienerDC-Pareto",
        "Oracle_TestPop2D",
        "Oracle_STO_CFO_Cond",
        "Oracle_PerFrame_Rank1",
    ]
    for col, sc in enumerate(SCENARIOS):
        ax_n = axes[0, col]
        ax_b = axes[1, col]
        for m in plot_order:
            st = MODEL_STYLES.get(m, dict(lw=1.2))
            sub = sorted((r for r in rows_9 if r["scenario"] == sc and r["method"] == m), key=lambda x: x["snr_db"])
            if not sub:
                continue
            xs = [r["snr_db"] for r in sub]
            ys = [r["nmse_pbch_db"] for r in sub]
            ax_n.plot(xs, ys, label=short_label(m), **st)

            bs = [(r["snr_db"], r["bler"] * 100.0) for r in sub if r["bler"] is not None]
            if bs:
                ax_b.plot([p[0] for p in bs], [max(p[1], 0.025) for p in bs], label=short_label(m), **st)

        ax_b.axhline(1.0, color="#C00020", ls=":", lw=1.2, label="Target BLER = 1%")
        ax_b.set_yscale("log")
        ax_b.set_ylim(0.02, 115.0)
        ax_n.set_title(f"({'ab'[col]}) {SC_TITLES[sc]} — PBCH-432 NMSE", fontweight="bold", fontsize=11)
        ax_n.set_xlabel("SNR (dB)")
        ax_n.set_ylabel("PBCH-432 NMSE (dB) [Lower is Better]")
        ax_n.set_xticks([-8, -6, -4, -2, 0, 2, 5, 10, 20])
        ax_n.grid(True, ls="--", alpha=0.35)

        ax_b.set_title(f"({'cd'[col]}) {SC_TITLES[sc]} — Polar SCL-8 MIB BLER", fontweight="bold", fontsize=11)
        ax_b.set_xlabel("SNR (dB)")
        ax_b.set_ylabel("PBCH BLER (%) [Log Scale, Lower is Better]")
        ax_b.set_xticks([-8, -6, -4, -2, 0, 2, 5])
        ax_b.grid(True, which="both", ls="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        fontsize=8.2,
        frameon=True,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "Fair Multi-Architecture Benchmark (144 RE PBCH DM-RS, All Neural Models Trained Fresh from Scratch)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}", flush=True)


def plot_pareto_flops(summary_rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=200)

    offsets_b: dict[str, tuple[float, float, str]] = {
        "LS + FIR (OAI filt8)": (10, -2, "left"),
        "1D-LMMSE": (-10, 14, "right"),
        "AMMSE-Transformer-Blind": (12, -10, "left"),
        "PatchMixerAMMSE-Blind": (12, 12, "left"),
        "Sample 2D-LMMSE (on r_p)": (-12, -10, "right"),
        "AMMSE-Transformer-PerSNR": (-12, 16, "right"),
        "U1WienerDC-OAI-Lite": (-14, -30, "right"),
        "U1WienerDC-Pareto": (10, -30, "left"),
        "Complex12x3LiteGated": (0, 22, "center"),
        "Spectral-Delay-12x3": (-18, -2, "right"),
        "PatchMixer-12x3+Pos": (14, 14, "left"),
        "ViT-Blind": (14, 12, "left"),
        "CE-ViT-Blind": (14, -6, "left"),
        "PhaseEquiv-Hybrid": (12, -20, "left"),
        "AMMSE-Transformer-PerSample": (-12, 10, "right"),
    }
    offsets_d: dict[str, tuple[float, float, str]] = {
        "LS + FIR (OAI filt8)": (10, -2, "left"),
        "1D-LMMSE": (-12, 22, "right"),
        "AMMSE-Transformer-Blind": (14, -14, "left"),
        "PatchMixerAMMSE-Blind": (12, 14, "left"),
        "Sample 2D-LMMSE (on r_p)": (-14, -10, "right"),
        "AMMSE-Transformer-PerSNR": (-14, 12, "right"),
        "U1WienerDC-OAI-Lite": (-16, -30, "right"),
        "U1WienerDC-Pareto": (12, -30, "left"),
        "Complex12x3LiteGated": (0, 22, "center"),
        "Spectral-Delay-12x3": (-20, -14, "right"),
        "PatchMixer-12x3+Pos": (14, 2, "left"),
        "ViT-Blind": (14, 12, "left"),
        "CE-ViT-Blind": (14, -6, "left"),
        "PhaseEquiv-Hybrid": (12, -20, "left"),
        "AMMSE-Transformer-PerSample": (-12, 10, "right"),
    }
    offsets_by_sc = {
        SCENARIOS[0]: offsets_b,
        SCENARIOS[1]: offsets_d,
    }

    for ax, sc in zip(axes, SCENARIOS):
        pts = [
            r for r in summary_rows
            if r["scenario"] == sc
            and r["flops_m"] is not None
            and r["mean_9snr_nmse_db"] is not None
            and r["category"] not in ("oracle_bound", "reference")
        ]
        # Horizontal Oracle reference lines
        for oracle_name, ls, col in [
            ("Oracle_TestPop2D", ":", "#8C564B"),
            ("Oracle_STO_CFO_Cond", "--", "#111111"),
            ("Oracle_Bucket_STO_CFO", "-.", "#5555AA"),
        ]:
            or_r = [r for r in summary_rows if r["scenario"] == sc and r["method"] == oracle_name]
            if or_r and or_r[0]["mean_9snr_nmse_db"] is not None:
                val = or_r[0]["mean_9snr_nmse_db"]
                ax.axhline(val, color=col, ls=ls, lw=1.4, label=f"{short_label(oracle_name)} ({val:.2f} dB)", zorder=2)

        # Compute strict Pareto frontier among BLIND practical models (exclude known-SNR)
        blind_pts = sorted(
            [r for r in pts if r["category"] in ("blind_neural", "classical_blind")],
            key=lambda r: r["flops_m"],
        )
        pareto_x, pareto_y = [], []
        best_y = float("inf")
        for r in blind_pts:
            if r["mean_9snr_nmse_db"] < best_y:
                best_y = r["mean_9snr_nmse_db"]
                pareto_x.append(r["flops_m"])
                pareto_y.append(best_y)
        if len(pareto_x) >= 2:
            ax.plot(pareto_x, pareto_y, color="#D62728", ls="-", lw=1.8, alpha=0.55, label="Blind Pareto Frontier", zorder=3)

        for r in pts:
            m = r["method"]
            st = MODEL_STYLES.get(m, {})
            col = st.get("color", "#333333")
            mk = st.get("marker", "o")
            is_known = "known" in r["category"]
            cpu_us = r.get("cpu_1t_median_us")
            over_budget = cpu_us is not None and cpu_us > 500.0
            edge = "#000000" if over_budget else "white"
            ax.scatter(
                r["flops_m"],
                r["mean_9snr_nmse_db"],
                s=115 if m.startswith("U1WienerDC") else 78,
                color=col,
                marker=mk if mk not in ("x", "+") else "o",
                edgecolors=edge,
                linewidths=1.4 if over_budget else 0.7,
                hatch="///" if is_known else None,
                zorder=6,
            )
            ox, oy, ha = offsets_by_sc[sc].get(m, (6, 6, "left"))
            tag = f"{short_label(m)}\n({r['mean_9snr_nmse_db']:.2f} dB)"
            ax.annotate(
                tag,
                xy=(r["flops_m"], r["mean_9snr_nmse_db"]),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=6.4,
                ha=ha,
                va="center",
                color="#222222",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.65, shrinkA=1, shrinkB=2),
                zorder=8,
            )

        ax.set_xscale("log")
        ax.set_xlim(0.002, 14000.0)
        if sc == "tdl_b_usrp_n78_step1":
            ax.set_ylim(-16.15, -3.0)
        else:
            ax.set_ylim(-19.25, -3.0)
        ax.set_title(SC_TITLES[sc], fontweight="bold", fontsize=11)
        ax.set_xlabel("Inference FLOPs / SSB (MFLOPs, log scale) [Lower is Better]")
        ax.set_ylabel("Mean PBCH-432 NMSE (-8..20 dB) [Lower is Better]")
        ax.grid(True, which="both", ls="--", alpha=0.35)
        ax.legend(fontsize=7.6, loc="upper right")

    fig.suptitle(
        "Compute vs Accuracy Pareto Frontier (Black border = CPU 1T > 500 us slot budget; Hatched = Known SNR)",
        fontsize=12.6,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}", flush=True)


def plot_ood_regions(rows_9: list[dict[str, Any]], ood_rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4), dpi=200)

    methods = [
        "LS + FIR (OAI filt8)",
        "1D-LMMSE",
        "Sample 2D-LMMSE (on r_p)",
        "AMMSE-Transformer-Blind",
        "PatchMixerAMMSE-Blind",
        "AMMSE-Transformer-PerSNR",
        "AMMSE-Transformer-PerSample",
        "ViT-Blind",
        "CE-ViT-Blind",
        "PatchMixer-12x3+Pos",
        "Complex12x3LiteGated",
        "Spectral-Delay-12x3",
        "PhaseEquiv-Hybrid",
        "U1WienerDC-OAI-Lite",
        "U1WienerDC-Pareto",
    ]
    present = [m for m in methods if any(r["method"] == m for r in ood_rows)]
    x = np.arange(len(present))
    w = 0.36

    # (a) OOD sync stress degradation at 20 dB (±8 samp / ±700 Hz)
    ax = axes[0]
    deg_b, deg_d = [], []
    for m in present:
        rb = [r["degradation_db"] for r in ood_rows if r["scenario"] == SCENARIOS[0] and r["snr_db"] == 20.0 and r["method"] == m]
        rd = [r["degradation_db"] for r in ood_rows if r["scenario"] == SCENARIOS[1] and r["snr_db"] == 20.0 and r["method"] == m]
        deg_b.append(rb[0] if rb else 0.0)
        deg_d.append(rd[0] if rd else 0.0)
    b1 = ax.bar(x - w / 2, deg_b, width=w, color="#1F77B4", label="TDL-B (NLOS)")
    b2 = ax.bar(x + w / 2, deg_d, width=w, color="#D62728", label="TDL-D (LOS)")
    ax.set_xticks(x)
    ax.set_xticklabels([short_label(m) for m in present], rotation=42, ha="right", fontsize=8)
    ax.set_ylabel("NMSE Degradation @ 20 dB (dB) [Lower is Better]")
    ax.set_title("(a) OOD Sync Stress (±8 samp / ±700 Hz @ 20 dB)", fontweight="bold", fontsize=11)
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(fontsize=8.5)
    for bar in (*b1, *b2):
        h = bar.get_height()
        if abs(h) >= 0.4:
            ax.text(bar.get_x() + bar.get_width() / 2, h + (0.25 if h >= 0 else -0.6), f"{h:.1f}", ha="center", va="bottom", fontsize=6.0)

    # (b) Structural error breakdown @ 20 dB on TDL-D (LOS) where STO/CFO + SSS-hole dominates
    ax2 = axes[1]
    w3 = 0.27
    edge_v, int_v, sss_v = [], [], []
    for m in present:
        r = [row for row in rows_9 if row["scenario"] == SCENARIOS[1] and row["snr_db"] == 20.0 and row["method"] == m]
        edge_v.append(r[0]["nmse_rb_edge_db"] if r else 0.0)
        int_v.append(r[0]["nmse_rb_interior_db"] if r else 0.0)
        sss_v.append(r[0]["nmse_sss_hole_db"] if r else 0.0)
    ax2.bar(x - w3, edge_v, width=w3, color="#FF7F0E", label="RB-Edge")
    ax2.bar(x, int_v, width=w3, color="#2CA02C", label="RB-Interior")
    ax2.bar(x + w3, sss_v, width=w3, color="#9467BD", label="SSS-Hole (Sym 2)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_label(m) for m in present], rotation=42, ha="right", fontsize=8)
    ax2.set_ylabel("Region NMSE @ 20 dB (dB) [More Negative = Better]")
    ax2.set_title("(b) Structural Error Breakdown — TDL-D @ 20 dB", fontweight="bold", fontsize=11)
    ax2.grid(True, axis="y", ls="--", alpha=0.35)
    ax2.legend(fontsize=8.5, loc="lower left")

    fig.suptitle("Robustness & Spatial-Temporal Error Decomposition", fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}", flush=True)


def main() -> None:
    with open(REPORTS_DIR / "fair_model_benchmark_9snr.json", encoding="utf-8") as f:
        d9 = json.load(f)
    with open(REPORTS_DIR / "fair_model_benchmark_summary.json", encoding="utf-8") as f:
        ds = json.load(f)

    plot_nmse_bler(d9["rows"], FIG_DIR / "fair_benchmark_nmse_bler.png")
    plot_pareto_flops(ds["rows"], FIG_DIR / "fair_benchmark_pareto_flops.png")
    plot_ood_regions(d9["rows"], d9["ood"], FIG_DIR / "fair_benchmark_ood_regions.png")


if __name__ == "__main__":
    main()
