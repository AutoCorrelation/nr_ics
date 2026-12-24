"""Generate summary figures for 2D OFDM Mixing & Input Optimization."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    base_rows = json.loads(Path("reports/mixing_baselines.json").read_text(encoding="utf-8"))
    arch_rows = json.loads(Path("reports/benchmark_mixing_architectures.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)

    style_map = {
        "patch_12x1": ("PatchMixer-12x1 (Baseline)", "#7f7f7f", "--", "o"),
        "patch_12x3_pos": ("PatchMixer-12x3+Pos", "#1f77b4", "-", "s"),
        "axial_3way": ("Axial-3Way", "#9467bd", ":", "^"),
        "complex_12x3": ("Complex-12x3", "#ff7f0e", "-", "D"),
        "spectral_delay_12x3": ("Spectral-Delay-12x3 (8.6M)", "#2ca02c", "-.", "P"),
        "overlap_complex_12x3": ("Overlap-Complex-12x3", "#d62728", "-", "v"),
        "phase_equiv_hybrid": ("PhaseEquiv-Hybrid (Ours)", "#000000", "-", "*"),
    }

    # Panel 1 & 2: NMSE vs SNR on TDL-B and TDL-D
    for ax, scen, title in [
        (axes[0, 0], "tdl_b_usrp_n78_step1", "TDL-B (USRP n78 Step 1): PBCH-432 NMSE vs SNR"),
        (axes[0, 1], "tdl_d_usrp_n78_step1", "TDL-D (USRP n78 Step 1): PBCH-432 NMSE vs SNR"),
    ]:
        b_s = [r for r in base_rows if r["scenario"] == scen]
        snrs_b = [r["snr_db"] for r in b_s]
        ax.plot(snrs_b, [r["lmmse_ls2d_db"] for r in b_s], color="#aaaaaa", linestyle=":", linewidth=2.0, label="Static 2D-LMMSE (Bound)")

        for arch, (lbl, col, ls, mk) in style_map.items():
            sub = sorted([r for r in arch_rows if r["scenario"] == scen and r["arch"] == arch], key=lambda x: x["snr_db"])
            ax.plot(
                [r["snr_db"] for r in sub],
                [r["nmse_pbch_db"] for r in sub],
                color=col,
                linestyle=ls,
                marker=mk,
                linewidth=2.2 if arch == "phase_equiv_hybrid" else 1.5,
                markersize=7 if arch == "phase_equiv_hybrid" else 5,
                label=lbl,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("PBCH-432 NMSE (dB)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")

    # Panel 3: RB-Boundary vs Interior vs SSS-Hole at 20 dB (TDL-D)
    ax = axes[1, 0]
    archs = list(style_map.keys())
    sub20 = {r["arch"]: r for r in arch_rows if r["scenario"] == "tdl_d_usrp_n78_step1" and r["snr_db"] == 20.0}
    x = np.arange(len(archs))
    w = 0.25
    ax.bar(x - w, [sub20[a]["nmse_rb_edge_db"] for a in archs], width=w, label="RB-Edge (k mod 12 in {0,11})", color="#d62728")
    ax.bar(x, [sub20[a]["nmse_rb_interior_db"] for a in archs], width=w, label="RB-Interior", color="#1f77b4")
    ax.bar(x + w, [sub20[a]["nmse_sss_hole_db"] for a in archs], width=w, label="SSS-Hole (Sym 2, RB 4-15)", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in archs], fontsize=8)
    ax.set_ylabel("NMSE (dB) [Lower is Better]")
    ax.set_title("TDL-D @ 20 dB: RB-Boundary & SSS-Hole Error Breakdown", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Accuracy vs FLOPs Pareto Frontier (TDL-D @ 20 dB)
    ax = axes[1, 1]
    for arch, (lbl, col, _, mk) in style_map.items():
        r = sub20[arch]
        ax.scatter(r["flops_per_sample"] / 1e6, r["nmse_pbch_db"], color=col, marker=mk, s=140 if arch == "phase_equiv_hybrid" else 90, label=lbl, zorder=4)
        ax.annotate(arch.replace("_", "-"), (r["flops_per_sample"] / 1e6 + 0.5, r["nmse_pbch_db"]), fontsize=7.5)
    ax.set_xlabel("Forward FLOPs per Sample (MFLOPs)")
    ax.set_ylabel("PBCH-432 NMSE @ 20 dB (dB)")
    ax.set_title("Compute-Accuracy Pareto Frontier (TDL-D @ 20 dB)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_fig = Path("reports/figures/mixing_optimization_summary.png")
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=150)
    print(f"[Done] Saved {out_fig}")


if __name__ == "__main__":
    main()
