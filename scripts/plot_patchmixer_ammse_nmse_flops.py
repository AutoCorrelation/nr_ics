"""Plot PBCH-432 NMSE vs. Inference FLOPs for PatchMixer A-MMSE (W_eff) vs. Empirical 2D-LMMSE.

Reads existing verified CSV/JSON benchmark results:
  - results/step1_assumption_diagnostics/diagnostics_summary.csv
  - reports/mixing_baselines.json
  - reports/step1_patch_mixer_12x3_vs_12x1.csv
  - results/direct_vs_ammse_patchmixer/comparison_summary.csv
  - results/direct_vs_ammse_patchmixer/comparison_summary.json

Output:
  - reports/figures/patchmixer_ammse_vs_lmmse_nmse_flops.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_csv_val(path: Path, scenario: str, method: str, snr_db: float) -> float:
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (
                row["scenario"] == scenario
                and row["method"] == method
                and abs(float(row["snr_db"]) - snr_db) < 1e-6
            ):
                return float(row["nmse_pbch_db"])
    raise KeyError(f"Missing {scenario} / {method} / {snr_db} in {path}")


def load_json_val(path: Path, scenario: str, key: str, snr_db: float) -> float:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for r in data:
        if r["scenario"] == scenario and abs(float(r["snr_db"]) - snr_db) < 1e-6:
            return float(r[key])
    raise KeyError(f"Missing {scenario} / {key} / {snr_db} in {path}")


def main() -> None:
    diag_csv = Path("results/step1_assumption_diagnostics/diagnostics_summary.csv")
    mix_json = Path("reports/mixing_baselines.json")
    pm_csv = Path("reports/step1_patch_mixer_12x3_vs_12x1.csv")
    oracle_csv = Path("reports/step1_per_frame_oracle_lmmse.csv")
    direct_csv = Path("results/direct_vs_ammse_patchmixer/comparison_summary.csv")
    comp_json = Path("results/direct_vs_ammse_patchmixer/comparison_summary.json")

    with open(comp_json, encoding="utf-8") as f:
        comp = json.load(f)["complexity"]

    flops_ls_m = 0.005  # ~4.7k real FLOPs (1D linear interp + 3-sym avg)
    flops_weff_m = comp["PatchMixer-AMMSE (Folded W_eff: 720x144)"]["inference_flops_per_ssb"] / 1e6
    flops_direct_m = comp["Direct PatchMixer (12x1 Residual)"]["inference_flops_per_ssb"] / 1e6

    scenarios = [
        ("tdl_b_usrp_n78_step1", "TDL-B (NLOS)"),
        ("tdl_d_usrp_n78_step1", "TDL-D (LOS)"),
    ]
    snrs = [0.0, 20.0]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.6,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2), sharex=True)

    for row_idx, snr_db in enumerate(snrs):
        for col_idx, (sc, sc_title) in enumerate(scenarios):
            ax = axes[row_idx, col_idx]

            pts = [
                (
                    "LS (1D + 3-sym avg)",
                    flops_ls_m,
                    load_csv_val(diag_csv, sc, "LS (1D + 3sym avg)", snr_db),
                    dict(color="#7F8C8D", marker="X", s=110, zorder=4),
                    (8, -12),
                    "left",
                ),
                (
                    "Empirical 2D-LMMSE (In-Domain, Clean Cov)",
                    flops_weff_m,
                    load_csv_val(diag_csv, sc, "In-Domain 2D-LMMSE", snr_db),
                    dict(color="#111111", marker="o", s=115, zorder=6),
                    (-10, -14),
                    "right",
                ),
                (
                    "Empirical 2D-LMMSE (Noisy Plug-in, r_p)",
                    flops_weff_m,
                    load_json_val(mix_json, sc, "lmmse_raw_perpci_db", snr_db),
                    dict(color="#2E8B57", marker="D", s=95, zorder=5),
                    (-10, 10),
                    "right",
                ),
                (
                    "PatchMixer-AMMSE 12×3 (W_eff)",
                    flops_weff_m,
                    load_csv_val(pm_csv, sc, "PatchMixer-12x3", snr_db),
                    dict(color="#1F77B4", marker="s", s=95, zorder=5),
                    (14, -18 if snr_db == 0.0 else -6),
                    "left",
                ),
                (
                    "PatchMixer-AMMSE 12×1 (W_eff)",
                    flops_weff_m,
                    load_csv_val(pm_csv, sc, "PatchMixer-12x1", snr_db),
                    dict(color="#00A0DC", marker="^", s=105, zorder=5),
                    (14, 18 if snr_db == 0.0 else 14),
                    "left",
                ),
                (
                    "Direct PatchMixer 12×1 (Per-sample NN)",
                    flops_direct_m,
                    load_csv_val(direct_csv, sc, "Direct PatchMixer (12x1)", snr_db),
                    dict(color="#D62728", marker="v", s=115, zorder=6),
                    (0, 20),
                    "center",
                ),
            ]

            for label, x, y, skw, (dx, dy), ha in pts:
                ax.scatter([x], [y], label=label, edgecolors="white", linewidths=0.7, **skw)
                short = (
                    label.replace("Empirical 2D-LMMSE (In-Domain, Clean Cov)", "LMMSE (Clean)")
                    .replace("Empirical 2D-LMMSE (Noisy Plug-in, r_p)", "LMMSE (Noisy)")
                    .replace("PatchMixer-AMMSE 12×3 (W_eff)", "PM-AMMSE 12×3")
                    .replace("PatchMixer-AMMSE 12×1 (W_eff)", "PM-AMMSE 12×1")
                    .replace("Direct PatchMixer 12×1 (Per-sample NN)", "Direct PM (NN)")
                    .replace("LS (1D + 3-sym avg)", "LS")
                )
                ax.annotate(
                    f"{short}\n({y:.2f} dB)",
                    xy=(x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    fontsize=8.0,
                    color=skw["color"],
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=skw["color"], lw=0.7, alpha=0.6),
                )

            oracle_y = load_csv_val(oracle_csv, sc, "Oracle LMMSE (Per-Frame Rank-1)", snr_db)
            ax.axhline(
                oracle_y,
                color="#8E44AD",
                ls="--",
                lw=1.9,
                zorder=2,
                label="Oracle LMMSE (Per-Frame Rank-1) [Lower Bound]",
            )
            ax.text(
                0.0032,
                oracle_y + (0.45 if snr_db == 0.0 else 0.7),
                f"Per-Frame Rank-1 Oracle LMMSE Lower Bound ({oracle_y:.2f} dB)",
                ha="left",
                va="bottom",
                fontsize=8.3,
                color="#6C3483",
                fontweight="bold",
            )

            ax.axvline(flops_weff_m, color="#1F77B4", ls=":", lw=1.1, alpha=0.5, zorder=1)
            ax.set_xscale("log")
            ax.set_xlim(0.0025, 45.0)
            ax.grid(True, which="both", linestyle="--", alpha=0.32)
            ax.set_title(f"{sc_title} @ SNR = {int(snr_db)} dB", fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel("PBCH-432 NMSE (dB)  [Lower is Better]")
            if row_idx == 1:
                ax.set_xlabel("Inference Compute per SSB (MFLOPs, log scale)  [Lower is Better]")

            # Give breathing room on y-axis including the per-frame Oracle lower bound
            ys_all = [p[2] for p in pts] + [oracle_y]
            span = max(ys_all) - min(ys_all)
            ax.set_ylim(min(ys_all) - 0.12 * span, max(ys_all) + 0.14 * span)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, framealpha=0.95, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Compute–Accuracy Tradeoff: PBCH-432 NMSE vs. Inference FLOPs (W_eff 0.83M vs. Direct NN 21.0M)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])

    out_path = Path("reports/figures/patchmixer_ammse_vs_lmmse_nmse_flops.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Done] Saved {out_path}")


if __name__ == "__main__":
    main()
