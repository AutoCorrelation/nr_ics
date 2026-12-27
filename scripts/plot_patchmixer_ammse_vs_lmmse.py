"""Plot PatchMixer A-MMSE (Global-token W_eff) vs Empirical 2D-LMMSE on USRP n78 Step 1.

Reads existing verified CSV/JSON benchmark results without re-training:
  - results/step1_assumption_diagnostics/diagnostics_summary.csv
  - reports/mixing_baselines.json
  - reports/step1_patch_mixer_12x3_vs_12x1.csv
  - reports/step1_per_frame_oracle_lmmse.csv
  - results/direct_vs_ammse_patchmixer/comparison_summary.csv

Output:
  - reports/figures/patchmixer_ammse_vs_empirical_lmmse.png
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_csv_series(path: Path, scenario: str, method: str) -> dict[float, float]:
    out: dict[float, float] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["scenario"] == scenario and row["method"] == method:
                out[float(row["snr_db"])] = float(row["nmse_pbch_db"])
    return out


def load_json_series(path: Path, scenario: str, key: str) -> dict[float, float]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {float(r["snr_db"]): float(r[key]) for r in data if r["scenario"] == scenario}


def to_sorted_xy(series: dict[float, float]) -> tuple[np.ndarray, np.ndarray]:
    xs = np.array(sorted(series.keys()), dtype=float)
    ys = np.array([series[x] for x in xs], dtype=float)
    return xs, ys


def main() -> None:
    diag_csv = Path("results/step1_assumption_diagnostics/diagnostics_summary.csv")
    mix_json = Path("reports/mixing_baselines.json")
    pm_csv = Path("reports/step1_patch_mixer_12x3_vs_12x1.csv")
    oracle_csv = Path("reports/step1_per_frame_oracle_lmmse.csv")
    direct_csv = Path("results/direct_vs_ammse_patchmixer/comparison_summary.csv")

    scenarios = [
        ("tdl_b_usrp_n78_step1", "TDL-B (NLOS, USRP n78 Step 1)"),
        ("tdl_d_usrp_n78_step1", "TDL-D (LOS, USRP n78 Step 1)"),
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.8,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), sharex="col", gridspec_kw={"height_ratios": [1.35, 1.0]})

    for col, (sc, title) in enumerate(scenarios):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        ls_s = load_csv_series(diag_csv, sc, "LS (1D + 3sym avg)")
        lmmse_clean = load_csv_series(diag_csv, sc, "In-Domain 2D-LMMSE")
        lmmse_noisy = load_json_series(mix_json, sc, "lmmse_raw_perpci_db")
        pm_12x3 = load_csv_series(pm_csv, sc, "PatchMixer-12x3")
        pm_12x1 = load_csv_series(pm_csv, sc, "PatchMixer-12x1")
        direct_12x1 = load_csv_series(direct_csv, sc, "Direct PatchMixer (12x1)")
        oracle_pf = load_csv_series(oracle_csv, sc, "Oracle LMMSE (Per-Frame Rank-1)")

        curves_top = [
            ("LS (1D + 3-sym avg)", ls_s, dict(color="#7F8C8D", ls=":", marker="x", ms=5.5, lw=1.6)),
            ("Empirical 2D-LMMSE (In-Domain, Clean Cov)", lmmse_clean, dict(color="#111111", ls="-", marker="o", ms=5.8, lw=2.3, zorder=5)),
            ("Empirical 2D-LMMSE (Noisy Plug-in, r_p)", lmmse_noisy, dict(color="#2E8B57", ls="--", marker="D", ms=5.2, lw=1.8, zorder=4)),
            ("PatchMixer-AMMSE 12×3 (Global-token W_eff)", pm_12x3, dict(color="#1F77B4", ls="-", marker="s", ms=5.2, lw=1.9, zorder=4)),
            ("PatchMixer-AMMSE 12×1 (Global-token W_eff)", pm_12x1, dict(color="#00A0DC", ls="-.", marker="^", ms=5.2, lw=1.7, zorder=3)),
            ("Direct PatchMixer 12×1 (Per-sample NN, Ref)", direct_12x1, dict(color="#D62728", ls="--", marker="v", ms=5.5, lw=1.9, zorder=4)),
            ("Oracle LMMSE (Per-Frame Rank-1) [Lower Bound]", oracle_pf, dict(color="#8E44AD", ls=":", marker="*", ms=7.8, lw=2.1, zorder=6)),
        ]

        for label, s, kw in curves_top:
            xs, ys = to_sorted_xy(s)
            ax_top.plot(xs, ys, label=label, **kw)

        ax_top.set_title(title, fontweight="bold")
        ax_top.grid(True, linestyle="--", alpha=0.35)
        ax_top.set_ylim(-44.0, 3.8)
        if col == 0:
            ax_top.set_ylabel("PBCH-432 NMSE (dB)  [Lower is Better]")
            ax_top.legend(loc="lower left", framealpha=0.93, fontsize=8.1)

        # Bottom panel: Delta NMSE relative to In-Domain Empirical 2D-LMMSE (0 dB reference)
        ax_bot.axhline(0.0, color="#111111", ls="-", lw=1.8, label="Empirical 2D-LMMSE (In-Domain, 0 dB ref)")

        curves_bot = [
            ("Empirical 2D-LMMSE (Noisy Plug-in, r_p)", lmmse_noisy, dict(color="#2E8B57", ls="--", marker="D", ms=5.2, lw=1.8)),
            ("PatchMixer-AMMSE 12×3 (Global-token W_eff)", pm_12x3, dict(color="#1F77B4", ls="-", marker="s", ms=5.2, lw=1.9)),
            ("PatchMixer-AMMSE 12×1 (Global-token W_eff)", pm_12x1, dict(color="#00A0DC", ls="-.", marker="^", ms=5.2, lw=1.7)),
            ("Direct PatchMixer 12×1 (Per-sample NN, Ref)", direct_12x1, dict(color="#D62728", ls="--", marker="v", ms=5.5, lw=1.9)),
        ]

        for label, s, kw in curves_bot:
            common_snrs = sorted(set(s.keys()) & set(lmmse_clean.keys()))
            xs = np.array(common_snrs, dtype=float)
            deltas = np.array([s[x] - lmmse_clean[x] for x in common_snrs], dtype=float)
            ax_bot.plot(xs, deltas, label=label, **kw)

        ax_bot.axhspan(-3.5, 0.0, color="#E8F5E9", alpha=0.45, zorder=0)
        ax_bot.axhspan(0.0, 2.2, color="#FFF3E0", alpha=0.45, zorder=0)
        ax_bot.text(-8.0, 1.85, "Worse than Static LMMSE (↑)", ha="left", va="top", fontsize=8.5, color="#E65100", fontweight="bold")
        ax_bot.text(19.8, -3.05, "Better than Static LMMSE (↓)", ha="right", va="bottom", fontsize=8.5, color="#1B5E20", fontweight="bold")

        ax_bot.set_xlabel("SNR (dB)")
        ax_bot.set_ylim(-3.3, 2.05)
        ax_bot.set_xticks([-8, -6, -4, -2, 0, 2, 5, 10, 20])
        ax_bot.grid(True, linestyle="--", alpha=0.35)
        if col == 0:
            ax_bot.set_ylabel("ΔNMSE vs. In-Domain 2D-LMMSE (dB)")
            ax_bot.legend(loc="lower left", framealpha=0.93)

    fig.suptitle(
        "PatchMixer A-MMSE (Static Linear Filter W_eff) vs. Empirical 2D-LMMSE (PBCH-432, Multi-PCI + STO/CFO)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = Path("reports/figures/patchmixer_ammse_vs_empirical_lmmse.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Done] Saved {out_path}")


if __name__ == "__main__":
    main()
