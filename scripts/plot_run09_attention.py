"""Zero-retraining Attention Map Diagnostics for Experiment 09 (NRdump-Calibrated L=2 CE-ViT v2).

Generates Mean Attention 2D maps, Query Patch 1D curves (240-SC + Registers),
Before (run_08b) vs. After (run_09) Single-Sample 2D comparison on identical
Calibrated-Impaired (+3 dB PSS, realistic dphi/STO/ADC) test samples, and
quantitative CSV stats under ``results/run_09_nrdump_calibrated/attention_diagnostics/``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import _load_test_samples
from scripts.run_06_cdlc_ood_benchmark import _load_dl_model_and_estimator
from scripts.run_08b_l2_attention import (
    QUERY_PATCHES,
    TOTAL_TOKENS,
    _compute_attention_metrics,
    _extract_model_attention,
    _style_2d_attention_axes,
)
from scripts.train_kd import resolve_device
from src.features.dump_aware import build_calibrated_dump_like_samples

CALIB_SNR_REGIMES: tuple[tuple[str, str, float, float, float], ...] = (
    ("Low", "Low SNR (-10..-2.5 dB)", -10.0, -2.5, -6.0),
    ("Mid", "Mid SNR (+2.5..+10 dB)", 2.5, 10.0, 6.0),
    ("High", "High SNR (+17.5..+25 dB)", 17.5, 25.01, 21.0),
)


def _group_regimes(samples: list[dict[str, Any]]) -> tuple[dict[str, list[int]], dict[str, int]]:
    snrs = np.array([float(s["snr_db"]) for s in samples], dtype=np.float64)
    reg_idxs: dict[str, list[int]] = {}
    rep_idxs: dict[str, int] = {}
    for key, _lbl, lo, hi, tgt in CALIB_SNR_REGIMES:
        idxs = np.where((snrs >= lo) & (snrs < hi))[0].tolist()
        reg_idxs[key] = idxs
        best_local = int(np.argmin(np.abs(snrs[idxs] - tgt)))
        rep_idxs[key] = int(idxs[best_local])
    return reg_idxs, rep_idxs


def _plot_mean_attn(attn_layers, reg_idxs, title: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(15.5, 9.2), dpi=180)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)

    mean_mats = {}
    stats_map = {}
    vmax = 0.0
    for l_idx in range(2):
        for r_key, _lbl, _lo, _hi, _tgt in CALIB_SNR_REGIMES:
            sub = attn_layers[l_idx][reg_idxs[r_key]]
            mat = np.mean(sub, axis=0)
            mean_mats[(l_idx, r_key)] = mat
            stats_map[(l_idx, r_key)] = _compute_attention_metrics(sub)
            vmax = max(vmax, float(np.percentile(mat, 99.5)))
    vmax = max(vmax, 0.08)

    im = None
    for l_idx in range(2):
        for c_idx, (r_key, r_lbl, _lo, _hi, _tgt) in enumerate(CALIB_SNR_REGIMES):
            ax = axes[l_idx, c_idx]
            mat = mean_mats[(l_idx, r_key)]
            st = stats_map[(l_idx, r_key)]
            im = ax.imshow(mat, cmap="inferno", vmin=0.0, vmax=vmax, aspect="equal", interpolation="nearest")
            _style_2d_attention_axes(ax, show_xlabel=(l_idx == 1), show_ylabel=(c_idx == 0))
            ax.set_title(
                f"Layer {l_idx + 1} | {r_lbl} (n={len(reg_idxs[r_key])})\n"
                f"Reg Mass: {st['reg_total_mass_pct']:.1f}% | Span: {st['mean_freq_span_sc']:.1f} SC",
                fontsize=9.2,
                fontweight="bold",
            )

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.91, top=0.89, bottom=0.09, wspace=0.20, hspace=0.28)
    cbar_ax = fig.add_axes([0.925, 0.12, 0.016, 0.74])
    if im is not None:
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Mean Attention Weight", fontsize=9.5)
    fig.savefig(out_path, dpi=180)


def _plot_patch_curves(attn_layers, reg_idxs, title: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(17.0, 8.2), dpi=180)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 4, sharex=True)

    x_tokens = np.arange(TOTAL_TOKENS, dtype=np.int64)
    colors = {"Low": "#1f77b4", "Mid": "#ff7f0e", "High": "#2ca02c"}
    tick_pos = [0, 7, 15, 22, 29, 30, 31, 32, 33]
    tick_lbl = ["4", "60", "124", "180", "236", "R0", "R1", "R2", "R3"]

    for l_idx in range(2):
        for c_idx, (q_idx, q_title) in enumerate(QUERY_PATCHES):
            ax = axes[l_idx, c_idx]
            for r_key, r_lbl, _lo, _hi, _tgt in CALIB_SNR_REGIMES:
                idxs = reg_idxs[r_key]
                curve = np.mean(attn_layers[l_idx][idxs, q_idx, :], axis=0)
                ax.plot(
                    x_tokens,
                    curve,
                    color=colors[r_key],
                    linewidth=1.8,
                    marker="o",
                    markersize=2.8,
                    label=f"{r_key} (n={len(idxs)})",
                )
            ax.axvline(29.5, color="#444444", linestyle="--", linewidth=1.1, alpha=0.85)
            ax.axvline(
                q_idx,
                color="#d63384",
                linestyle="-.",
                linewidth=1.4,
                alpha=0.9,
                label="Query Patch" if (l_idx == 0 and c_idx == 0) else None,
            )
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.set_xticks(tick_pos)
            ax.set_xticklabels(tick_lbl, fontsize=8.0, rotation=35)
            if l_idx == 0:
                ax.set_title(q_title, fontsize=9.5, fontweight="bold")
            if l_idx == 1:
                ax.set_xlabel("Key SC Center / Register Token", fontsize=8.5)
            if c_idx == 0:
                ax.set_ylabel(f"Layer {l_idx + 1} Attention", fontsize=9.5, fontweight="bold")
            if l_idx == 0 and c_idx == 0:
                ax.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180)


def _plot_before_after_single(
    attn_before, nmse_before, attn_after, nmse_after, samples, rep_idxs, out_path: Path
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(15.5, 16.5), dpi=180)
    FigureCanvasAgg(fig)
    axes = fig.subplots(4, 3)

    rows = [
        ("Before (run_08b) Layer 1", attn_before[0], nmse_before),
        ("Before (run_08b) Layer 2", attn_before[1], nmse_before),
        ("After (run_09 Calib) Layer 1", attn_after[0], nmse_after),
        ("After (run_09 Calib) Layer 2", attn_after[1], nmse_after),
    ]

    vmax = 0.0
    for _lbl, amat, _nm in rows:
        for r_key, *_ in CALIB_SNR_REGIMES:
            vmax = max(vmax, float(np.percentile(amat[rep_idxs[r_key]], 99.5)))
    vmax = max(vmax, 0.08)

    im = None
    for r_i, (row_lbl, amat, nm) in enumerate(rows):
        for c_i, (r_key, r_lbl, *_rest) in enumerate(CALIB_SNR_REGIMES):
            s_idx = rep_idxs[r_key]
            s = samples[s_idx]
            ax = axes[r_i, c_i]
            im = ax.imshow(amat[s_idx], cmap="inferno", vmin=0.0, vmax=vmax, aspect="equal", interpolation="nearest")
            _style_2d_attention_axes(ax, show_xlabel=(r_i == 3), show_ylabel=(c_i == 0))
            ax.set_title(
                f"{row_lbl} | {r_key} SNR\n"
                f"SNR={float(s['snr_db']):+.1f} dB, {s['channel_model']}, PBCH={float(nm[s_idx]):+.2f} dB",
                fontsize=8.8,
                fontweight="bold",
            )

    fig.suptitle(
        "Before (run_08b) vs. After (run_09 Calibrated) — Single-Sample 2D Attention on +3 dB PSS Impaired Test",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.06, right=0.91, top=0.93, bottom=0.05, wspace=0.18, hspace=0.30)
    cbar_ax = fig.add_axes([0.925, 0.08, 0.016, 0.82])
    if im is not None:
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Attention Weight", fontsize=9.5)
    fig.savefig(out_path, dpi=180)


def main() -> None:
    device = resolve_device("cuda:0")
    out_dir = REPO_ROOT / "results" / "run_09_nrdump_calibrated" / "attention_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    calib_h5 = REPO_ROOT / "results" / "run_09_nrdump_calibrated" / "dataset_calibrated.h5"
    clean_samples = _load_test_samples(calib_h5, None)
    imp_samples, _records = build_calibrated_dump_like_samples(clean_samples, seed=20261209)
    reg_idxs, rep_idxs = _group_regimes(imp_samples)

    ckpts = [
        ("run09_L2_zf_rms", REPO_ROOT / "results/run_09_nrdump_calibrated/cevit_v2_L2_zf_rms/best.pt", "zero_filled", "rms_only"),
        ("run09_L2_interp_blind", REPO_ROOT / "results/run_09_nrdump_calibrated/cevit_v2_L2_interp_blind/best.pt", "interp_mask_3ch", "blind_align"),
        ("run08b_L2_zf_rms_before", REPO_ROOT / "results/run_08_wide_dump_aware/cevit_v2_L2_zf_rms/best.pt", "zero_filled", "rms_only"),
    ]

    extracted: dict[str, dict[str, Any]] = {}
    stats_rows: list[dict[str, Any]] = []

    for name, ckpt_p, repr_m, norm_m in ckpts:
        model, _, _ = _load_dl_model_and_estimator(ckpt_p, device)
        res_imp = _extract_model_attention(model, imp_samples, repr_m, norm_m, device)
        res_cln = _extract_model_attention(model, clean_samples, repr_m, norm_m, device)
        extracted[name] = {"imp": res_imp, "clean": res_cln}
        for dom_name, res in (("Calib_Impaired", res_imp), ("Calib_Clean", res_cln)):
            for l_idx in range(2):
                for r_key, *_ in CALIB_SNR_REGIMES:
                    sub = res["attn_layers"][l_idx][reg_idxs[r_key]]
                    st = _compute_attention_metrics(sub)
                    stats_rows.append(
                        {
                            "model": name,
                            "domain": dom_name,
                            "layer": l_idx + 1,
                            "snr_regime": r_key,
                            "n_samples": len(reg_idxs[r_key]),
                            **{k: round(v, 4) for k, v in st.items()},
                        }
                    )
        del model
        torch.cuda.empty_cache()

    csv_path = out_dir / "run09_attention_stats.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats_rows[0].keys()))
        w.writeheader()
        w.writerows(stats_rows)

    _plot_mean_attn(
        extracted["run09_L2_zf_rms"]["imp"]["attn_layers"],
        reg_idxs,
        "Run 09 CE-ViT v2 L=2 (ZF, RMS) [Calibrated] — Mean Attention (+3 dB PSS Impaired)",
        out_dir / "fig_run09_mean_attn_zf_rms_impaired.png",
    )
    _plot_patch_curves(
        extracted["run09_L2_zf_rms"]["imp"]["attn_layers"],
        reg_idxs,
        "Run 09 CE-ViT v2 L=2 (ZF, RMS) [Calibrated] — Query Patch 1D Attention (+3 dB PSS Impaired)",
        out_dir / "fig_run09_patch_curves_zf_rms_impaired.png",
    )
    _plot_mean_attn(
        extracted["run09_L2_interp_blind"]["imp"]["attn_layers"],
        reg_idxs,
        "Run 09 CE-ViT v2 L=2 (Interp, Blind) [Calibrated] — Mean Attention (+3 dB PSS Impaired)",
        out_dir / "fig_run09_mean_attn_interp_blind_impaired.png",
    )
    _plot_before_after_single(
        extracted["run08b_L2_zf_rms_before"]["imp"]["attn_layers"],
        extracted["run08b_L2_zf_rms_before"]["imp"]["pbch_nmse_db"],
        extracted["run09_L2_zf_rms"]["imp"]["attn_layers"],
        extracted["run09_L2_zf_rms"]["imp"]["pbch_nmse_db"],
        imp_samples,
        rep_idxs,
        out_dir / "fig_run09_before_after_single_attn.png",
    )
    print(f"[Done] Saved 4 figures + CSV to {out_dir}")


if __name__ == "__main__":
    main()
