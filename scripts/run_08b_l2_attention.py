"""run_08b_l2_attention: L=2 vs L=4 CE-ViT v2 Benchmark & Attention Visualization Suite.

Implements Experiment 08b under ``<out_dir>`` (default ``results/run_08_wide_dump_aware``):

  - **Stage 1 — Train 2 ``L=2`` CE-ViT v2 Models (GPU VRAM-Resident, ``--resume``)**:
      1. ``cevit_v2_L2_zf_rms``: ``input_repr="zero_filled"``, ``norm_mode="rms_only"``,
         ``seed = RUN08_SEED + 12``.
      2. ``cevit_v2_L2_interp_blind``: ``input_repr="interp_mask_3ch"``,
         ``norm_mode="blind_align"``, ``seed = RUN08_SEED + 13``.
      Both use the exact same ``run_08`` 20% Clean + 80% Dump-Aware dataset
      (``results/run_02/dataset_master.h5``, ``RUN08_SEED = 20261208``), ``num_layers=2``,
      ``patch_size=(8, 4)``, ``output_mode="pbch_dmrs_576"``, ``use_cls_token=False``,
      ``num_registers=4``, ``cls_aux_dim=0``, ``masked_pbch_mse_loss``, ``AdamW(lr=1e-3, wd=1e-4)``,
      and ``CosineAnnealingLR(T_max=epochs, eta_min=1e-6)``.

  - **Stage 2 — Quantitative Evaluation (``L=2`` vs Read-Only ``L=4`` + LS & Empirical Oracle)**:
      - Reuses read-only ``L=4`` checkpoints from ``<base_dir>/cevit_v2_zf_rms/best.pt`` and
        ``<base_dir>/cevit_v2_interp_blind/best.pt``.
      - Evaluates across 5 synthetic regimes (``Clean_10Prof``, ``Veh_120kmh``, ``Ped_3kmh``,
        ``Dump_Like``, ``CDLC_CFO_STO``), Real ``NRdump`` 26-window Overall & per-operator
        (``LGU/SKT/KT``) DD-NMSE / EVM / CRC, and complexity (Params, MFLOPs, CPU/GPU ms).
      - Bounded by ``LS + 2D Interp (398 RE)`` and ``Empirical Oracle LMMSE (398 RE)``.

  - **Stage 3 — Attention Extraction & Visualization Suite (Low / Mid / High SNR)**:
      - Runs ``model.forward_with_diagnostics(xb)`` on ``Clean_10Prof`` test split.
      - Computes quantitative attention metrics (``l2_attention_stats.csv``) and generates
        mean attention 2D heatmaps, representative query patch 1D curves, and single-sample
        2D patch attention maps under ``<out_dir>/l2_attention/``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import _load_test_samples
from scripts.run_06_cdlc_ood_benchmark import (
    CLS_LS,
    CLS_ORACLE,
    DEFAULT_NRDUMP_ROOT,
    DEFAULT_RUN01_H5,
    DEFAULT_RUN02_H5,
    DEFAULT_RUN02_VEH_H5,
    PILOT_MODE,
    _aggregate_nmse_by_estimator,
    _build_dump_like_oracle_lookup,
    _build_train_empirical_cov_bank,
    _fmt,
    _fmt_int,
    _fmt_signed,
    _import_nrdump_dd,
    _load_cdlc_cfo_sto_lookup,
    _load_dl_model_and_estimator,
    _make_emp_oracle_estimator,
    _make_ls_estimator,
    _profile_model_both_devices,
)
from scripts.run_08_wide_dump_aware_benchmark import (
    CLEAN_RATIO,
    DEFAULT_CDLC_H5,
    DEFAULT_OUT_DIR,
    DEFAULT_PED_H5,
    DUMP_LIKE_SEED,
    IN_CHANNELS,
    REGIME_KEYS,
    REGIME_LABELS,
    RUN08_SEED,
    TARGET_BURST_IDX,
    Run08ModelSpec,
    _train_single_run08_model,
    _write_csv,
)
from src.eval.evaluator import EstimatorFn, evaluate_synthetic
from src.eval.metrics import nmse_pbch
from src.features.dump_aware import build_dump_like_samples
from src.features.multiburst import build_multiburst_features
from src.features.pilots import validate_input_repr
from src.features.preprocessing import restore, resolve_target_burst_idx
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS

RUN08B_L2_SPECS: tuple[Run08ModelSpec, ...] = (
    Run08ModelSpec(
        run_name="cevit_v2_L2_zf_rms",
        display_label="CE-ViT v2 L2 (ZF, RMS)",
        short_label="L2 ZF+RMS",
        input_repr="zero_filled",
        norm_mode="rms_only",
        seed_offset=12,
        patch_size=(8, 4),
        num_layers=2,
        output_mode="pbch_dmrs_576",
        use_cls_token=False,
        num_registers=4,
        cls_aux_dim=0,
    ),
    Run08ModelSpec(
        run_name="cevit_v2_L2_interp_blind",
        display_label="CE-ViT v2 L2 (Interp, Blind)",
        short_label="L2 Interp+Blind",
        input_repr="interp_mask_3ch",
        norm_mode="blind_align",
        seed_offset=13,
        patch_size=(8, 4),
        num_layers=2,
        output_mode="pbch_dmrs_576",
        use_cls_token=False,
        num_registers=4,
        cls_aux_dim=0,
    ),
)

L4_REUSED_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("cevit_v2_L4_zf_rms", "CE-ViT v2 L4 (ZF, RMS)", "L4 ZF+RMS", "cevit_v2_zf_rms"),
    (
        "cevit_v2_L4_interp_blind",
        "CE-ViT v2 L4 (Interp, Blind)",
        "L4 Interp+Blind",
        "cevit_v2_interp_blind",
    ),
)

SNR_REGIMES: tuple[tuple[str, str, float, float, float], ...] = (
    ("Low", "Low SNR", -12.5, -5.0, -7.5),
    ("Mid", "Mid SNR", 0.0, 5.0, 2.5),
    ("High", "High SNR", 15.0, 22.5, 17.5),
)

QUERY_PATCHES: tuple[tuple[int, str], ...] = (
    (2, "P2: Lower Edge/Guard (SC 16..23)"),
    (7, "P7: Guard/Sync Boundary (SC 56..63)"),
    (15, "P15: Center Sync+PBCH (SC 120..127)"),
    (27, "P27: Upper Edge/Guard (SC 216..223)"),
)

NUM_PATCH_TOKENS: int = 30
NUM_REG_TOKENS: int = 4
TOTAL_TOKENS: int = NUM_PATCH_TOKENS + NUM_REG_TOKENS


# ---------------------------------------------------------------------------
# SNR Regime Selection & Preprocessing for Attention Diagnostics
# ---------------------------------------------------------------------------
def _select_snr_regimes(
    samples: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[int]], dict[str, int], bool]:
    """Group ``Clean_10Prof`` test sample indices into Low/Mid/High SNR regimes.

    Uses fixed bands ``[-12.5, -5.0)``, ``[0.0, 5.0)``, ``[15.0, 22.5]`` and picks
    one representative sample closest to ``-7.5 / +2.5 / +17.5 dB``. If any band
    is empty (e.g. small ``--max-test-samples``), falls back gracefully to tertiles.
    """
    snrs = np.array([float(s["snr_db"]) for s in samples], dtype=np.float64)
    n = len(samples)
    if n == 0:
        raise ValueError("Cannot select SNR regimes from empty test sample list.")

    regime_indices: dict[str, list[int]] = {}
    used_fallback = False
    for r_key, _r_lbl, lo, hi, _target in SNR_REGIMES:
        if r_key == "High":
            idxs = np.where((snrs >= lo) & (snrs <= hi))[0].tolist()
        else:
            idxs = np.where((snrs >= lo) & (snrs < hi))[0].tolist()
        regime_indices[r_key] = idxs

    if any(len(v) == 0 for v in regime_indices.values()):
        used_fallback = True
        order = np.argsort(snrs, kind="mergesort")
        if n >= 3:
            splits = np.array_split(order, 3)
            regime_indices = {
                "Low": splits[0].tolist(),
                "Mid": splits[1].tolist(),
                "High": splits[2].tolist(),
            }
        else:
            regime_indices = {
                "Low": [int(order[0])],
                "Mid": [int(order[min(1, n - 1)])],
                "High": [int(order[-1])],
            }

    rep_indices: dict[str, int] = {}
    for r_key, _r_lbl, _lo, _hi, target in SNR_REGIMES:
        idxs = regime_indices[r_key]
        if used_fallback:
            tgt = float(np.median(snrs[idxs]))
        else:
            tgt = float(target)
        best_idx = min(idxs, key=lambda i: abs(float(snrs[i]) - tgt))
        rep_indices[r_key] = int(best_idx)

    return regime_indices, rep_indices, used_fallback


def _prepare_single_sample_input(
    sample: Mapping[str, Any],
    input_repr: str,
    norm_mode: str,
) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray]:
    """Build single-SSB feature tensor & reference target grid for a test sample."""
    repr_mode = validate_input_repr(input_repr)
    rx_arr = np.asarray(sample["rx"], dtype=np.complex128)
    h_arr = np.asarray(sample["h_true"], dtype=np.complex128)
    if rx_arr.ndim == 3:
        b_idx = resolve_target_burst_idx(rx_arr.shape[0], TARGET_BURST_IDX)
        rx_single = rx_arr[b_idx]
        h_single = h_arr[b_idx]
    else:
        rx_single = rx_arr
        h_single = h_arr

    pci = int(sample["pci"])
    ssb_index = int(sample["ssb_index"])
    feats = build_multiburst_features(
        rx_grid=rx_single,
        pci=pci,
        ssb_index=ssb_index,
        h_true=None,
        pilot_mode=PILOT_MODE,
        norm_mode=norm_mode,
        temporal_mode="single_ssb",
        target_burst_idx=0,
        include_conjugate_diff=False,
        input_repr=repr_mode,
    )
    x_np = np.ascontiguousarray(feats["concat"], dtype=np.float32)
    return x_np, feats["norm_state"], rx_single, h_single


def _extract_model_attention(
    model: torch.nn.Module,
    samples: Sequence[Mapping[str, Any]],
    input_repr: str,
    norm_mode: str,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Extract head-averaged attention maps ``[N, L, 34, 34]`` and per-sample PBCH NMSE."""
    model.eval()
    n = len(samples)
    x_list: list[np.ndarray] = []
    norm_states: list[Any] = []
    h_trues: list[np.ndarray] = []
    pcis: list[int] = []

    for s in samples:
        x_np, n_state, _rx_single, h_single = _prepare_single_sample_input(
            s, input_repr=input_repr, norm_mode=norm_mode
        )
        x_list.append(x_np)
        norm_states.append(n_state)
        h_trues.append(h_single)
        pcis.append(int(s["pci"]))

    x_all = np.stack(x_list, axis=0)
    attn_per_layer: list[list[np.ndarray]] | None = None
    pbch_nmse_db = np.empty((n,), dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = torch.from_numpy(x_all[start:end]).to(device)
            diag = model.forward_with_diagnostics(xb)
            attn_maps = diag["attn_maps"]
            h_est_norm = diag["h_est"].detach().cpu().numpy()

            if attn_per_layer is None:
                attn_per_layer = [[] for _ in range(len(attn_maps))]
            for l_idx, a_l in enumerate(attn_maps):
                # Head-averaged attention: [B, 34, 34]
                a_mean = a_l.mean(dim=1).detach().cpu().numpy().astype(np.float32)
                attn_per_layer[l_idx].append(a_mean)

            for b_i in range(end - start):
                g_i = start + b_i
                pred_c = h_est_norm[b_i, 0].astype(np.float64) + 1j * h_est_norm[b_i, 1].astype(np.float64)
                h_est = np.asarray(restore(pred_c, norm_states[g_i]), dtype=np.complex128)
                _lin, db_val = nmse_pbch(h_est, h_trues[g_i], pcis[g_i])
                pbch_nmse_db[g_i] = float(db_val)

    assert attn_per_layer is not None
    stacked_layers = [np.concatenate(chunks, axis=0) for chunks in attn_per_layer]
    return {
        "attn_layers": stacked_layers,  # list of [N, 34, 34]
        "pbch_nmse_db": pbch_nmse_db,
    }


def _compute_attention_metrics(attn_batch: np.ndarray) -> dict[str, float]:
    """Compute quantitative attention summary stats for ``attn_batch [B, 34, 34]``."""
    if attn_batch.ndim != 3 or attn_batch.shape[1:] != (TOTAL_TOKENS, TOTAL_TOKENS):
        raise ValueError(f"Expected [B, 34, 34] attention tensor, got {attn_batch.shape}")

    p2p = attn_batch[:, :NUM_PATCH_TOKENS, :NUM_PATCH_TOKENS].astype(np.float64)
    p2r = attn_batch[:, :NUM_PATCH_TOKENS, NUM_PATCH_TOKENS:].astype(np.float64)
    p_all = attn_batch[:, :NUM_PATCH_TOKENS, :].astype(np.float64)

    idx = np.arange(NUM_PATCH_TOKENS, dtype=np.int64)
    dist = np.abs(idx[:, None] - idx[None, :])
    diag_mask = (dist <= 1).astype(np.float64)[None, :, :]
    local_mask = (dist <= 3).astype(np.float64)[None, :, :]

    diag_mass_pct = float(np.mean(np.sum(p2p * diag_mask, axis=-1)) * 100.0)
    local_band_pct = float(np.mean(np.sum(p2p * local_mask, axis=-1)) * 100.0)
    reg_total_mass_pct = float(np.mean(np.sum(p2r, axis=-1)) * 100.0)

    p2p_sum = np.clip(np.sum(p2p, axis=-1, keepdims=True), 1e-12, None)
    p2p_norm = p2p / p2p_sum
    mean_freq_span_sc = float(np.mean(np.sum(p2p_norm * (dist[None, :, :] * 8.0), axis=-1)))

    p_clamped = np.clip(p_all, 1e-12, None)
    entropy = -np.sum(p_all * np.log(p_clamped), axis=-1)
    attn_entropy = float(np.mean(entropy))

    return {
        "diag_mass_pct": diag_mass_pct,
        "local_band_pct": local_band_pct,
        "reg_total_mass_pct": reg_total_mass_pct,
        "mean_freq_span_sc": mean_freq_span_sc,
        "attn_entropy": attn_entropy,
    }


# ---------------------------------------------------------------------------
# Attention Visualization Figures
# ---------------------------------------------------------------------------
def _style_2d_attention_axes(ax: Any, show_xlabel: bool, show_ylabel: bool) -> None:
    """Apply patch/register dividers, guard-band markers, and clean token ticks."""
    ax.axhline(29.5, color="white", linestyle="--", linewidth=1.2, alpha=0.95)
    ax.axvline(29.5, color="white", linestyle="--", linewidth=1.2, alpha=0.95)
    for boundary in (6.5, 22.5):
        ax.axhline(boundary, color="cyan", linestyle=":", linewidth=1.0, alpha=0.85)
        ax.axvline(boundary, color="cyan", linestyle=":", linewidth=1.0, alpha=0.85)

    tick_pos = [0, 7, 15, 22, 29, 30, 31, 32, 33]
    tick_lbl = ["P0", "P7", "P15", "P22", "P29", "R0", "R1", "R2", "R3"]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, fontsize=7.5, rotation=45)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_lbl, fontsize=7.5)
    if show_xlabel:
        ax.set_xlabel("Key Token (Patches P0..P29, Registers R0..R3)", fontsize=9.0)
    if show_ylabel:
        ax.set_ylabel("Query Token", fontsize=9.0)


def _plot_mean_attention_heatmaps(
    attn_layers: Sequence[np.ndarray],
    regime_indices: Mapping[str, list[int]],
    model_title: str,
    out_path: Path,
) -> None:
    """Plot 2x3 (Layer 1/2 x Low/Mid/High SNR) mean attention heatmaps."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(15.5, 9.2), dpi=180)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)

    mean_mats: dict[tuple[int, str], np.ndarray] = {}
    stats_map: dict[tuple[int, str], dict[str, float]] = {}
    vmax = 0.0
    for l_idx in range(2):
        for r_key, _r_lbl, _lo, _hi, _tgt in SNR_REGIMES:
            idxs = regime_indices[r_key]
            sub = attn_layers[l_idx][idxs]
            mat = np.mean(sub, axis=0)
            mean_mats[(l_idx, r_key)] = mat
            stats_map[(l_idx, r_key)] = _compute_attention_metrics(sub)
            vmax = max(vmax, float(np.percentile(mat, 99.5)))
    vmax = max(vmax, 0.08)

    im = None
    for l_idx in range(2):
        for c_idx, (r_key, r_lbl, _lo, _hi, _tgt) in enumerate(SNR_REGIMES):
            ax = axes[l_idx, c_idx]
            mat = mean_mats[(l_idx, r_key)]
            st = stats_map[(l_idx, r_key)]
            im = ax.imshow(
                mat,
                cmap="inferno",
                vmin=0.0,
                vmax=vmax,
                aspect="equal",
                interpolation="nearest",
            )
            _style_2d_attention_axes(ax, show_xlabel=(l_idx == 1), show_ylabel=(c_idx == 0))
            ax.set_title(
                f"Layer {l_idx + 1} | {r_lbl} (n={len(regime_indices[r_key])})\n"
                f"Reg Mass: {st['reg_total_mass_pct']:.1f}% | Span: {st['mean_freq_span_sc']:.1f} SC",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.suptitle(
        f"{model_title} — Mean Attention Maps (Patch 0..29 + Register R0..R3)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.06, right=0.91, top=0.89, bottom=0.09, wspace=0.20, hspace=0.28)
    cbar_ax = fig.add_axes([0.925, 0.12, 0.016, 0.74])
    if im is not None:
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Mean Attention Weight", fontsize=9.5)
    fig.savefig(out_path, dpi=180)


def _plot_patch_1d_curves(
    attn_layers: Sequence[np.ndarray],
    regime_indices: Mapping[str, list[int]],
    model_title: str,
    out_path: Path,
) -> None:
    """Plot 2x4 (Layer 1/2 x 4 Query Patches) 1D attention curves across SNR regimes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(17.0, 8.2), dpi=180)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 4, sharex=True)

    x_tokens = np.arange(TOTAL_TOKENS, dtype=np.int64)
    regime_colors = {"Low": "#1f77b4", "Mid": "#ff7f0e", "High": "#2ca02c"}
    tick_pos = [0, 7, 15, 22, 29, 30, 31, 32, 33]
    tick_lbl = ["4", "60", "124", "180", "236", "R0", "R1", "R2", "R3"]

    for l_idx in range(2):
        for c_idx, (q_idx, q_title) in enumerate(QUERY_PATCHES):
            ax = axes[l_idx, c_idx]
            for r_key, r_lbl, _lo, _hi, _tgt in SNR_REGIMES:
                idxs = regime_indices[r_key]
                curve = np.mean(attn_layers[l_idx][idxs, q_idx, :], axis=0)
                ax.plot(
                    x_tokens,
                    curve,
                    color=regime_colors[r_key],
                    linewidth=1.8,
                    marker="o",
                    markersize=2.8,
                    label=f"{r_lbl} (n={len(idxs)})",
                )
            ax.axvline(29.5, color="#444444", linestyle="--", linewidth=1.1, alpha=0.85)
            ax.axvline(q_idx, color="#d63384", linestyle="-.", linewidth=1.4, alpha=0.9, label="Query Patch" if (l_idx == 0 and c_idx == 0) else None)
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

    fig.suptitle(
        f"{model_title} — Representative Query Patch 1D Attention Curves (240-SC + Registers)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180)


def _plot_single_sample_attention(
    attn_zf: Sequence[np.ndarray],
    nmse_zf: np.ndarray,
    attn_ib: Sequence[np.ndarray],
    nmse_ib: np.ndarray,
    samples: Sequence[Mapping[str, Any]],
    rep_indices: Mapping[str, int],
    out_path: Path,
) -> None:
    """Plot 4x3 single-sample 2D patch attention maps across Low/Mid/High SNR."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(15.5, 16.5), dpi=180)
    FigureCanvasAgg(fig)
    axes = fig.subplots(4, 3)

    row_specs = [
        ("L2 ZF-RMS Layer 1", attn_zf[0], nmse_zf),
        ("L2 ZF-RMS Layer 2", attn_zf[1], nmse_zf),
        ("L2 Interp-Blind Layer 1", attn_ib[0], nmse_ib),
        ("L2 Interp-Blind Layer 2", attn_ib[1], nmse_ib),
    ]

    vmax = 0.0
    for _row_lbl, a_mat, _nmse_arr in row_specs:
        for r_key, _r_lbl, _lo, _hi, _tgt in SNR_REGIMES:
            s_idx = rep_indices[r_key]
            vmax = max(vmax, float(np.percentile(a_mat[s_idx], 99.5)))
    vmax = max(vmax, 0.08)

    im = None
    for r_idx, (row_lbl, a_mat, nmse_arr) in enumerate(row_specs):
        for c_idx, (r_key, r_lbl, _lo, _hi, _tgt) in enumerate(SNR_REGIMES):
            s_idx = rep_indices[r_key]
            sample = samples[s_idx]
            snr_val = float(sample["snr_db"])
            ch_name = str(sample["channel_model"])
            pbch_db = float(nmse_arr[s_idx])

            ax = axes[r_idx, c_idx]
            im = ax.imshow(
                a_mat[s_idx],
                cmap="inferno",
                vmin=0.0,
                vmax=vmax,
                aspect="equal",
                interpolation="nearest",
            )
            _style_2d_attention_axes(ax, show_xlabel=(r_idx == 3), show_ylabel=(c_idx == 0))
            ax.set_title(
                f"{row_lbl} | {r_lbl}\n"
                f"SNR={snr_val:+.1f} dB, {ch_name}, PBCH={pbch_db:+.2f} dB",
                fontsize=8.8,
                fontweight="bold",
            )

    fig.suptitle(
        "Single-Sample 2D Patch Attention Maps (Identical Clean_10Prof Samples Across Models)",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.06, right=0.91, top=0.93, bottom=0.05, wspace=0.18, hspace=0.30)
    cbar_ax = fig.add_axes([0.925, 0.08, 0.016, 0.82])
    if im is not None:
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Attention Weight", fontsize=9.5)
    fig.savefig(out_path, dpi=180)


# ---------------------------------------------------------------------------
# Report Writer
# ---------------------------------------------------------------------------
def _write_l2_report_md(
    out_path: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    attn_stats_rows: Sequence[Mapping[str, Any]],
    display_labels: Mapping[str, str],
    used_fallback: bool,
    args: argparse.Namespace,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Run 08b: L=2 vs L=4 CE-ViT v2 Benchmark & Attention Analysis",
        "",
        "## Experimental Setup",
        f"- **Training Dataset**: `{args.train_h5}` (20% Clean + 80% Dump-Aware, `seed={args.seed}`)",
        "- **L=2 Models**: `cevit_v2_L2_zf_rms` (`seed+12`), `cevit_v2_L2_interp_blind` (`seed+13`), `num_layers=2`, `patch_size=(8,4)`, `num_registers=4`",
        f"- **Reused Read-Only L=4 Models**: from `{args.base_dir}` (`cevit_v2_zf_rms`, `cevit_v2_interp_blind`)",
        f"- **SNR Regime Grouping**: {'Tertile fallback (small test subset)' if used_fallback else 'Fixed bands: Low [-12.5,-5.0), Mid [0.0,5.0), High [15.0,22.5]'}",
        "",
        "## 1. L=2 vs L=4 Quantitative Summary (Bounded by LS & Empirical Oracle)",
        "",
        "| Model | Params | MFLOPs | CPU (ms) | GPU (ms) | Clean 10P | Veh 120 | Ped 3 | Dump-Like | CDL-C | Mean 5-Dom | NRdump DD-NMSE | EVM (%) | CRC (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lbl = display_labels.get(r["model"], r["model"])
        lines.append(
            f"| {lbl} | {_fmt_int(r['params'])} | {_fmt(r['mflops'], 2)} | "
            f"{_fmt(r['cpu_ms'], 3)} | {_fmt(r['gpu_ms'], 3)} | "
            f"{_fmt_signed(r['Clean_10Prof_PBCH_dB'])} | {_fmt_signed(r['Veh_120kmh_PBCH_dB'])} | "
            f"{_fmt_signed(r['Ped_3kmh_PBCH_dB'])} | {_fmt_signed(r['Dump_Like_PBCH_dB'])} | "
            f"{_fmt_signed(r['CDLC_CFO_STO_PBCH_dB'])} | {_fmt_signed(r['Mean_5Domain_PBCH_dB'])} | "
            f"{_fmt_signed(r['NRdump_Overall_DD_NMSE_dB'])} | {_fmt(r['NRdump_Overall_EVM_Pct'], 2)} | "
            f"{_fmt(r['NRdump_Overall_CRC_Pct'], 1)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Quantitative Attention Statistics (`Clean_10Prof` Test Split)",
            "",
            "| Model | Layer | SNR Regime | N | Diag Mass (|i-j|<=1, %) | Local Band (|i-j|<=3, %) | Reg Mass (%) | Mean Span (SC) | Entropy |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for st in attn_stats_rows:
        lines.append(
            f"| {st['model']} | {st['layer']} | {st['snr_regime']} | {st['n_samples']} | "
            f"{st['diag_mass_pct']:.2f} | {st['local_band_pct']:.2f} | "
            f"{st['reg_total_mass_pct']:.2f} | {st['mean_freq_span_sc']:.2f} | "
            f"{st['attn_entropy']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Generated Figures",
            "- `fig_l2_mean_attn_zf_rms.png`",
            "- `fig_l2_mean_attn_interp_blind.png`",
            "- `fig_l2_patch_curves_zf_rms.png`",
            "- `fig_l2_patch_curves_interp_blind.png`",
            "- `fig_l2_single_sample_attn.png`",
        ]
    )
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# CLI & Main Pipeline
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 08b: L=2 vs L=4 CE-ViT v2 Benchmark & Attention Visualization Suite."
    )
    parser.add_argument("--base-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument("--train-h5", type=Path, default=Path(DEFAULT_RUN02_H5))
    parser.add_argument("--run01-h5", type=Path, default=Path(DEFAULT_RUN01_H5))
    parser.add_argument("--veh-h5", type=Path, default=Path(DEFAULT_RUN02_VEH_H5))
    parser.add_argument("--ped-h5", type=Path, default=Path(DEFAULT_PED_H5))
    parser.add_argument("--cdlc-h5", type=Path, default=Path(DEFAULT_CDLC_H5))
    parser.add_argument("--nrdump-root", type=Path, default=Path(DEFAULT_NRDUMP_ROOT))

    parser.add_argument("--clean-ratio", type=float, default=CLEAN_RATIO)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=RUN08_SEED)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--max-nrdump-captures", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from scripts.train_kd import resolve_device

    dev = resolve_device(args.device)
    base_dir: Path = args.base_dir
    out_dir: Path = args.out_dir
    attn_dir = out_dir / "l2_attention"
    out_dir.mkdir(parents=True, exist_ok=True)
    attn_dir.mkdir(parents=True, exist_ok=True)

    # Verify read-only L=4 checkpoints exist upfront
    l4_ckpts: dict[str, Path] = {}
    for l4_key, _disp, _short, src_subdir in L4_REUSED_SPECS:
        ckpt_path = base_dir / src_subdir / "best.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Required read-only L=4 checkpoint '{l4_key}' not found: {ckpt_path}")
        l4_ckpts[l4_key] = ckpt_path

    print(f"=== Run 08b: L=2 vs L=4 CE-ViT v2 & Attention Suite | device={dev} | base={base_dir} | out={out_dir} ===")

    # ------------------------------------------------------------------
    # Stage 1: Train 2 New L=2 CE-ViT v2 Models (VRAM-resident, --resume)
    # ------------------------------------------------------------------
    l2_ckpts: dict[str, Path] = {}
    for spec in RUN08B_L2_SPECS:
        run_dir = out_dir / spec.run_name
        _train_single_run08_model(
            spec=spec,
            run_dir=run_dir,
            train_h5=args.train_h5,
            clean_ratio=float(args.clean_ratio),
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            cache_seed=int(args.seed),
            device=dev,
            resume=bool(args.resume),
        )
        l2_ckpts[spec.run_name] = run_dir / "best.pt"

    # ------------------------------------------------------------------
    # Stage 2: Load L=2 + RO L=4 Models, Profile Complexity & Classical Bounds
    # ------------------------------------------------------------------
    print("\n=== Stage 2: Loading L=2 & RO L=4 Models + Profiling Complexity ===")
    all_ckpt_entries: list[tuple[str, str, str, Path]] = [
        (s.run_name, s.display_label, s.short_label, l2_ckpts[s.run_name])
        for s in RUN08B_L2_SPECS
    ] + [
        (l4_key, disp_lbl, short_lbl, l4_ckpts[l4_key])
        for l4_key, disp_lbl, short_lbl, _src in L4_REUSED_SPECS
    ]

    dl_models: dict[str, torch.nn.Module] = {}
    dl_estimators: dict[str, EstimatorFn] = {}
    dl_infos: dict[str, dict[str, Any]] = {}
    dl_profiles: dict[str, dict[str, Any]] = {}
    display_labels: dict[str, str] = {CLS_LS: CLS_LS, CLS_ORACLE: CLS_ORACLE}

    for key, disp_lbl, _short_lbl, ckpt_path in all_ckpt_entries:
        model, est_fn, info = _load_dl_model_and_estimator(ckpt_path, dev)
        dl_models[key] = model
        dl_estimators[key] = est_fn
        dl_infos[key] = info
        dl_profiles[key] = _profile_model_both_devices(model, int(info["in_channels"]), dev)
        display_labels[key] = disp_lbl
        print(
            f"  Loaded {key}: layers={info['model_kwargs'].get('num_layers')}, "
            f"params={dl_profiles[key]['params']:,}, "
            f"MFLOPs={dl_profiles[key]['flops'] / 1e6:.2f}"
        )

    ls_est = _make_ls_estimator(PILOT_MODE)
    cov_run01 = _build_train_empirical_cov_bank(args.run01_h5, derotate_cfo_sto=False)
    cov_run02 = _build_train_empirical_cov_bank(args.train_h5, derotate_cfo_sto=False)
    cov_cdlc = _build_train_empirical_cov_bank(args.cdlc_h5, derotate_cfo_sto=True)
    cfo_sto_lookup = _load_cdlc_cfo_sto_lookup(args.cdlc_h5)

    # ------------------------------------------------------------------
    # Stage 3A: 5-Domain Synthetic Evaluation
    # ------------------------------------------------------------------
    print("\n=== Stage 3A: 5-Domain Synthetic Evaluation (eval_bler=False) ===")
    agg_by_regime: dict[str, dict[str, dict[str, float]]] = {}

    print("[1/5] Clean_10Prof...")
    clean_10prof_test = _load_test_samples(args.run01_h5, max_test_samples=args.max_test_samples)
    t_clean, _ = evaluate_synthetic(
        clean_10prof_test,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_run01)},
        eval_bler=False,
    )
    agg_by_regime["Clean_10Prof"] = _aggregate_nmse_by_estimator(t_clean)

    print("[2/5] Veh_120kmh...")
    veh_test = _load_test_samples(args.veh_h5, max_test_samples=args.max_test_samples)
    t_veh, _ = evaluate_synthetic(
        veh_test,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_run02)},
        eval_bler=False,
    )
    agg_by_regime["Veh_120kmh"] = _aggregate_nmse_by_estimator(t_veh)

    print("[3/5] Ped_3kmh...")
    ped_test = _load_test_samples(args.ped_h5, max_test_samples=args.max_test_samples)
    t_ped, _ = evaluate_synthetic(
        ped_test,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_run02)},
        eval_bler=False,
    )
    agg_by_regime["Ped_3kmh"] = _aggregate_nmse_by_estimator(t_ped)

    print("[4/5] Dump_Like (seed=20261205)...")
    dump_like_test = build_dump_like_samples(clean_10prof_test, seed=DUMP_LIKE_SEED)
    dump_like_lookup = _build_dump_like_oracle_lookup(clean_10prof_test, dump_like_test)
    t_dump, _ = evaluate_synthetic(
        dump_like_test,
        {
            **dl_estimators,
            CLS_LS: ls_est,
            CLS_ORACLE: _make_emp_oracle_estimator(cov_run01, dump_like_lookup=dump_like_lookup),
        },
        eval_bler=False,
    )
    agg_by_regime["Dump_Like"] = _aggregate_nmse_by_estimator(t_dump)

    print("[5/5] CDLC_CFO_STO...")
    cdlc_test = _load_test_samples(args.cdlc_h5, max_test_samples=args.max_test_samples)
    t_cdlc, _ = evaluate_synthetic(
        cdlc_test,
        {
            **dl_estimators,
            CLS_LS: ls_est,
            CLS_ORACLE: _make_emp_oracle_estimator(cov_cdlc, cfo_sto_lookup=cfo_sto_lookup),
        },
        eval_bler=False,
    )
    agg_by_regime["CDLC_CFO_STO"] = _aggregate_nmse_by_estimator(t_cdlc)

    # ------------------------------------------------------------------
    # Stage 3B: Real NRdump 26-Window DD-NMSE / EVM / CRC
    # ------------------------------------------------------------------
    print("\n=== Stage 3B: Real NRdump 26-Window DD-NMSE (Read-Only) ===")
    evaluate_nrdump_dd_nmse = _import_nrdump_dd()
    nrdump_estimators = {**dl_estimators, CLS_LS: ls_est}
    dd_res = evaluate_nrdump_dd_nmse(
        estimators=nrdump_estimators,
        nrdump_root=args.nrdump_root,
        max_captures=args.max_nrdump_captures,
    )
    dd_summary = dd_res.get("summary", {})
    dd_by_op = dd_res.get("by_operator", {})

    # ------------------------------------------------------------------
    # Stage 4: Attention Extraction & Visualizations on Clean_10Prof
    # ------------------------------------------------------------------
    print("\n=== Stage 4: Extracting Attention Diagnostics on Clean_10Prof ===")
    regime_indices, rep_indices, used_fallback = _select_snr_regimes(clean_10prof_test)
    if used_fallback:
        print("  [Notice] Using tertile SNR fallback due to small test sample count.")

    extracted: dict[str, dict[str, Any]] = {}
    for key in [k for k, _, _, _ in all_ckpt_entries]:
        info = dl_infos[key]
        extracted[key] = _extract_model_attention(
            model=dl_models[key],
            samples=clean_10prof_test,
            input_repr=str(info["input_repr"]),
            norm_mode=str(info["norm_mode"]),
            device=dev,
            batch_size=128,
        )

    attn_stats_rows: list[dict[str, Any]] = []
    # L=2 models: all layers (1, 2)
    for l2_key in ("cevit_v2_L2_zf_rms", "cevit_v2_L2_interp_blind"):
        layers = extracted[l2_key]["attn_layers"]
        for l_idx, a_mat in enumerate(layers):
            for r_key, _r_lbl, _lo, _hi, _tgt in SNR_REGIMES:
                idxs = regime_indices[r_key]
                st = _compute_attention_metrics(a_mat[idxs])
                attn_stats_rows.append(
                    {
                        "model": l2_key,
                        "layer": l_idx + 1,
                        "snr_regime": r_key,
                        "n_samples": len(idxs),
                        "diag_mass_pct": round(st["diag_mass_pct"], 4),
                        "local_band_pct": round(st["local_band_pct"], 4),
                        "reg_total_mass_pct": round(st["reg_total_mass_pct"], 4),
                        "mean_freq_span_sc": round(st["mean_freq_span_sc"], 4),
                        "attn_entropy": round(st["attn_entropy"], 4),
                    }
                )

    # L=4 models: final layer (layer 4) as reference in CSV
    for l4_key in ("cevit_v2_L4_zf_rms", "cevit_v2_L4_interp_blind"):
        layers = extracted[l4_key]["attn_layers"]
        a_final = layers[-1]
        for r_key, _r_lbl, _lo, _hi, _tgt in SNR_REGIMES:
            idxs = regime_indices[r_key]
            st = _compute_attention_metrics(a_final[idxs])
            attn_stats_rows.append(
                {
                    "model": l4_key,
                    "layer": len(layers),
                    "snr_regime": r_key,
                    "n_samples": len(idxs),
                    "diag_mass_pct": round(st["diag_mass_pct"], 4),
                    "local_band_pct": round(st["local_band_pct"], 4),
                    "reg_total_mass_pct": round(st["reg_total_mass_pct"], 4),
                    "mean_freq_span_sc": round(st["mean_freq_span_sc"], 4),
                    "attn_entropy": round(st["attn_entropy"], 4),
                }
            )

    # ------------------------------------------------------------------
    # Stage 5: Write All 8 Required Artifacts under <out_dir>/l2_attention/
    # ------------------------------------------------------------------
    print(f"\n=== Stage 5: Writing 8 Artifacts to {attn_dir} ===")
    dl_keys = [k for k, _, _, _ in all_ckpt_entries]
    ordered_all = dl_keys + [CLS_LS, CLS_ORACLE]

    summary_rows: list[dict[str, Any]] = []
    for key in ordered_all:
        info = dl_infos.get(key, {})
        prof = dl_profiles.get(key, {})
        ov_dd = dd_summary.get(key, {})
        op_dd = dd_by_op.get(key, {})

        pbch_vals = [float(agg_by_regime[rk][key]["NMSE_PBCH_dB"]) for rk in REGIME_KEYS]
        finite_pbch = [v for v in pbch_vals if math.isfinite(v)]
        mean_5dom = float(np.mean(finite_pbch)) if finite_pbch else float("nan")
        flops = prof.get("flops")

        summary_rows.append(
            {
                "model": key,
                "num_layers": info.get("model_kwargs", {}).get("num_layers", ""),
                "input_repr": info.get("input_repr", "398_RE"),
                "norm_mode": info.get("norm_mode", "none"),
                "params": prof.get("params", ""),
                "mflops": round(float(flops) / 1e6, 3) if flops is not None else "",
                "cpu_ms": round(float(prof["cpu_latency_ms"]), 4) if "cpu_latency_ms" in prof else "",
                "gpu_ms": round(float(prof["gpu_latency_ms"]), 4)
                if ("gpu_latency_ms" in prof and math.isfinite(prof["gpu_latency_ms"]))
                else "",
                "Clean_10Prof_PBCH_dB": round(pbch_vals[0], 4),
                "Veh_120kmh_PBCH_dB": round(pbch_vals[1], 4),
                "Ped_3kmh_PBCH_dB": round(pbch_vals[2], 4),
                "Dump_Like_PBCH_dB": round(pbch_vals[3], 4),
                "CDLC_CFO_STO_PBCH_dB": round(pbch_vals[4], 4),
                "Mean_5Domain_PBCH_dB": round(mean_5dom, 4) if math.isfinite(mean_5dom) else "",
                "NRdump_Overall_DD_NMSE_dB": ov_dd.get("mean_dd_nmse_db", ""),
                "NRdump_Overall_EVM_Pct": ov_dd.get("mean_evm_pct", ""),
                "NRdump_Overall_CRC_Pct": ov_dd.get("crc_pass_pct", ""),
                "NRdump_LGU_DD_NMSE_dB": op_dd.get("LGU", {}).get("mean_dd_nmse_db", ""),
                "NRdump_LGU_EVM_Pct": op_dd.get("LGU", {}).get("mean_evm_pct", ""),
                "NRdump_SKT_DD_NMSE_dB": op_dd.get("SKT", {}).get("mean_dd_nmse_db", ""),
                "NRdump_SKT_EVM_Pct": op_dd.get("SKT", {}).get("mean_evm_pct", ""),
                "NRdump_KT_DD_NMSE_dB": op_dd.get("KT", {}).get("mean_dd_nmse_db", ""),
                "NRdump_KT_EVM_Pct": op_dd.get("KT", {}).get("mean_evm_pct", ""),
            }
        )

    _write_csv(
        attn_dir / "l2_vs_l4_summary.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )
    _write_csv(
        attn_dir / "l2_attention_stats.csv",
        list(attn_stats_rows[0].keys()),
        attn_stats_rows,
    )
    _write_l2_report_md(
        out_path=attn_dir / "run08b_l2_report.md",
        summary_rows=summary_rows,
        attn_stats_rows=attn_stats_rows,
        display_labels=display_labels,
        used_fallback=used_fallback,
        args=args,
    )

    _plot_mean_attention_heatmaps(
        attn_layers=extracted["cevit_v2_L2_zf_rms"]["attn_layers"],
        regime_indices=regime_indices,
        model_title="CE-ViT v2 L=2 (ZF, RMS)",
        out_path=attn_dir / "fig_l2_mean_attn_zf_rms.png",
    )
    _plot_mean_attention_heatmaps(
        attn_layers=extracted["cevit_v2_L2_interp_blind"]["attn_layers"],
        regime_indices=regime_indices,
        model_title="CE-ViT v2 L=2 (Interp, Blind)",
        out_path=attn_dir / "fig_l2_mean_attn_interp_blind.png",
    )
    _plot_patch_1d_curves(
        attn_layers=extracted["cevit_v2_L2_zf_rms"]["attn_layers"],
        regime_indices=regime_indices,
        model_title="CE-ViT v2 L=2 (ZF, RMS)",
        out_path=attn_dir / "fig_l2_patch_curves_zf_rms.png",
    )
    _plot_patch_1d_curves(
        attn_layers=extracted["cevit_v2_L2_interp_blind"]["attn_layers"],
        regime_indices=regime_indices,
        model_title="CE-ViT v2 L=2 (Interp, Blind)",
        out_path=attn_dir / "fig_l2_patch_curves_interp_blind.png",
    )
    _plot_single_sample_attention(
        attn_zf=extracted["cevit_v2_L2_zf_rms"]["attn_layers"],
        nmse_zf=extracted["cevit_v2_L2_zf_rms"]["pbch_nmse_db"],
        attn_ib=extracted["cevit_v2_L2_interp_blind"]["attn_layers"],
        nmse_ib=extracted["cevit_v2_L2_interp_blind"]["pbch_nmse_db"],
        samples=clean_10prof_test,
        rep_indices=rep_indices,
        out_path=attn_dir / "fig_l2_single_sample_attn.png",
    )

    gc.collect()
    print(f"=== Run 08b Complete! All 8 artifacts saved to {attn_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
