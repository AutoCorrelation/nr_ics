"""Visualize Attention Maps of the recently trained CE-ViT models (run_06_cdlc_ood).

Extracts exact post-softmax multi-head self-attention weights [B, H, 48, 48] via
a non-invasive forward hook on ``model.encoder[0].attn`` and generates:
1. ``fig_cevit_attn_4heads_cdlc.png``: Per-head (Head 0..3) and Head-Mean 48x48
   attention matrices on ``dataset_cdlc.h5`` test split (reordered as Sym 0-1
   followed by Sym 2-3 along frequency blocks f=0..23).
2. ``fig_cevit_attn_snr_and_2d_queries.png``: SNR-stratified attention maps
   (Low / Mid / High SNR) + Real ``NRdump`` average (26 windows), alongside
   [240, 4] 2D time-frequency spatial query projections.
3. ``fig_cevit_attn_repr_and_pos_embed.png``: Learned ``pos_embed`` cosine
   similarity (48x48) + Input representation attention comparison
   (``zero_filled`` vs ``interp_2ch`` vs ``interp_mask_3ch``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import _load_test_samples
from scripts.run_06_cdlc_ood_benchmark import _load_dl_model_and_estimator
from scripts.train_kd import resolve_device
from src.data.nrdump import (
    build_sync_config_from_json,
    discover_nrdump_files,
    load_nrdump_capture,
)
from src.features.multiburst import build_multiburst_features
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS

DEFAULT_OUT_DIR = Path("results/run_06_cdlc_ood/attention_viz")
DEFAULT_CDLC_H5 = Path("results/run_06_cdlc_ood/dataset_cdlc.h5")
DEFAULT_PRIMARY_CKPT = Path("results/run_06_cdlc_ood/batch_size_sweep/ce_vit_bs256/best.pt")

# Patch reordering: raw index is 2*f + t (f=0..23, t in {0, 1}).
# Grouping t=0 (Sym 0-1, indices 0..23) then t=1 (Sym 2-3, indices 24..47)
# separates intra-slot and cross-slot attention cleanly into 4 quadrants.
PERM_TIME_MAJOR: np.ndarray = np.array(
    [2 * f for f in range(24)] + [2 * f + 1 for f in range(24)],
    dtype=np.int64,
)


def extract_cevit_attention_maps(
    model: torch.nn.Module,
    x_tensor: torch.Tensor,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Run ``model`` and capture ``[N, num_heads, 48, 48]`` post-softmax attention."""
    attn_mod = model.encoder[0].attn
    captured: list[torch.Tensor] = []

    def _hook(_mod: torch.nn.Module, args: tuple[Any, ...], _out: Any) -> None:
        x_in = args[0]
        bsz, seq_len, _dim = x_in.shape
        qkv = attn_mod.qkv(x_in).reshape(
            bsz, seq_len, 3, attn_mod.num_heads, attn_mod.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]
        scores = torch.matmul(q, k.transpose(-2, -1)) * attn_mod.scale
        attn_weights = torch.softmax(scores, dim=-1)
        captured.append(attn_weights.detach().cpu())

    handle = attn_mod.register_forward_hook(_hook)
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, x_tensor.shape[0], batch_size):
                xb = x_tensor[start : start + batch_size].to(device)
                _ = model(xb)
    finally:
        handle.remove()

    return torch.cat(captured, dim=0).numpy()  # [N, H, 48, 48]


def build_feature_tensor_from_samples(
    samples: Sequence[Mapping[str, Any]],
    pilot_mode: str,
    input_repr: str,
    norm_mode: str,
) -> tuple[torch.Tensor, np.ndarray]:
    """Build ``[N, C, 240, 4]`` input tensor and SNR array from synthetic samples."""
    xs: list[np.ndarray] = []
    snrs: list[float] = []
    for sample in samples:
        rx = np.asarray(sample["rx"], dtype=np.complex128)
        if rx.ndim == 3:
            rx = rx[-1]
        feats = build_multiburst_features(
            rx_grid=rx,
            pci=int(sample["pci"]),
            ssb_index=int(sample["ssb_index"]),
            h_true=None,
            pilot_mode=pilot_mode,
            norm_mode=norm_mode,
            temporal_mode="single_ssb",
            target_burst_idx=-1,
            include_conjugate_diff=False,
            input_repr=input_repr,
        )
        xs.append(np.asarray(feats["concat"], dtype=np.float32))
        snrs.append(float(sample["snr_db"]))
    return torch.from_numpy(np.stack(xs, axis=0)), np.asarray(snrs, dtype=np.float64)


def load_nrdump_feature_tensor(
    pilot_mode: str,
    input_repr: str,
    norm_mode: str,
    nrdump_root: Path = Path("NRdump"),
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Build ``[N_win, C, 240, 4]`` input tensor from read-only ``NRdump`` captures."""
    pairs = discover_nrdump_files(nrdump_root)
    xs: list[np.ndarray] = []
    metas: list[dict[str, Any]] = []
    for dat_path, json_path in pairs:
        cap = load_nrdump_capture(dat_path, json_path, dtype=np.complex128)
        _ = build_sync_config_from_json(cap.json_metadata, use_target_pci=False)
        for win_idx, win in enumerate(cap.windows):
            if not (win.success and win.pci >= 0 and win.ssb_index >= 0):
                continue
            rx_grid = cap.ssb_grids[win_idx]
            feats = build_multiburst_features(
                rx_grid=rx_grid,
                pci=int(win.pci),
                ssb_index=int(win.ssb_index),
                h_true=None,
                pilot_mode=pilot_mode,
                norm_mode=norm_mode,
                temporal_mode="single_ssb",
                target_burst_idx=-1,
                include_conjugate_diff=False,
                input_repr=input_repr,
            )
            xs.append(np.asarray(feats["concat"], dtype=np.float32))
            metas.append(
                {
                    "operator": str(cap.operator).strip().upper(),
                    "file_id": cap.file_id,
                    "window_idx": win_idx,
                    "pci": int(win.pci),
                    "ssb_index": int(win.ssb_index),
                }
            )
    return torch.from_numpy(np.stack(xs, axis=0)), metas


def reorder_attn_48(mat: np.ndarray) -> np.ndarray:
    """Reorder ``(..., 48, 48)`` from raw ``2*f+t`` to time-major ``[t=0 (24), t=1 (24)]``."""
    return mat[..., PERM_TIME_MAJOR, :][..., :, PERM_TIME_MAJOR]


def query_row_to_grid_240x4(attn_row_raw: np.ndarray) -> np.ndarray:
    """Expand a single query's 48-patch attention vector (raw 2*f+t order) to ``(240, 4)``."""
    patch_map = attn_row_raw.reshape(24, 2)  # [f_patch, t_patch]
    grid = np.repeat(patch_map, repeats=10, axis=0)  # [240, 2]
    grid = np.repeat(grid, repeats=2, axis=1)  # [240, 4]
    return grid


def _annotate_48x48_ax(ax: Any, title: str, show_ylabel: bool = True) -> None:
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
    ax.axvline(23.5, color="cyan", linestyle="--", linewidth=1.1, alpha=0.85)
    ax.axhline(23.5, color="cyan", linestyle="--", linewidth=1.1, alpha=0.85)

    # Tick positions at start/center/end of each 24-patch block
    ticks = [0, 6, 12, 18, 24, 30, 36, 42]
    tick_labels = ["S01:k0", "k60", "k120", "k180", "S23:k0", "k60", "k120", "k180"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_xlabel("Key Patch (Subcarrier / Symbol Half)", fontsize=8.5)
    if show_ylabel:
        ax.set_yticks(ticks)
        ax.set_yticklabels(tick_labels, fontsize=7.5)
        ax.set_ylabel("Query Patch", fontsize=8.5)
    else:
        ax.set_yticks([])


def compute_attention_stats(attn_n_h_48_48: np.ndarray) -> dict[str, Any]:
    """Compute head-level entropy, diagonal concentration, and cross-slot weight."""
    mean_h = attn_n_h_48_48.mean(axis=0)  # [H, 48, 48]
    reord = reorder_attn_48(mean_h)  # [H, 48, 48]
    eps = 1e-12
    ent = -np.sum(mean_h * np.log2(np.clip(mean_h, eps, 1.0)), axis=-1).mean(axis=-1)
    # Self / same-freq-pair weight (raw patch i->i and i->i^1)
    idx = np.arange(48)
    diag_w = mean_h[:, idx, idx].mean(axis=-1)
    same_freq_other_t = mean_h[:, idx, idx ^ 1].mean(axis=-1)
    # Cross-slot attention fraction: sum over quadrant (t_q=0 -> t_k=1) + (t_q=1 -> t_k=0)
    cross_01 = reord[:, :24, 24:].sum(axis=-1).mean(axis=-1)
    cross_10 = reord[:, 24:, :24].sum(axis=-1).mean(axis=-1)
    # Center PSS/SSS band weight (f in 6..17 => reordered indices [6..17] and [30..41])
    pss_cols = np.arange(6, 18)
    sss_cols = np.arange(30, 42)
    pss_key_w = reord[:, :, pss_cols].sum(axis=-1).mean(axis=-1)
    sss_key_w = reord[:, :, sss_cols].sum(axis=-1).mean(axis=-1)
    return {
        "entropy_bits_per_head": [float(v) for v in ent],
        "self_patch_weight_per_head": [float(v) for v in diag_w],
        "same_freq_other_slot_per_head": [float(v) for v in same_freq_other_t],
        "cross_slot_0to1_per_head": [float(v) for v in cross_01],
        "cross_slot_1to0_per_head": [float(v) for v in cross_10],
        "center_pss_key_weight_per_head": [float(v) for v in pss_key_w],
        "center_sss_key_weight_per_head": [float(v) for v in sss_key_w],
    }


def plot_fig1_4heads(
    attn: np.ndarray,
    stats: Mapping[str, Any],
    out_path: Path,
    model_label: str,
) -> None:
    """Plot Head 0..3 + Head-Mean 48x48 attention matrices."""
    mean_by_head = reorder_attn_48(attn.mean(axis=0))  # [4, 48, 48]
    head_avg = mean_by_head.mean(axis=0)

    fig = Figure(figsize=(21.0, 4.6))
    FigureCanvasAgg(fig)
    vmax = float(np.percentile(mean_by_head, 99.5))

    im = None
    for h in range(4):
        ax = fig.add_subplot(1, 5, h + 1)
        im = ax.imshow(mean_by_head[h], cmap="inferno", vmin=0.0, vmax=vmax, aspect="equal")
        ent = stats["entropy_bits_per_head"][h]
        self_w = stats["self_patch_weight_per_head"][h]
        _annotate_48x48_ax(
            ax,
            f"Head {h}\n(H={ent:.2f} bits, diag={self_w:.2f})",
            show_ylabel=(h == 0),
        )

    ax_m = fig.add_subplot(1, 5, 5)
    im_m = ax_m.imshow(head_avg, cmap="inferno", vmin=0.0, vmax=vmax, aspect="equal")
    _annotate_48x48_ax(ax_m, "4-Head Mean\n(All 48 Patches)", show_ylabel=False)

    cbar = fig.colorbar(im_m, ax=fig.axes, fraction=0.015, pad=0.015)
    cbar.set_label("Attention Weight", fontsize=9)
    fig.suptitle(
        f"{model_label} — Multi-Head Self-Attention Maps (N={attn.shape[0]} CDL-C Test, S01=Sym0-1 / S23=Sym2-3)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=220, bbox_inches="tight")


def plot_fig2_snr_and_queries(
    attn_cdlc: np.ndarray,
    snrs_cdlc: np.ndarray,
    attn_nrdump: np.ndarray,
    out_path: Path,
    model_label: str,
) -> None:
    """Plot SNR-stratified + NRdump attention maps (top) and 2D spatial queries (bottom)."""
    low_mask = snrs_cdlc <= -5.0
    mid_mask = (snrs_cdlc > -5.0) & (snrs_cdlc < 10.0)
    high_mask = snrs_cdlc >= 10.0

    groups = [
        (f"Low SNR <= -5 dB (N={int(low_mask.sum())})", attn_cdlc[low_mask].mean(axis=(0, 1))),
        (f"Mid SNR (-5..10 dB, N={int(mid_mask.sum())})", attn_cdlc[mid_mask].mean(axis=(0, 1))),
        (f"High SNR >= +10 dB (N={int(high_mask.sum())})", attn_cdlc[high_mask].mean(axis=(0, 1))),
        (f"Real NRdump (N={attn_nrdump.shape[0]} wins)", attn_nrdump.mean(axis=(0, 1))),
    ]

    fig = Figure(figsize=(18.5, 9.2))
    FigureCanvasAgg(fig)
    vmax_top = float(max(np.percentile(g[1], 99.5) for g in groups))

    for idx, (title, mat_raw) in enumerate(groups):
        ax = fig.add_subplot(2, 4, idx + 1)
        mat_re = reorder_attn_48(mat_raw)
        im_top = ax.imshow(mat_re, cmap="inferno", vmin=0.0, vmax=vmax_top, aspect="equal")
        _annotate_48x48_ax(ax, title, show_ylabel=(idx == 0))
        if idx == 3:
            cbar = fig.colorbar(im_top, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Mean Attn", fontsize=8.5)

    # Bottom row: 2D [240, 4] query spatial maps on High-SNR vs Low-SNR & NRdump
    # Raw query indices:
    # - Outer PBCH (f=2, t=1) -> raw idx = 2*2 + 1 = 5 (k=20..29, l=2..3)
    # - Center PSS (f=12, t=0) -> raw idx = 2*12 + 0 = 24 (k=120..129, l=0..1)
    # - Center SSS/PBCH (f=12, t=1) -> raw idx = 2*12 + 1 = 25 (k=120..129, l=2..3)
    query_specs = [
        ("Query: Outer PBCH (k=20..29, l=2..3)\n[High SNR >= +10 dB]", 2, 1, attn_cdlc[high_mask].mean(axis=(0, 1))),
        ("Query: Outer PBCH (k=20..29, l=2..3)\n[Low SNR <= -5 dB]", 2, 1, attn_cdlc[low_mask].mean(axis=(0, 1))),
        ("Query: Center PSS (k=120..129, l=0..1)\n[Real NRdump]", 12, 0, attn_nrdump.mean(axis=(0, 1))),
        ("Query: Center SSS/PBCH (k=120..129, l=2..3)\n[Real NRdump]", 12, 1, attn_nrdump.mean(axis=(0, 1))),
    ]
    grids = [query_row_to_grid_240x4(mat[2 * fq + tq]) for _, fq, tq, mat in query_specs]
    vmax_bot = float(max(np.max(g) for g in grids))

    for idx, ((q_title, fq, tq, _mat), grid_2d) in enumerate(zip(query_specs, grids)):
        ax = fig.add_subplot(2, 4, 4 + idx + 1)
        im_bot = ax.imshow(
            grid_2d,
            cmap="viridis",
            vmin=0.0,
            vmax=vmax_bot,
            aspect="auto",
            origin="lower",
        )
        # Highlight PSS/SSS frequency span [56, 182]
        ax.axhline(56, color="white", linestyle=":", linewidth=0.9, alpha=0.8)
        ax.axhline(182, color="white", linestyle=":", linewidth=0.9, alpha=0.8)
        # Red box around the query patch
        rect = Rectangle(
            (tq * 2 - 0.5, fq * 10 - 0.5),
            2.0,
            10.0,
            linewidth=1.8,
            edgecolor="red",
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.set_title(q_title, fontsize=9.5, fontweight="bold", pad=6)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["l=0\n(PSS)", "l=1\n(PBCH)", "l=2\n(SSS)", "l=3\n(PBCH)"], fontsize=8)
        ax.set_xlabel("OFDM Symbol (l)", fontsize=8.5)
        if idx == 0:
            ax.set_ylabel("Subcarrier k (0..239)", fontsize=8.5)
        else:
            ax.set_yticks([])
        if idx == 3:
            cbar_b = fig.colorbar(im_bot, ax=ax, fraction=0.046, pad=0.04)
            cbar_b.set_label("Patch Attn", fontsize=8.5)

    fig.suptitle(
        f"{model_label} — SNR-Dependent Attention & 2D Time-Frequency Query Maps (Red Box = Query Patch, Dotted = PSS/SSS Band)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")


def plot_fig3_repr_and_pos_embed(
    primary_model: torch.nn.Module,
    repr_mats: Sequence[tuple[str, np.ndarray]],
    out_path: Path,
) -> None:
    """Plot learned pos_embed cosine similarity + zero_filled vs interp_2ch vs interp_mask_3ch."""
    pos = primary_model.pos_embed.detach().cpu().numpy()[0]  # [48, 128]
    pos_re = pos[PERM_TIME_MAJOR]
    norms = np.linalg.norm(pos_re, axis=1, keepdims=True)
    pos_unit = pos_re / np.maximum(norms, 1e-12)
    pos_cos = pos_unit @ pos_unit.T

    fig = Figure(figsize=(21.5, 4.9))
    FigureCanvasAgg(fig)
    fig.subplots_adjust(wspace=0.30)

    ax0 = fig.add_subplot(1, 4, 1)
    im0 = ax0.imshow(pos_cos, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="equal")
    _annotate_48x48_ax(ax0, "Learned pos_embed\nCosine Similarity (bs=256)", show_ylabel=True)
    cbar0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)
    cbar0.set_label("Cosine Sim", fontsize=8.5, labelpad=2)

    vmax_attn = float(max(np.percentile(m, 99.5) for _, m in repr_mats))
    im_a = None
    for idx, (label, mat_raw) in enumerate(repr_mats):
        ax = fig.add_subplot(1, 4, idx + 2)
        im_a = ax.imshow(
            reorder_attn_48(mat_raw),
            cmap="inferno",
            vmin=0.0,
            vmax=vmax_attn,
            aspect="equal",
        )
        _annotate_48x48_ax(ax, label, show_ylabel=False)

    if im_a is not None:
        cbar_a = fig.colorbar(im_a, ax=fig.axes[1:], fraction=0.018, pad=0.02)
        cbar_a.set_label("4-Head Mean Attn", fontsize=8.5)

    fig.suptitle(
        "CE-ViT Positional Embedding Structure & Input Representation Attention Comparison (CDL-C Test, N=2,000)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=220, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize CE-ViT Attention Maps")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_PRIMARY_CKPT)
    parser.add_argument("--cdlc-h5", type=Path, default=DEFAULT_CDLC_H5)
    parser.add_argument("--nrdump-root", type=Path, default=Path("NRdump"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load primary recent CE-ViT checkpoint (run_06 bs=256)
    primary_model, _, primary_info = _load_dl_model_and_estimator(args.ckpt, device=device)
    pilot_mode = "dmrs_pss_sss"
    norm_mode = primary_info["norm_mode"]
    input_repr = primary_info["input_repr"]
    model_label = f"CE-ViT ({args.ckpt.parent.name}, {input_repr}, {norm_mode})"

    # 2. Load CDL-C test split & extract attention maps
    test_samples = _load_test_samples(args.cdlc_h5, max_test_samples=None)
    x_cdlc, snrs_cdlc = build_feature_tensor_from_samples(
        test_samples, pilot_mode=pilot_mode, input_repr=input_repr, norm_mode=norm_mode
    )
    attn_cdlc = extract_cevit_attention_maps(
        primary_model, x_cdlc, batch_size=256, device=device
    )
    stats_cdlc = compute_attention_stats(attn_cdlc)

    # 3. Load Real NRdump windows & extract attention maps
    x_nrdump, nrdump_metas = load_nrdump_feature_tensor(
        pilot_mode=pilot_mode,
        input_repr=input_repr,
        norm_mode=norm_mode,
        nrdump_root=args.nrdump_root,
    )
    attn_nrdump = extract_cevit_attention_maps(
        primary_model, x_nrdump, batch_size=32, device=device
    )
    stats_nrdump = compute_attention_stats(attn_nrdump)

    # Figure 1 & Figure 2
    fig1_path = args.out_dir / "fig_cevit_attn_4heads_cdlc.png"
    plot_fig1_4heads(attn_cdlc, stats_cdlc, fig1_path, model_label=model_label)

    fig2_path = args.out_dir / "fig_cevit_attn_snr_and_2d_queries.png"
    plot_fig2_snr_and_queries(
        attn_cdlc=attn_cdlc,
        snrs_cdlc=snrs_cdlc,
        attn_nrdump=attn_nrdump,
        out_path=fig2_path,
        model_label=model_label,
    )

    # Figure 3: Compare zero_filled vs interp_2ch vs interp_mask_3ch on run_06 CE-ViT (bs=128)
    repr_ckpts = [
        ("zero_filled (3ch)\n[ID -21.38 dB]", Path("results/run_06_cdlc_ood/cdlc_ce_vit/best.pt"), "zero_filled"),
        ("interp_2ch (2ch)\n[ID -21.32 dB]", Path("results/run_06_cdlc_ood/pilot_ablation_cevit_interp_2ch/best.pt"), "interp_2ch"),
        ("interp_mask_3ch (3ch)\n[ID -21.22 dB]", Path("results/run_06_cdlc_ood/pilot_ablation_cevit_interp_mask_3ch/best.pt"), "interp_mask_3ch"),
    ]
    repr_mats: list[tuple[str, np.ndarray]] = []
    repr_stats: dict[str, Any] = {}
    for label, ckpt_p, r_mode in repr_ckpts:
        m_r, _, info_r = _load_dl_model_and_estimator(ckpt_p, device=device)
        x_r, _ = build_feature_tensor_from_samples(
            test_samples, pilot_mode=pilot_mode, input_repr=r_mode, norm_mode=info_r["norm_mode"]
        )
        a_r = extract_cevit_attention_maps(m_r, x_r, batch_size=256, device=device)
        repr_mats.append((label, a_r.mean(axis=(0, 1))))
        repr_stats[r_mode] = compute_attention_stats(a_r)

    fig3_path = args.out_dir / "fig_cevit_attn_repr_and_pos_embed.png"
    plot_fig3_repr_and_pos_embed(primary_model, repr_mats, fig3_path)

    summary = {
        "primary_ckpt": str(args.ckpt),
        "n_cdlc_test": int(x_cdlc.shape[0]),
        "n_nrdump_windows": int(x_nrdump.shape[0]),
        "nrdump_operators": sorted({m["operator"] for m in nrdump_metas}),
        "cdlc_stats": stats_cdlc,
        "nrdump_stats": stats_nrdump,
        "repr_comparison_stats": repr_stats,
        "figures": [str(fig1_path), str(fig2_path), str(fig3_path)],
    }
    stats_path = args.out_dir / "attention_stats.json"
    stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved figures and stats to {args.out_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
