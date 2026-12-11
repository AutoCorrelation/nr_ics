"""run_07b_stage_c_followup: Stage C Root-Cause Isolation Ablation (L=4 Variants).

Isolates the effect of Register Tokens (Darcet et al., ICLR 2024) vs. ``[CLS]``
auxiliary supervision (5D all-parameter vs. 2D observable-only ``[SNR_dB, STO_samples]``)
across all four ``L=4, 8x4, pbch_dmrs_576`` variants:

  1. ``8x4_pbchmask_L4``   (reused RO from ``--base-dir``: L=4, Reg=0, no [CLS])
  2. ``8x4_L4_reg4``       (new: L=4, Reg=4, no [CLS])
  3. ``8x4_L4_cls2_reg4``  (new: L=4, Reg=4, [CLS] 2D [SNR_dB, STO_samples], lambda=0.01)
  4. ``8x4_L4_cls_reg4``   (reused RO from ``--base-dir``: L=4, Reg=4, [CLS] 5D, lambda=0.05)

All four variants are compared against ``LS + 2D Interp (398 RE)`` (Upper Bound) and
``Empirical Oracle LMMSE (398 RE)`` (Lower Bound) on:
  - 4-Domain Synthetic PBCH NMSE (ID, OOD-1 Wide 10-Profile, OOD-2 Veh 120 km/h, OOD-3 Dump-Like)
  - Real ``NRdump`` 26-Window Overall & Per-Operator (``LGU / SKT / KT``) DD-NMSE, EVM, CRC-24C
  - Darcet et al. (ICLR 2024) Region-Split Token L2 Norm Diagnostics & Attention Maps
  - ``[CLS]`` Auxiliary Regression Accuracy across ``train``, ``val``, and ``test``
"""

from __future__ import annotations

import argparse
import csv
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
    _import_dump_aware,
    _import_nrdump_dd,
    _load_cdlc_cfo_sto_lookup,
    _load_dl_model_and_estimator,
    _make_emp_oracle_estimator,
    _make_ls_estimator,
    _profile_model_both_devices,
)
from scripts.run_07_cevit_arch_benchmark import (
    AUX_PARAM_NAMES,
    AUX_PARAM_UNITS,
    DEFAULT_CDLC_H5,
    DEFAULT_OUT_DIR,
    RUN07_SEED,
    ArchRunSpec,
    _build_feature_and_aux_cache,
    _collect_token_norm_diagnostics,
    _train_cevit_v2_run,
    _write_csv,
    _write_nrdump_dd_summary_csv,
)
from scripts.train_kd import resolve_device
from src.eval.evaluator import EstimatorFn, evaluate_synthetic

_EPS: float = 1e-12
BEST_PATCH: tuple[int, int] = (8, 4)
CLS2_INDICES: tuple[int, int] = (0, 4)  # SNR_dB (0), STO_samples (4)
CLS2_PARAM_NAMES: tuple[str, str] = ("SNR_dB", "STO_samples")
CLS2_PARAM_UNITS: tuple[str, str] = ("dB", "samples")


# ---------------------------------------------------------------------------
# Helpers for 2D Aux Cache, RO Checkpoint Loading, and [CLS] Evaluation
# ---------------------------------------------------------------------------
def _slice_cache_2d(cache_5d: Mapping[str, Any]) -> dict[str, Any]:
    """Slice 5D aux cache to 2D ``[SNR_dB, STO_samples]`` (train-only z-score preserved)."""
    idx = list(CLS2_INDICES)
    sliced_splits: dict[str, dict[str, torch.Tensor]] = {}
    for sp, tensors in cache_5d["splits"].items():
        sliced_splits[sp] = {
            **tensors,
            "aux": tensors["aux"][:, idx].contiguous(),
            "aux_raw": tensors["aux_raw"][:, idx].contiguous(),
        }
    return {
        "splits": sliced_splits,
        "aux_mean": np.asarray(cache_5d["aux_mean"], dtype=np.float32)[idx],
        "aux_std": np.asarray(cache_5d["aux_std"], dtype=np.float32)[idx],
    }


def _ensure_cls2_aux_param_names(ckpt_path: Path) -> None:
    """Ensure ``aux_param_names`` is stored inside the 2D ``[CLS]`` checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    expected = list(CLS2_PARAM_NAMES)
    if ckpt.get("aux_param_names") != expected:
        ckpt["aux_param_names"] = expected
        torch.save(ckpt, ckpt_path)


def _load_ro_meta(base_run_dir: Path, spec: ArchRunSpec) -> tuple[Path, dict[str, Any]]:
    """Load read-only metadata and checkpoint path for an existing Stage B/C run."""
    ckpt_path = base_run_dir / "best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Required read-only checkpoint not found for {spec.run_name}: {ckpt_path}"
        )
    meta_path = base_run_dir / "run_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        meta = {
            "run_name": spec.run_name,
            "stage": spec.stage,
            "best_epoch": ckpt.get("best_epoch", ""),
            "best_val_pbch_nmse_db": ckpt.get("best_val_nmse_db", float("nan")),
            "train_time_sec": float("nan"),
        }
    return ckpt_path, meta


def _compute_regression_metrics(
    yt_raw: np.ndarray,
    yp_raw: np.ndarray,
    zt: np.ndarray,
    zp: np.ndarray,
) -> dict[str, float]:
    """Compute corr, z-space R^2, physical R^2, physical MAE, and predicted z std."""
    yt = np.asarray(yt_raw, dtype=np.float64)
    yp = np.asarray(yp_raw, dtype=np.float64)
    zt_f = np.asarray(zt, dtype=np.float64)
    zp_f = np.asarray(zp, dtype=np.float64)

    mae_phys = float(np.mean(np.abs(yp - yt)))
    ss_res_phys = float(np.sum((yt - yp) ** 2))
    ss_tot_phys = float(np.sum((yt - np.mean(yt)) ** 2))
    r2_phys = 1.0 - ss_res_phys / max(ss_tot_phys, _EPS)

    ss_res_z = float(np.sum((zt_f - zp_f) ** 2))
    ss_tot_z = float(np.sum((zt_f - np.mean(zt_f)) ** 2))
    r2_z = 1.0 - ss_res_z / max(ss_tot_z, _EPS)

    pz_std = float(np.std(zp_f))
    yt_std = float(np.std(yt))
    yp_std = float(np.std(yp))
    if yt_std > 1e-12 and yp_std > 1e-12:
        corr = float(np.corrcoef(yt, yp)[0, 1])
    else:
        corr = float("nan")

    return {
        "corr": corr,
        "r2_z": r2_z,
        "r2_phys": r2_phys,
        "mae_phys": mae_phys,
        "pz_std": pz_std,
    }


def _evaluate_cls_observable_aux(
    eval_jobs: Sequence[tuple[ArchRunSpec, Path, Sequence[str]]],
    splits_data: Mapping[str, Mapping[str, Any]],
    device: torch.device,
    batch_size: int = 256,
) -> list[dict[str, Any]]:
    """Evaluate ``[CLS]`` observable targets (``SNR_dB``, ``STO_samples``) across splits."""
    rows: list[dict[str, Any]] = []
    for spec, ckpt_path, split_names in eval_jobs:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        aux_mean = np.asarray(ckpt["aux_mean"], dtype=np.float64)
        aux_std = np.asarray(ckpt["aux_std"], dtype=np.float64)
        is_2d = len(aux_mean) == 2

        model, _, _ = _load_dl_model_and_estimator(ckpt_path, device)
        model.eval()

        # Mapping: (param_name, unit, pred_col_idx, raw_5d_col_idx)
        target_map = (
            [("SNR_dB", "dB", 0, 0), ("STO_samples", "samples", 1, 4)]
            if is_2d
            else [("SNR_dB", "dB", 0, 0), ("STO_samples", "samples", 4, 4)]
        )

        for sp in split_names:
            x_cpu = splits_data[sp]["x"]
            raw_5d = splits_data[sp]["aux_raw"]
            n_sp = int(x_cpu.shape[0])
            preds_z: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, n_sp, batch_size):
                    xb = x_cpu[start : min(start + batch_size, n_sp)].to(device)
                    _, aux_pred = model.forward_with_aux(xb)
                    preds_z.append(aux_pred.detach().cpu().numpy())

            pred_z_all = np.concatenate(preds_z, axis=0).astype(np.float64)
            for p_name, p_unit, pred_col, raw_col in target_map:
                zp = pred_z_all[:, pred_col]
                yp = zp * aux_std[pred_col] + aux_mean[pred_col]
                yt = np.asarray(raw_5d[:, raw_col], dtype=np.float64)
                zt = (yt - aux_mean[pred_col]) / max(aux_std[pred_col], 1e-12)
                metrics = _compute_regression_metrics(yt, yp, zt, zp)
                rows.append(
                    {
                        "run_name": spec.run_name,
                        "display_label": spec.display_label,
                        "split": sp,
                        "cls_aux_dim": spec.cls_aux_dim,
                        "parameter": p_name,
                        "unit": p_unit,
                        "n_samples": n_sp,
                        **metrics,
                    }
                )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


# ---------------------------------------------------------------------------
# Plotting (2 Publication Figures)
# ---------------------------------------------------------------------------
def _plot_stage_c_comparison(
    dl_rows: Sequence[Mapping[str, Any]],
    ls_pbch_db: float,
    oracle_pbch_db: float,
    out_path: Path,
) -> None:
    """Figure 1: 3-panel bar chart (ID PBCH NMSE, Real NRdump DD-NMSE, Edge_Guard Outlier %)."""
    labels = [str(r["short_label"]) for r in dl_rows]
    x = np.arange(len(dl_rows), dtype=np.float64)
    id_vals = [float(r["ID_PBCH_NMSE_dB"]) for r in dl_rows]
    dd_vals = [float(r["NRdump_DD_NMSE_dB"]) for r in dl_rows]
    edge_out_vals = [float(r["Edge_Guard_Outlier_Pct"]) for r in dl_rows]
    bar_colors = ["#2563EB", "#D97706", "#059669", "#7C3AED"][: len(dl_rows)]

    fig = Figure(figsize=(15.5, 5.4))
    FigureCanvasAgg(fig)

    # Panel 1: ID PBCH NMSE
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.bar(x, id_vals, color=bar_colors, alpha=0.88, edgecolor="#111827", linewidth=0.8)
    ax1.axhline(
        oracle_pbch_db,
        linestyle=":",
        color="#111827",
        linewidth=1.5,
        label=f"Emp. Oracle ({oracle_pbch_db:.2f} dB)",
    )
    ax1.axhline(
        ls_pbch_db,
        linestyle="--",
        color="#6B7280",
        linewidth=1.3,
        label=f"LS ({ls_pbch_db:.2f} dB)",
    )
    for xi, yi in zip(x, id_vals):
        if math.isfinite(yi):
            ax1.text(xi, yi - 0.15, f"{yi:.2f}", ha="center", va="top", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.8)
    ax1.set_ylabel("ID Test PBCH NMSE (dB)")
    ax1.set_title("ID Test PBCH NMSE (432 RE)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="best", fontsize=7.8)

    # Panel 2: Real NRdump DD-NMSE
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.bar(x, dd_vals, color=bar_colors, alpha=0.88, edgecolor="#111827", linewidth=0.8)
    for xi, yi in zip(x, dd_vals):
        if math.isfinite(yi):
            ax2.text(xi, yi - 0.15, f"{yi:.2f}", ha="center", va="top", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.8)
    ax2.set_ylabel("Real NRdump Mean DD-NMSE (dB)")
    ax2.set_title("Real NRdump 26-Window DD-NMSE", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)

    # Panel 3: Edge_Guard Outlier %
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.bar(x, edge_out_vals, color=bar_colors, alpha=0.88, edgecolor="#111827", linewidth=0.8)
    for xi, yi in zip(x, edge_out_vals):
        if math.isfinite(yi):
            ax3.text(xi, yi + 0.15, f"{yi:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.8)
    ax3.set_ylabel("Edge/Guard Patch Outlier (%)")
    ax3.set_title("Edge/Guard Token Norm Outlier (%)", fontsize=10.5, fontweight="bold")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.suptitle(
        "run_07b Stage C Root-Cause Isolation (L=4, 8x4): No-Reg vs. Reg4 Only vs. CLS2+Reg4 vs. CLS5+Reg4",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_attention_and_norms(
    ordered_specs: Sequence[ArchRunSpec],
    ckpts_by_name: Mapping[str, Path],
    raw_norms: Mapping[str, Mapping[str, np.ndarray]],
    test_x: torch.Tensor,
    test_snr_db: np.ndarray,
    device: torch.device,
    out_path: Path,
) -> None:
    """Figure 2: Row 1 = High-SNR Final-Layer Attention Maps; Row 2 = Token L2 Norm Boxplots."""
    high_idx = int(np.argmin(np.abs(test_snr_db - 15.0)))
    xb_high = test_x[high_idx : high_idx + 1].to(device)
    high_snr_val = float(test_snr_db[high_idx])

    fig = Figure(figsize=(18.5, 9.2))
    FigureCanvasAgg(fig)

    # Row 1: High-SNR Final-Layer head-averaged attention maps for all 4 L=4 variants
    for col_idx, spec in enumerate(ordered_specs, 1):
        model, _, _ = _load_dl_model_and_estimator(ckpts_by_name[spec.run_name], device)
        model.eval()
        with torch.no_grad():
            diag = model.forward_with_diagnostics(xb_high)
        attn_mat = diag["attn_maps"][-1][0].mean(dim=0).detach().cpu().numpy()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ax = fig.add_subplot(2, 4, col_idx)
        im = ax.imshow(attn_mat, cmap="viridis", aspect="auto", interpolation="nearest")
        ax.set_title(
            f"{spec.short_label}\nFinal-Layer Attn (SNR={high_snr_val:.1f} dB)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xlabel("Key Token Index")
        if col_idx == 1:
            ax.set_ylabel("Query Token Index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Row 2: Region-Split Token L2 Norm Boxplots (tick_labels= only, never deprecated labels=)
    region_order = [
        ("Edge", "Edge_Guard_Patches", "#EF4444"),
        ("Center", "Center_Sync_PBCH_Patches", "#2563EB"),
        ("[CLS]", "CLS_Token", "#7C3AED"),
        ("[REG]", "Register_Tokens_All", "#059669"),
    ]
    for col_idx, spec in enumerate(ordered_specs, 1):
        ax = fig.add_subplot(2, 4, 4 + col_idx)
        rmap = raw_norms.get(spec.run_name, {})
        box_data: list[np.ndarray] = []
        box_labels: list[str] = []
        box_colors: list[str] = []
        for lbl, key, color in region_order:
            arr = rmap.get(key)
            if arr is not None and arr.size > 0:
                box_data.append(arr)
                box_labels.append(lbl)
                box_colors.append(color)
        if box_data:
            bp = ax.boxplot(box_data, tick_labels=box_labels, showfliers=False, patch_artist=True)
            for patch, c in zip(bp["boxes"], box_colors):
                patch.set_facecolor(c)
                patch.set_alpha(0.65)
            for median in bp["medians"]:
                median.set_color("#111827")
                median.set_linewidth(1.5)
        ax.set_title(f"{spec.short_label}: Token L2 Norms", fontsize=9.5, fontweight="bold")
        if col_idx == 1:
            ax.set_ylabel("Final-Layer Token L2 Norm")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.suptitle(
        "run_07b Stage C Diagnostics: High-SNR Final-Layer Attention & Region-Split Token L2 Norms",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Markdown Report Writer
# ---------------------------------------------------------------------------
def _write_followup_report_md(
    summary_rows: Sequence[Mapping[str, Any]],
    token_norm_rows: Sequence[Mapping[str, Any]],
    cls_aux_rows: Sequence[Mapping[str, Any]],
    cls2_aux_weight: float,
    out_path: Path,
) -> None:
    lines: list[str] = [
        "# Experiment 07b (`run_07b_stage_c_followup`): Stage C Root-Cause Isolation (L=4, 8x4)",
        "",
        "- **Dataset**: `results/run_06_cdlc_ood/dataset_cdlc.h5` (`CDL-C`, `398 RE`, `zero_filled`, `rms_only`, `bs=256`, `300 epochs`)",
        f"- **2D `[CLS]` Aux Config (`8x4_L4_cls2_reg4`)**: Targets=`[SNR_dB, STO_samples]` (train-only z-score), `lambda_aux={cls2_aux_weight}`",
        "- **Classical Bounds**: `LS + 2D Interp (398 RE)` (Upper) & `Empirical Oracle LMMSE (398 RE)` (Lower)",
        "",
        "## Table 1: L=4 Stage C Isolation Summary & Complexity",
        "",
        "| Variant | CLS / Reg | Params | MFLOPs | ID PBCH (dB) | OOD-1 (dB) | OOD-2 (dB) | OOD-3 (dB) | NRdump DD-NMSE (dB) | EVM (%) | CRC | Edge Outlier (%) | Center Outlier (%) |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for r in summary_rows:
        if r["estimator"] in (CLS_LS, CLS_ORACLE):
            cls_reg = "-"
        elif r["use_cls_token"]:
            cls_reg = f"CLS({r['cls_aux_dim']}D)+R{r['num_registers']}"
        else:
            cls_reg = f"No / R{r['num_registers']}"
        crc_str = (
            "-"
            if r["estimator"] == CLS_ORACLE
            else f"{_fmt_int(r['NRdump_CRC_Pass'])} ({_fmt(r['NRdump_CRC_Pass_Pct'], 1)}%)"
        )
        lines.append(
            f"| {r['display_name']} | {cls_reg} | {_fmt_int(r['params'])} | {_fmt(r['mflops'])} | "
            f"{_fmt(r['ID_PBCH_NMSE_dB'])} | {_fmt(r['OOD1_PBCH_NMSE_dB'])} | "
            f"{_fmt(r['OOD2_PBCH_NMSE_dB'])} | {_fmt(r['OOD3_PBCH_NMSE_dB'])} | "
            f"{_fmt(r['NRdump_DD_NMSE_dB'])} | {_fmt(r['NRdump_EVM_Pct'])} | {crc_str} | "
            f"{_fmt(r['Edge_Guard_Outlier_Pct'], 2)} | {_fmt(r['Center_Outlier_Pct'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## Table 2: Real `NRdump` 26-Window Overall & Per-Operator (`LGU / SKT / KT`)",
            "",
            "| Estimator | Overall DD-NMSE | Overall EVM (%) | CRC Pass | LGU DD-NMSE | LGU EVM (%) | SKT DD-NMSE | SKT EVM (%) | KT DD-NMSE | KT EVM (%) |",
            "| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in summary_rows:
        if r["estimator"] == CLS_ORACLE:
            continue
        crc_str = f"{_fmt_int(r['NRdump_CRC_Pass'])} ({_fmt(r['NRdump_CRC_Pass_Pct'], 1)}%)"
        lines.append(
            f"| {r['display_name']} | {_fmt(r['NRdump_DD_NMSE_dB'])} | {_fmt(r['NRdump_EVM_Pct'])} | {crc_str} | "
            f"{_fmt(r['LGU_DD_NMSE_dB'])} | {_fmt(r['LGU_EVM_Pct'])} | "
            f"{_fmt(r['SKT_DD_NMSE_dB'])} | {_fmt(r['SKT_EVM_Pct'])} | "
            f"{_fmt(r['KT_DD_NMSE_dB'])} | {_fmt(r['KT_EVM_Pct'])} |"
        )

    lines.extend(
        [
            "",
            "## Table 3: Darcet et al. (ICLR 2024) Region-Split Token L2 Norm Summary",
            "",
            "| Run | Region | Mean | Std | Median | P95 | Max | Outlier (%) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in token_norm_rows:
        if r["region"].startswith("Register_Token_"):
            continue
        lines.append(
            f"| `{r['run_name']}` | `{r['region']}` | {_fmt(r['mean'], 3)} | {_fmt(r['std'], 3)} | "
            f"{_fmt(r['median'], 3)} | {_fmt(r['p95'], 3)} | {_fmt(r['max'], 3)} | {_fmt(r['outlier_pct'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## Table 4: `[CLS]` Observable Target Accuracy (`SNR_dB`, `STO_samples` across Train/Val/Test)",
            "",
            "| Run | Split | Parameter | Unit | Corr | R² (z) | R² (phys) | MAE (phys) | Pred z Std |",
            "| --- | :---: | --- | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in cls_aux_rows:
        lines.append(
            f"| `{r['run_name']}` | {r['split']} | {r['parameter']} | {r['unit']} | "
            f"{_fmt(r['corr'], 4)} | {_fmt(r['r2_z'], 4)} | {_fmt(r['r2_phys'], 4)} | "
            f"{_fmt(r['mae_phys'], 3)} | {_fmt(r['pz_std'], 4)} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 07b: Stage C Root-Cause Isolation Ablation (L=4, 8x4)."
    )
    parser.add_argument("--base-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cls2-aux-weight", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=RUN07_SEED)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--max-nrdump-captures", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_pipeline = time.perf_counter()

    dev = resolve_device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    base_dir = Path(args.base_dir)
    if not base_dir.is_absolute():
        base_dir = REPO_ROOT / base_dir

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_dir = out_dir / "stage_c_followup"
    summary_dir.mkdir(parents=True, exist_ok=True)

    cdlc_h5 = REPO_ROOT / DEFAULT_CDLC_H5
    run01_h5 = REPO_ROOT / DEFAULT_RUN01_H5
    run02_veh_h5 = REPO_ROOT / DEFAULT_RUN02_VEH_H5
    run02_h5 = REPO_ROOT / DEFAULT_RUN02_H5
    nrdump_root = REPO_ROOT / DEFAULT_NRDUMP_ROOT

    if not cdlc_h5.is_file():
        raise FileNotFoundError(f"Required CDL-C dataset not found: {cdlc_h5}")

    # Define all 4 L=4 variants in exact comparison order
    spec_l4_noreg = ArchRunSpec(
        run_name="8x4_pbchmask_L4",
        stage="Stage B (RO)",
        display_label="8x4 L4 No-Reg",
        short_label="L4 No-Reg",
        patch_size=BEST_PATCH,
        num_layers=4,
        output_mode="pbch_dmrs_576",
        loss_mode="pbch_432",
        use_cls_token=False,
        num_registers=0,
        cls_aux_dim=0,
    )
    spec_l4_reg4 = ArchRunSpec(
        run_name="8x4_L4_reg4",
        stage="Stage C Followup",
        display_label="8x4 L4 Reg4 Only",
        short_label="L4 Reg4 Only",
        patch_size=BEST_PATCH,
        num_layers=4,
        output_mode="pbch_dmrs_576",
        loss_mode="pbch_432",
        use_cls_token=False,
        num_registers=4,
        cls_aux_dim=0,
    )
    spec_l4_cls2_reg4 = ArchRunSpec(
        run_name="8x4_L4_cls2_reg4",
        stage="Stage C Followup",
        display_label="8x4 L4 CLS2+Reg4",
        short_label="L4 CLS2+Reg4",
        patch_size=BEST_PATCH,
        num_layers=4,
        output_mode="pbch_dmrs_576",
        loss_mode="pbch_432",
        use_cls_token=True,
        num_registers=4,
        cls_aux_dim=2,
    )
    spec_l4_cls5_reg4 = ArchRunSpec(
        run_name="8x4_L4_cls_reg4",
        stage="Stage C (RO)",
        display_label="8x4 L4 CLS5+Reg4",
        short_label="L4 CLS5+Reg4",
        patch_size=BEST_PATCH,
        num_layers=4,
        output_mode="pbch_dmrs_576",
        loss_mode="pbch_432",
        use_cls_token=True,
        num_registers=4,
        cls_aux_dim=5,
    )

    ordered_specs = [spec_l4_noreg, spec_l4_reg4, spec_l4_cls2_reg4, spec_l4_cls5_reg4]
    specs_by_name = {s.run_name: s for s in ordered_specs}
    ckpts_by_name: dict[str, Path] = {}
    metas_by_name: dict[str, dict[str, Any]] = {}

    # 1. Load READ-ONLY references from --base-dir
    for ro_spec in (spec_l4_noreg, spec_l4_cls5_reg4):
        ro_ckpt, ro_meta = _load_ro_meta(base_dir / ro_spec.run_name, ro_spec)
        ckpts_by_name[ro_spec.run_name] = ro_ckpt
        metas_by_name[ro_spec.run_name] = ro_meta
        print(f"[RO] Loaded {ro_spec.run_name} -> {ro_ckpt}")

    # 2. Build leak-free feature + aux cache (train-only z-score)
    cache_5d = _build_feature_and_aux_cache(cdlc_h5, splits=("train", "val", "test"))
    cache_2d = _slice_cache_2d(cache_5d)

    # 3. Train 2 new Stage C isolation models under --out-dir
    metas_by_name[spec_l4_reg4.run_name] = _train_cevit_v2_run(
        spec=spec_l4_reg4,
        out_dir=out_dir / spec_l4_reg4.run_name,
        h5_path=cdlc_h5,
        cache=cache_5d,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        aux_weight=0.0,
        seed=int(args.seed) + 101,
        device=dev,
        resume=bool(args.resume),
    )
    ckpts_by_name[spec_l4_reg4.run_name] = out_dir / spec_l4_reg4.run_name / "best.pt"

    metas_by_name[spec_l4_cls2_reg4.run_name] = _train_cevit_v2_run(
        spec=spec_l4_cls2_reg4,
        out_dir=out_dir / spec_l4_cls2_reg4.run_name,
        h5_path=cdlc_h5,
        cache=cache_2d,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        aux_weight=float(args.cls2_aux_weight),
        seed=int(args.seed) + 102,
        device=dev,
        resume=bool(args.resume),
    )
    cls2_ckpt_path = out_dir / spec_l4_cls2_reg4.run_name / "best.pt"
    _ensure_cls2_aux_param_names(cls2_ckpt_path)
    ckpts_by_name[spec_l4_cls2_reg4.run_name] = cls2_ckpt_path

    # Retain CPU tensors needed for diagnostics & [CLS] evaluation, then free train/val cache
    eval_splits: dict[str, dict[str, Any]] = {}
    for sp in ("train", "val", "test"):
        x_sp = cache_5d["splits"][sp]["x"]
        aux_sp = cache_5d["splits"][sp]["aux_raw"].numpy()
        if args.max_test_samples is not None:
            lim = int(args.max_test_samples)
            x_sp = x_sp[:lim]
            aux_sp = aux_sp[:lim]
        eval_splits[sp] = {"x": x_sp, "aux_raw": aux_sp}

    test_x_cpu = eval_splits["test"]["x"]
    test_snr_db_np = eval_splits["test"]["aux_raw"][:, 0]
    del cache_5d, cache_2d

    # 4. Unified 4-Domain Synthetic + Real NRdump Evaluation + Profiling
    print("\n[Eval] Loading all 4 L=4 variants & profiling complexity...")
    dl_estimators: dict[str, EstimatorFn] = {}
    dl_profiles: dict[str, dict[str, Any]] = {}
    for spec in ordered_specs:
        model, est_fn, info = _load_dl_model_and_estimator(ckpts_by_name[spec.run_name], dev)
        dl_estimators[spec.run_name] = est_fn
        dl_profiles[spec.run_name] = _profile_model_both_devices(model, int(info["in_channels"]), dev)

    ls_est = _make_ls_estimator(PILOT_MODE)
    cov_cdlc = _build_train_empirical_cov_bank(cdlc_h5, derotate_cfo_sto=True)
    cfo_sto_lookup = _load_cdlc_cfo_sto_lookup(cdlc_h5)
    cov_run01 = _build_train_empirical_cov_bank(run01_h5, derotate_cfo_sto=False)
    cov_run02 = (
        _build_train_empirical_cov_bank(run02_h5, derotate_cfo_sto=False)
        if run02_h5.is_file()
        else cov_run01
    )

    print("\n[Eval 1/4] ID Test (CDL-C, CFO ±150 Hz, STO ±6)...")
    id_test_samples = _load_test_samples(cdlc_h5, max_test_samples=args.max_test_samples)
    trials_id, _ = evaluate_synthetic(
        id_test_samples,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_cdlc, cfo_sto_lookup=cfo_sto_lookup)},
        eval_bler=False,
    )
    agg_id = _aggregate_nmse_by_estimator(trials_id)

    print("[Eval 2/4] OOD-1 (run_01 Wide 10-Profile)...")
    ood1_samples = _load_test_samples(run01_h5, max_test_samples=args.max_test_samples)
    trials_ood1, _ = evaluate_synthetic(
        ood1_samples,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_run01)},
        eval_bler=False,
    )
    agg_ood1 = _aggregate_nmse_by_estimator(trials_ood1)

    print("[Eval 3/4] OOD-2 (Vehicular 120 km/h)...")
    ood2_samples = _load_test_samples(run02_veh_h5, max_test_samples=args.max_test_samples)
    trials_ood2, _ = evaluate_synthetic(
        ood2_samples,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_run02)},
        eval_bler=False,
    )
    agg_ood2 = _aggregate_nmse_by_estimator(trials_ood2)

    print("[Eval 4/4] OOD-3 (Dump-Like RF Impaired)...")
    _, build_dump_like_samples = _import_dump_aware()
    ood3_samples = build_dump_like_samples(ood1_samples, seed=int(args.seed))
    dump_like_lookup = _build_dump_like_oracle_lookup(ood1_samples, ood3_samples)
    trials_ood3, _ = evaluate_synthetic(
        ood3_samples,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_run01, dump_like_lookup=dump_like_lookup)},
        eval_bler=False,
    )
    agg_ood3 = _aggregate_nmse_by_estimator(trials_ood3)

    print("[Eval NRdump] Real NRdump 26-Window DD-NMSE (Overall + LGU/SKT/KT)...")
    evaluate_nrdump_dd_nmse = _import_nrdump_dd()
    dd_res = evaluate_nrdump_dd_nmse(
        estimators={**dl_estimators, CLS_LS: ls_est},
        nrdump_root=nrdump_root,
        max_captures=args.max_nrdump_captures,
    )
    dd_summary = dd_res.get("summary", {})
    dd_by_op = dd_res.get("by_operator", {})

    del dl_estimators
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Darcet et al. (2024) Region-Split Token L2 Norms + [CLS] Observable Aux Accuracy
    print("\n[Diagnostics] Computing Region-Split Token L2 Norms & [CLS] Aux Metrics...")
    token_norm_rows, raw_norms = _collect_token_norm_diagnostics(
        run_specs_by_name=specs_by_name,
        ckpts_by_name=ckpts_by_name,
        target_names=[s.run_name for s in ordered_specs],
        test_x=test_x_cpu,
        best_patch=BEST_PATCH,
        device=dev,
        batch_size=int(args.batch_size),
    )

    outlier_lookup: dict[tuple[str, str], float] = {
        (str(r["run_name"]), str(r["region"])): float(r["outlier_pct"])
        for r in token_norm_rows
    }

    cls_aux_rows = _evaluate_cls_observable_aux(
        eval_jobs=[
            (spec_l4_cls2_reg4, ckpts_by_name[spec_l4_cls2_reg4.run_name], ("train", "val", "test")),
            (spec_l4_cls5_reg4, ckpts_by_name[spec_l4_cls5_reg4.run_name], ("test",)),
        ],
        splits_data=eval_splits,
        device=dev,
        batch_size=int(args.batch_size),
    )

    # 6. Build unified summary rows
    summary_rows: list[dict[str, Any]] = []
    ordered_entries: list[tuple[str, str, ArchRunSpec | None]] = [
        (s.run_name, s.display_label, s) for s in ordered_specs
    ] + [
        (CLS_LS, CLS_LS, None),
        (CLS_ORACLE, CLS_ORACLE, None),
    ]
    for est_key, disp_name, spec_opt in ordered_entries:
        prof = dl_profiles.get(est_key, {})
        meta = metas_by_name.get(est_key, {})
        dd_rec = dd_summary.get(est_key, {})
        op_rec = dd_by_op.get(est_key, {})
        id_pbch = float(agg_id[est_key]["NMSE_PBCH_dB"])
        ood1_pbch = float(agg_ood1[est_key]["NMSE_PBCH_dB"])
        ood2_pbch = float(agg_ood2[est_key]["NMSE_PBCH_dB"])
        ood3_pbch = float(agg_ood3[est_key]["NMSE_PBCH_dB"])
        summary_rows.append(
            {
                "estimator": est_key,
                "stage": spec_opt.stage if spec_opt else "Classical",
                "display_name": disp_name,
                "short_label": spec_opt.short_label if spec_opt else est_key,
                "patch_size": f"{spec_opt.patch_size[0]}x{spec_opt.patch_size[1]}" if spec_opt else "-",
                "num_layers": spec_opt.num_layers if spec_opt else "-",
                "use_cls_token": spec_opt.use_cls_token if spec_opt else False,
                "num_registers": spec_opt.num_registers if spec_opt else 0,
                "cls_aux_dim": spec_opt.cls_aux_dim if spec_opt else 0,
                "best_epoch": meta.get("best_epoch", ""),
                "best_val_pbch_nmse_db": meta.get("best_val_pbch_nmse_db", float("nan")),
                "params": prof.get("params", ""),
                "mflops": float(prof["flops"]) / 1e6 if "flops" in prof else float("nan"),
                "cpu_latency_ms": prof.get("cpu_latency_ms", float("nan")),
                "gpu_latency_ms": prof.get("gpu_latency_ms", float("nan")),
                "ID_PBCH_NMSE_dB": id_pbch,
                "ID_Full_NMSE_dB": float(agg_id[est_key]["NMSE_Full_dB"]),
                "OOD1_PBCH_NMSE_dB": ood1_pbch,
                "OOD1_Full_NMSE_dB": float(agg_ood1[est_key]["NMSE_Full_dB"]),
                "OOD1_Delta_PBCH_dB": ood1_pbch - id_pbch,
                "OOD2_PBCH_NMSE_dB": ood2_pbch,
                "OOD2_Full_NMSE_dB": float(agg_ood2[est_key]["NMSE_Full_dB"]),
                "OOD2_Delta_PBCH_dB": ood2_pbch - id_pbch,
                "OOD3_PBCH_NMSE_dB": ood3_pbch,
                "OOD3_Full_NMSE_dB": float(agg_ood3[est_key]["NMSE_Full_dB"]),
                "OOD3_Delta_PBCH_dB": ood3_pbch - id_pbch,
                "NRdump_DD_NMSE_dB": dd_rec.get("mean_dd_nmse_db", float("nan")),
                "NRdump_Median_DD_NMSE_dB": dd_rec.get("median_dd_nmse_db", float("nan")),
                "NRdump_EVM_Pct": dd_rec.get("mean_evm_pct", float("nan")),
                "NRdump_CRC_Pass": dd_rec.get("n_crc_pass", ""),
                "NRdump_CRC_Pass_Pct": dd_rec.get("crc_pass_pct", float("nan")),
                "LGU_DD_NMSE_dB": op_rec.get("LGU", {}).get("mean_dd_nmse_db", float("nan")),
                "LGU_EVM_Pct": op_rec.get("LGU", {}).get("mean_evm_pct", float("nan")),
                "SKT_DD_NMSE_dB": op_rec.get("SKT", {}).get("mean_dd_nmse_db", float("nan")),
                "SKT_EVM_Pct": op_rec.get("SKT", {}).get("mean_evm_pct", float("nan")),
                "KT_DD_NMSE_dB": op_rec.get("KT", {}).get("mean_dd_nmse_db", float("nan")),
                "KT_EVM_Pct": op_rec.get("KT", {}).get("mean_evm_pct", float("nan")),
                "Edge_Guard_Outlier_Pct": outlier_lookup.get((est_key, "Edge_Guard_Patches"), float("nan")),
                "Center_Outlier_Pct": outlier_lookup.get((est_key, "Center_Sync_PBCH_Patches"), float("nan")),
            }
        )

    # 7. Write CSVs, Figures, and Markdown Report
    _write_csv(summary_rows, summary_dir / "run07b_followup_summary.csv")
    id_ood_cols = [
        "estimator",
        "stage",
        "display_name",
        "ID_PBCH_NMSE_dB",
        "ID_Full_NMSE_dB",
        "OOD1_PBCH_NMSE_dB",
        "OOD1_Full_NMSE_dB",
        "OOD1_Delta_PBCH_dB",
        "OOD2_PBCH_NMSE_dB",
        "OOD2_Full_NMSE_dB",
        "OOD2_Delta_PBCH_dB",
        "OOD3_PBCH_NMSE_dB",
        "OOD3_Full_NMSE_dB",
        "OOD3_Delta_PBCH_dB",
    ]
    id_ood_rows = [{k: r[k] for k in id_ood_cols} for r in summary_rows]
    _write_csv(id_ood_rows, summary_dir / "run07b_id_ood_nmse.csv", fieldnames=id_ood_cols)
    _write_nrdump_dd_summary_csv(
        dd_res,
        estimator_order=[s.run_name for s in ordered_specs] + [CLS_LS],
        out_path=summary_dir / "run07b_nrdump_dd_summary.csv",
    )
    _write_csv(token_norm_rows, summary_dir / "run07b_token_norm_stats.csv")
    _write_csv(cls_aux_rows, summary_dir / "run07b_cls2_aux_metrics.csv")

    dl_summary_rows = [r for r in summary_rows if r["estimator"] not in (CLS_LS, CLS_ORACLE)]
    _plot_stage_c_comparison(
        dl_rows=dl_summary_rows,
        ls_pbch_db=float(agg_id[CLS_LS]["NMSE_PBCH_dB"]),
        oracle_pbch_db=float(agg_id[CLS_ORACLE]["NMSE_PBCH_dB"]),
        out_path=summary_dir / "fig_run07b_stage_c_comparison.png",
    )
    _plot_attention_and_norms(
        ordered_specs=ordered_specs,
        ckpts_by_name=ckpts_by_name,
        raw_norms=raw_norms,
        test_x=test_x_cpu,
        test_snr_db=test_snr_db_np,
        device=dev,
        out_path=summary_dir / "fig_run07b_attention_and_norms.png",
    )
    _write_followup_report_md(
        summary_rows=summary_rows,
        token_norm_rows=token_norm_rows,
        cls_aux_rows=cls_aux_rows,
        cls2_aux_weight=float(args.cls2_aux_weight),
        out_path=summary_dir / "run07b_report.md",
    )

    print(f"\n[Done] Experiment 07b complete in {time.perf_counter() - t_pipeline:.1f}s -> {summary_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
