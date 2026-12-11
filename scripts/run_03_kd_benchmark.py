"""run_03 Offline Knowledge Distillation (KD) 17-Run Benchmark Orchestrator.

Orchestrates end-to-end Offline KD training, unified synthetic & real NRdump
evaluation, complexity profiling, and report/figure generation into ``results/run_03/``:

  Stage 1: Precompute frozen CE-ViT Teacher cache (``h_t``, ``h_t_phys``, ``f_t``)
           once from ``results/run_02/dmrs398_single_interp3/ce_vit/best.pt`` on
           ``results/run_02/dataset_master.h5`` (train/val splits).
  Stage 2: Train 14 core Student runs (7 Same-Pilot ``398 -> 398 RE`` +
           7 Cross-Pilot ``398 -> 144 RE``) across 3 architectures:
           ``flat_resmlp``, ``patch_mixer``, ``compact_yednn``.
  Stage 3: Select the best Same-Pilot (398 RE) KD Student by Continuous Test
           PBCH NMSE (dB) and run the 3-point Alpha Sensitivity Sweep
           (``alpha in {0.3, 0.5, 0.7}`` -> ``sweep_alpha_0.3/0.5/0.7``).
  Stage 4: Unified Synthetic NMSE evaluation (``eval_bler=False``) for all 17 runs
           + Frozen Teacher ``CE-ViT`` + Classical Baselines (``LS + 2D Interp``,
           ``Practical 2D LMMSE``, ``Empirical Oracle LMMSE`` for 398 & 144 RE) on:
             1) Continuous Test (0~400 Hz, N=2000)
             2) Pedestrian 3 km/h (9.72 Hz, N=1000)
             3) Vehicular 120 km/h (388.89 Hz, N=1000)
  Stage 5: Read-Only USRP B210 ``NRdump`` 26-window evaluation (EVM % + CRC-24C)
           and complexity profiling (Params, FLOPs, GPU/CPU Latency, Compression Ratio).
  Stage 6: Write ``results/run_03/ablation_summary/`` outputs:
           - ``kd_summary.csv``
           - ``kd_alpha_sweep.csv``
           - ``kd_report.md``
           - ``fig_run03_kd_nmse_vs_snr.png``
           - ``fig_run03_pareto_flops_vs_nmse.png``
           - ``fig_run03_alpha_sweep.png``
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import _load_test_samples, build_dl_estimator
from scripts.train_kd import (
    DEFAULT_DATASET_H5,
    DEFAULT_TEACHER_CKPT,
    build_split_feature_tensors,
    precompute_teacher_cache,
    resolve_device,
    train_kd_student,
)
from src.baselines.lmmse import (
    compute_empirical_covariance,
    estimate_lmmse_empirical_oracle,
)
from src.data.channel import ChannelConfig, SionnaSSBChannelGenerator
from src.eval.evaluator import (
    EstimatorFn,
    evaluate_nrdump,
    evaluate_synthetic,
    make_classical_estimators,
)
from src.eval.metrics import profile_model_complexity
from src.models.factory import build_model, count_parameters

RUN03_SEED: int = 20261203
TEACHER_KEY: str = "teacher::ce_vit_398_interp3"


@dataclass(frozen=True)
class KDRunSpec:
    run_name: str
    group: str  # "Same-Pilot (398->398)" | "Cross-Pilot (398->144)" | "Alpha Sweep (398->398)"
    model_name: str
    pilot_mode: str  # "dmrs_pss_sss" | "dmrs_only"
    pilot_tag: str  # "398 RE" | "144 RE"
    kd_mode: str  # "Scratch" | "Response KD" | "Response+Feature KD"
    alpha: float
    beta: float


CORE_14_RUNS: tuple[KDRunSpec, ...] = (
    # Same-Pilot (398 -> 398 RE): 7 runs
    KDRunSpec("sp398_flat_resmlp_scratch", "Same-Pilot (398->398)", "flat_resmlp", "dmrs_pss_sss", "398 RE", "Scratch", 0.0, 0.0),
    KDRunSpec("sp398_flat_resmlp_reskd", "Same-Pilot (398->398)", "flat_resmlp", "dmrs_pss_sss", "398 RE", "Response KD", 0.5, 0.0),
    KDRunSpec("sp398_patch_mixer_scratch", "Same-Pilot (398->398)", "patch_mixer", "dmrs_pss_sss", "398 RE", "Scratch", 0.0, 0.0),
    KDRunSpec("sp398_patch_mixer_reskd", "Same-Pilot (398->398)", "patch_mixer", "dmrs_pss_sss", "398 RE", "Response KD", 0.5, 0.0),
    KDRunSpec("sp398_patch_mixer_resfeakd", "Same-Pilot (398->398)", "patch_mixer", "dmrs_pss_sss", "398 RE", "Response+Feature KD", 0.5, 0.1),
    KDRunSpec("sp398_compact_yednn_scratch", "Same-Pilot (398->398)", "compact_yednn", "dmrs_pss_sss", "398 RE", "Scratch", 0.0, 0.0),
    KDRunSpec("sp398_compact_yednn_reskd", "Same-Pilot (398->398)", "compact_yednn", "dmrs_pss_sss", "398 RE", "Response KD", 0.5, 0.0),
    # Cross-Pilot (398 -> 144 RE): 7 runs
    KDRunSpec("cp144_flat_resmlp_scratch", "Cross-Pilot (398->144)", "flat_resmlp", "dmrs_only", "144 RE", "Scratch", 0.0, 0.0),
    KDRunSpec("cp144_flat_resmlp_reskd", "Cross-Pilot (398->144)", "flat_resmlp", "dmrs_only", "144 RE", "Response KD", 0.5, 0.0),
    KDRunSpec("cp144_patch_mixer_scratch", "Cross-Pilot (398->144)", "patch_mixer", "dmrs_only", "144 RE", "Scratch", 0.0, 0.0),
    KDRunSpec("cp144_patch_mixer_reskd", "Cross-Pilot (398->144)", "patch_mixer", "dmrs_only", "144 RE", "Response KD", 0.5, 0.0),
    KDRunSpec("cp144_patch_mixer_resfeakd", "Cross-Pilot (398->144)", "patch_mixer", "dmrs_only", "144 RE", "Response+Feature KD", 0.5, 0.1),
    KDRunSpec("cp144_compact_yednn_scratch", "Cross-Pilot (398->144)", "compact_yednn", "dmrs_only", "144 RE", "Scratch", 0.0, 0.0),
    KDRunSpec("cp144_compact_yednn_reskd", "Cross-Pilot (398->144)", "compact_yednn", "dmrs_only", "144 RE", "Response KD", 0.5, 0.0),
)

SP_KD_CANDIDATES: tuple[str, ...] = (
    "sp398_flat_resmlp_reskd",
    "sp398_patch_mixer_reskd",
    "sp398_patch_mixer_resfeakd",
    "sp398_compact_yednn_reskd",
)

ALPHA_SWEEP_VALUES: tuple[float, ...] = (0.3, 0.5, 0.7)


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None:
        return "-"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(f):
        return "-"
    return f"{f:.{digits}f}"


def _fmt_signed(val: Any, digits: int = 2) -> str:
    if val is None:
        return "-"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(f):
        return "-"
    return f"{f:+.{digits}f}"


def _fmt_int(val: Any) -> str:
    if val is None or val == "":
        return "-"
    try:
        return f"{int(round(float(val))):,}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_mflops(flops: Any) -> str:
    if flops is None or flops == "":
        return "-"
    try:
        f = float(flops)
    except (TypeError, ValueError):
        return str(flops)
    if not math.isfinite(f):
        return "-"
    return f"{f / 1e6:.2f}"


def _load_dl_model_and_estimator(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, EstimatorFn, dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = str(ckpt["model_name"])
    in_channels = int(ckpt["in_channels"])
    extra_kwargs = dict(ckpt.get("model_kwargs", {}))
    pilot_mode_ckpt = str(ckpt.get("pilot_mode", "dmrs_pss_sss"))
    if model_name == "flat_resmlp" and "num_pilots" not in extra_kwargs:
        from src.features.pilots import num_pilots_for_mode
        extra_kwargs["num_pilots"] = num_pilots_for_mode(pilot_mode_ckpt)

    model = build_model(model_name, in_channels=in_channels, **extra_kwargs).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    est_fn = build_dl_estimator(
        model=model,
        device=device,
        pilot_mode=str(ckpt.get("pilot_mode", "dmrs_pss_sss")),
        temporal_mode=str(ckpt.get("temporal_mode", "single_ssb")),
        norm_mode=str(ckpt.get("norm_mode", "rms_only")),
        include_conjugate_diff=bool(ckpt.get("include_conjugate_diff", False)),
        target_burst_idx=int(ckpt.get("target_burst_idx", -1)),
        in_channels=in_channels,
        input_repr=str(ckpt.get("input_repr", "interp_mask_3ch")),
    )
    info = {
        "model_name": model_name,
        "in_channels": in_channels,
        "params": count_parameters(model),
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_nmse_db": ckpt.get("best_val_nmse_db"),
    }
    return model, est_fn, info


def _profile_model_both_devices(
    model: torch.nn.Module,
    in_channels: int,
    eval_device: torch.device,
) -> dict[str, int | float]:
    """Profile Params, MACs, FLOPs, CPU latency (ms), and GPU latency (ms)."""
    if hasattr(model, "num_pilots") and model.__class__.__name__ == "FlatResMLPStudent":
        input_shape: tuple[int, ...] = (1, 2 * int(getattr(model, "num_pilots")))
    else:
        input_shape = (1, in_channels, 240, 4)
    cpu_prof = profile_model_complexity(
        model=model,
        input_shape=input_shape,
        device="cpu",
        warmup=5,
        runs=30,
    )
    gpu_latency_ms = float("nan")
    if torch.cuda.is_available():
        gpu_prof = profile_model_complexity(
            model=model,
            input_shape=input_shape,
            device="cuda",
            warmup=10,
            runs=50,
        )
        gpu_latency_ms = float(gpu_prof["latency_ms"])

    model.to(eval_device)
    model.eval()
    return {
        "params": int(cpu_prof["params"]),
        "macs": int(cpu_prof["macs"]),
        "flops": int(cpu_prof["flops"]),
        "cpu_latency_ms": float(cpu_prof["latency_ms"]),
        "gpu_latency_ms": gpu_latency_ms,
    }


def _aggregate_nmse_by_estimator(
    trial_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in trial_rows:
        grouped[str(row["estimator"])].append(row)

    out: dict[str, dict[str, float | int]] = {}
    for est_name, rows in grouped.items():
        pbch_dbs = [
            float(r["nmse_pbch_db"])
            for r in rows
            if math.isfinite(float(r["nmse_pbch_db"]))
        ]
        full_dbs = [
            float(r["nmse_full_db"])
            for r in rows
            if math.isfinite(float(r["nmse_full_db"]))
        ]
        out[est_name] = {
            "N_Trials": len(rows),
            "NMSE_PBCH_dB": float(np.mean(pbch_dbs)) if pbch_dbs else float("nan"),
            "NMSE_Full_dB": float(np.mean(full_dbs)) if full_dbs else float("nan"),
        }
    return out


def _aggregate_nrdump_raw(
    raw_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        grouped[str(row["estimator"])].append(row)

    out: dict[str, dict[str, Any]] = {}
    for est_name, rows in grouped.items():
        n_win = len(rows)
        det = [r for r in rows if bool(r.get("detected", False))]
        n_det = len(det)
        n_pass = sum(1 for r in det if bool(r.get("crc_ok", False)))
        evms = [
            float(r["evm_percent"])
            for r in det
            if r.get("evm_percent") is not None and math.isfinite(float(r["evm_percent"]))
        ]
        out[est_name] = {
            "N_Windows": n_win,
            "N_Detected": n_det,
            "N_CRC_Pass": n_pass,
            "CRC_Pass_Pct": 100.0 * n_pass / n_win if n_win else float("nan"),
            "CRC_Pass_Cond_Pct": 100.0 * n_pass / n_det if n_det else float("nan"),
            "EVM_Pct": float(np.mean(evms)) if evms else float("nan"),
        }
    return out


def _build_empirical_cov_banks(master_h5: Path) -> dict[str, dict[str, np.ndarray]]:
    """Build strictly leak-free empirical covariance banks matching run_02_tn_benchmark.py."""
    print("Building leak-free Empirical Oracle LMMSE covariance banks...")
    t_cov = time.perf_counter()
    cov_banks: dict[str, dict[str, np.ndarray]] = {
        "continuous": {},
        "ped_3kmh": {},
        "veh_120kmh": {},
    }

    with h5py.File(master_h5, "r") as h5f:
        splits_m = np.array(
            [
                s.decode("utf-8") if isinstance(s, (bytes, np.bytes_)) else str(s)
                for s in h5f["split"][:]
            ]
        )
        train_mask = splits_m == "train"
        h_train = np.asarray(h5f["h_true"][train_mask], dtype=np.complex128)
        ch_train = np.array(
            [
                s.decode("utf-8") if isinstance(s, (bytes, np.bytes_)) else str(s)
                for s in h5f["channel_model"][train_mask]
            ]
        )
    cov_banks["continuous"]["__all__"] = compute_empirical_covariance(h_train)
    for cm in np.unique(ch_train):
        cov_banks["continuous"][str(cm)] = compute_empirical_covariance(
            h_train[ch_train == cm]
        )

    cal_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    for skey, dop_hz, cal_seed in [
        ("ped_3kmh", 9.72, 20261291),
        ("veh_120kmh", 388.89, 20261292),
    ]:
        all_h_cal = []
        for m_idx, cm in enumerate(("TDL-C", "CDL-C")):
            cal_cfg = ChannelConfig(
                models=(cm,),
                snr_db_range=(0.0, 0.0),
                delay_spread_ns_range=(300.0, 300.0),
                doppler_hz_range=(dop_hz, dop_hz),
                num_bursts=2,
                t_ssb_ms=20.0,
                rf_impairments=False,
                device=cal_dev,
                seed=cal_seed + m_idx * 100,
            )
            cal_gen = SionnaSSBChannelGenerator(config=cal_cfg)
            cal_samples = cal_gen.generate_batch(num_realizations=1000, batch_size=256)
            h_cm = np.stack([s.h_true for s in cal_samples], axis=0)
            cov_banks[skey][cm] = compute_empirical_covariance(h_cm)
            all_h_cal.append(h_cm)
        cov_banks[skey]["__all__"] = compute_empirical_covariance(
            np.concatenate(all_h_cal, axis=0)
        )

    print(f"  Empirical covariance banks ready in {time.perf_counter() - t_cov:.2f}s")
    return cov_banks


def _plot_kd_nmse_vs_snr(
    trials_by_slice: Mapping[str, Sequence[Mapping[str, Any]]],
    best_sp_kd_key: str,
    best_cp_kd_key: str,
    out_path: Path,
) -> None:
    """3-panel SNR curve: Continuous / Ped 3 km/h / Veh 120 km/h."""
    panel_specs = [
        ("continuous", "Continuous Test (0~400 Hz, N=2000)"),
        ("ped_3kmh", "Pedestrian 3 km/h (9.72 Hz, N=1000)"),
        ("veh_120kmh", "Vehicular 120 km/h (388.89 Hz, N=1000)"),
    ]
    curve_specs = [
        ("LS + 2D Interp (398 RE)", "LS + Interp (398 RE, Upper)", "--", None, "#6B7280"),
        (TEACHER_KEY, "Teacher CE-ViT (398 RE)", "-", "o", "#1F77B4"),
        (best_sp_kd_key, f"Best Same-Pilot KD ({best_sp_kd_key})", "-", "s", "#E45756"),
        (best_cp_kd_key, f"Best Cross-Pilot KD ({best_cp_kd_key})", "-", "^", "#FF7F0E"),
        ("Practical 2D LMMSE (398 RE)", "Practical LMMSE (398 RE)", "-.", None, "#8C564B"),
        ("Practical 2D LMMSE (144 RE)", "Practical LMMSE (144 RE)", "-.", None, "#9467BD"),
        ("Empirical Oracle LMMSE (398 RE)", "Empirical Oracle LMMSE (398 RE, Lower)", ":", None, "#111827"),
    ]

    bin_edges = np.arange(-15.0, 25.1, 5.0)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    fig = Figure(figsize=(16.0, 5.2))
    FigureCanvasAgg(fig)

    for p_idx, (slice_key, title) in enumerate(panel_specs, 1):
        ax = fig.add_subplot(1, 3, p_idx)
        rows = trials_by_slice[slice_key]
        by_est: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for r in rows:
            by_est[str(r["estimator"])].append(
                (float(r["snr_db"]), float(r["nmse_pbch_db"]))
            )

        plotted: dict[str, tuple[list[float], list[float]]] = {}
        for est_key, label, ls, marker, color in curve_specs:
            pts = by_est.get(est_key, [])
            if not pts:
                continue
            snrs = np.array([p[0] for p in pts], dtype=np.float64)
            nmses = np.array([p[1] for p in pts], dtype=np.float64)
            xs: list[float] = []
            ys: list[float] = []
            for b_i in range(len(bin_centers)):
                lo, hi = bin_edges[b_i], bin_edges[b_i + 1]
                mask = (
                    (snrs >= lo) & (snrs <= hi)
                    if b_i == len(bin_centers) - 1
                    else (snrs >= lo) & (snrs < hi)
                )
                if np.any(mask):
                    xs.append(float(bin_centers[b_i]))
                    ys.append(float(np.mean(nmses[mask])))
            plotted[est_key] = (xs, ys)
            lw = 1.9 if est_key in ("LS + 2D Interp (398 RE)", "Empirical Oracle LMMSE (398 RE)", TEACHER_KEY) else 1.5
            ax.plot(
                xs,
                ys,
                linestyle=ls,
                marker=marker,
                color=color,
                markersize=4.5,
                linewidth=lw,
                label=label,
            )

        if "LS + 2D Interp (398 RE)" in plotted and "Empirical Oracle LMMSE (398 RE)" in plotted:
            xs_u, ys_u = plotted["LS + 2D Interp (398 RE)"]
            xs_l, ys_l = plotted["Empirical Oracle LMMSE (398 RE)"]
            if xs_u == xs_l:
                ax.fill_between(xs_u, ys_l, ys_u, color="#9CA3AF", alpha=0.10, zorder=0)

        ax.set_title(title, fontsize=10)
        ax.set_xlabel("SNR (dB)")
        if p_idx == 1:
            ax.set_ylabel("PBCH NMSE (dB) [Lower is Better]")
        ax.grid(True, linestyle="--", alpha=0.45)
        if p_idx == 3:
            ax.legend(loc="upper right", fontsize=7.0)

    fig.suptitle("run_03 Offline KD: PBCH NMSE vs. SNR (5 dB Bins)", fontsize=12, y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_pareto_flops_vs_nmse(
    cont_summary: Mapping[str, Mapping[str, Any]],
    complexity_map: Mapping[str, Mapping[str, Any]],
    out_path: Path,
) -> None:
    """FLOPs (log scale) vs Continuous Test PBCH NMSE scatter plot."""
    fig = Figure(figsize=(10.5, 6.0))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    # Teacher point
    t_flops = float(complexity_map[TEACHER_KEY]["flops"]) / 1e6
    t_nmse = float(cont_summary[TEACHER_KEY]["NMSE_PBCH_dB"])
    ax.scatter(
        [t_flops],
        [t_nmse],
        marker="*",
        s=260,
        color="#111827",
        zorder=6,
        label="Teacher CE-ViT (398 RE)",
    )
    ax.annotate(
        f"CE-ViT Teacher\n({t_flops:.1f} MFLOPs, {t_nmse:.2f} dB)",
        xy=(t_flops, t_nmse),
        xytext=(-12, 10),
        textcoords="offset points",
        ha="right",
        fontsize=8.5,
        fontweight="bold",
        color="#111827",
    )

    # Same-Pilot & Cross-Pilot Students
    style_map = {
        ("Same-Pilot (398->398)", "Scratch"): ("o", "#93C5FD", "#1D4ED8", "Same-Pilot 398 Scratch"),
        ("Same-Pilot (398->398)", "KD"): ("o", "#EF4444", "#991B1B", "Same-Pilot 398 KD"),
        ("Cross-Pilot (398->144)", "Scratch"): ("^", "#FDE68A", "#B45309", "Cross-Pilot 144 Scratch"),
        ("Cross-Pilot (398->144)", "KD"): ("^", "#10B981", "#065F46", "Cross-Pilot 144 KD"),
    }
    plotted_labels: set[str] = set()

    for spec in CORE_14_RUNS:
        key = spec.run_name
        flops_m = float(complexity_map[key]["flops"]) / 1e6
        nmse = float(cont_summary[key]["NMSE_PBCH_dB"])
        bucket = "Scratch" if spec.kd_mode == "Scratch" else "KD"
        marker, face, edge, legend_label = style_map[(spec.group, bucket)]
        lbl = legend_label if legend_label not in plotted_labels else None
        plotted_labels.add(legend_label)
        ax.scatter(
            [flops_m],
            [nmse],
            marker=marker,
            s=85 if bucket == "KD" else 65,
            facecolor=face,
            edgecolor=edge,
            linewidth=1.3,
            zorder=5 if bucket == "KD" else 4,
            label=lbl,
        )
        short = key.replace("sp398_", "398:").replace("cp144_", "144:")
        ax.annotate(
            short,
            xy=(flops_m, nmse),
            xytext=(5, 4 if bucket == "Scratch" else -10),
            textcoords="offset points",
            fontsize=7.0,
            color="#374151",
        )

    # Reference classical LMMSE lines
    for b_key, color, ls in [
        ("Practical 2D LMMSE (398 RE)", "#8C564B", "--"),
        ("Empirical Oracle LMMSE (398 RE)", "#2CA02C", ":"),
    ]:
        if b_key in cont_summary:
            v = float(cont_summary[b_key]["NMSE_PBCH_dB"])
            ax.axhline(v, color=color, linestyle=ls, linewidth=1.3, label=f"{b_key} ({v:.2f} dB)")

    ax.set_xscale("log")
    ax.set_xlabel("Forward Compute per SSB (MFLOPs, log scale)")
    ax.set_ylabel("Continuous Test (0~400 Hz) PBCH NMSE (dB) [Lower is Better]")
    ax.set_title("run_03 Pareto Frontier: Compute (MFLOPs) vs. PBCH Channel Estimation NMSE")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_alpha_sweep(
    sweep_specs: Sequence[KDRunSpec],
    summary_by_slice: Mapping[str, Mapping[str, Mapping[str, Any]]],
    best_sp_scratch_key: str,
    out_path: Path,
) -> None:
    """Alpha sensitivity plot for alpha in {0.3, 0.5, 0.7}."""
    alphas = [s.alpha for s in sweep_specs]
    cont_vals = [float(summary_by_slice["continuous"][s.run_name]["NMSE_PBCH_dB"]) for s in sweep_specs]
    ped_vals = [float(summary_by_slice["ped_3kmh"][s.run_name]["NMSE_PBCH_dB"]) for s in sweep_specs]
    veh_vals = [float(summary_by_slice["veh_120kmh"][s.run_name]["NMSE_PBCH_dB"]) for s in sweep_specs]

    fig = Figure(figsize=(8.8, 5.2))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    ax.plot(alphas, cont_vals, "-o", color="#1F77B4", linewidth=2.0, markersize=7, label="Continuous 0~400 Hz (N=2000)")
    ax.plot(alphas, ped_vals, "-s", color="#2CA02C", linewidth=2.0, markersize=7, label="Pedestrian 3 km/h (N=1000)")
    ax.plot(alphas, veh_vals, "-^", color="#E45756", linewidth=2.0, markersize=7, label="Vehicular 120 km/h (N=1000)")

    # Reference lines on Continuous Test
    t_cont = float(summary_by_slice["continuous"][TEACHER_KEY]["NMSE_PBCH_dB"])
    ax.axhline(t_cont, color="#111827", linestyle=":", linewidth=1.4, label=f"Teacher CE-ViT Cont ({t_cont:.2f} dB)")
    if best_sp_scratch_key in summary_by_slice["continuous"]:
        s_cont = float(summary_by_slice["continuous"][best_sp_scratch_key]["NMSE_PBCH_dB"])
        ax.axhline(s_cont, color="#6B7280", linestyle="--", linewidth=1.4, label=f"Scratch (alpha=0.0) Cont ({s_cont:.2f} dB)")

    for x_val, y_val in zip(alphas, cont_vals):
        ax.annotate(
            f"{y_val:.2f} dB",
            xy=(x_val, y_val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1F77B4",
        )

    ax.set_xticks(alphas)
    ax.set_xticklabels([f"{a:.1f}" for a in alphas])
    ax.set_xlabel("Response KD Weight α")
    ax.set_ylabel("PBCH NMSE (dB) [Lower is Better]")
    model_lbl = sweep_specs[0].model_name if sweep_specs else "Student"
    beta_lbl = sweep_specs[0].beta if sweep_specs else 0.0
    ax.set_title(f"run_03 Alpha Sensitivity Sweep ({model_lbl}, 398 RE, β={beta_lbl})")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="best", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute full run_03 Offline Knowledge Distillation 17-run benchmark."
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Skip training for runs where best.pt and train_history.csv already exist.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs per Student run.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--seed", type=int, default=RUN03_SEED, help="Random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: 'auto', 'cuda:0', or 'cpu'.",
    )
    parser.add_argument(
        "--teacher-ckpt",
        type=str,
        default=DEFAULT_TEACHER_CKPT,
        help="Frozen Teacher CE-ViT checkpoint path.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results/run_03",
        help="Root output directory for run_03 checkpoints and ablation_summary/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    dev = resolve_device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    run03_dir = Path(args.out_dir)
    if not run03_dir.is_absolute():
        run03_dir = REPO_ROOT / run03_dir
    summary_dir = run03_dir / "ablation_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    teacher_ckpt = Path(args.teacher_ckpt)
    if not teacher_ckpt.is_absolute():
        teacher_ckpt = REPO_ROOT / teacher_ckpt
    if not teacher_ckpt.is_file():
        raise FileNotFoundError(f"Teacher checkpoint not found: {teacher_ckpt}")

    master_h5 = REPO_ROOT / DEFAULT_DATASET_H5
    ped_h5 = REPO_ROOT / "results" / "run_02" / "test_slice_ped_3kmh.h5"
    veh_h5 = REPO_ROOT / "results" / "run_02" / "test_slice_veh_120kmh.h5"
    for p in (master_h5, ped_h5, veh_h5):
        if not p.is_file():
            raise FileNotFoundError(f"Required run_02 HDF5 dataset not found: {p}")

    # Lazy caches (only computed when at least one non-resumed run requires them)
    teacher_cache: dict[str, dict[str, torch.Tensor]] | None = None
    student_caches: dict[str, dict[str, dict[str, torch.Tensor]]] = {}

    def _get_teacher_cache() -> dict[str, dict[str, torch.Tensor]]:
        nonlocal teacher_cache
        if teacher_cache is None:
            print("\n=== Stage 1: Precompute Frozen CE-ViT Teacher Cache ===")
            teacher_cache = precompute_teacher_cache(
                teacher_ckpt_path=teacher_ckpt,
                h5_path=master_h5,
                splits=("train", "val"),
                batch_size=256,
                device=dev,
            )
        return teacher_cache

    def _get_student_cache(pilot_mode: str) -> dict[str, dict[str, torch.Tensor]]:
        if pilot_mode not in student_caches:
            t_sc = time.perf_counter()
            print(f"[Student Feature Cache] Precomputing '{pilot_mode}' (interp_mask_3ch, rms_only) for train/val...")
            student_caches[pilot_mode] = {
                "train": build_split_feature_tensors(
                    h5_path=master_h5,
                    split="train",
                    pilot_mode=pilot_mode,
                    input_repr="interp_mask_3ch",
                    norm_mode="rms_only",
                    target_burst_idx=-1,
                ),
                "val": build_split_feature_tensors(
                    h5_path=master_h5,
                    split="val",
                    pilot_mode=pilot_mode,
                    input_repr="interp_mask_3ch",
                    norm_mode="rms_only",
                    target_burst_idx=-1,
                ),
            }
            print(f"[Student Feature Cache] '{pilot_mode}' ready in {time.perf_counter() - t_sc:.2f}s")
        return student_caches[pilot_mode]

    # ------------------------------------------------------------------
    # Stage 2: Train 14 core Student runs (7 Same-Pilot + 7 Cross-Pilot)
    # ------------------------------------------------------------------
    print("\n=== Stage 2: Train 14 Core Student Runs (7 Same-Pilot 398 + 7 Cross-Pilot 144) ===")
    train_meta: dict[str, dict[str, Any]] = {}
    ckpt_paths: dict[str, Path] = {}

    for idx, spec in enumerate(CORE_14_RUNS, 1):
        run_out = run03_dir / spec.run_name
        best_pt = run_out / "best.pt"
        hist_csv = run_out / "train_history.csv"
        ckpt_paths[spec.run_name] = best_pt

        needs_run = not (args.resume and best_pt.is_file() and hist_csv.is_file())
        t_cache = _get_teacher_cache() if (needs_run and (spec.alpha > 0.0 or spec.beta > 0.0)) else None
        s_cache = _get_student_cache(spec.pilot_mode) if needs_run else None

        print(f"\n--- [{idx}/14] {spec.run_name} ({spec.group}, {spec.kd_mode}) ---")
        meta = train_kd_student(
            model_name=spec.model_name,
            out_dir=run_out,
            h5_path=master_h5,
            teacher_ckpt=teacher_ckpt,
            teacher_cache=t_cache,
            student_feature_cache=s_cache,
            pilot_mode=spec.pilot_mode,
            input_repr="interp_mask_3ch",
            norm_mode="rms_only",
            alpha=spec.alpha,
            beta=spec.beta,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            device=dev,
            resume=args.resume,
            run_name=spec.run_name,
        )
        train_meta[spec.run_name] = meta

    # ------------------------------------------------------------------
    # Stage 3: Select Best Same-Pilot KD Student & Run Alpha Sweep (3 runs)
    # ------------------------------------------------------------------
    print("\n=== Stage 3: Select Best Same-Pilot KD Student & Run Alpha Sensitivity Sweep ===")
    cont_samples = _load_test_samples(master_h5, max_test_samples=None)
    sp_kd_estimators: dict[str, EstimatorFn] = {}
    for cand_key in SP_KD_CANDIDATES:
        _m, est_fn, _info = _load_dl_model_and_estimator(ckpt_paths[cand_key], device=dev)
        sp_kd_estimators[cand_key] = est_fn

    cand_trials, _ = evaluate_synthetic(
        samples=cont_samples,
        estimators=sp_kd_estimators,
        out_dir=summary_dir / "_tmp_sp_kd_select",
        eval_bler=False,
    )
    cand_agg = _aggregate_nmse_by_estimator(cand_trials)
    best_sp_kd_key = min(
        SP_KD_CANDIDATES,
        key=lambda k: float(cand_agg[k]["NMSE_PBCH_dB"]),
    )
    best_sp_kd_spec = next(s for s in CORE_14_RUNS if s.run_name == best_sp_kd_key)
    print(
        f"Selected Best Same-Pilot KD Student for Alpha Sweep: {best_sp_kd_key} "
        f"(model={best_sp_kd_spec.model_name}, beta={best_sp_kd_spec.beta}, "
        f"Cont PBCH NMSE={cand_agg[best_sp_kd_key]['NMSE_PBCH_dB']:.3f} dB)"
    )

    sweep_specs: list[KDRunSpec] = []
    for sw_idx, alpha_val in enumerate(ALPHA_SWEEP_VALUES, 15):
        sw_name = f"sweep_alpha_{alpha_val:.1f}"
        sw_spec = KDRunSpec(
            run_name=sw_name,
            group="Alpha Sweep (398->398)",
            model_name=best_sp_kd_spec.model_name,
            pilot_mode="dmrs_pss_sss",
            pilot_tag="398 RE",
            kd_mode=best_sp_kd_spec.kd_mode,
            alpha=float(alpha_val),
            beta=float(best_sp_kd_spec.beta),
        )
        sweep_specs.append(sw_spec)
        sw_out = run03_dir / sw_name
        sw_best_pt = sw_out / "best.pt"
        sw_hist_csv = sw_out / "train_history.csv"
        ckpt_paths[sw_name] = sw_best_pt

        print(f"\n--- [{sw_idx}/17] {sw_name} (model={sw_spec.model_name}, alpha={alpha_val}, beta={sw_spec.beta}) ---")

        # Reuse exact alpha=0.5 checkpoint from winning Same-Pilot KD run (identical seed & hyperparams)
        if (
            abs(alpha_val - best_sp_kd_spec.alpha) < 1e-9
            and not (args.resume and sw_best_pt.is_file() and sw_hist_csv.is_file())
            and ckpt_paths[best_sp_kd_key].is_file()
        ):
            sw_out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt_paths[best_sp_kd_key], sw_best_pt)
            src_hist = run03_dir / best_sp_kd_key / "train_history.csv"
            if src_hist.is_file():
                shutil.copy2(src_hist, sw_hist_csv)
            copied_meta = dict(train_meta[best_sp_kd_key])
            copied_meta["run_name"] = sw_name
            copied_meta["best_ckpt"] = str(sw_best_pt)
            copied_meta["reused_from"] = best_sp_kd_key
            with (sw_out / "kd_meta.json").open("w", encoding="utf-8") as fh:
                json.dump(copied_meta, fh, indent=2)
            train_meta[sw_name] = copied_meta
            print(f"[Reuse] Copied identical alpha=0.5 artifacts from {best_sp_kd_key} -> {sw_out}")
            continue

        needs_run = not (args.resume and sw_best_pt.is_file() and sw_hist_csv.is_file())
        t_cache = _get_teacher_cache() if needs_run else None
        s_cache = _get_student_cache("dmrs_pss_sss") if needs_run else None

        meta = train_kd_student(
            model_name=sw_spec.model_name,
            out_dir=sw_out,
            h5_path=master_h5,
            teacher_ckpt=teacher_ckpt,
            teacher_cache=t_cache,
            student_feature_cache=s_cache,
            pilot_mode="dmrs_pss_sss",
            input_repr="interp_mask_3ch",
            norm_mode="rms_only",
            alpha=float(alpha_val),
            beta=float(sw_spec.beta),
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            device=dev,
            resume=args.resume,
            run_name=sw_name,
        )
        train_meta[sw_name] = meta

    # Free training caches before unified evaluation
    teacher_cache = None
    student_caches.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_17_specs: list[KDRunSpec] = list(CORE_14_RUNS) + sweep_specs

    # ------------------------------------------------------------------
    # Stage 4: Unified Synthetic NMSE Evaluation + Complexity Profiling
    # ------------------------------------------------------------------
    print("\n=== Stage 4: Unified Synthetic NMSE Evaluation & Complexity Profiling ===")
    estimators: dict[str, EstimatorFn] = {}
    model_meta: dict[str, dict[str, Any]] = {}
    complexity_map: dict[str, dict[str, Any]] = {}

    # Frozen Teacher CE-ViT
    t_model, t_est_fn, t_info = _load_dl_model_and_estimator(teacher_ckpt, device=dev)
    estimators[TEACHER_KEY] = t_est_fn
    t_prof = _profile_model_both_devices(t_model, in_channels=int(t_info["in_channels"]), eval_device=dev)
    complexity_map[TEACHER_KEY] = t_prof
    teacher_params = max(int(t_prof["params"]), 1)
    teacher_flops = max(int(t_prof["flops"]), 1)
    model_meta[TEACHER_KEY] = {
        "group": "Teacher (Frozen)",
        "model_name": "ce_vit",
        "pilot": "398 RE",
        "kd_mode": "Teacher",
        "alpha": None,
        "beta": None,
        "best_epoch": t_info["best_epoch"],
        "best_val_nmse_db": t_info["best_val_nmse_db"],
        "train_time_sec": None,
    }

    # All 17 Student runs
    for spec in all_17_specs:
        s_model, s_est_fn, s_info = _load_dl_model_and_estimator(ckpt_paths[spec.run_name], device=dev)
        estimators[spec.run_name] = s_est_fn
        s_prof = _profile_model_both_devices(s_model, in_channels=int(s_info["in_channels"]), eval_device=dev)
        complexity_map[spec.run_name] = s_prof
        tm = train_meta.get(spec.run_name, {})
        model_meta[spec.run_name] = {
            "group": spec.group,
            "model_name": spec.model_name,
            "pilot": spec.pilot_tag,
            "kd_mode": spec.kd_mode,
            "alpha": spec.alpha,
            "beta": spec.beta,
            "best_epoch": s_info["best_epoch"],
            "best_val_nmse_db": s_info["best_val_nmse_db"],
            "train_time_sec": tm.get("train_time_sec"),
        }

    # Classical baselines (398 RE and 144 RE)
    cls_398 = make_classical_estimators(pilot_mode="dmrs_pss_sss", include_oracle=False)
    cls_144 = make_classical_estimators(pilot_mode="dmrs_only", include_oracle=False)
    cov_banks = _build_empirical_cov_banks(master_h5)

    def _make_emp_oracle(slice_key_ref: str, pilot_mode: str) -> EstimatorFn:
        bank = cov_banks[slice_key_ref]

        def _fn(rx_grid: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
            cm = str(meta.get("channel_model", "__all__"))
            cov = bank.get(cm, bank["__all__"])
            return estimate_lmmse_empirical_oracle(
                rx_grid=rx_grid,
                pci=int(meta["pci"]),
                ssb_index=int(meta["ssb_index"]),
                cov_full=cov,
                noise_var=float(meta["nv_true"]),
                pilot_mode=pilot_mode,
            )

        return _fn

    classical_specs = [
        ("LS + 2D Interp (398 RE)", "398 RE", cls_398["LS + 2D Interp"]),
        ("Practical 2D LMMSE (398 RE)", "398 RE", cls_398["Practical 2D LMMSE"]),
        ("Empirical Oracle LMMSE (398 RE)", "398 RE", None),
        ("LS + 2D Interp (144 RE)", "144 RE", cls_144["LS + 2D Interp"]),
        ("Practical 2D LMMSE (144 RE)", "144 RE", cls_144["Practical 2D LMMSE"]),
        ("Empirical Oracle LMMSE (144 RE)", "144 RE", None),
    ]
    for c_name, pilot_tag, c_fn in classical_specs:
        if c_fn is not None:
            estimators[c_name] = c_fn
        model_meta[c_name] = {
            "group": "Classical",
            "model_name": c_name,
            "pilot": pilot_tag,
            "kd_mode": "Classical",
            "alpha": None,
            "beta": None,
            "best_epoch": None,
            "best_val_nmse_db": None,
            "train_time_sec": None,
        }

    test_sets = [
        ("continuous", "Continuous Test (0~400 Hz)", master_h5, cont_samples),
        ("ped_3kmh", "Pedestrian 3 km/h (9.72 Hz)", ped_h5, None),
        ("veh_120kmh", "Vehicular 120 km/h (388.89 Hz)", veh_h5, None),
    ]

    trials_by_slice: dict[str, list[dict[str, Any]]] = {}
    summary_by_slice: dict[str, dict[str, dict[str, float | int]]] = {}

    for slice_key, slice_label, h5_path, preloaded in test_sets:
        t_ev = time.perf_counter()
        samples = preloaded if preloaded is not None else _load_test_samples(h5_path, max_test_samples=None)
        slice_estimators = dict(estimators)
        slice_estimators["Empirical Oracle LMMSE (398 RE)"] = _make_emp_oracle(slice_key, "dmrs_pss_sss")
        slice_estimators["Empirical Oracle LMMSE (144 RE)"] = _make_emp_oracle(slice_key, "dmrs_only")
        print(f"Evaluating {len(slice_estimators)} estimators on {slice_label} (N={len(samples)})...")
        trial_rows, _ = evaluate_synthetic(
            samples=samples,
            estimators=slice_estimators,
            out_dir=summary_dir / f"eval_{slice_key}",
            eval_bler=False,
        )
        trials_by_slice[slice_key] = trial_rows
        summary_by_slice[slice_key] = _aggregate_nmse_by_estimator(trial_rows)
        print(f"  Completed {slice_label} in {time.perf_counter() - t_ev:.1f}s")

    # ------------------------------------------------------------------
    # Stage 5: Real NRdump 26-Window Read-Only Evaluation
    # ------------------------------------------------------------------
    print("\n=== Stage 5: Real NRdump 26-Window Read-Only Evaluation (EVM % + CRC-24C) ===")
    t_nr = time.perf_counter()
    nrdump_estimators: dict[str, EstimatorFn] = {TEACHER_KEY: estimators[TEACHER_KEY]}
    for spec in all_17_specs:
        nrdump_estimators[spec.run_name] = estimators[spec.run_name]
    nrdump_estimators["Practical 2D LMMSE (398 RE)"] = cls_398["Practical 2D LMMSE"]
    nrdump_estimators["Practical 2D LMMSE (144 RE)"] = cls_144["Practical 2D LMMSE"]

    raw_rows, _ = evaluate_nrdump(
        nrdump_root=REPO_ROOT / "NRdump",
        estimators=nrdump_estimators,
        snr_grid_db=None,
        out_dir=summary_dir / "nrdump_raw",
        seed=args.seed,
    )
    nrdump_agg = _aggregate_nrdump_raw(raw_rows)
    print(f"Completed Real NRdump raw 26-window eval in {time.perf_counter() - t_nr:.1f}s")

    # ------------------------------------------------------------------
    # Stage 6: CSVs, Plots, and Comprehensive Markdown Report
    # ------------------------------------------------------------------
    print("\n=== Stage 6: Generate CSVs, Markdown Report, and Plots ===")
    ordered_keys: list[str] = (
        [TEACHER_KEY]
        + [s.run_name for s in all_17_specs]
        + [c[0] for c in classical_specs]
    )

    def _build_summary_row(key: str) -> dict[str, Any]:
        meta = model_meta[key]
        prof = complexity_map.get(key)
        c_agg = summary_by_slice["continuous"][key]
        p_agg = summary_by_slice["ped_3kmh"][key]
        v_agg = summary_by_slice["veh_120kmh"][key]
        nr = nrdump_agg.get(key)
        params = prof["params"] if prof else None
        flops = prof["flops"] if prof else None
        p_comp = (teacher_params / params) if params else None
        f_comp = (teacher_flops / flops) if flops else None
        return {
            "Estimator": key,
            "Group": meta["group"],
            "Model": meta["model_name"],
            "Pilot": meta["pilot"],
            "KD_Mode": meta["kd_mode"],
            "Alpha": _fmt(meta["alpha"], 2) if meta["alpha"] is not None else "",
            "Beta": _fmt(meta["beta"], 2) if meta["beta"] is not None else "",
            "Params": params if params is not None else "",
            "FLOPs": flops if flops is not None else "",
            "MFLOPs": _fmt_mflops(flops) if flops is not None else "",
            "Param_Compression_x": _fmt(p_comp, 2) if p_comp is not None else "",
            "FLOPs_Compression_x": _fmt(f_comp, 2) if f_comp is not None else "",
            "GPU_Latency_ms": _fmt(prof["gpu_latency_ms"], 3) if prof else "",
            "CPU_Latency_ms": _fmt(prof["cpu_latency_ms"], 3) if prof else "",
            "Best_Epoch": meta["best_epoch"] if meta["best_epoch"] is not None else "",
            "Val_PBCH_NMSE_dB": _fmt(meta["best_val_nmse_db"], 3),
            "Cont_0_400Hz_NMSE_PBCH_dB": _fmt(c_agg["NMSE_PBCH_dB"], 3),
            "Cont_0_400Hz_NMSE_Full_dB": _fmt(c_agg["NMSE_Full_dB"], 3),
            "Ped_3kmh_NMSE_PBCH_dB": _fmt(p_agg["NMSE_PBCH_dB"], 3),
            "Ped_3kmh_NMSE_Full_dB": _fmt(p_agg["NMSE_Full_dB"], 3),
            "Veh_120kmh_NMSE_PBCH_dB": _fmt(v_agg["NMSE_PBCH_dB"], 3),
            "Veh_120kmh_NMSE_Full_dB": _fmt(v_agg["NMSE_Full_dB"], 3),
            "NRdump_N_Windows": nr["N_Windows"] if nr else "",
            "NRdump_N_CRC_Pass": nr["N_CRC_Pass"] if nr else "",
            "NRdump_CRC_Pass_Pct": _fmt(nr["CRC_Pass_Pct"], 2) if nr else "",
            "NRdump_EVM_Pct": _fmt(nr["EVM_Pct"], 2) if nr else "",
            "Train_Time_s": _fmt(meta["train_time_sec"], 1) if meta["train_time_sec"] is not None else "",
        }

    # 1. kd_summary.csv
    summary_rows = [_build_summary_row(k) for k in ordered_keys]
    summary_csv_path = summary_dir / "kd_summary.csv"
    with summary_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # 2. kd_alpha_sweep.csv
    sweep_rows = [_build_summary_row(s.run_name) for s in sweep_specs]
    sweep_csv_path = summary_dir / "kd_alpha_sweep.csv"
    with sweep_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)

    # Identify best Cross-Pilot KD Student for SNR plot & report
    cp_kd_candidates = [
        "cp144_flat_resmlp_reskd",
        "cp144_patch_mixer_reskd",
        "cp144_patch_mixer_resfeakd",
        "cp144_compact_yednn_reskd",
    ]
    best_cp_kd_key = min(
        cp_kd_candidates,
        key=lambda k: float(summary_by_slice["continuous"][k]["NMSE_PBCH_dB"]),
    )
    best_sp_scratch_key = f"sp398_{best_sp_kd_spec.model_name}_scratch"

    # 3. Figures
    _plot_kd_nmse_vs_snr(
        trials_by_slice=trials_by_slice,
        best_sp_kd_key=best_sp_kd_key,
        best_cp_kd_key=best_cp_kd_key,
        out_path=summary_dir / "fig_run03_kd_nmse_vs_snr.png",
    )
    _plot_pareto_flops_vs_nmse(
        cont_summary=summary_by_slice["continuous"],
        complexity_map=complexity_map,
        out_path=summary_dir / "fig_run03_pareto_flops_vs_nmse.png",
    )
    _plot_alpha_sweep(
        sweep_specs=sweep_specs,
        summary_by_slice=summary_by_slice,
        best_sp_scratch_key=best_sp_scratch_key,
        out_path=summary_dir / "fig_run03_alpha_sweep.png",
    )

    # 4. Comprehensive Markdown Report (kd_report.md)
    elapsed_total = time.perf_counter() - t_start
    t_cont_pbch = float(summary_by_slice["continuous"][TEACHER_KEY]["NMSE_PBCH_dB"])
    t_ped_pbch = float(summary_by_slice["ped_3kmh"][TEACHER_KEY]["NMSE_PBCH_dB"])
    t_veh_pbch = float(summary_by_slice["veh_120kmh"][TEACHER_KEY]["NMSE_PBCH_dB"])

    lines: list[str] = [
        "# run_03 Offline Knowledge Distillation (KD) 17-Run Benchmark Report",
        "",
        "## Experiment Setup",
        "",
        f"- **Frozen Teacher**: `CE-ViT (398 RE, interp_mask_3ch)` from `{teacher_ckpt.relative_to(REPO_ROOT).as_posix()}`",
        f"  - Complexity: `{_fmt_int(teacher_params)}` params, `{_fmt_mflops(teacher_flops)}` MFLOPs, GPU `{_fmt(t_prof['gpu_latency_ms'], 3)}` ms, CPU `{_fmt(t_prof['cpu_latency_ms'], 3)}` ms",
        f"  - Teacher PBCH NMSE: Continuous `{t_cont_pbch:.2f}` dB | Ped 3 km/h `{t_ped_pbch:.2f}` dB | Veh 120 km/h `{t_veh_pbch:.2f}` dB",
        f"- **Training Protocol**: `AdamW(lr={args.lr}, weight_decay={args.weight_decay})`, `CosineAnnealingLR`, `epochs={args.epochs}`, `batch_size={args.batch_size}`, `seed={args.seed}`, `norm_mode=rms_only`.",
        "- **Cross-Pilot Physical Scale Alignment**: Teacher predictions are denormalized (`h_t_phys = h_t_norm * scale_t`) and re-normalized into the Student's `rms_only` frame (`h_t_for_student = h_t_phys / scale_s`) for exact physical equivalence on `398 -> 144 RE`.",
        "- **Synthetic Evaluation (`eval_bler=False`)**: Continuous `0~400 Hz` (`N=2,000`), Pedestrian `3 km/h` (`N=1,000`), Vehicular `120 km/h` (`N=1,000`).",
        "- **Real Signal Validation**: Read-Only USRP B210 `NRdump` 26-window EVM (%) & CRC-24C pass rate.",
        f"- **Total Pipeline Elapsed**: `{elapsed_total:.1f}s`",
        "",
        "## 1. Same-Pilot (`398 -> 398 RE`) KD Gain (`Δ NMSE = KD - Scratch`)",
        "",
        "Negative `Δ` indicates lower PBCH NMSE (better channel estimation) achieved by Knowledge Distillation over training from scratch.",
        "",
        "| Architecture | KD Variant | α | β | Cont Scratch (dB) | Cont KD (dB) | Cont Δ (dB) | Ped Δ (dB) | Veh Δ (dB) | Gap to Teacher (dB) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    sp_pairs = [
        ("flat_resmlp", "Response KD", "sp398_flat_resmlp_scratch", "sp398_flat_resmlp_reskd", 0.5, 0.0),
        ("patch_mixer", "Response KD", "sp398_patch_mixer_scratch", "sp398_patch_mixer_reskd", 0.5, 0.0),
        ("patch_mixer", "Response+Feature KD", "sp398_patch_mixer_scratch", "sp398_patch_mixer_resfeakd", 0.5, 0.1),
        ("compact_yednn", "Response KD", "sp398_compact_yednn_scratch", "sp398_compact_yednn_reskd", 0.5, 0.0),
    ]
    for arch, variant, sc_k, kd_k, a_v, b_v in sp_pairs:
        c_sc = float(summary_by_slice["continuous"][sc_k]["NMSE_PBCH_dB"])
        c_kd = float(summary_by_slice["continuous"][kd_k]["NMSE_PBCH_dB"])
        p_d = float(summary_by_slice["ped_3kmh"][kd_k]["NMSE_PBCH_dB"]) - float(summary_by_slice["ped_3kmh"][sc_k]["NMSE_PBCH_dB"])
        v_d = float(summary_by_slice["veh_120kmh"][kd_k]["NMSE_PBCH_dB"]) - float(summary_by_slice["veh_120kmh"][sc_k]["NMSE_PBCH_dB"])
        lines.append(
            f"| `{arch}` | {variant} | {a_v:.1f} | {b_v:.1f} | "
            f"{_fmt(c_sc, 2)} | {_fmt(c_kd, 2)} | {_fmt_signed(c_kd - c_sc, 2)} | "
            f"{_fmt_signed(p_d, 2)} | {_fmt_signed(v_d, 2)} | {_fmt_signed(c_kd - t_cont_pbch, 2)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Cross-Pilot (`398 -> 144 RE`) Transfer Analysis (`Δ NMSE = KD - Scratch`)",
            "",
            "Students observe only 144 PBCH DM-RS REs at inference while distilling from the privileged 398-RE Teacher.",
            "",
            "| Architecture | KD Variant | α | β | Cont Scratch (dB) | Cont KD (dB) | Cont Δ (dB) | Ped Δ (dB) | Veh Δ (dB) | vs. LMMSE 144 (dB) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    lmmse144_cont = float(summary_by_slice["continuous"]["Practical 2D LMMSE (144 RE)"]["NMSE_PBCH_dB"])
    cp_pairs = [
        ("flat_resmlp", "Response KD", "cp144_flat_resmlp_scratch", "cp144_flat_resmlp_reskd", 0.5, 0.0),
        ("patch_mixer", "Response KD", "cp144_patch_mixer_scratch", "cp144_patch_mixer_reskd", 0.5, 0.0),
        ("patch_mixer", "Response+Feature KD", "cp144_patch_mixer_scratch", "cp144_patch_mixer_resfeakd", 0.5, 0.1),
        ("compact_yednn", "Response KD", "cp144_compact_yednn_scratch", "cp144_compact_yednn_reskd", 0.5, 0.0),
    ]
    for arch, variant, sc_k, kd_k, a_v, b_v in cp_pairs:
        c_sc = float(summary_by_slice["continuous"][sc_k]["NMSE_PBCH_dB"])
        c_kd = float(summary_by_slice["continuous"][kd_k]["NMSE_PBCH_dB"])
        p_d = float(summary_by_slice["ped_3kmh"][kd_k]["NMSE_PBCH_dB"]) - float(summary_by_slice["ped_3kmh"][sc_k]["NMSE_PBCH_dB"])
        v_d = float(summary_by_slice["veh_120kmh"][kd_k]["NMSE_PBCH_dB"]) - float(summary_by_slice["veh_120kmh"][sc_k]["NMSE_PBCH_dB"])
        lines.append(
            f"| `{arch}` | {variant} | {a_v:.1f} | {b_v:.1f} | "
            f"{_fmt(c_sc, 2)} | {_fmt(c_kd, 2)} | {_fmt_signed(c_kd - c_sc, 2)} | "
            f"{_fmt_signed(p_d, 2)} | {_fmt_signed(v_d, 2)} | {_fmt_signed(c_kd - lmmse144_cont, 2)} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Alpha Sensitivity Sweep (`{best_sp_kd_spec.model_name}`, 398 RE, `β={best_sp_kd_spec.beta}`)",
            "",
            "| Run | α | Cont PBCH (dB) | Ped 3 km/h PBCH (dB) | Veh 120 km/h PBCH (dB) | NRdump CRC Pass | NRdump EVM (%) |",
            "| :--- | ---: | ---: | ---: | ---: | :---: | ---: |",
        ]
    )
    for sw in sweep_specs:
        nr = nrdump_agg[sw.run_name]
        lines.append(
            f"| `{sw.run_name}` | {sw.alpha:.1f} | "
            f"{_fmt(summary_by_slice['continuous'][sw.run_name]['NMSE_PBCH_dB'], 2)} | "
            f"{_fmt(summary_by_slice['ped_3kmh'][sw.run_name]['NMSE_PBCH_dB'], 2)} | "
            f"{_fmt(summary_by_slice['veh_120kmh'][sw.run_name]['NMSE_PBCH_dB'], 2)} | "
            f"{nr['N_CRC_Pass']}/{nr['N_Windows']} | {_fmt(nr['EVM_Pct'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 4. Complexity & Pareto Efficiency vs. Frozen `CE-ViT` Teacher",
            "",
            "| Estimator | Model | Pilot | Params | Param Comp. | MFLOPs | FLOPs Comp. | GPU (ms) | CPU (ms) | Cont PBCH (dB) |",
            "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key in [TEACHER_KEY] + [s.run_name for s in CORE_14_RUNS]:
        prof = complexity_map[key]
        m = model_meta[key]
        p_comp = teacher_params / max(int(prof["params"]), 1)
        f_comp = teacher_flops / max(int(prof["flops"]), 1)
        lines.append(
            f"| `{key}` | `{m['model_name']}` | {m['pilot']} | "
            f"{_fmt_int(prof['params'])} | {p_comp:.2f}x | "
            f"{_fmt_mflops(prof['flops'])} | {f_comp:.2f}x | "
            f"{_fmt(prof['gpu_latency_ms'], 3)} | {_fmt(prof['cpu_latency_ms'], 3)} | "
            f"{_fmt(summary_by_slice['continuous'][key]['NMSE_PBCH_dB'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 5. Real `NRdump` 26-Window Read-Only Evaluation (EVM % + CRC-24C)",
            "",
            "| Estimator | Group | Pilot | N Detected | CRC Pass | CRC Pass (%) | EVM (%) |",
            "| :--- | :--- | :---: | ---: | :---: | ---: | ---: |",
        ]
    )
    for key in list(nrdump_estimators.keys()):
        m = model_meta[key]
        nr = nrdump_agg[key]
        lines.append(
            f"| `{key}` | {m['group']} | {m['pilot']} | {nr['N_Detected']} | "
            f"{nr['N_CRC_Pass']}/{nr['N_Windows']} | {_fmt(nr['CRC_Pass_Pct'], 2)} | {_fmt(nr['EVM_Pct'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 6. Unified Synthetic Benchmark Summary (All Estimators)",
            "",
            "| Estimator | Group | Pilot | Cont PBCH (dB) | Ped 3 km/h PBCH (dB) | Veh 120 km/h PBCH (dB) |",
            "| :--- | :--- | :---: | ---: | ---: | ---: |",
        ]
    )
    for key in ordered_keys:
        m = model_meta[key]
        lines.append(
            f"| `{key}` | {m['group']} | {m['pilot']} | "
            f"{_fmt(summary_by_slice['continuous'][key]['NMSE_PBCH_dB'], 2)} | "
            f"{_fmt(summary_by_slice['ped_3kmh'][key]['NMSE_PBCH_dB'], 2)} | "
            f"{_fmt(summary_by_slice['veh_120kmh'][key]['NMSE_PBCH_dB'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 7. Generated Artifacts",
            "",
            "- `kd_summary.csv`",
            "- `kd_alpha_sweep.csv`",
            "- `fig_run03_kd_nmse_vs_snr.png`",
            "- `fig_run03_pareto_flops_vs_nmse.png`",
            "- `fig_run03_alpha_sweep.png`",
            "",
        ]
    )

    report_path = summary_dir / "kd_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Saved Summary CSV -> {summary_csv_path.resolve()}")
    print(f"Saved Sweep CSV   -> {sweep_csv_path.resolve()}")
    print(f"Saved Report      -> {report_path.resolve()}")
    print(f"Saved Plots       -> {summary_dir.resolve()}")
    print(f"Total elapsed: {elapsed_total:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
