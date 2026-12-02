"""run_02 3GPP TN 0~400 Hz Stratified Doppler Benchmark Pipeline.

Executes all 6 stages end-to-end:
  Stage 1: Generate results/run_02/dataset_master.h5 (20,000 realizations, stratified 0~400 Hz,
           16k Train / 2k Val / 2k Continuous Test, zero Data Leakage verified).
  Stage 2: Generate 2 dedicated 3GPP TN standard test slice HDF5s (TDL-C/CDL-C, DS=300 ns,
           SNR=-15..25 dB, N=1,000 each, test_ratio=1.0):
           - results/run_02/test_slice_ped_3kmh.h5  (9.72 Hz, Pedestrian 3 km/h @ 3.5 GHz)
           - results/run_02/test_slice_veh_120kmh.h5 (388.89 Hz, Vehicular 120 km/h @ 3.5 GHz)
  Stage 3: Train 6 CE-ViT Teacher models on RTX 3060 CUDA (epochs=60, bs=128, lr=1e-3,
           seed=20261201) into results/run_02/<cfg_name>/ce_vit/.
  Stage 4: Fast NMSE-only evaluation (eval_bler=False) on all 3 synthetic test sets for:
           - All 6 run_02 (0~400 Hz) CE-ViT models
           - All 6 existing run_01 (0~100 Hz) CE-ViT OOD models (read-only!)
           - Classical baselines: LS + 2D Interp, Practical 2D LMMSE, Oracle 2D LMMSE (144 & 398 RE)
  Stage 5: Real NRdump raw 26-window Read-Only evaluation (EVM % + CRC-24C) for all 6 run_02
           CE-ViT models + Practical LMMSE (144/398 RE).
  Stage 6: Write results/run_02/ablation_summary/ablation_summary.csv,
           ablation_report.md, and 3 matplotlib PNG plots.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import replace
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
from scripts.generate_data import make_3gpp_tx_grid_fn
from src.baselines.lmmse import (
    compute_empirical_covariance,
    estimate_lmmse_empirical_oracle,
)
from src.data.channel import ChannelConfig, SionnaSSBChannelGenerator
from src.data.dataset import build_dataset_hdf5, verify_no_data_leakage
from src.eval.evaluator import (
    EstimatorFn,
    evaluate_nrdump,
    evaluate_synthetic,
    make_classical_estimators,
)
from src.models.factory import build_model, count_parameters

RUN02_SEED: int = 20261201
PED_SLICE_SEED: int = 20261202
VEH_SLICE_SEED: int = 20261203

CEVIT_CONFIGS: list[tuple[str, str, str, str, Path]] = [
    # (cfg_name, config_json, pilot_tag, repr_tag, run01_ood_ckpt_rel)
    (
        "dmrs144_single",
        "configs/dmrs144_single.json",
        "144 RE",
        "single / zero_filled (3ch)",
        Path("results/run_01/dmrs144_single/ce_vit/best.pt"),
    ),
    (
        "dmrs398_single",
        "configs/dmrs398_single.json",
        "398 RE",
        "single / zero_filled (3ch)",
        Path("results/run_01/dmrs398_single/ce_vit/best.pt"),
    ),
    (
        "dmrs144_multi",
        "configs/dmrs144_multi.json",
        "144 RE",
        "multi (K=2) / conj_diff (8ch)",
        Path("results/run_01/dmrs144_multi/ce_vit/best.pt"),
    ),
    (
        "dmrs398_multi",
        "configs/dmrs398_multi.json",
        "398 RE",
        "multi (K=2) / conj_diff (8ch)",
        Path("results/run_01/dmrs398_multi/ce_vit/best.pt"),
    ),
    (
        "dmrs144_single_interp2",
        "configs/dmrs144_single_interp2.json",
        "144 RE",
        "single / interp_2ch (2ch)",
        Path("results/run_01_cevit_bilinear/dmrs144_single_interp2/ce_vit/best.pt"),
    ),
    (
        "dmrs398_single_interp3",
        "configs/dmrs398_single_interp3.json",
        "398 RE",
        "single / interp_mask_3ch (3ch)",
        Path("results/run_01_cevit_bilinear/dmrs398_single_interp3/ce_vit/best.pt"),
    ),
]


def _decode_str(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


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


def _load_dl_estimator(ckpt_path: Path, device: torch.device) -> tuple[EstimatorFn, dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(
        str(ckpt["model_name"]),
        in_channels=int(ckpt["in_channels"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    est_fn = build_dl_estimator(
        model=model,
        device=device,
        pilot_mode=str(ckpt.get("pilot_mode", "dmrs_only")),
        temporal_mode=str(ckpt.get("temporal_mode", "single_ssb")),
        norm_mode=str(ckpt.get("norm_mode", "rms_only")),
        include_conjugate_diff=bool(ckpt.get("include_conjugate_diff", False)),
        target_burst_idx=int(ckpt.get("target_burst_idx", -1)),
        in_channels=int(ckpt["in_channels"]),
        input_repr=str(ckpt.get("input_repr", "zero_filled")),
    )
    info = {
        "params": count_parameters(model),
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_nmse_db": ckpt.get("best_val_nmse_db"),
        "in_channels": int(ckpt["in_channels"]),
    }
    return est_fn, info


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


def stage1_generate_master_dataset(
    out_path: Path,
    force: bool = False,
) -> Path:
    print("\n=== Stage 1: Generate run_02 Master Dataset (20,000 realizations, stratified 0~400 Hz) ===")
    if out_path.is_file() and not force:
        print(f"Reusing existing master dataset: {out_path}")
    else:
        t0 = time.perf_counter()
        cfg = ChannelConfig.from_json(REPO_ROOT / "configs" / "data_run02_tn.json")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        cfg = replace(cfg, device=device, seed=RUN02_SEED)
        tx_grid_fn = make_3gpp_tx_grid_fn(seed=RUN02_SEED)
        build_dataset_hdf5(
            config=cfg,
            output_path=out_path,
            num_realizations=20000,
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            split_seed=RUN02_SEED,
            tx_grid_fn=tx_grid_fn,
            batch_size=256,
        )
        print(f"Generated {out_path} in {time.perf_counter() - t0:.1f}s")

    # Always verify zero data leakage and print strata statistics
    with h5py.File(out_path, "r") as h5f:
        rids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
        splits = np.asarray([_decode_str(s) for s in h5f["split"][:]], dtype=object)
        dopplers = np.asarray(h5f["doppler_hz"][:], dtype=np.float64)

    verify_no_data_leakage(rids, splits)
    n_train = int(np.sum(splits == "train"))
    n_val = int(np.sum(splits == "val"))
    n_test = int(np.sum(splits == "test"))
    c0 = int(np.sum((dopplers >= 0.0) & (dopplers < 50.0)))
    c1 = int(np.sum((dopplers >= 50.0) & (dopplers < 200.0)))
    c2 = int(np.sum((dopplers >= 200.0) & (dopplers <= 400.0)))
    print(
        f"Verified zero Data Leakage | train={n_train}, val={n_val}, test={n_test} | "
        f"Doppler strata: [0..50)={c0}, [50..200)={c1}, [200..400]={c2}"
    )
    return out_path


def stage2_generate_tn_slices(
    ped_path: Path,
    veh_path: Path,
    force: bool = False,
) -> tuple[Path, Path]:
    print("\n=== Stage 2: Generate 3GPP TN Standard Velocity Test Slices (Ped 3 km/h & Veh 120 km/h) ===")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    slices = [
        ("Pedestrian 3 km/h (9.72 Hz)", ped_path, 9.72, PED_SLICE_SEED),
        ("Vehicular 120 km/h (388.89 Hz)", veh_path, 388.89, VEH_SLICE_SEED),
    ]
    for label, path, fd_hz, seed in slices:
        if path.is_file() and not force:
            print(f"Reusing existing slice ({label}): {path}")
            continue
        t0 = time.perf_counter()
        cfg = ChannelConfig(
            models=("TDL-C", "CDL-C"),
            snr_db_range=(-15.0, 25.0),
            delay_spread_ns_range=(300.0, 300.0),
            doppler_hz_range=(fd_hz, fd_hz),
            doppler_strata_hz=None,
            num_bursts=2,
            t_ssb_ms=20.0,
            rf_impairments=False,
            device=device,
            seed=seed,
        )
        tx_grid_fn = make_3gpp_tx_grid_fn(seed=seed)
        build_dataset_hdf5(
            config=cfg,
            output_path=path,
            num_realizations=1000,
            train_ratio=0.0,
            val_ratio=0.0,
            test_ratio=1.0,
            split_seed=seed,
            tx_grid_fn=tx_grid_fn,
            batch_size=256,
        )
        print(f"Generated {label} -> {path} in {time.perf_counter() - t0:.1f}s")

    return ped_path, veh_path


def stage3_train_cevit_models(
    master_h5: Path,
    run02_dir: Path,
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 1e-3,
    force: bool = False,
) -> dict[str, Path]:
    print("\n=== Stage 3: Train 6 CE-ViT Teacher Models on RTX 3060 CUDA ===")
    ckpt_map: dict[str, Path] = {}
    device_arg = "cuda" if torch.cuda.is_available() else "cpu"

    for idx, (cfg_name, cfg_json, _pilot_tag, _repr_tag, _ood_rel) in enumerate(CEVIT_CONFIGS, 1):
        out_dir = run02_dir / cfg_name / "ce_vit"
        best_pt = out_dir / "best.pt"
        ckpt_map[cfg_name] = best_pt

        if best_pt.is_file() and not force:
            print(f"[{idx}/6] Reusing existing checkpoint: {best_pt}")
            continue

        print(f"\n--- [{idx}/6] Training CE-ViT: {cfg_name} ({cfg_json}) ---")
        t0 = time.perf_counter()
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "--config",
            str(REPO_ROOT / cfg_json),
            "--dataset",
            str(master_h5),
            "--model",
            "ce_vit",
            "--out-dir",
            str(out_dir),
            "--epochs",
            str(epochs),
            "--batch-size",
            str(batch_size),
            "--lr",
            str(lr),
            "--seed",
            str(RUN02_SEED),
            "--device",
            device_arg,
        ]
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
        print(f"[{idx}/6] Finished {cfg_name} in {time.perf_counter() - t0:.1f}s")

    return ckpt_map


def _plot_nmse_by_velocity(
    summary_by_slice: Mapping[str, Mapping[str, Mapping[str, Any]]],
    out_path: Path,
) -> None:
    labels = [
        ("CE-ViT 144 single (run_02)", "run02::dmrs144_single"),
        ("CE-ViT 144 interp2 (run_02)", "run02::dmrs144_single_interp2"),
        ("CE-ViT 144 multi (run_02)", "run02::dmrs144_multi"),
        ("CE-ViT 398 single (run_02)", "run02::dmrs398_single"),
        ("CE-ViT 398 interp3 (run_02)", "run02::dmrs398_single_interp3"),
        ("CE-ViT 398 multi (run_02)", "run02::dmrs398_multi"),
        ("Practical LMMSE (144 RE)", "Practical 2D LMMSE (144 RE)"),
        ("Practical LMMSE (398 RE)", "Practical 2D LMMSE (398 RE)"),
        ("Empirical Oracle LMMSE (398 RE)", "Empirical Oracle LMMSE (398 RE)"),
    ]

    x = np.arange(len(labels))
    width = 0.25

    cont_vals = [float(summary_by_slice["continuous"][k]["NMSE_PBCH_dB"]) for _, k in labels]
    ped_vals = [float(summary_by_slice["ped_3kmh"][k]["NMSE_PBCH_dB"]) for _, k in labels]
    veh_vals = [float(summary_by_slice["veh_120kmh"][k]["NMSE_PBCH_dB"]) for _, k in labels]

    fig = Figure(figsize=(13, 5.8))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    ax.bar(x - width, cont_vals, width, label="Continuous 0~400 Hz (N=2000)", color="#4C78A8")
    ax.bar(x, ped_vals, width, label="Pedestrian 3 km/h / 9.72 Hz (N=1000)", color="#54A24B")
    ax.bar(x + width, veh_vals, width, label="Vehicular 120 km/h / 388.89 Hz (N=1000)", color="#E45756")

    ax.set_xticks(x)
    ax.set_xticklabels([disp for disp, _ in labels], rotation=22, ha="right", fontsize=9)
    ax.set_ylabel("Mean PBCH NMSE (dB) [Lower is Better]")
    ax.set_title("run_02 (0~400 Hz) PBCH Channel Estimation NMSE Across Velocity Regimes")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="best", fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_ood_gap_120kmh(
    veh_summary: Mapping[str, Mapping[str, Any]],
    out_path: Path,
) -> None:
    cfgs = [c[0] for c in CEVIT_CONFIGS]
    x = np.arange(len(cfgs))
    width = 0.35

    r1_vals = [float(veh_summary[f"run01::{c}"]["NMSE_PBCH_dB"]) for c in cfgs]
    r2_vals = [float(veh_summary[f"run02::{c}"]["NMSE_PBCH_dB"]) for c in cfgs]

    fig = Figure(figsize=(11.5, 5.5))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    bars1 = ax.bar(x - width / 2, r1_vals, width, label="run_01 (Trained 0~100 Hz, OOD)", color="#F58518")
    bars2 = ax.bar(x + width / 2, r2_vals, width, label="run_02 (Trained 0~400 Hz, In-Dist)", color="#4C78A8")

    # Reference horizontal lines for Classical LMMSE at 120 km/h
    prac_398 = float(veh_summary["Practical 2D LMMSE (398 RE)"]["NMSE_PBCH_dB"])
    orac_398 = float(veh_summary["Empirical Oracle LMMSE (398 RE)"]["NMSE_PBCH_dB"])
    ax.axhline(prac_398, color="#72B7B2", linestyle="--", linewidth=1.4, label=f"Practical LMMSE 398 RE ({prac_398:.2f} dB)")
    ax.axhline(orac_398, color="#2CA02C", linestyle=":", linewidth=1.6, label=f"Empirical Oracle LMMSE 398 RE ({orac_398:.2f} dB)")

    # Annotate exact OOD recovery gain (run_02 - run_01)
    for idx, (v1, v2) in enumerate(zip(r1_vals, r2_vals)):
        delta = v2 - v1  # negative means improvement (lower NMSE dB)
        y_pos = min(v1, v2) - 0.6
        ax.text(
            x[idx],
            y_pos,
            f"Δ={delta:+.2f} dB",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#1F2937",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(cfgs, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Mean PBCH NMSE (dB) [Lower is Better]")
    ax.set_title("Vehicular 120 km/h (388.89 Hz, TDL-C/CDL-C 300 ns): run_01 OOD vs. run_02 In-Distribution")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="best", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_nmse_vs_snr_panels(
    trials_by_slice: Mapping[str, Sequence[Mapping[str, Any]]],
    out_path: Path,
) -> None:
    panel_specs = [
        ("continuous", "Continuous Test (0~400 Hz, N=2000)"),
        ("ped_3kmh", "Pedestrian 3 km/h (9.72 Hz, N=1000)"),
        ("veh_120kmh", "Vehicular 120 km/h (388.89 Hz, N=1000)"),
    ]
    curve_specs = [
        ("LS + 2D Interp (398 RE)", "LS + Interp (398 RE, Upper)", "--", None, "#6B7280"),
        ("run02::dmrs398_multi", "CE-ViT 398 multi (run_02)", "-", "o", "#1F77B4"),
        ("run02::dmrs398_single_interp3", "CE-ViT 398 interp3 (run_02)", "-", "s", "#FF7F0E"),
        ("run02::dmrs398_single", "CE-ViT 398 single (run_02)", "-", "^", "#2CA02C"),
        ("run02::dmrs144_single_interp2", "CE-ViT 144 interp2 (run_02)", "--", "d", "#D62728"),
        ("run01::dmrs398_multi", "CE-ViT 398 multi (run_01 OOD)", ":", "x", "#9467BD"),
        ("Practical 2D LMMSE (398 RE)", "Practical LMMSE (398 RE)", "-.", None, "#8C564B"),
        ("Empirical Oracle LMMSE (398 RE)", "Empirical Oracle LMMSE (398 RE, Lower)", ":", None, "#111827"),
    ]

    bin_edges = np.arange(-15.0, 25.1, 5.0)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    fig = Figure(figsize=(15.5, 5.0))
    FigureCanvasAgg(fig)

    for p_idx, (slice_key, title) in enumerate(panel_specs, 1):
        ax = fig.add_subplot(1, 3, p_idx)
        rows = trials_by_slice[slice_key]
        by_est: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for r in rows:
            by_est[str(r["estimator"])].append((float(r["snr_db"]), float(r["nmse_pbch_db"])))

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
                if b_i == len(bin_centers) - 1:
                    mask = (snrs >= lo) & (snrs <= hi)
                else:
                    mask = (snrs >= lo) & (snrs < hi)
                if np.any(mask):
                    xs.append(float(bin_centers[b_i]))
                    ys.append(float(np.mean(nmses[mask])))
            plotted[est_key] = (xs, ys)
            lw = 1.9 if est_key in ("LS + 2D Interp (398 RE)", "Empirical Oracle LMMSE (398 RE)") else 1.5
            ax.plot(xs, ys, linestyle=ls, marker=marker, color=color, markersize=4.5, linewidth=lw, label=label)

        if "LS + 2D Interp (398 RE)" in plotted and "Empirical Oracle LMMSE (398 RE)" in plotted:
            xs_u, ys_u = plotted["LS + 2D Interp (398 RE)"]
            xs_l, ys_l = plotted["Empirical Oracle LMMSE (398 RE)"]
            if xs_u == xs_l:
                ax.fill_between(xs_u, ys_l, ys_u, color="#9CA3AF", alpha=0.10, zorder=0)

        ax.set_title(title, fontsize=10)
        ax.set_xlabel("SNR (dB)")
        if p_idx == 1:
            ax.set_ylabel("PBCH NMSE (dB)")
        ax.grid(True, linestyle="--", alpha=0.45)
        if p_idx == 3:
            ax.legend(loc="upper right", fontsize=7.2)

    fig.suptitle("run_02 PBCH NMSE vs. SNR (5 dB Bins)", fontsize=12, y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute full run_02 3GPP TN 0~400 Hz benchmark.")
    parser.add_argument("--force-regen", action="store_true", help="Regenerate HDF5 datasets even if present.")
    parser.add_argument("--force-train", action="store_true", help="Retrain all 6 CE-ViT models even if best.pt exists.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    run02_dir = REPO_ROOT / "results" / "run_02"
    summary_dir = run02_dir / "ablation_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    master_h5 = run02_dir / "dataset_master.h5"
    ped_h5 = run02_dir / "test_slice_ped_3kmh.h5"
    veh_h5 = run02_dir / "test_slice_veh_120kmh.h5"

    # Stage 1 & 2
    stage1_generate_master_dataset(master_h5, force=args.force_regen)
    stage2_generate_tn_slices(ped_h5, veh_h5, force=args.force_regen)

    # Stage 3
    run02_ckpts = stage3_train_cevit_models(
        master_h5=master_h5,
        run02_dir=run02_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        force=args.force_train,
    )

    # Stage 4: Fast NMSE-only evaluation (eval_bler=False) on all 3 synthetic test sets
    print("\n=== Stage 4: Fast NMSE-Only Synthetic Evaluation (eval_bler=False) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    estimators: dict[str, EstimatorFn] = {}
    model_meta: dict[str, dict[str, Any]] = {}

    # 6 run_02 CE-ViT models
    for cfg_name, _cfg_json, pilot_tag, repr_tag, _ood_rel in CEVIT_CONFIGS:
        est_fn, info = _load_dl_estimator(run02_ckpts[cfg_name], device=device)
        key = f"run02::{cfg_name}"
        estimators[key] = est_fn
        model_meta[key] = {
            "group": "run_02 (0~400 Hz)",
            "cfg_name": cfg_name,
            "pilot": pilot_tag,
            "repr": repr_tag,
            **info,
        }

    # 6 run_01 OOD CE-ViT models (strictly read-only!)
    for cfg_name, _cfg_json, pilot_tag, repr_tag, ood_rel in CEVIT_CONFIGS:
        ood_ckpt = REPO_ROOT / ood_rel
        est_fn, info = _load_dl_estimator(ood_ckpt, device=device)
        key = f"run01::{cfg_name}"
        estimators[key] = est_fn
        model_meta[key] = {
            "group": "run_01 (0~100 Hz OOD)",
            "cfg_name": cfg_name,
            "pilot": pilot_tag,
            "repr": repr_tag,
            **info,
        }

    # Classical baselines (144 RE and 398 RE)
    cls_144 = make_classical_estimators(pilot_mode="dmrs_only", include_oracle=True)
    cls_398 = make_classical_estimators(pilot_mode="dmrs_pss_sss", include_oracle=True)

    # Build strictly leak-free empirical covariance banks (disjoint from test splits)
    print("Building leak-free Empirical Oracle LMMSE covariance banks (CUDA)...")
    t_cov = time.perf_counter()
    cov_banks: dict[str, dict[str, np.ndarray]] = {"continuous": {}, "ped_3kmh": {}, "veh_120kmh": {}}

    # 1) Continuous slice: compute per-model covariance strictly from TRAIN split of master_h5
    with h5py.File(master_h5, "r") as h5f:
        splits_m = np.array([s.decode("utf-8") if isinstance(s, (bytes, np.bytes_)) else str(s) for s in h5f["split"][:]])
        train_mask = splits_m == "train"
        h_train = np.asarray(h5f["h_true"][train_mask], dtype=np.complex128)  # [N_tr, K, 240, 4]
        ch_train = np.array([s.decode("utf-8") if isinstance(s, (bytes, np.bytes_)) else str(s) for s in h5f["channel_model"][train_mask]])
    cov_banks["continuous"]["__all__"] = compute_empirical_covariance(h_train)
    for cm in np.unique(ch_train):
        cov_banks["continuous"][str(cm)] = compute_empirical_covariance(h_train[ch_train == cm])

    # 2) Pedestrian 3 km/h & Vehicular 120 km/h slices: independent calibration channels (disjoint seeds)
    cal_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    for skey, dop_hz, cal_seed in [("ped_3kmh", 9.72, 20261291), ("veh_120kmh", 388.89, 20261292)]:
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
            h_cm = np.stack([s.h_true for s in cal_samples], axis=0)  # [1000, 2, 240, 4]
            cov_banks[skey][cm] = compute_empirical_covariance(h_cm)
            all_h_cal.append(h_cm)
        cov_banks[skey]["__all__"] = compute_empirical_covariance(np.concatenate(all_h_cal, axis=0))
    print(f"  Empirical covariance banks ready in {time.perf_counter() - t_cov:.2f}s")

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

    classical_map = [
        ("LS + 2D Interp (144 RE)", "144 RE", "Classical LS", cls_144["LS + 2D Interp"]),
        ("Practical 2D LMMSE (144 RE)", "144 RE", "Classical LMMSE", cls_144["Practical 2D LMMSE"]),
        ("Oracle 2D LMMSE (144 RE)", "144 RE", "Parametric Oracle", cls_144["Oracle 2D LMMSE"]),
        ("Empirical Oracle LMMSE (144 RE)", "144 RE", "Empirical Oracle", None),
        ("LS + 2D Interp (398 RE)", "398 RE", "Classical LS", cls_398["LS + 2D Interp"]),
        ("Practical 2D LMMSE (398 RE)", "398 RE", "Classical LMMSE", cls_398["Practical 2D LMMSE"]),
        ("Oracle 2D LMMSE (398 RE)", "398 RE", "Parametric Oracle", cls_398["Oracle 2D LMMSE"]),
        ("Empirical Oracle LMMSE (398 RE)", "398 RE", "Empirical Oracle", None),
    ]
    for name, pilot_tag, repr_tag, fn in classical_map:
        if fn is not None:
            estimators[name] = fn
        model_meta[name] = {
            "group": "Classical",
            "cfg_name": name,
            "pilot": pilot_tag,
            "repr": repr_tag,
            "params": None,
            "best_epoch": None,
            "best_val_nmse_db": None,
        }

    test_sets = [
        ("continuous", "Continuous Test (0~400 Hz)", master_h5),
        ("ped_3kmh", "Pedestrian 3 km/h (9.72 Hz)", ped_h5),
        ("veh_120kmh", "Vehicular 120 km/h (388.89 Hz)", veh_h5),
    ]

    trials_by_slice: dict[str, list[dict[str, Any]]] = {}
    summary_by_slice: dict[str, dict[str, dict[str, float | int]]] = {}

    for slice_key, slice_label, h5_path in test_sets:
        t_ev = time.perf_counter()
        samples = _load_test_samples(h5_path, max_test_samples=None)
        slice_estimators = dict(estimators)
        slice_estimators["Empirical Oracle LMMSE (144 RE)"] = _make_emp_oracle(slice_key, "dmrs_only")
        slice_estimators["Empirical Oracle LMMSE (398 RE)"] = _make_emp_oracle(slice_key, "dmrs_pss_sss")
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

    # Stage 5: Real NRdump raw 26-window Read-Only evaluation (EVM % + CRC-24C)
    print("\n=== Stage 5: Real NRdump Raw 26-Window Read-Only Evaluation (EVM % + CRC-24C) ===")
    t_nr = time.perf_counter()
    nrdump_estimators: dict[str, EstimatorFn] = {}
    for cfg_name, *_ in CEVIT_CONFIGS:
        nrdump_estimators[f"run02::{cfg_name}"] = estimators[f"run02::{cfg_name}"]
    nrdump_estimators["Practical 2D LMMSE (144 RE)"] = cls_144["Practical 2D LMMSE"]
    nrdump_estimators["Practical 2D LMMSE (398 RE)"] = cls_398["Practical 2D LMMSE"]

    raw_rows, _ = evaluate_nrdump(
        nrdump_root=REPO_ROOT / "NRdump",
        estimators=nrdump_estimators,
        snr_grid_db=None,
        out_dir=summary_dir / "nrdump_raw",
        seed=RUN02_SEED,
    )
    nrdump_agg = _aggregate_nrdump_raw(raw_rows)
    print(f"Completed Real NRdump raw 26-window eval in {time.perf_counter() - t_nr:.1f}s")

    # Stage 6: Write ablation_summary.csv, ablation_report.md, and 3 PNG plots
    print("\n=== Stage 6: Generate CSV, Markdown Report, and Plots ===")
    ordered_keys = (
        [f"run02::{c[0]}" for c in CEVIT_CONFIGS]
        + [f"run01::{c[0]}" for c in CEVIT_CONFIGS]
        + [c[0] for c in classical_map]
    )

    csv_rows: list[dict[str, Any]] = []
    for key in ordered_keys:
        meta = model_meta[key]
        c_agg = summary_by_slice["continuous"][key]
        p_agg = summary_by_slice["ped_3kmh"][key]
        v_agg = summary_by_slice["veh_120kmh"][key]
        nr = nrdump_agg.get(key)
        csv_rows.append(
            {
                "Estimator": key,
                "Group": meta["group"],
                "Config": meta["cfg_name"],
                "Pilot": meta["pilot"],
                "Repr": meta["repr"],
                "Params": meta["params"] if meta["params"] is not None else "",
                "Best_Epoch": meta["best_epoch"] if meta["best_epoch"] is not None else "",
                "Val_NMSE_dB": _fmt(meta["best_val_nmse_db"], 3),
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
            }
        )

    csv_path = summary_dir / "ablation_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Plots
    _plot_nmse_by_velocity(summary_by_slice, summary_dir / "fig_run02_nmse_by_velocity.png")
    _plot_ood_gap_120kmh(summary_by_slice["veh_120kmh"], summary_dir / "fig_run02_ood_gap_120kmh.png")
    _plot_nmse_vs_snr_panels(trials_by_slice, summary_dir / "fig_run02_nmse_vs_snr.png")

    # Markdown Report
    elapsed_total = time.perf_counter() - t_start
    lines: list[str] = [
        "# run_02 3GPP TN Stratified 0~400 Hz Doppler Benchmark Report",
        "",
        "## Experiment Setup",
        "",
        "- **Master Dataset (`results/run_02/dataset_master.h5`)**: 20,000 realizations (16,000 Train / 2,000 Val / 2,000 Continuous Test), zero `realization_id` Data Leakage verified.",
        "- **Channel Generalization**: 3GPP TR 38.901 `TDL-(A..E)` + `CDL-(A..E)`, SNR `[-15, 25]` dB, Log-Uniform Delay Spread `[30, 1000]` ns, Stratified Doppler `0~400 Hz` (`[0,50)`, `[50,200)`, `[200,400]` Hz), `num_bursts=2`, `t_ssb_ms=20.0`, `seed=20261201`.",
        "- **3GPP TN Velocity Test Slices (`N=1,000` each, `TDL-C`/`CDL-C`, `DS=300 ns`, `SNR=-15..25 dB`)**:",
        "  - Pedestrian `3 km/h` @ 3.5 GHz (`9.72 Hz`): `results/run_02/test_slice_ped_3kmh.h5`",
        "  - Vehicular `120 km/h` @ 3.5 GHz (`388.89 Hz`): `results/run_02/test_slice_veh_120kmh.h5`",
        "- **Synthetic Evaluation Mode**: Fast NMSE-only (`eval_bler=False`, no Polar SCL).",
        "- **Real Signal Validation**: Read-Only USRP B210 `NRdump` raw 26-window evaluation (EVM % + CRC-24C).",
        f"- **Total Pipeline Elapsed**: `{elapsed_total:.1f}s`",
        "",
        "## 1. Continuous Test Set (`0~400 Hz`, N=2,000)",
        "",
        "| Estimator | Group | Pilot | Repr | NMSE_PBCH (dB) | NMSE_Full (dB) |",
        "| :--- | :--- | :---: | :--- | ---: | ---: |",
    ]
    for key in ordered_keys:
        m = model_meta[key]
        a = summary_by_slice["continuous"][key]
        lines.append(
            f"| {key} | {m['group']} | {m['pilot']} | {m['repr']} | "
            f"{_fmt(a['NMSE_PBCH_dB'], 2)} | {_fmt(a['NMSE_Full_dB'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 2. 3GPP TN Pedestrian Slice (`3 km/h`, `9.72 Hz`, TDL-C/CDL-C 300 ns, N=1,000)",
            "",
            "| Estimator | Group | Pilot | Repr | NMSE_PBCH (dB) | NMSE_Full (dB) |",
            "| :--- | :--- | :---: | :--- | ---: | ---: |",
        ]
    )
    for key in ordered_keys:
        m = model_meta[key]
        a = summary_by_slice["ped_3kmh"][key]
        lines.append(
            f"| {key} | {m['group']} | {m['pilot']} | {m['repr']} | "
            f"{_fmt(a['NMSE_PBCH_dB'], 2)} | {_fmt(a['NMSE_Full_dB'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 3. 3GPP TN Vehicular Slice (`120 km/h`, `388.89 Hz`, TDL-C/CDL-C 300 ns, N=1,000)",
            "",
            "| Estimator | Group | Pilot | Repr | NMSE_PBCH (dB) | NMSE_Full (dB) |",
            "| :--- | :--- | :---: | :--- | ---: | ---: |",
        ]
    )
    for key in ordered_keys:
        m = model_meta[key]
        a = summary_by_slice["veh_120kmh"][key]
        lines.append(
            f"| {key} | {m['group']} | {m['pilot']} | {m['repr']} | "
            f"{_fmt(a['NMSE_PBCH_dB'], 2)} | {_fmt(a['NMSE_Full_dB'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 4. `run_01` (`0~100 Hz`) vs. `run_02` (`0~400 Hz`) OOD Gap Analysis",
            "",
            "Negative Δ (`run_02 - run_01`) indicates lower NMSE (better channel estimation) by `run_02`.",
            "",
            "| Config | Pilot | 3 km/h `run_01` (dB) | 3 km/h `run_02` (dB) | 3 km/h Δ (dB) | 120 km/h `run_01` OOD (dB) | 120 km/h `run_02` (dB) | 120 km/h Δ (dB) |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cfg_name, _cfg_json, pilot_tag, _repr_tag, _ood_rel in CEVIT_CONFIGS:
        p1 = float(summary_by_slice["ped_3kmh"][f"run01::{cfg_name}"]["NMSE_PBCH_dB"])
        p2 = float(summary_by_slice["ped_3kmh"][f"run02::{cfg_name}"]["NMSE_PBCH_dB"])
        v1 = float(summary_by_slice["veh_120kmh"][f"run01::{cfg_name}"]["NMSE_PBCH_dB"])
        v2 = float(summary_by_slice["veh_120kmh"][f"run02::{cfg_name}"]["NMSE_PBCH_dB"])
        lines.append(
            f"| {cfg_name} | {pilot_tag} | "
            f"{_fmt(p1, 2)} | {_fmt(p2, 2)} | {_fmt_signed(p2 - p1, 2)} | "
            f"{_fmt(v1, 2)} | {_fmt(v2, 2)} | {_fmt_signed(v2 - v1, 2)} |"
        )

    lines.extend(
        [
            "",
            "## 5. Real `NRdump` Raw 26-Window Read-Only Evaluation (EVM % + CRC-24C)",
            "",
            "| Estimator | Pilot | N Windows | N Detected | N CRC Pass | CRC Pass (%) | EVM (%) |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key in list(nrdump_estimators.keys()):
        m = model_meta[key]
        nr = nrdump_agg[key]
        lines.append(
            f"| {key} | {m['pilot']} | {nr['N_Windows']} | {nr['N_Detected']} | "
            f"{nr['N_CRC_Pass']} | {_fmt(nr['CRC_Pass_Pct'], 2)} | {_fmt(nr['EVM_Pct'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 6. Generated Figures",
            "",
            "- `fig_run02_nmse_by_velocity.png`",
            "- `fig_run02_ood_gap_120kmh.png`",
            "- `fig_run02_nmse_vs_snr.png`",
            "",
        ]
    )

    report_path = summary_dir / "ablation_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Saved CSV    -> {csv_path.resolve()}")
    print(f"Saved Report -> {report_path.resolve()}")
    print(f"Saved Plots  -> {summary_dir.resolve()}")
    print(f"Total elapsed: {elapsed_total:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
