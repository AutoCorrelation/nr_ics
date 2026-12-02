"""run_04_ep300 High-Epoch (300 Epochs) Fair Channel NMSE Comparison Benchmark.

Orchestrates an end-to-end 300-epoch fair comparison between the CE-ViT Teacher
and 7 Same-Pilot (398 -> 398 RE) lightweight Student runs under an identical
``AdamW + CosineAnnealingLR`` training protocol, saving all outputs strictly
under ``--out-dir`` (default: ``results/run_04_ep300/``):

  Stage 1: Train 300-epoch ``CE-ViT`` Teacher (``teacher_ce_vit_ep300``) from
           scratch on ``results/run_02/dataset_master.h5`` (``dmrs_pss_sss``,
           ``interp_mask_3ch``, ``rms_only``).
  Stage 2: Precompute frozen ``teacher_ce_vit_ep300`` cache (``h_t``,
           ``h_t_phys``, ``f_t``, ``scale_t``) via ``precompute_teacher_cache``.
  Stage 3: Train 7 Same-Pilot (``398 -> 398 RE``) Student runs for 300 epochs:
             1) ``sp398_flat_resmlp_scratch``     (alpha=0.0, beta=0.0)
             2) ``sp398_flat_resmlp_reskd``       (alpha=0.5, beta=0.0)
             3) ``sp398_patch_mixer_scratch``     (alpha=0.0, beta=0.0)
             4) ``sp398_patch_mixer_reskd``       (alpha=0.3, beta=0.0)
             5) ``sp398_patch_mixer_resfeakd``    (alpha=0.3, beta=0.1)
             6) ``sp398_compact_yednn_scratch``   (alpha=0.0, beta=0.0)
             7) ``sp398_compact_yednn_reskd``     (alpha=0.5, beta=0.0)
  Stage 4: Unified Synthetic NMSE evaluation (``eval_bler=False``) + Complexity
           profiling (Params, MFLOPs, CPU/GPU latency) for all 8 new models and
           Classical 398-RE Baselines (``LS + 2D Interp``,
           ``Practical 2D LMMSE``, ``Empirical Oracle LMMSE``) across:
             1) Continuous Test (0~400 Hz, N=2000)
             2) Pedestrian 3 km/h (9.72 Hz, N=1000)
             3) Vehicular 120 km/h (388.89 Hz, N=1000)
  Stage 5: Read-Only USRP B210 ``NRdump`` 26-window evaluation (EVM % + CRC-24C)
           for all 8 ``run_04_ep300`` models + ``Practical 2D LMMSE (398 RE)``.
  Stage 6: Read-Only comparison vs. ``run_02`` (60 ep) & ``run_03`` (100 ep)
           from ``results/run_03/ablation_summary/kd_summary.csv`` and
           ``kd_alpha_sweep.csv``, writing under
           ``<out_dir>/ablation_summary/``:
             - ``epoch_comparison_summary.csv``
             - ``epoch_comparison_report.md``
             - ``fig_run04_val_nmse_convergence.png``
             - ``fig_run04_epoch_gain_bar.png``
             - ``fig_run04_nmse_vs_snr.png``
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import _load_test_samples, build_dl_estimator
from scripts.train_kd import (
    DEFAULT_DATASET_H5,
    KDDataset,
    _evaluate_student_val,
    _evaluate_student_val_tensors,
    build_split_feature_tensors,
    precompute_teacher_cache,
    resolve_device,
    set_seed,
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
from src.features.pilots import (
    channels_per_burst_for_input_repr,
    num_pilots_for_mode,
    validate_input_repr,
)
from src.models.factory import build_model, count_parameters
from src.models.kd_loss import CombinedKDLoss

RUN04_SEED: int = 20261204
TEACHER_RUN_NAME: str = "teacher_ce_vit_ep300"
DEFAULT_OUT_DIR: str = "results/run_04_ep300"
DEFAULT_RUN03_SUMMARY_CSV: str = "results/run_03/ablation_summary/kd_summary.csv"
DEFAULT_RUN03_SWEEP_CSV: str = "results/run_03/ablation_summary/kd_alpha_sweep.csv"


@dataclass(frozen=True)
class Run04ModelSpec:
    run_name: str
    display_label: str
    bar_label: str
    group: str
    model_name: str
    pilot_mode: str
    pilot_tag: str
    kd_mode: str
    alpha: float
    beta: float
    is_teacher: bool
    prev_source: str
    prev_epochs: int
    prev_ref_csv: str  # "kd_summary" | "kd_alpha_sweep"
    prev_ref_key: str
    prev_note: str = ""


TEACHER_SPEC = Run04ModelSpec(
    run_name=TEACHER_RUN_NAME,
    display_label="CE-ViT Teacher (300 ep)",
    bar_label="CE-ViT\nTeacher\n(60->300)",
    group="Teacher (300 ep)",
    model_name="ce_vit",
    pilot_mode="dmrs_pss_sss",
    pilot_tag="398 RE",
    kd_mode="Teacher",
    alpha=0.0,
    beta=0.0,
    is_teacher=True,
    prev_source="run_02 (60 ep)",
    prev_epochs=60,
    prev_ref_csv="kd_summary",
    prev_ref_key="teacher::ce_vit_398_interp3",
    prev_note="run_02 used Adam + ReduceLROnPlateau (60 ep)",
)

STUDENT_7_SPECS: tuple[Run04ModelSpec, ...] = (
    Run04ModelSpec(
        run_name="sp398_flat_resmlp_scratch",
        display_label="FlatResMLP Scratch",
        bar_label="FlatResMLP\nScratch\n(100->300)",
        group="Same-Pilot (398->398)",
        model_name="flat_resmlp",
        pilot_mode="dmrs_pss_sss",
        pilot_tag="398 RE",
        kd_mode="Scratch",
        alpha=0.0,
        beta=0.0,
        is_teacher=False,
        prev_source="run_03 (100 ep)",
        prev_epochs=100,
        prev_ref_csv="kd_summary",
        prev_ref_key="sp398_flat_resmlp_scratch",
    ),
    Run04ModelSpec(
        run_name="sp398_flat_resmlp_reskd",
        display_label="FlatResMLP ResKD (a=0.5)",
        bar_label="FlatResMLP\nResKD\n(100->300)",
        group="Same-Pilot (398->398)",
        model_name="flat_resmlp",
        pilot_mode="dmrs_pss_sss",
        pilot_tag="398 RE",
        kd_mode="Response KD",
        alpha=0.5,
        beta=0.0,
        is_teacher=False,
        prev_source="run_03 (100 ep)",
        prev_epochs=100,
        prev_ref_csv="kd_summary",
        prev_ref_key="sp398_flat_resmlp_reskd",
    ),
    Run04ModelSpec(
        run_name="sp398_patch_mixer_scratch",
        display_label="PatchMixer Scratch",
        bar_label="PatchMixer\nScratch\n(100->300)",
        group="Same-Pilot (398->398)",
        model_name="patch_mixer",
        pilot_mode="dmrs_pss_sss",
        pilot_tag="398 RE",
        kd_mode="Scratch",
        alpha=0.0,
        beta=0.0,
        is_teacher=False,
        prev_source="run_03 (100 ep)",
        prev_epochs=100,
        prev_ref_csv="kd_summary",
        prev_ref_key="sp398_patch_mixer_scratch",
    ),
    Run04ModelSpec(
        run_name="sp398_patch_mixer_reskd",
        display_label="PatchMixer ResKD (a=0.3)",
        bar_label="PatchMixer\nResKD a=0.3\n(100->300)",
        group="Same-Pilot (398->398)",
        model_name="patch_mixer",
        pilot_mode="dmrs_pss_sss",
        pilot_tag="398 RE",
        kd_mode="Response KD",
        alpha=0.3,
        beta=0.0,
        is_teacher=False,
        prev_source="run_03 (100 ep)",
        prev_epochs=100,
        prev_ref_csv="kd_alpha_sweep",
        prev_ref_key="sweep_alpha_0.3",
        prev_note="matched run_03 sweep_alpha_0.3 (alpha=0.3)",
    ),
    Run04ModelSpec(
        run_name="sp398_patch_mixer_resfeakd",
        display_label="PatchMixer Res+FeaKD (a=0.3, b=0.1)",
        bar_label="PatchMixer\nRes+FeaKD\n(100->300)",
        group="Same-Pilot (398->398)",
        model_name="patch_mixer",
        pilot_mode="dmrs_pss_sss",
        pilot_tag="398 RE",
        kd_mode="Response+Feature KD",
        alpha=0.3,
        beta=0.1,
        is_teacher=False,
        prev_source="run_03 (100 ep)",
        prev_epochs=100,
        prev_ref_csv="kd_summary",
        prev_ref_key="sp398_patch_mixer_resfeakd",
        prev_note="run_03 used alpha=0.5, beta=0.1",
    ),
    Run04ModelSpec(
        run_name="sp398_compact_yednn_scratch",
        display_label="CompactYeDNN Scratch",
        bar_label="CompactYeDNN\nScratch\n(100->300)",
        group="Same-Pilot (398->398)",
        model_name="compact_yednn",
        pilot_mode="dmrs_pss_sss",
        pilot_tag="398 RE",
        kd_mode="Scratch",
        alpha=0.0,
        beta=0.0,
        is_teacher=False,
        prev_source="run_03 (100 ep)",
        prev_epochs=100,
        prev_ref_csv="kd_summary",
        prev_ref_key="sp398_compact_yednn_scratch",
    ),
    Run04ModelSpec(
        run_name="sp398_compact_yednn_reskd",
        display_label="CompactYeDNN ResKD (a=0.5)",
        bar_label="CompactYeDNN\nResKD\n(100->300)",
        group="Same-Pilot (398->398)",
        model_name="compact_yednn",
        pilot_mode="dmrs_pss_sss",
        pilot_tag="398 RE",
        kd_mode="Response KD",
        alpha=0.5,
        beta=0.0,
        is_teacher=False,
        prev_source="run_03 (100 ep)",
        prev_epochs=100,
        prev_ref_csv="kd_summary",
        prev_ref_key="sp398_compact_yednn_reskd",
    ),
)

ALL_8_SPECS: tuple[Run04ModelSpec, ...] = (TEACHER_SPEC,) + STUDENT_7_SPECS


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None or val == "":
        return "-"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(f):
        return "-"
    return f"{f:.{digits}f}"


def _fmt_signed(val: Any, digits: int = 2) -> str:
    if val is None or val == "":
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


def _to_float_or_nan(val: Any) -> float:
    if val is None or val == "" or val == "-":
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _train_cevit_teacher(
    out_dir: str | Path,
    h5_path: str | Path = DEFAULT_DATASET_H5,
    feature_cache: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    pilot_mode: str = "dmrs_pss_sss",
    input_repr: str = "interp_mask_3ch",
    norm_mode: str = "rms_only",
    epochs: int = 300,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = RUN04_SEED,
    device: str | torch.device = "auto",
    resume: bool = False,
    run_name: str = TEACHER_RUN_NAME,
) -> dict[str, Any]:
    """Train the 300-epoch ``CE-ViT`` Teacher from scratch under the exact KD loop.

    Saves ``best.pt`` (compatible with ``precompute_teacher_cache`` and
    ``_load_dl_model_and_estimator``), ``train_history.csv`` (with columns
    ``epoch, train_loss, val_gt_mse, val_pbch_nmse_db, val_full_nmse_db, lr,
    elapsed_sec``), and ``kd_meta.json``.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_path / "best.pt"
    history_csv_path = out_path / "train_history.csv"
    meta_json_path = out_path / "kd_meta.json"

    if resume and best_ckpt_path.is_file() and history_csv_path.is_file():
        print(f"[Resume] Skipping {run_name}: found {best_ckpt_path}")
        if meta_json_path.is_file():
            with meta_json_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        return {
            "run_name": run_name,
            "model_name": str(ckpt.get("model_name", "ce_vit")),
            "pilot_mode": str(ckpt.get("pilot_mode", pilot_mode)),
            "input_repr": str(ckpt.get("input_repr", input_repr)),
            "norm_mode": str(ckpt.get("norm_mode", norm_mode)),
            "alpha": 0.0,
            "beta": 0.0,
            "teacher_ckpt": "",
            "best_epoch": ckpt.get("best_epoch"),
            "best_val_pbch_nmse_db": ckpt.get("best_val_nmse_db"),
            "best_val_full_nmse_db": ckpt.get("best_val_full_nmse_db"),
            "best_val_gt_mse": ckpt.get("best_val_gt_mse"),
            "best_ckpt": str(best_ckpt_path),
            "resumed": True,
        }

    if norm_mode != "rms_only":
        raise ValueError(
            f"_train_cevit_teacher requires norm_mode='rms_only', got {norm_mode!r}"
        )
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")

    set_seed(seed)
    dev = resolve_device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    repr_mode = validate_input_repr(input_repr)
    in_channels = channels_per_burst_for_input_repr(repr_mode)

    if feature_cache is not None and "train" in feature_cache and "val" in feature_cache:
        tr_feats = feature_cache["train"]
        va_feats = feature_cache["val"]
    else:
        tr_feats = build_split_feature_tensors(
            h5_path=h5_path,
            split="train",
            pilot_mode=pilot_mode,
            input_repr=repr_mode,
            norm_mode=norm_mode,
            target_burst_idx=-1,
        )
        va_feats = build_split_feature_tensors(
            h5_path=h5_path,
            split="val",
            pilot_mode=pilot_mode,
            input_repr=repr_mode,
            norm_mode=norm_mode,
            target_burst_idx=-1,
        )

    # Preload tensors onto target device (GPU VRAM-resident batching avoids CPU DataLoader bottleneck)
    tr_x_dev = tr_feats["x"].to(dev, non_blocking=True)
    tr_y_dev = tr_feats["y"].to(dev, non_blocking=True)
    va_x_dev = va_feats["x"].to(dev, non_blocking=True)
    va_y_dev = va_feats["y"].to(dev, non_blocking=True)
    va_pbch_dev = va_feats["pbch_mask"].to(dev, non_blocking=True)
    n_train = int(tr_x_dev.shape[0])

    model = build_model("ce_vit", in_channels=in_channels).to(dev)
    n_params = count_parameters(model)
    criterion = CombinedKDLoss(alpha=0.0, beta=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )

    print(
        f"\n[Train Teacher] {run_name} | model=ce_vit (params={n_params:,}) | "
        f"pilot={pilot_mode} repr={repr_mode} | alpha=0.0 beta=0.0 | "
        f"epochs={epochs} bs={batch_size} lr={lr} wd={weight_decay} device={dev}"
    )

    t_train_start = time.perf_counter()
    best_val_pbch_nmse_db = float("inf")
    best_val_full_nmse_db = float("inf")
    best_val_gt_mse = float("inf")
    best_epoch = 0
    history_rows: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()

        running_loss = torch.zeros((), dtype=torch.float64, device=dev)
        seen = 0
        perm = torch.randperm(n_train, device=dev)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            x = tr_x_dev[idx]
            y = tr_y_dev[idx]

            optimizer.zero_grad(set_to_none=True)
            h_est = model(x)
            loss, _metrics = criterion(h_est, y)
            loss.backward()
            optimizer.step()

            bs = int(idx.shape[0])
            running_loss += loss.detach().to(torch.float64) * bs
            seen += bs

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = float((running_loss / max(seen, 1)).item())

        val_metrics = _evaluate_student_val_tensors(
            model=model,
            va_x=va_x_dev,
            va_y=va_y_dev,
            va_pbch_mask=va_pbch_dev,
            criterion=criterion,
            use_response_kd=False,
            use_feature_kd=False,
            batch_size=max(batch_size * 4, 512),
        )
        val_gt_mse = val_metrics["val_gt_mse"]
        val_pbch_nmse_db = val_metrics["val_pbch_nmse_db"]
        val_full_nmse_db = val_metrics["val_full_nmse_db"]
        elapsed_sec = time.perf_counter() - t_ep

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_gt_mse": val_gt_mse,
                "val_pbch_nmse_db": val_pbch_nmse_db,
                "val_full_nmse_db": val_full_nmse_db,
                "lr": current_lr,
                "elapsed_sec": elapsed_sec,
            }
        )

        improved = (
            math.isfinite(val_pbch_nmse_db)
            and val_pbch_nmse_db < best_val_pbch_nmse_db
        )
        if improved:
            best_val_pbch_nmse_db = val_pbch_nmse_db
            best_val_full_nmse_db = val_full_nmse_db
            best_val_gt_mse = val_gt_mse
            best_epoch = epoch
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_name": "ce_vit",
                "model_kwargs": {},
                "in_channels": in_channels,
                "best_val_nmse_db": best_val_pbch_nmse_db,
                "best_val_full_nmse_db": best_val_full_nmse_db,
                "best_val_gt_mse": best_val_gt_mse,
                "best_epoch": best_epoch,
                "pilot_mode": pilot_mode,
                "input_repr": repr_mode,
                "temporal_mode": "single_ssb",
                "norm_mode": norm_mode,
                "include_conjugate_diff": False,
                "target_burst_idx": -1,
                "alpha": 0.0,
                "beta": 0.0,
                "teacher_ckpt": "",
                "seed": int(seed),
            }
            torch.save(checkpoint, best_ckpt_path)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs or improved:
            print(
                f"  Epoch {epoch:03d}/{epochs:03d} | "
                f"tr_loss={train_loss:.5f} | val_gt={val_gt_mse:.5f} | "
                f"val_pbch={val_pbch_nmse_db:.3f} dB | lr={current_lr:.2e} | "
                f"{elapsed_sec:.2f}s" + (" *" if improved else "")
            )

    train_time_sec = time.perf_counter() - t_train_start

    del tr_x_dev, tr_y_dev, va_x_dev, va_y_dev, va_pbch_dev
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    with history_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_gt_mse",
                "val_pbch_nmse_db",
                "val_full_nmse_db",
                "lr",
                "elapsed_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(history_rows)

    meta: dict[str, Any] = {
        "run_name": run_name,
        "model_name": "ce_vit",
        "model_kwargs": {},
        "in_channels": in_channels,
        "pilot_mode": pilot_mode,
        "input_repr": repr_mode,
        "norm_mode": norm_mode,
        "temporal_mode": "single_ssb",
        "alpha": 0.0,
        "beta": 0.0,
        "teacher_ckpt": "",
        "dataset": str(h5_path),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_pbch_nmse_db": float(best_val_pbch_nmse_db),
        "best_val_full_nmse_db": float(best_val_full_nmse_db),
        "best_val_gt_mse": float(best_val_gt_mse),
        "train_time_sec": float(train_time_sec),
        "best_ckpt": str(best_ckpt_path),
    }
    with meta_json_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(
        f"[Done] {run_name} | best_val_pbch={best_val_pbch_nmse_db:.3f} dB (ep {best_epoch}) | "
        f"time={train_time_sec:.1f}s -> {best_ckpt_path}"
    )
    return meta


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
        extra_kwargs["num_pilots"] = num_pilots_for_mode(pilot_mode_ckpt)

    model = build_model(model_name, in_channels=in_channels, **extra_kwargs).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    est_fn = build_dl_estimator(
        model=model,
        device=device,
        pilot_mode=pilot_mode_ckpt,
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
    """Build strictly leak-free empirical covariance banks matching run_02/run_03."""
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


def _load_csv_by_estimator(csv_path: Path) -> dict[str, dict[str, str]]:
    """Read a summary CSV in read-only mode keyed by ``Estimator``."""
    if not csv_path.is_file():
        print(f"[Warning] Reference CSV not found (skipping): {csv_path}")
        return {}
    rows: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = str(row.get("Estimator", "")).strip()
            if key:
                rows[key] = row
    return rows


def _load_val_history_curve(history_csv: Path) -> tuple[list[int], list[float]]:
    """Load ``(epochs, val_pbch_nmse_db)`` curve from a run's ``train_history.csv``."""
    epochs_list: list[int] = []
    vals_list: list[float] = []
    if not history_csv.is_file():
        return epochs_list, vals_list
    with history_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ep_raw = row.get("epoch")
            val_raw = row.get("val_pbch_nmse_db", row.get("val_nmse_db"))
            if ep_raw is None or val_raw is None:
                continue
            try:
                ep = int(float(ep_raw))
                val = float(val_raw)
            except ValueError:
                continue
            if math.isfinite(val):
                epochs_list.append(ep)
                vals_list.append(val)
    return epochs_list, vals_list


def _plot_val_nmse_convergence(
    run04_dir: Path,
    epochs_total: int,
    out_path: Path,
) -> None:
    """Multi-line plot of Epoch 1..300 vs Val PBCH NMSE (dB) with ep 60 & 100 markers."""
    style_specs: list[tuple[str, str, str, str, float]] = [
        (TEACHER_RUN_NAME, f"CE-ViT Teacher ({epochs_total} ep)", "-", "#111827", 2.3),
        ("sp398_patch_mixer_scratch", "PatchMixer Scratch", "--", "#2563EB", 1.5),
        ("sp398_patch_mixer_reskd", "PatchMixer ResKD (α=0.3)", "-", "#DC2626", 2.0),
        ("sp398_patch_mixer_resfeakd", "PatchMixer Res+FeaKD (α=0.3, β=0.1)", "-.", "#D97706", 1.6),
        ("sp398_flat_resmlp_scratch", "FlatResMLP Scratch", "--", "#10B981", 1.4),
        ("sp398_flat_resmlp_reskd", "FlatResMLP ResKD (α=0.5)", "-", "#047857", 1.8),
        ("sp398_compact_yednn_scratch", "CompactYeDNN Scratch", "--", "#A855F7", 1.4),
        ("sp398_compact_yednn_reskd", "CompactYeDNN ResKD (α=0.5)", "-", "#6D28D9", 1.8),
    ]

    fig = Figure(figsize=(11.5, 6.2))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    max_ep_seen = 1
    all_y: list[float] = []

    for run_name, label, ls, color, lw in style_specs:
        hist_csv = run04_dir / run_name / "train_history.csv"
        eps, vals = _load_val_history_curve(hist_csv)
        if not eps:
            continue
        max_ep_seen = max(max_ep_seen, max(eps))
        all_y.extend(vals)
        best_idx = int(np.argmin(vals))
        best_ep = eps[best_idx]
        best_val = vals[best_idx]

        ax.plot(
            eps,
            vals,
            linestyle=ls,
            color=color,
            linewidth=lw,
            alpha=0.92,
            label=f"{label} [best ep {best_ep}: {best_val:.2f} dB]",
        )
        ax.scatter(
            [best_ep],
            [best_val],
            color=color,
            s=36,
            zorder=6,
            edgecolors="white",
            linewidths=0.7,
        )

    # Vertical reference markers at epoch 60 (run_02 Teacher) and epoch 100 (run_03 Students)
    y_top = max(all_y) if all_y else -12.0
    y_bot = min(all_y) if all_y else -20.0
    y_span = max(y_top - y_bot, 1.0)
    ax.set_ylim(y_bot - 0.08 * y_span, y_top + 0.10 * y_span)
    y_label_pos = y_top + 0.04 * y_span

    if max_ep_seen >= 60:
        ax.axvline(60, color="#4B5563", linestyle=":", linewidth=1.6, zorder=2)
        ax.text(
            57,
            y_label_pos,
            "run_02 Teacher\n(ep 60)",
            fontsize=8.5,
            color="#374151",
            fontweight="bold",
            va="top",
            ha="right",
        )
    if max_ep_seen >= 100:
        ax.axvline(100, color="#1F2937", linestyle="--", linewidth=1.6, zorder=2)
        ax.text(
            103,
            y_label_pos,
            "run_03 Students\n(ep 100)",
            fontsize=8.5,
            color="#111827",
            fontweight="bold",
            va="top",
            ha="left",
        )

    ax.set_xlim(1, max(max_ep_seen, 1) + 2)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Validation PBCH NMSE (dB) [Lower is Better]")
    ax.set_title(
        f"run_04_ep{epochs_total}: Validation PBCH NMSE Convergence (398 RE, AdamW + CosineAnnealingLR)"
    )
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_epoch_gain_bar(
    prev_cont_map: Mapping[str, float],
    cur_cont_map: Mapping[str, float],
    lmmse_cont_db: float | None,
    oracle_cont_db: float | None,
    epochs_total: int,
    out_path: Path,
) -> None:
    """Grouped bar chart comparing run_02 (60 ep) / run_03 (100 ep) vs run_04 (300 ep)."""
    labels = [spec.bar_label for spec in ALL_8_SPECS]
    prev_vals = [float(prev_cont_map.get(spec.run_name, float("nan"))) for spec in ALL_8_SPECS]
    cur_vals = [float(cur_cont_map.get(spec.run_name, float("nan"))) for spec in ALL_8_SPECS]

    finite_vals = [v for v in prev_vals + cur_vals if math.isfinite(v)]
    if lmmse_cont_db is not None and math.isfinite(lmmse_cont_db):
        finite_vals.append(lmmse_cont_db)
    if oracle_cont_db is not None and math.isfinite(oracle_cont_db):
        finite_vals.append(oracle_cont_db)

    y_base = math.ceil(max(finite_vals)) + 1.5 if finite_vals else -12.0
    y_top = math.floor(min(finite_vals)) - 2.0 if finite_vals else -21.0

    x = np.arange(len(ALL_8_SPECS), dtype=np.float64)
    width = 0.36

    fig = Figure(figsize=(13.5, 6.2))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    prev_heights = [
        (v - y_base) if math.isfinite(v) else 0.0 for v in prev_vals
    ]
    cur_heights = [
        (v - y_base) if math.isfinite(v) else 0.0 for v in cur_vals
    ]

    ax.bar(
        x - width / 2.0,
        prev_heights,
        width=width,
        bottom=y_base,
        color="#93C5FD",
        edgecolor="#1D4ED8",
        linewidth=1.0,
        label="Previous (run_02 60 ep / run_03 100 ep)",
        zorder=3,
    )
    ax.bar(
        x + width / 2.0,
        cur_heights,
        width=width,
        bottom=y_base,
        color="#EF4444",
        edgecolor="#991B1B",
        linewidth=1.0,
        label=f"run_04_ep{epochs_total} ({epochs_total} ep)",
        zorder=3,
    )

    # Reference classical lines
    if lmmse_cont_db is not None and math.isfinite(lmmse_cont_db):
        ax.axhline(
            lmmse_cont_db,
            color="#8C564B",
            linestyle="--",
            linewidth=1.3,
            zorder=2,
            label=f"Practical 2D LMMSE 398 RE ({lmmse_cont_db:.2f} dB)",
        )
    if oracle_cont_db is not None and math.isfinite(oracle_cont_db):
        ax.axhline(
            oracle_cont_db,
            color="#111827",
            linestyle=":",
            linewidth=1.5,
            zorder=2,
            label=f"Empirical Oracle LMMSE 398 RE ({oracle_cont_db:.2f} dB)",
        )

    # Inverted y-axis so more negative (better) NMSE bars extend upward cleanly
    ax.set_ylim(y_base, y_top)

    for idx in range(len(ALL_8_SPECS)):
        pv = prev_vals[idx]
        cv = cur_vals[idx]
        if math.isfinite(pv):
            ax.text(
                x[idx] - width / 2.0,
                pv - 0.12,
                f"{pv:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1E3A8A",
                zorder=6,
            )
        if math.isfinite(cv):
            ax.text(
                x[idx] + width / 2.0,
                cv - 0.12,
                f"{cv:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#7F1D1D",
                zorder=6,
            )
        if math.isfinite(pv) and math.isfinite(cv):
            delta = cv - pv
            badge_y = min(pv, cv) - 0.65
            badge_color = "#065F46" if delta <= 0.0 else "#B91C1C"
            ax.text(
                x[idx],
                badge_y,
                f"Δ={delta:+.2f} dB",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=badge_color,
                zorder=7,
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "#F9FAFB",
                    "edgecolor": badge_color,
                    "alpha": 0.92,
                    "linewidth": 0.8,
                },
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Continuous Test (0~400 Hz) PBCH NMSE (dB) [Lower / Taller is Better]")
    ax.set_title(
        f"Epoch Scaling Gain: run_02 (60 ep) / run_03 (100 ep) vs. run_04_ep{epochs_total} ({epochs_total} ep)",
        pad=38,
    )
    ax.grid(True, axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
        fontsize=8.5,
        framealpha=0.92,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_run04_nmse_vs_snr(
    trials_by_slice: Mapping[str, Sequence[Mapping[str, Any]]],
    epochs_total: int,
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
        (TEACHER_RUN_NAME, f"CE-ViT Teacher ({epochs_total} ep)", "-", "o", "#1F77B4"),
        ("sp398_patch_mixer_reskd", f"PatchMixer ResKD ({epochs_total} ep, α=0.3)", "-", "s", "#E45756"),
        ("sp398_flat_resmlp_reskd", f"FlatResMLP ResKD ({epochs_total} ep, α=0.5)", "-", "^", "#2CA02C"),
        ("sp398_compact_yednn_reskd", f"CompactYeDNN ResKD ({epochs_total} ep, α=0.5)", "-", "D", "#9467BD"),
        ("Practical 2D LMMSE (398 RE)", "Practical 2D LMMSE (398 RE)", "-.", None, "#8C564B"),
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
            lw = (
                1.9
                if est_key
                in (
                    "LS + 2D Interp (398 RE)",
                    "Empirical Oracle LMMSE (398 RE)",
                    TEACHER_RUN_NAME,
                )
                else 1.5
            )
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
            ax.legend(loc="upper right", fontsize=7.2)

    fig.suptitle(
        f"run_04_ep{epochs_total} High-Epoch Benchmark: PBCH NMSE vs. SNR (398 RE, 5 dB Bins)",
        fontsize=12,
        y=1.02,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Execute run_04_ep300 high-epoch (300 epochs) fair channel NMSE comparison "
            "benchmark (CE-ViT Teacher + 7 Same-Pilot 398-RE Students)."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help=f"Root output directory for run_04_ep300 artifacts (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET_H5,
        help=f"Path to master HDF5 dataset (default: {DEFAULT_DATASET_H5}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=300,
        help="Training epochs for Teacher and all 7 Student runs (default: 300).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Mini-batch size (default: 128).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Initial AdamW learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay (default: 1e-4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RUN04_SEED,
        help=f"Random seed (default: {RUN04_SEED}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: 'auto', 'cuda:0', or 'cpu'.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Skip any run whose best.pt AND train_history.csv already exist.",
    )
    parser.add_argument(
        "--run03-summary-csv",
        type=str,
        default=DEFAULT_RUN03_SUMMARY_CSV,
        help=f"Read-only path to run_03 kd_summary.csv (default: {DEFAULT_RUN03_SUMMARY_CSV}).",
    )
    parser.add_argument(
        "--run03-sweep-csv",
        type=str,
        default=DEFAULT_RUN03_SWEEP_CSV,
        help=f"Read-only path to run_03 kd_alpha_sweep.csv (default: {DEFAULT_RUN03_SWEEP_CSV}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    dev = resolve_device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    run04_dir = Path(args.out_dir)
    if not run04_dir.is_absolute():
        run04_dir = REPO_ROOT / run04_dir
    summary_dir = run04_dir / "ablation_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    master_h5 = Path(args.dataset)
    if not master_h5.is_absolute():
        master_h5 = REPO_ROOT / master_h5
    ped_h5 = REPO_ROOT / "results" / "run_02" / "test_slice_ped_3kmh.h5"
    veh_h5 = REPO_ROOT / "results" / "run_02" / "test_slice_veh_120kmh.h5"
    for p in (master_h5, ped_h5, veh_h5):
        if not p.is_file():
            raise FileNotFoundError(f"Required HDF5 dataset not found: {p}")

    run03_summary_csv = Path(args.run03_summary_csv)
    if not run03_summary_csv.is_absolute():
        run03_summary_csv = REPO_ROOT / run03_summary_csv
    run03_sweep_csv = Path(args.run03_sweep_csv)
    if not run03_sweep_csv.is_absolute():
        run03_sweep_csv = REPO_ROOT / run03_sweep_csv

    # Lazy shared 398-RE feature cache (reused across Teacher + all 7 Students)
    shared_feature_cache: dict[str, dict[str, torch.Tensor]] | None = None

    def _get_shared_feature_cache() -> dict[str, dict[str, torch.Tensor]]:
        nonlocal shared_feature_cache
        if shared_feature_cache is None:
            t_fc = time.perf_counter()
            print(
                "[Feature Cache] Precomputing 'dmrs_pss_sss' "
                "(interp_mask_3ch, rms_only) for train/val..."
            )
            shared_feature_cache = {
                "train": build_split_feature_tensors(
                    h5_path=master_h5,
                    split="train",
                    pilot_mode="dmrs_pss_sss",
                    input_repr="interp_mask_3ch",
                    norm_mode="rms_only",
                    target_burst_idx=-1,
                ),
                "val": build_split_feature_tensors(
                    h5_path=master_h5,
                    split="val",
                    pilot_mode="dmrs_pss_sss",
                    input_repr="interp_mask_3ch",
                    norm_mode="rms_only",
                    target_burst_idx=-1,
                ),
            }
            print(f"[Feature Cache] Ready in {time.perf_counter() - t_fc:.2f}s")
        return shared_feature_cache

    train_meta: dict[str, dict[str, Any]] = {}
    ckpt_paths: dict[str, Path] = {}

    # ------------------------------------------------------------------
    # Stage 1: Train 300-Epoch CE-ViT Teacher (1 run)
    # ------------------------------------------------------------------
    print(f"\n=== Stage 1: Train {args.epochs}-Epoch CE-ViT Teacher ({TEACHER_RUN_NAME}) ===")
    teacher_out_dir = run04_dir / TEACHER_RUN_NAME
    teacher_best_pt = teacher_out_dir / "best.pt"
    teacher_hist_csv = teacher_out_dir / "train_history.csv"
    ckpt_paths[TEACHER_RUN_NAME] = teacher_best_pt

    teacher_needs_run = not (
        args.resume and teacher_best_pt.is_file() and teacher_hist_csv.is_file()
    )
    t_feat_cache = _get_shared_feature_cache() if teacher_needs_run else None
    train_meta[TEACHER_RUN_NAME] = _train_cevit_teacher(
        out_dir=teacher_out_dir,
        h5_path=master_h5,
        feature_cache=t_feat_cache,
        pilot_mode="dmrs_pss_sss",
        input_repr="interp_mask_3ch",
        norm_mode="rms_only",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=dev,
        resume=args.resume,
        run_name=TEACHER_RUN_NAME,
    )

    # ------------------------------------------------------------------
    # Stage 2: Precompute Frozen teacher_ce_vit_ep300 Cache
    # ------------------------------------------------------------------
    print(f"\n=== Stage 2: Precompute Frozen {TEACHER_RUN_NAME} Teacher Cache ===")
    any_kd_student_needs_run = any(
        (spec.alpha > 0.0 or spec.beta > 0.0)
        and not (
            args.resume
            and (run04_dir / spec.run_name / "best.pt").is_file()
            and (run04_dir / spec.run_name / "train_history.csv").is_file()
        )
        for spec in STUDENT_7_SPECS
    )
    teacher_cache: dict[str, dict[str, torch.Tensor]] | None = None
    if any_kd_student_needs_run:
        teacher_cache = precompute_teacher_cache(
            teacher_ckpt_path=teacher_best_pt,
            h5_path=master_h5,
            splits=("train", "val"),
            batch_size=256,
            device=dev,
        )
    else:
        print(
            "[Resume] All KD student runs already have best.pt & train_history.csv; "
            "skipping Teacher cache precomputation."
        )

    # ------------------------------------------------------------------
    # Stage 3: Train 7 Same-Pilot (398 -> 398 RE) Students for 300 Epochs
    # ------------------------------------------------------------------
    print(
        f"\n=== Stage 3: Train 7 Same-Pilot (398 -> 398 RE) Students ({args.epochs} Epochs) ==="
    )
    for idx, spec in enumerate(STUDENT_7_SPECS, 1):
        run_out = run04_dir / spec.run_name
        best_pt = run_out / "best.pt"
        hist_csv = run_out / "train_history.csv"
        ckpt_paths[spec.run_name] = best_pt

        needs_run = not (args.resume and best_pt.is_file() and hist_csv.is_file())
        uses_kd = spec.alpha > 0.0 or spec.beta > 0.0
        s_cache = _get_shared_feature_cache() if needs_run else None
        t_cache = teacher_cache if (needs_run and uses_kd) else None

        print(
            f"\n--- [{idx}/7] {spec.run_name} "
            f"({spec.model_name}, {spec.kd_mode}, alpha={spec.alpha}, beta={spec.beta}) ---"
        )
        meta = train_kd_student(
            model_name=spec.model_name,
            out_dir=run_out,
            h5_path=master_h5,
            teacher_ckpt=teacher_best_pt if uses_kd else None,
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

    # Free training caches before unified evaluation
    teacher_cache = None
    shared_feature_cache = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 4: Unified Synthetic NMSE Evaluation + Complexity Profiling
    # ------------------------------------------------------------------
    print("\n=== Stage 4: Unified Synthetic NMSE Evaluation & Complexity Profiling ===")
    estimators: dict[str, EstimatorFn] = {}
    model_meta: dict[str, dict[str, Any]] = {}
    complexity_map: dict[str, dict[str, Any]] = {}

    for spec in ALL_8_SPECS:
        model, est_fn, info = _load_dl_model_and_estimator(
            ckpt_paths[spec.run_name], device=dev
        )
        estimators[spec.run_name] = est_fn
        prof = _profile_model_both_devices(
            model, in_channels=int(info["in_channels"]), eval_device=dev
        )
        complexity_map[spec.run_name] = prof
        tm = train_meta.get(spec.run_name, {})
        model_meta[spec.run_name] = {
            "group": spec.group,
            "model_name": spec.model_name,
            "pilot": spec.pilot_tag,
            "kd_mode": spec.kd_mode,
            "alpha": None if spec.is_teacher else spec.alpha,
            "beta": None if spec.is_teacher else spec.beta,
            "epochs": args.epochs,
            "best_epoch": info["best_epoch"],
            "best_val_nmse_db": info["best_val_nmse_db"],
            "train_time_sec": tm.get("train_time_sec"),
        }

    teacher_params = max(int(complexity_map[TEACHER_RUN_NAME]["params"]), 1)
    teacher_flops = max(int(complexity_map[TEACHER_RUN_NAME]["flops"]), 1)

    # Classical 398-RE Baselines
    cls_398 = make_classical_estimators(pilot_mode="dmrs_pss_sss", include_oracle=False)
    cov_banks = _build_empirical_cov_banks(master_h5)

    def _make_emp_oracle(slice_key_ref: str) -> EstimatorFn:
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
                pilot_mode="dmrs_pss_sss",
            )

        return _fn

    classical_specs = [
        ("LS + 2D Interp (398 RE)", "398 RE", cls_398["LS + 2D Interp"]),
        ("Practical 2D LMMSE (398 RE)", "398 RE", cls_398["Practical 2D LMMSE"]),
        ("Empirical Oracle LMMSE (398 RE)", "398 RE", None),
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
            "epochs": None,
            "best_epoch": None,
            "best_val_nmse_db": None,
            "train_time_sec": None,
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
        slice_estimators["Empirical Oracle LMMSE (398 RE)"] = _make_emp_oracle(slice_key)
        print(
            f"Evaluating {len(slice_estimators)} estimators on {slice_label} (N={len(samples)})..."
        )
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
    # Stage 5: Real NRdump 26-Window Read-Only Evaluation (EVM % + CRC-24C)
    # ------------------------------------------------------------------
    print("\n=== Stage 5: Real NRdump 26-Window Read-Only Evaluation (EVM % + CRC-24C) ===")
    t_nr = time.perf_counter()
    nrdump_estimators: dict[str, EstimatorFn] = {
        spec.run_name: estimators[spec.run_name] for spec in ALL_8_SPECS
    }
    nrdump_estimators["Practical 2D LMMSE (398 RE)"] = cls_398["Practical 2D LMMSE"]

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
    # Stage 6: Read-Only Comparison vs run_02 (60 ep) & run_03 (100 ep) + Plots
    # ------------------------------------------------------------------
    print("\n=== Stage 6: Comparison vs. run_02 (60 ep) & run_03 (100 ep), Report & Plots ===")
    ref_tables = {
        "kd_summary": _load_csv_by_estimator(run03_summary_csv),
        "kd_alpha_sweep": _load_csv_by_estimator(run03_sweep_csv),
    }

    prev_ref_map: dict[str, dict[str, Any]] = {}
    prev_cont_map: dict[str, float] = {}
    cur_cont_map: dict[str, float] = {}

    for spec in ALL_8_SPECS:
        ref_row = ref_tables.get(spec.prev_ref_csv, {}).get(spec.prev_ref_key)
        prev_cont = _to_float_or_nan(
            ref_row.get("Cont_0_400Hz_NMSE_PBCH_dB") if ref_row else None
        )
        prev_ped = _to_float_or_nan(
            ref_row.get("Ped_3kmh_NMSE_PBCH_dB") if ref_row else None
        )
        prev_veh = _to_float_or_nan(
            ref_row.get("Veh_120kmh_NMSE_PBCH_dB") if ref_row else None
        )
        prev_best_ep = (
            ref_row.get("Best_Epoch", "") if ref_row is not None else ""
        )
        cur_cont = float(summary_by_slice["continuous"][spec.run_name]["NMSE_PBCH_dB"])
        cur_ped = float(summary_by_slice["ped_3kmh"][spec.run_name]["NMSE_PBCH_dB"])
        cur_veh = float(summary_by_slice["veh_120kmh"][spec.run_name]["NMSE_PBCH_dB"])

        prev_cont_map[spec.run_name] = prev_cont
        cur_cont_map[spec.run_name] = cur_cont
        prev_ref_map[spec.run_name] = {
            "prev_source": spec.prev_source,
            "prev_epochs": spec.prev_epochs,
            "prev_ref_key": spec.prev_ref_key,
            "prev_best_epoch": prev_best_ep,
            "prev_cont_pbch_db": prev_cont,
            "prev_ped_pbch_db": prev_ped,
            "prev_veh_pbch_db": prev_veh,
            "delta_cont_db": (cur_cont - prev_cont) if math.isfinite(prev_cont) else float("nan"),
            "delta_ped_db": (cur_ped - prev_ped) if math.isfinite(prev_ped) else float("nan"),
            "delta_veh_db": (cur_veh - prev_veh) if math.isfinite(prev_veh) else float("nan"),
        }

    ordered_keys: list[str] = [s.run_name for s in ALL_8_SPECS] + [
        c[0] for c in classical_specs
    ]

    def _build_summary_row(key: str) -> dict[str, Any]:
        meta = model_meta[key]
        prof = complexity_map.get(key)
        c_agg = summary_by_slice["continuous"][key]
        p_agg = summary_by_slice["ped_3kmh"][key]
        v_agg = summary_by_slice["veh_120kmh"][key]
        nr = nrdump_agg.get(key)
        prev = prev_ref_map.get(key)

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
            "Epochs": meta["epochs"] if meta["epochs"] is not None else "",
            "Params": params if params is not None else "",
            "FLOPs": flops if flops is not None else "",
            "MFLOPs": _fmt_mflops(flops) if flops is not None else "",
            "Param_Compression_x": _fmt(p_comp, 2) if p_comp is not None else "",
            "FLOPs_Compression_x": _fmt(f_comp, 2) if f_comp is not None else "",
            "GPU_Latency_ms": _fmt(prof["gpu_latency_ms"], 3) if prof else "",
            "CPU_Latency_ms": _fmt(prof["cpu_latency_ms"], 3) if prof else "",
            "Best_Epoch": meta["best_epoch"] if meta["best_epoch"] is not None else "",
            "Val_PBCH_NMSE_dB": _fmt(meta["best_val_nmse_db"], 3)
            if meta["best_val_nmse_db"] is not None
            else "",
            "Cont_0_400Hz_NMSE_PBCH_dB": _fmt(c_agg["NMSE_PBCH_dB"], 3),
            "Cont_0_400Hz_NMSE_Full_dB": _fmt(c_agg["NMSE_Full_dB"], 3),
            "Ped_3kmh_NMSE_PBCH_dB": _fmt(p_agg["NMSE_PBCH_dB"], 3),
            "Ped_3kmh_NMSE_Full_dB": _fmt(p_agg["NMSE_Full_dB"], 3),
            "Veh_120kmh_NMSE_PBCH_dB": _fmt(v_agg["NMSE_PBCH_dB"], 3),
            "Veh_120kmh_NMSE_Full_dB": _fmt(v_agg["NMSE_Full_dB"], 3),
            "Prev_Source": prev["prev_source"] if prev else "",
            "Prev_Epochs": prev["prev_epochs"] if prev else "",
            "Prev_Estimator": prev["prev_ref_key"] if prev else "",
            "Prev_Best_Epoch": prev["prev_best_epoch"] if prev else "",
            "Prev_Cont_0_400Hz_NMSE_PBCH_dB": _fmt(prev["prev_cont_pbch_db"], 3)
            if prev and math.isfinite(prev["prev_cont_pbch_db"])
            else "",
            "Delta_Epoch_Cont_PBCH_dB": _fmt_signed(prev["delta_cont_db"], 3)
            if prev and math.isfinite(prev["delta_cont_db"])
            else "",
            "Prev_Ped_3kmh_NMSE_PBCH_dB": _fmt(prev["prev_ped_pbch_db"], 3)
            if prev and math.isfinite(prev["prev_ped_pbch_db"])
            else "",
            "Delta_Epoch_Ped_PBCH_dB": _fmt_signed(prev["delta_ped_db"], 3)
            if prev and math.isfinite(prev["delta_ped_db"])
            else "",
            "Prev_Veh_120kmh_NMSE_PBCH_dB": _fmt(prev["prev_veh_pbch_db"], 3)
            if prev and math.isfinite(prev["prev_veh_pbch_db"])
            else "",
            "Delta_Epoch_Veh_PBCH_dB": _fmt_signed(prev["delta_veh_db"], 3)
            if prev and math.isfinite(prev["delta_veh_db"])
            else "",
            "NRdump_N_Windows": nr["N_Windows"] if nr else "",
            "NRdump_N_CRC_Pass": nr["N_CRC_Pass"] if nr else "",
            "NRdump_CRC_Pass_Pct": _fmt(nr["CRC_Pass_Pct"], 2) if nr else "",
            "NRdump_EVM_Pct": _fmt(nr["EVM_Pct"], 2) if nr else "",
            "Train_Time_s": _fmt(meta["train_time_sec"], 1)
            if meta["train_time_sec"] is not None
            else "",
        }

    # 1. epoch_comparison_summary.csv
    summary_rows = [_build_summary_row(k) for k in ordered_keys]
    summary_csv_path = summary_dir / "epoch_comparison_summary.csv"
    with summary_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # 2. Figures
    fig_conv_path = summary_dir / "fig_run04_val_nmse_convergence.png"
    fig_bar_path = summary_dir / "fig_run04_epoch_gain_bar.png"
    fig_snr_path = summary_dir / "fig_run04_nmse_vs_snr.png"

    _plot_val_nmse_convergence(
        run04_dir=run04_dir,
        epochs_total=args.epochs,
        out_path=fig_conv_path,
    )
    _plot_epoch_gain_bar(
        prev_cont_map=prev_cont_map,
        cur_cont_map=cur_cont_map,
        lmmse_cont_db=float(
            summary_by_slice["continuous"]["Practical 2D LMMSE (398 RE)"]["NMSE_PBCH_dB"]
        ),
        oracle_cont_db=float(
            summary_by_slice["continuous"]["Empirical Oracle LMMSE (398 RE)"]["NMSE_PBCH_dB"]
        ),
        epochs_total=args.epochs,
        out_path=fig_bar_path,
    )
    _plot_run04_nmse_vs_snr(
        trials_by_slice=trials_by_slice,
        epochs_total=args.epochs,
        out_path=fig_snr_path,
    )

    # 3. epoch_comparison_report.md
    elapsed_total = time.perf_counter() - t_start
    t_prof = complexity_map[TEACHER_RUN_NAME]
    t_cont_pbch = float(summary_by_slice["continuous"][TEACHER_RUN_NAME]["NMSE_PBCH_dB"])
    t_ped_pbch = float(summary_by_slice["ped_3kmh"][TEACHER_RUN_NAME]["NMSE_PBCH_dB"])
    t_veh_pbch = float(summary_by_slice["veh_120kmh"][TEACHER_RUN_NAME]["NMSE_PBCH_dB"])
    t_best_ep = model_meta[TEACHER_RUN_NAME]["best_epoch"]

    lines: list[str] = [
        f"# run_04_ep{args.epochs} High-Epoch ({args.epochs} Epochs) Fair Channel NMSE Comparison Report",
        "",
        "## Experiment Setup",
        "",
        f"- **Common Training Protocol (All 8 Runs)**: `AdamW(lr={args.lr}, weight_decay={args.weight_decay})`, `CosineAnnealingLR(T_max={args.epochs}, eta_min=1e-6)`, `epochs={args.epochs}`, `batch_size={args.batch_size}`, `seed={args.seed}`.",
        "- **Dataset & Features**: `results/run_02/dataset_master.h5` (Zero-Leakage 16k/2k/2k, `0~400 Hz`, `pilot_mode=dmrs_pss_sss` 398 RE, `input_repr=interp_mask_3ch`, `norm_mode=rms_only`).",
        f"- **Stage 1 Teacher (`{TEACHER_RUN_NAME}`)**: `CE-ViT` trained from scratch for `{args.epochs}` epochs (best epoch `{t_best_ep}`):",
        f"  - Complexity: `{_fmt_int(teacher_params)}` params, `{_fmt_mflops(teacher_flops)}` MFLOPs, GPU `{_fmt(t_prof['gpu_latency_ms'], 3)}` ms, CPU `{_fmt(t_prof['cpu_latency_ms'], 3)}` ms",
        f"  - Teacher PBCH NMSE: Continuous `{t_cont_pbch:.2f}` dB | Ped 3 km/h `{t_ped_pbch:.2f}` dB | Veh 120 km/h `{t_veh_pbch:.2f}` dB",
        "- **Read-Only Reference Baselines**: `results/run_03/ablation_summary/kd_summary.csv` (run_02 60-ep Teacher & run_03 100-ep Students) and `kd_alpha_sweep.csv` (`sweep_alpha_0.3` for `patch_mixer` `α=0.3`).",
        "- **Synthetic Evaluation (`eval_bler=False`)**: Continuous `0~400 Hz` (`N=2,000`), Pedestrian `3 km/h` (`N=1,000`), Vehicular `120 km/h` (`N=1,000`).",
        "- **Real Signal Validation**: Read-Only USRP B210 `NRdump` 26-window EVM (%) & CRC-24C pass rate.",
        f"- **Total Pipeline Elapsed**: `{elapsed_total:.1f}s`",
        "",
        f"## Table 1. 60/100 ep vs. {args.epochs} ep Test PBCH NMSE Comparison (`Δ_Epoch = NMSE_{args.epochs}ep - NMSE_prev_ep`)",
        "",
        "Negative `Δ_Epoch` indicates lower PBCH NMSE (better channel estimation) from extended high-epoch training. `Best Ep` tracks the validation PBCH NMSE optimum for convergence/overfitting inspection.",
        "",
        f"| Run | Model | KD Mode (α, β) | Prev Exp | Prev Best Ep | Prev Cont (dB) | {args.epochs}ep Best Ep | {args.epochs}ep Cont (dB) | Cont Δ_Epoch (dB) | Ped Δ_Epoch (dB) | Veh Δ_Epoch (dB) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for spec in ALL_8_SPECS:
        prev = prev_ref_map[spec.run_name]
        cur_best_ep = model_meta[spec.run_name]["best_epoch"]
        cur_cont = summary_by_slice["continuous"][spec.run_name]["NMSE_PBCH_dB"]
        kd_desc = (
            "Teacher (Scratch)"
            if spec.is_teacher
            else f"{spec.kd_mode} ({spec.alpha:.1f}, {spec.beta:.1f})"
        )
        lines.append(
            f"| `{spec.run_name}` | `{spec.model_name}` | {kd_desc} | {spec.prev_source} | "
            f"{prev['prev_best_epoch'] or '-'} | {_fmt(prev['prev_cont_pbch_db'], 2)} | "
            f"{cur_best_ep if cur_best_ep is not None else '-'} | {_fmt(cur_cont, 2)} | "
            f"{_fmt_signed(prev['delta_cont_db'], 2)} | {_fmt_signed(prev['delta_ped_db'], 2)} | "
            f"{_fmt_signed(prev['delta_veh_db'], 2)} |"
        )

    lines.extend(
        [
            "",
            "> **Reference Matching Notes**:",
            f"> - `{TEACHER_RUN_NAME}` compares against `run_02` `teacher::ce_vit_398_interp3` (60 epochs, `Adam + ReduceLROnPlateau`).",
            "> - `sp398_patch_mixer_reskd` (`α=0.3, β=0.0`) compares against `run_03` `sweep_alpha_0.3` (`α=0.3, β=0.0`, 100 epochs).",
            "> - `sp398_patch_mixer_resfeakd` (`α=0.3, β=0.1`) compares against `run_03` `sp398_patch_mixer_resfeakd` (`α=0.5, β=0.1`, 100 epochs).",
            "",
            f"## Table 2. Same-Pilot (`398 -> 398 RE`) {args.epochs} ep KD Gain (`Δ_KD = KD - Scratch` & Gap to {args.epochs} ep Teacher)",
            "",
            "Negative `Δ_KD` indicates KD improves over Scratch at the same epoch budget; negative `Gap to Teacher` indicates the Student surpasses the high-epoch `CE-ViT` Teacher.",
            "",
            f"| Architecture | KD Variant | α | β | Cont Scratch (dB) | Cont KD (dB) | Cont Δ_KD (dB) | Ped Δ_KD (dB) | Veh Δ_KD (dB) | Gap to {args.epochs}ep Teacher (dB) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    sp_pairs = [
        ("flat_resmlp", "Response KD", "sp398_flat_resmlp_scratch", "sp398_flat_resmlp_reskd", 0.5, 0.0),
        ("patch_mixer", "Response KD", "sp398_patch_mixer_scratch", "sp398_patch_mixer_reskd", 0.3, 0.0),
        ("patch_mixer", "Response+Feature KD", "sp398_patch_mixer_scratch", "sp398_patch_mixer_resfeakd", 0.3, 0.1),
        ("compact_yednn", "Response KD", "sp398_compact_yednn_scratch", "sp398_compact_yednn_reskd", 0.5, 0.0),
    ]
    for arch, variant, sc_k, kd_k, a_v, b_v in sp_pairs:
        c_sc = float(summary_by_slice["continuous"][sc_k]["NMSE_PBCH_dB"])
        c_kd = float(summary_by_slice["continuous"][kd_k]["NMSE_PBCH_dB"])
        p_d = float(summary_by_slice["ped_3kmh"][kd_k]["NMSE_PBCH_dB"]) - float(
            summary_by_slice["ped_3kmh"][sc_k]["NMSE_PBCH_dB"]
        )
        v_d = float(summary_by_slice["veh_120kmh"][kd_k]["NMSE_PBCH_dB"]) - float(
            summary_by_slice["veh_120kmh"][sc_k]["NMSE_PBCH_dB"]
        )
        lines.append(
            f"| `{arch}` | {variant} | {a_v:.1f} | {b_v:.1f} | "
            f"{_fmt(c_sc, 2)} | {_fmt(c_kd, 2)} | {_fmt_signed(c_kd - c_sc, 2)} | "
            f"{_fmt_signed(p_d, 2)} | {_fmt_signed(v_d, 2)} | {_fmt_signed(c_kd - t_cont_pbch, 2)} |"
        )

    lines.extend(
        [
            "",
            "## Table 3. Complexity & Real `NRdump` 26-Window Read-Only Evaluation (EVM % + CRC-24C)",
            "",
            "| Estimator | Model | Params | Param Comp. | MFLOPs | FLOPs Comp. | GPU (ms) | CPU (ms) | NRdump Det. | CRC Pass | CRC Pass (%) | EVM (%) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
        ]
    )

    for key in list(nrdump_estimators.keys()):
        m = model_meta[key]
        prof = complexity_map.get(key)
        nr = nrdump_agg[key]
        if prof is not None:
            p_comp = teacher_params / max(int(prof["params"]), 1)
            f_comp = teacher_flops / max(int(prof["flops"]), 1)
            comp_str = (
                f"{_fmt_int(prof['params'])} | {p_comp:.2f}x | "
                f"{_fmt_mflops(prof['flops'])} | {f_comp:.2f}x | "
                f"{_fmt(prof['gpu_latency_ms'], 3)} | {_fmt(prof['cpu_latency_ms'], 3)}"
            )
        else:
            comp_str = "- | - | - | - | - | -"
        lines.append(
            f"| `{key}` | `{m['model_name']}` | {comp_str} | "
            f"{nr['N_Detected']} | {nr['N_CRC_Pass']}/{nr['N_Windows']} | "
            f"{_fmt(nr['CRC_Pass_Pct'], 2)} | {_fmt(nr['EVM_Pct'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## Table 4. Unified Synthetic Benchmark Summary (All Estimators Including Classical Baselines)",
            "",
            "| Estimator | Group | Pilot | Best Ep | Val PBCH (dB) | Cont PBCH (dB) | Cont Full (dB) | Ped 3 km/h PBCH (dB) | Veh 120 km/h PBCH (dB) |",
            "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for key in ordered_keys:
        m = model_meta[key]
        best_ep_str = str(m["best_epoch"]) if m["best_epoch"] is not None else "-"
        val_str = _fmt(m["best_val_nmse_db"], 2) if m["best_val_nmse_db"] is not None else "-"
        lines.append(
            f"| `{key}` | {m['group']} | {m['pilot']} | {best_ep_str} | {val_str} | "
            f"{_fmt(summary_by_slice['continuous'][key]['NMSE_PBCH_dB'], 2)} | "
            f"{_fmt(summary_by_slice['continuous'][key]['NMSE_Full_dB'], 2)} | "
            f"{_fmt(summary_by_slice['ped_3kmh'][key]['NMSE_PBCH_dB'], 2)} | "
            f"{_fmt(summary_by_slice['veh_120kmh'][key]['NMSE_PBCH_dB'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## Generated Artifacts",
            "",
            "- `epoch_comparison_summary.csv`",
            "- `epoch_comparison_report.md`",
            "- `fig_run04_val_nmse_convergence.png`",
            "- `fig_run04_epoch_gain_bar.png`",
            "- `fig_run04_nmse_vs_snr.png`",
            "",
        ]
    )

    report_path = summary_dir / "epoch_comparison_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Saved Summary CSV -> {summary_csv_path.resolve()}")
    print(f"Saved Report      -> {report_path.resolve()}")
    print(f"Saved Plots       -> {summary_dir.resolve()}")
    print(f"Total elapsed: {elapsed_total:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
