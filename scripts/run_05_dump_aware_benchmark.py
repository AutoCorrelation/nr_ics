"""run_05_dump_aware: Dump-Aware Channel Estimation & Positional Embedding Benchmark.

Evaluates ``CE-ViT`` vs. ``PatchMixer (pos_embed=True)`` vs.
``PatchMixer (pos_embed=False)`` under ``(Un)Aware x (Un)Like`` synthetic regimes
and Read-Only real USRP B210 ``NRdump`` captures (raw 26 windows + shared-sync
AWGN Noise-Loading SNR sweep), saving all outputs strictly under ``--out-dir``
(default: ``results/run_05_dump_aware/``):

  Stage 0: Build/cache two zero-leakage ``train``/``val`` feature sets from
           READ-ONLY ``results/run_01/dataset_master.h5`` (16k/2k/2k, 0~100 Hz,
           ``dmrs_pss_sss`` 398 RE, ``interp_mask_3ch``, ``target_burst_idx=-1``):
             - Unaware cache: clean ``rx_grid``/``h_true``, ``norm_mode="rms_only"``
             - Aware cache: ``apply_dump_aware_impairments(..., mode="train")``,
               ``norm_mode="blind_align"`` with target ``y`` normalized via the
               exact noisy-pilot ``norm_state``.
  Stage 1: Train 6 models for 300 epochs (GPU VRAM-resident batching,
           ``AdamW + CosineAnnealingLR``, MSE loss, ``--resume`` support):
             1) ``ce_vit_unaware``           (``ce_vit``, ``rms_only``)
             2) ``ce_vit_aware``             (``ce_vit``, ``blind_align``)
             3) ``patch_mixer_posO_unaware`` (``patch_mixer``, ``use_pos_embed=True``,  ``rms_only``)
             4) ``patch_mixer_posO_aware``   (``patch_mixer``, ``use_pos_embed=True``,  ``blind_align``)
             5) ``patch_mixer_posX_unaware`` (``patch_mixer``, ``use_pos_embed=False``, ``rms_only``)
             6) ``patch_mixer_posX_aware``   (``patch_mixer``, ``use_pos_embed=False``, ``blind_align``)
  Stage 2: Synthetic NMSE-only evaluation (``eval_bler=False``) + complexity
           profiling (Params, MACs, FLOPs, GPU/CPU ms) on:
             - ``Dump-Unlike``: Clean ``run_01`` test split (``N=2,000``)
             - ``Dump-Like``: ``build_dump_like_samples(clean_test, seed=20261205)``
           alongside 4 fair 398-RE classical baselines:
             - ``LS + 2D Interp (398 RE)``
             - ``Practical 2D LMMSE (398 RE)``
             - ``Practical 2D LMMSE Aligned (398 RE)``
             - ``Empirical Oracle LMMSE (398 RE)`` (zero-crossover genie-aligned
               lower bound on ``Dump-Like``)
  Stage 3: Real ``NRdump`` 100% Hold-Out Read-Only evaluation (Raw 26-window
           EVM % & CRC-24C + Shared-Sync AWGN Noise-Loading Sweep at
           ``-10, -5, 0, 5, 10 dB``, ``repeats=3``) for all 6 DL models +
           ``Practical 2D LMMSE (398 RE)`` + ``Practical 2D LMMSE Aligned (398 RE)``.
  Stage 4: Reports & 4 publication-ready figures under
           ``<out_dir>/ablation_summary/``:
             - ``run05_summary.csv``
             - ``run05_nrdump_sweep.csv``
             - ``run05_report.md``
             - ``fig_run05_aware_vs_unaware_nmse.png``
             - ``fig_run05_pos_embed_and_2x2_bar.png``
             - ``fig_run05_val_convergence.png``
             - ``fig_run05_nrdump_sweep.png``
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
from typing import Any, Callable, Mapping, Sequence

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
    _evaluate_student_val_tensors,
    _pbch_mask_for_pci,
    build_split_feature_tensors,
    resolve_device,
    set_seed,
)
from src.baselines.lmmse import (
    DEFAULT_SCS_HZ,
    compute_empirical_covariance,
    estimate_lmmse_empirical_oracle,
    estimate_lmmse_practical,
)
from src.data.channel import (
    RealizationParams,
    RealizationSample,
    doppler_hz_to_speed_mps,
)
from src.data.dataset import SSBChannelDataset
from src.eval.evaluator import (
    EstimatorFn,
    evaluate_nrdump,
    evaluate_synthetic,
    make_classical_estimators,
)
from src.eval.metrics import profile_model_complexity
from src.features.multiburst import (
    build_multiburst_features,
    complex_grid_to_two_channel,
)
from src.features.pilots import (
    channels_per_burst_for_input_repr,
    compute_ls_grid,
    validate_input_repr,
)
from src.features.preprocessing import (
    NormState,
    apply_norm,
    estimate_norm_state,
    normalize,
    resolve_target_burst_idx,
    restore,
)
from src.models.factory import build_model, count_parameters
from src.models.kd_loss import CombinedKDLoss
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS

RUN05_SEED: int = 20261205
DEFAULT_DATASET_H5: str = "results/run_01/dataset_master.h5"
DEFAULT_OUT_DIR: str = "results/run_05_dump_aware"
DEFAULT_NRDUMP_ROOT: str = "NRdump"
DEFAULT_NRDUMP_SNR_GRID: str = "-10,-5,0,5,10"

PILOT_MODE: str = "dmrs_pss_sss"
INPUT_REPR: str = "interp_mask_3ch"
TARGET_BURST_IDX: int = -1

CLS_LS: str = "LS + 2D Interp (398 RE)"
CLS_LMMSE: str = "Practical 2D LMMSE (398 RE)"
CLS_LMMSE_ALIGNED: str = "Practical 2D LMMSE Aligned (398 RE)"
CLS_ORACLE: str = "Empirical Oracle LMMSE (398 RE)"


@dataclass(frozen=True)
class Run05ModelSpec:
    run_name: str
    display_label: str
    short_label: str
    arch_label: str
    model_name: str
    pos_embed_label: str
    model_kwargs: tuple[tuple[str, Any], ...]
    regime: str  # "Unaware" | "Aware"
    norm_mode: str  # "rms_only" | "blind_align"

    def kwargs_dict(self) -> dict[str, Any]:
        return dict(self.model_kwargs)


ALL_6_SPECS: tuple[Run05ModelSpec, ...] = (
    Run05ModelSpec(
        run_name="ce_vit_unaware",
        display_label="CE-ViT (Unaware)",
        short_label="CE-ViT Unaware",
        arch_label="CE-ViT",
        model_name="ce_vit",
        pos_embed_label="True (Fixed/ViT)",
        model_kwargs=(),
        regime="Unaware",
        norm_mode="rms_only",
    ),
    Run05ModelSpec(
        run_name="ce_vit_aware",
        display_label="CE-ViT (Aware)",
        short_label="CE-ViT Aware",
        arch_label="CE-ViT",
        model_name="ce_vit",
        pos_embed_label="True (Fixed/ViT)",
        model_kwargs=(),
        regime="Aware",
        norm_mode="blind_align",
    ),
    Run05ModelSpec(
        run_name="patch_mixer_posO_unaware",
        display_label="PatchMixer pos_O (Unaware)",
        short_label="PM-posO Unaware",
        arch_label="PatchMixer (pos_O)",
        model_name="patch_mixer",
        pos_embed_label="True",
        model_kwargs=(("use_pos_embed", True),),
        regime="Unaware",
        norm_mode="rms_only",
    ),
    Run05ModelSpec(
        run_name="patch_mixer_posO_aware",
        display_label="PatchMixer pos_O (Aware)",
        short_label="PM-posO Aware",
        arch_label="PatchMixer (pos_O)",
        model_name="patch_mixer",
        pos_embed_label="True",
        model_kwargs=(("use_pos_embed", True),),
        regime="Aware",
        norm_mode="blind_align",
    ),
    Run05ModelSpec(
        run_name="patch_mixer_posX_unaware",
        display_label="PatchMixer pos_X (Unaware)",
        short_label="PM-posX Unaware",
        arch_label="PatchMixer (pos_X)",
        model_name="patch_mixer",
        pos_embed_label="False",
        model_kwargs=(("use_pos_embed", False),),
        regime="Unaware",
        norm_mode="rms_only",
    ),
    Run05ModelSpec(
        run_name="patch_mixer_posX_aware",
        display_label="PatchMixer pos_X (Aware)",
        short_label="PM-posX Aware",
        arch_label="PatchMixer (pos_X)",
        model_name="patch_mixer",
        pos_embed_label="False",
        model_kwargs=(("use_pos_embed", False),),
        regime="Aware",
        norm_mode="blind_align",
    ),
)

SPEC_BY_NAME: dict[str, Run05ModelSpec] = {s.run_name: s for s in ALL_6_SPECS}


def _import_dump_aware() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Lazily import Dump-Aware impairment utilities from ``src.features.dump_aware``."""
    from src.features.dump_aware import (
        apply_dump_aware_impairments,
        build_dump_like_samples,
    )

    return apply_dump_aware_impairments, build_dump_like_samples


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


def _parse_snr_grid(raw: str) -> list[float]:
    return [float(tok.strip()) for tok in raw.split(",") if tok.strip()]


# ---------------------------------------------------------------------------
# Stage 0: Feature Cache Builders (Unaware vs. Aware)
# ---------------------------------------------------------------------------
def build_aware_split_feature_tensors(
    h5_path: str | Path,
    split: str,
    seed: int = RUN05_SEED,
    pilot_mode: str = PILOT_MODE,
    input_repr: str = INPUT_REPR,
    norm_mode: str = "blind_align",
    target_burst_idx: int = TARGET_BURST_IDX,
) -> dict[str, torch.Tensor]:
    """Precompute Dump-Aware (``blind_align``) ``single_ssb`` tensors for a split.

    Applies ``apply_dump_aware_impairments(rx_grid, h_true, rng, mode="train")``
    deterministically per split, estimates ``NormState`` strictly from the noisy
    impaired pilots via ``build_multiburst_features(..., norm_mode="blind_align")``,
    and normalizes ``h_imp`` into the exact blind-aligned target space via
    ``normalize(h_imp, pci=pci, pilot_mode=pilot_mode, norm_mode="blind_align",
    state=norm_state)[0]``.
    """
    apply_dump_aware_impairments, _ = _import_dump_aware()

    dataset_path = Path(h5_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset HDF5 file not found: {dataset_path}")

    repr_mode = validate_input_repr(input_repr)
    with h5py.File(dataset_path, "r") as h5f:
        num_bursts = int(h5f["rx"].shape[1])
    resolved_burst_idx = resolve_target_burst_idx(num_bursts, target_burst_idx)

    split_offset = {"train": 101, "val": 202, "test": 303}.get(split, 404)
    rng = np.random.default_rng(int(seed) + split_offset)

    base = SSBChannelDataset(
        hdf5_path=dataset_path,
        split=split,
        mode="single_ssb",
        burst_index=resolved_burst_idx,
        load_in_memory=True,
    )
    try:
        n_samples = len(base)
        if n_samples == 0:
            raise ValueError(f"Split '{split}' is empty in {dataset_path}")

        x_arr: np.ndarray | None = None
        y_arr: np.ndarray | None = None
        scales = np.empty((n_samples,), dtype=np.float32)
        pbch_masks = np.empty(
            (n_samples, 1, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32
        )
        mask_cache: dict[int, np.ndarray] = {}

        for idx in range(n_samples):
            sample = base[idx]
            pci = int(sample["pci"])
            ssb_index = int(sample["ssb_index"])
            rx_clean = sample["rx"].numpy()
            h_clean = sample["h_true"].numpy()

            rx_imp, h_imp, _imp_meta = apply_dump_aware_impairments(
                rx_clean, h_clean, rng, mode="train"
            )
            rx_imp_np = np.asarray(rx_imp, dtype=np.complex128)
            h_imp_np = np.asarray(h_imp, dtype=np.complex128)
            if h_imp_np.ndim == 3:
                h_imp_ref = h_imp_np[resolve_target_burst_idx(h_imp_np.shape[0], target_burst_idx)]
            else:
                h_imp_ref = h_imp_np

            feats = build_multiburst_features(
                rx_grid=rx_imp_np,
                pci=pci,
                ssb_index=ssb_index,
                h_true=None,
                pilot_mode=pilot_mode,
                norm_mode=norm_mode,
                temporal_mode="single_ssb",
                target_burst_idx=target_burst_idx,
                include_conjugate_diff=False,
                input_repr=repr_mode,
            )
            norm_state = feats["norm_state"]
            h_imp_norm, _ = normalize(
                h_imp_ref,
                pci=pci,
                pilot_mode=pilot_mode,
                norm_mode=norm_mode,
                state=norm_state,
            )
            xc = np.ascontiguousarray(feats["concat"], dtype=np.float32)
            yc = np.ascontiguousarray(
                complex_grid_to_two_channel(h_imp_norm), dtype=np.float32
            )
            if x_arr is None:
                x_arr = np.empty((n_samples, *xc.shape), dtype=np.float32)
                y_arr = np.empty((n_samples, *yc.shape), dtype=np.float32)
            x_arr[idx] = xc
            y_arr[idx] = yc
            scales[idx] = float(norm_state.scale)
            pbch_masks[idx] = _pbch_mask_for_pci(pci, mask_cache)

        assert x_arr is not None and y_arr is not None
        return {
            "x": torch.from_numpy(x_arr),
            "y": torch.from_numpy(y_arr),
            "scale": torch.from_numpy(scales),
            "pbch_mask": torch.from_numpy(pbch_masks),
        }
    finally:
        base.close()


# ---------------------------------------------------------------------------
# Stage 1: GPU VRAM-Resident Training Loop
# ---------------------------------------------------------------------------
def _train_single_model(
    spec: Run05ModelSpec,
    out_dir: str | Path,
    h5_path: str | Path,
    feature_cache: Mapping[str, Mapping[str, torch.Tensor]] | None,
    epochs: int = 300,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = RUN05_SEED,
    device: str | torch.device = "auto",
    resume: bool = False,
) -> dict[str, Any]:
    """Train one Run 05 model with 100% GPU VRAM-resident batching and MSE loss."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_path / "best.pt"
    history_csv_path = out_path / "train_history.csv"
    meta_json_path = out_path / "run_meta.json"

    if resume and best_ckpt_path.is_file() and history_csv_path.is_file():
        print(f"[Resume] Skipping {spec.run_name}: found {best_ckpt_path}")
        if meta_json_path.is_file():
            with meta_json_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        return {
            "run_name": spec.run_name,
            "model_name": str(ckpt.get("model_name", spec.model_name)),
            "model_kwargs": dict(ckpt.get("model_kwargs", spec.kwargs_dict())),
            "regime": spec.regime,
            "pilot_mode": str(ckpt.get("pilot_mode", PILOT_MODE)),
            "input_repr": str(ckpt.get("input_repr", INPUT_REPR)),
            "norm_mode": str(ckpt.get("norm_mode", spec.norm_mode)),
            "best_epoch": ckpt.get("best_epoch"),
            "best_val_pbch_nmse_db": ckpt.get("best_val_nmse_db"),
            "best_val_full_nmse_db": ckpt.get("best_val_full_nmse_db"),
            "best_val_gt_mse": ckpt.get("best_val_gt_mse"),
            "best_ckpt": str(best_ckpt_path),
            "resumed": True,
        }

    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if feature_cache is None or "train" not in feature_cache or "val" not in feature_cache:
        raise ValueError(f"feature_cache with 'train' and 'val' is required for {spec.run_name}")

    set_seed(seed)
    dev = resolve_device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    repr_mode = validate_input_repr(INPUT_REPR)
    in_channels = channels_per_burst_for_input_repr(repr_mode)
    model_kwargs = spec.kwargs_dict()

    tr_feats = feature_cache["train"]
    va_feats = feature_cache["val"]

    # Preload tensors onto target device (GPU VRAM-resident batching)
    tr_x_dev = tr_feats["x"].to(dev, non_blocking=True)
    tr_y_dev = tr_feats["y"].to(dev, non_blocking=True)
    va_x_dev = va_feats["x"].to(dev, non_blocking=True)
    va_y_dev = va_feats["y"].to(dev, non_blocking=True)
    va_pbch_dev = va_feats["pbch_mask"].to(dev, non_blocking=True)
    n_train = int(tr_x_dev.shape[0])

    model = build_model(spec.model_name, in_channels=in_channels, **model_kwargs).to(dev)
    n_params = count_parameters(model)
    criterion = CombinedKDLoss(alpha=0.0, beta=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )

    print(
        f"\n[Train] {spec.run_name} | model={spec.model_name} kwargs={model_kwargs} "
        f"(params={n_params:,}) | regime={spec.regime} norm={spec.norm_mode} | "
        f"pilot={PILOT_MODE} repr={repr_mode} | epochs={epochs} bs={batch_size} "
        f"lr={lr} wd={weight_decay} device={dev}"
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
                "model_name": spec.model_name,
                "model_kwargs": model_kwargs,
                "in_channels": in_channels,
                "best_val_nmse_db": best_val_pbch_nmse_db,
                "best_val_full_nmse_db": best_val_full_nmse_db,
                "best_val_gt_mse": best_val_gt_mse,
                "best_epoch": best_epoch,
                "pilot_mode": PILOT_MODE,
                "input_repr": repr_mode,
                "temporal_mode": "single_ssb",
                "norm_mode": spec.norm_mode,
                "include_conjugate_diff": False,
                "target_burst_idx": TARGET_BURST_IDX,
                "regime": spec.regime,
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
        "run_name": spec.run_name,
        "model_name": spec.model_name,
        "model_kwargs": model_kwargs,
        "regime": spec.regime,
        "in_channels": in_channels,
        "pilot_mode": PILOT_MODE,
        "input_repr": repr_mode,
        "norm_mode": spec.norm_mode,
        "temporal_mode": "single_ssb",
        "target_burst_idx": TARGET_BURST_IDX,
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
        f"[Done] {spec.run_name} | best_val_pbch={best_val_pbch_nmse_db:.3f} dB "
        f"(ep {best_epoch}) | time={train_time_sec:.1f}s -> {best_ckpt_path}"
    )
    return meta


# ---------------------------------------------------------------------------
# Stage 2 & 3 Helpers: Model Loading, Classical Baselines, Aggregation
# ---------------------------------------------------------------------------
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
    pilot_mode_ckpt = str(ckpt.get("pilot_mode", PILOT_MODE))
    norm_mode_ckpt = str(ckpt.get("norm_mode", "rms_only"))
    input_repr_ckpt = str(ckpt.get("input_repr", INPUT_REPR))

    model = build_model(model_name, in_channels=in_channels, **extra_kwargs).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    est_fn = build_dl_estimator(
        model=model,
        device=device,
        pilot_mode=pilot_mode_ckpt,
        temporal_mode=str(ckpt.get("temporal_mode", "single_ssb")),
        norm_mode=norm_mode_ckpt,
        include_conjugate_diff=bool(ckpt.get("include_conjugate_diff", False)),
        target_burst_idx=int(ckpt.get("target_burst_idx", TARGET_BURST_IDX)),
        in_channels=in_channels,
        input_repr=input_repr_ckpt,
    )
    info = {
        "model_name": model_name,
        "model_kwargs": extra_kwargs,
        "norm_mode": norm_mode_ckpt,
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
    input_shape = (1, in_channels, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)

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


def _make_practical_lmmse_aligned_estimator(
    pilot_mode: str = PILOT_MODE,
    nominal_delay_spread_ns: float = 100.0,
) -> EstimatorFn:
    """Fair Dump-Aware classical baseline: blind_align -> 2D LMMSE -> restore.

    Applies invertible blind phase/scale alignment (``norm_mode="blind_align"``)
    estimated from noisy pilots before invoking ``estimate_lmmse_practical``
    (with ``noise_var=None`` so blind noise variance is re-estimated on the
    CFO-derotated, scaled grid), then restores the exact phase and scale.

    Because ``estimate_lmmse_practical`` uses a causal exponential PDP with
    nominal mean delay ``E[tau] = nominal_delay_spread_ns`` (100 ns), we offset
    ``omega_f`` by the nominal causal slope ``-2 * pi * tau_rms * scs_hz`` so
    the blind-aligned channel matches the causal support of the Wiener filter
    without any oracle knowledge, while ``restore(..., st_eff)`` inverts the
    exact same transform.
    """
    omega_causal_nom = (
        -2.0 * math.pi * (float(nominal_delay_spread_ns) * 1e-9) * DEFAULT_SCS_HZ
    )

    def _estimate(rx_grid: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
        pci = int(meta["pci"])
        ssb_index = int(meta["ssb_index"])
        h_ls_grid, _mask = compute_ls_grid(
            rx_grid, pci, ssb_index, pilot_mode=pilot_mode
        )
        norm_state = estimate_norm_state(
            h_ls_grid,
            pci=pci,
            pilot_mode=pilot_mode,
            norm_mode="blind_align",
            target_burst_idx=0,
        )
        st_eff = NormState(
            norm_mode="blind_align",
            scale=norm_state.scale,
            omega_f=norm_state.omega_f - omega_causal_nom,
            dphi_t=norm_state.dphi_t,
            target_burst_idx=norm_state.target_burst_idx,
            eps=norm_state.eps,
        )
        rx_aligned = np.asarray(apply_norm(rx_grid, st_eff), dtype=np.complex128)
        h_est_aligned = estimate_lmmse_practical(
            rx_grid=rx_aligned,
            pci=pci,
            ssb_index=ssb_index,
            noise_var=None,
            pilot_mode=pilot_mode,
            delay_spread_ns=nominal_delay_spread_ns,
        )
        return np.asarray(restore(h_est_aligned, st_eff), dtype=np.complex128)

    return _estimate


def _build_train_empirical_cov_bank(master_h5: Path) -> dict[str, np.ndarray]:
    """Build strictly leak-free empirical covariance bank from ``train`` split only."""
    print("Building leak-free Empirical Oracle LMMSE covariance bank from train split...")
    t_cov = time.perf_counter()
    cov_bank: dict[str, np.ndarray] = {}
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
    cov_bank["__all__"] = compute_empirical_covariance(h_train)
    for cm in np.unique(ch_train):
        cov_bank[str(cm)] = compute_empirical_covariance(h_train[ch_train == cm])
    print(
        f"  Empirical covariance bank ready ({len(cov_bank) - 1} models) "
        f"in {time.perf_counter() - t_cov:.2f}s"
    )
    return cov_bank


def _dict_samples_to_realization_samples(
    dict_samples: Sequence[Mapping[str, Any]],
) -> list[RealizationSample]:
    """Convert HDF5 dict test records into ``RealizationSample`` instances."""
    out: list[RealizationSample] = []
    dummy_tx = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex64)
    for item in dict_samples:
        dop_hz = float(item["doppler_hz"])
        params = RealizationParams(
            realization_id=int(item["realization_id"]),
            channel_model=str(item["channel_model"]),
            snr_db=float(item["snr_db"]),
            delay_spread_ns=float(item["delay_spread_ns"]),
            doppler_hz=dop_hz,
            ue_speed_mps=doppler_hz_to_speed_mps(dop_hz),
            pci=int(item["pci"]),
            ssb_index=int(item["ssb_index"]),
        )
        out.append(
            RealizationSample(
                rx=np.asarray(item["rx"], dtype=np.complex64),
                h_true=np.asarray(item["h_true"], dtype=np.complex64),
                tx_grid=dummy_tx,
                nv_true=float(item["nv_true"]),
                params=params,
            )
        )
    return out


def _extract_h_true_2d_and_rid(
    sample: RealizationSample | Mapping[str, Any],
    fallback_idx: int,
) -> tuple[int, np.ndarray, float]:
    """Extract ``(realization_id, h_true_2d [240, 4], nv_true)`` from any sample type."""
    if isinstance(sample, RealizationSample):
        h_arr = np.asarray(sample.h_true, dtype=np.complex128)
        h_2d = h_arr[-1] if h_arr.ndim == 3 else h_arr
        return int(sample.params.realization_id), h_2d, float(sample.nv_true)
    h_arr = np.asarray(sample["h_true"], dtype=np.complex128)
    h_2d = h_arr[-1] if h_arr.ndim == 3 else h_arr
    return (
        int(sample.get("realization_id", fallback_idx)),
        h_2d,
        float(sample["nv_true"]),
    )


def _build_dump_like_oracle_lookup(
    clean_samples: Sequence[RealizationSample | Mapping[str, Any]],
    dump_like_samples: Sequence[RealizationSample | Mapping[str, Any]],
) -> dict[int, tuple[np.ndarray, float]]:
    """Precompute exact genie impairment factor ``M = h_imp / h_clean`` per ``realization_id``.

    Under multiplicative RF impairments ``H_imp = M * H_clean`` (gain ``g``, global
    phase ``theta``, STO slope ``omega_f``, CFO step ``dphi_t``), derotating
    ``rx_imp / M`` recovers the exact clean-aligned grid with noise variance
    ``nv_clean``. Applying the leak-free ``train``-split Empirical Oracle LMMSE
    there and multiplying ``h_est_clean * M`` yields a mathematically airtight,
    strictly zero-crossover theoretical MMSE lower bound on ``Dump-Like``.
    """
    if len(clean_samples) != len(dump_like_samples):
        raise ValueError(
            f"Length mismatch between clean ({len(clean_samples)}) and "
            f"dump_like ({len(dump_like_samples)}) samples."
        )

    clean_by_rid: dict[int, tuple[np.ndarray, float]] = {}
    for idx, s in enumerate(clean_samples):
        rid, h_clean, nv_clean = _extract_h_true_2d_and_rid(s, idx)
        clean_by_rid[rid] = (h_clean, nv_clean)

    lookup: dict[int, tuple[np.ndarray, float]] = {}
    for idx, s_imp in enumerate(dump_like_samples):
        rid, h_imp, nv_imp = _extract_h_true_2d_and_rid(s_imp, idx)
        if rid in clean_by_rid:
            h_clean, nv_clean = clean_by_rid[rid]
        else:
            _, h_clean, nv_clean = _extract_h_true_2d_and_rid(clean_samples[idx], idx)

        valid = np.abs(h_clean) > 1e-9
        m_grid = np.ones_like(h_imp, dtype=np.complex128)
        m_grid[valid] = h_imp[valid] / h_clean[valid]
        if not np.all(valid):
            g_med = float(np.median(np.abs(m_grid[valid]))) if np.any(valid) else 1.0
            m_grid[~valid] = g_med
        lookup[rid] = (m_grid, nv_clean if nv_clean > 0.0 else nv_imp)
    return lookup


def _make_emp_oracle_estimator(
    cov_bank: Mapping[str, np.ndarray],
    dump_like_lookup: Mapping[int, tuple[np.ndarray, float]] | None = None,
) -> EstimatorFn:
    """Create leak-free Empirical Oracle LMMSE estimator (clean or genie-aligned Dump-Like)."""

    def _fn(rx_grid: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
        cm = str(meta.get("channel_model", "__all__"))
        cov = cov_bank.get(cm, cov_bank["__all__"])
        pci = int(meta["pci"])
        ssb_index = int(meta["ssb_index"])

        if dump_like_lookup is None:
            return estimate_lmmse_empirical_oracle(
                rx_grid=rx_grid,
                pci=pci,
                ssb_index=ssb_index,
                cov_full=cov,
                noise_var=float(meta["nv_true"]),
                pilot_mode=PILOT_MODE,
            )

        rid = int(meta["realization_id"])
        m_grid, nv_clean = dump_like_lookup[rid]
        safe_m = np.where(np.abs(m_grid) > 1e-12, m_grid, 1.0 + 0.0j)
        rx_derot = np.asarray(rx_grid, dtype=np.complex128) / safe_m
        h_est_clean = estimate_lmmse_empirical_oracle(
            rx_grid=rx_derot,
            pci=pci,
            ssb_index=ssb_index,
            cov_full=cov,
            noise_var=float(nv_clean),
            pilot_mode=PILOT_MODE,
        )
        return np.asarray(h_est_clean * m_grid, dtype=np.complex128)

    return _fn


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
            if r.get("evm_percent") is not None
            and math.isfinite(float(r["evm_percent"]))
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


def _load_val_history_curve(history_csv: Path) -> tuple[list[int], list[float]]:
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


# ---------------------------------------------------------------------------
# Stage 4: Publication Plots
# ---------------------------------------------------------------------------
def _plot_aware_vs_unaware_nmse(
    trials_unlike: Sequence[Mapping[str, Any]],
    trials_like: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Figure 1: 2-panel SNR curve (Dump-Unlike vs Dump-Like), bounded by LS & Oracle."""
    panel_specs = [
        ("Dump-Unlike (Clean run_01 Test, 0~100 Hz)", trials_unlike),
        ("Dump-Like (STO + CFO + Gain + Phase Impaired)", trials_like),
    ]
    curve_specs: list[tuple[str, str, str, str | None, str, float]] = [
        (CLS_LS, "LS + 2D Interp (398 RE, Upper)", "--", None, "#6B7280", 1.8),
        ("ce_vit_unaware", "CE-ViT (Unaware)", "--", "o", "#1D4ED8", 1.5),
        ("ce_vit_aware", "CE-ViT (Aware)", "-", "o", "#1E3A8A", 2.1),
        ("patch_mixer_posO_unaware", "PatchMixer pos_O (Unaware)", "--", "s", "#EF4444", 1.5),
        ("patch_mixer_posO_aware", "PatchMixer pos_O (Aware)", "-", "s", "#991B1B", 2.1),
        ("patch_mixer_posX_unaware", "PatchMixer pos_X (Unaware)", "--", "^", "#10B981", 1.5),
        ("patch_mixer_posX_aware", "PatchMixer pos_X (Aware)", "-", "^", "#047857", 2.1),
        (CLS_LMMSE, "Practical 2D LMMSE (Unaligned)", "-.", None, "#92400E", 1.4),
        (CLS_LMMSE_ALIGNED, "Practical 2D LMMSE (Aligned)", "-.", "D", "#D97706", 1.7),
        (CLS_ORACLE, "Empirical Oracle LMMSE (Lower)", ":", None, "#111827", 2.0),
    ]

    bin_edges = np.arange(-15.0, 25.1, 5.0)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    fig = Figure(figsize=(14.5, 5.8))
    FigureCanvasAgg(fig)

    for p_idx, (title, rows) in enumerate(panel_specs, 1):
        ax = fig.add_subplot(1, 2, p_idx)
        by_est: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for r in rows:
            val = float(r["nmse_pbch_db"])
            if math.isfinite(val):
                by_est[str(r["estimator"])].append((float(r["snr_db"]), val))

        plotted: dict[str, tuple[list[float], list[float]]] = {}
        for est_key, label, ls, marker, color, lw in curve_specs:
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

        if CLS_LS in plotted and CLS_ORACLE in plotted:
            xs_u, ys_u = plotted[CLS_LS]
            xs_l, ys_l = plotted[CLS_ORACLE]
            if xs_u == xs_l:
                ax.fill_between(xs_u, ys_l, ys_u, color="#9CA3AF", alpha=0.10, zorder=0)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("SNR (dB)")
        if p_idx == 1:
            ax.set_ylabel("PBCH NMSE (dB) [Lower is Better]")
        ax.grid(True, linestyle="--", alpha=0.45)
        if p_idx == 2:
            ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "run_05_dump_aware: PBCH NMSE vs. SNR (398 RE, 5 dB Bins) - Unaware vs. Aware",
        fontsize=12.5,
        y=1.01,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_pos_embed_and_2x2_bar(
    agg_unlike: Mapping[str, Mapping[str, Any]],
    agg_like: Mapping[str, Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Figure 2: Grouped bar comparing CE-ViT & PatchMixer (pos_O/pos_X) across 2x2."""
    arch_groups = [
        ("CE-ViT\n(151.6k)", "ce_vit_unaware", "ce_vit_aware"),
        ("PatchMixer pos_O\n(61.0k)", "patch_mixer_posO_unaware", "patch_mixer_posO_aware"),
        ("PatchMixer pos_X\n(57.9k)", "patch_mixer_posX_unaware", "patch_mixer_posX_aware"),
    ]
    panels = [
        ("Dump-Unlike (Clean Test)", agg_unlike),
        ("Dump-Like (Impaired Test)", agg_like),
    ]

    fig = Figure(figsize=(13.5, 5.8))
    FigureCanvasAgg(fig)
    x = np.arange(len(arch_groups), dtype=np.float64)
    width = 0.34

    for p_idx, (title, agg) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 2, p_idx)
        un_vals = [float(agg[u]["NMSE_PBCH_dB"]) for _, u, _ in arch_groups]
        aw_vals = [float(agg[a]["NMSE_PBCH_dB"]) for _, _, a in arch_groups]
        lmmse_val = float(agg[CLS_LMMSE]["NMSE_PBCH_dB"])
        lmmse_al_val = float(agg[CLS_LMMSE_ALIGNED]["NMSE_PBCH_dB"])
        oracle_val = float(agg[CLS_ORACLE]["NMSE_PBCH_dB"])

        finite_vals = [
            v
            for v in un_vals + aw_vals + [lmmse_val, lmmse_al_val, oracle_val]
            if math.isfinite(v)
        ]
        y_base = math.ceil(max(finite_vals)) + 2.0 if finite_vals else 5.0
        y_top = math.floor(min(finite_vals)) - 2.5 if finite_vals else -22.0

        un_h = [(v - y_base) if math.isfinite(v) else 0.0 for v in un_vals]
        aw_h = [(v - y_base) if math.isfinite(v) else 0.0 for v in aw_vals]

        ax.bar(
            x - width / 2.0,
            un_h,
            width=width,
            bottom=y_base,
            color="#93C5FD",
            edgecolor="#1D4ED8",
            linewidth=1.0,
            label="Unaware (rms_only)",
            zorder=3,
        )
        ax.bar(
            x + width / 2.0,
            aw_h,
            width=width,
            bottom=y_base,
            color="#EF4444",
            edgecolor="#991B1B",
            linewidth=1.0,
            label="Aware (blind_align)",
            zorder=3,
        )

        if math.isfinite(lmmse_val):
            ax.axhline(
                lmmse_val,
                color="#92400E",
                linestyle="--",
                linewidth=1.2,
                zorder=2,
                label=f"LMMSE Unaligned ({lmmse_val:.2f} dB)",
            )
        if math.isfinite(lmmse_al_val):
            ax.axhline(
                lmmse_al_val,
                color="#D97706",
                linestyle="-.",
                linewidth=1.3,
                zorder=2,
                label=f"LMMSE Aligned ({lmmse_al_val:.2f} dB)",
            )
        if math.isfinite(oracle_val):
            ax.axhline(
                oracle_val,
                color="#111827",
                linestyle=":",
                linewidth=1.6,
                zorder=2,
                label=f"Empirical Oracle ({oracle_val:.2f} dB)",
            )

        # Invert y-axis so more negative (better) NMSE bars extend upward
        ax.set_ylim(y_base, y_top)
        span = abs(y_base - y_top)

        for idx in range(len(arch_groups)):
            uv, av = un_vals[idx], aw_vals[idx]
            if math.isfinite(uv):
                ax.text(
                    x[idx] - width / 2.0,
                    uv - 0.015 * span,
                    f"{uv:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    color="#1E3A8A",
                    zorder=6,
                )
            if math.isfinite(av):
                ax.text(
                    x[idx] + width / 2.0,
                    av - 0.015 * span,
                    f"{av:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#7F1D1D",
                    zorder=6,
                )
            if math.isfinite(uv) and math.isfinite(av):
                delta = av - uv
                badge_y = min(uv, av) - 0.075 * span
                badge_color = "#065F46" if delta <= 0.0 else "#B91C1C"
                ax.text(
                    x[idx],
                    badge_y,
                    f"$\\Delta$={delta:+.2f} dB",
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
        ax.set_xticklabels([g[0] for g in arch_groups], fontsize=9.0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        if p_idx == 1:
            ax.set_ylabel("PBCH NMSE (dB) [Lower / Taller is Better]")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45, zorder=0)
        ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        "run_05_dump_aware: (Un)Aware x (Un)Like & PatchMixer Positional Embedding Ablation",
        fontsize=12.5,
        y=1.01,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_val_convergence(
    run05_dir: Path,
    epochs_total: int,
    out_path: Path,
) -> None:
    """Figure 3: Epoch 1..300 Val PBCH NMSE convergence curves for all 6 runs."""
    style_specs: list[tuple[str, str, str, str, float]] = [
        ("ce_vit_unaware", "CE-ViT (Unaware, rms_only)", "--", "#3B82F6", 1.7),
        ("ce_vit_aware", "CE-ViT (Aware, blind_align)", "-", "#1E3A8A", 2.2),
        ("patch_mixer_posO_unaware", "PatchMixer pos_O (Unaware)", "--", "#F87171", 1.6),
        ("patch_mixer_posO_aware", "PatchMixer pos_O (Aware)", "-", "#B91C1C", 2.1),
        ("patch_mixer_posX_unaware", "PatchMixer pos_X (Unaware)", "--", "#34D399", 1.6),
        ("patch_mixer_posX_aware", "PatchMixer pos_X (Aware)", "-", "#047857", 2.1),
    ]

    fig = Figure(figsize=(11.2, 6.0))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    max_ep_seen = 1
    all_y: list[float] = []

    for run_name, label, ls, color, lw in style_specs:
        hist_csv = run05_dir / run_name / "train_history.csv"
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
            s=38,
            zorder=6,
            edgecolors="white",
            linewidths=0.7,
        )

    if all_y:
        y_top = max(all_y)
        y_bot = min(all_y)
        y_span = max(y_top - y_bot, 1.0)
        ax.set_ylim(y_bot - 0.08 * y_span, y_top + 0.10 * y_span)

    ax.set_xlim(1, max(max_ep_seen, 1) + 2)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Validation PBCH NMSE (dB) [Lower is Better]")
    ax.set_title(
        f"run_05_dump_aware: Validation PBCH NMSE Convergence ({epochs_total} Epochs, 398 RE)"
    )
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_nrdump_sweep(
    sweep_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Figure 4: Real NRdump AWGN Noise-Loading Cond. BLER (%) & EVM (%) vs SNR."""
    curve_specs: list[tuple[str, str, str, str | None, str, float]] = [
        ("ce_vit_unaware", "CE-ViT (Unaware)", "--", "o", "#3B82F6", 1.5),
        ("ce_vit_aware", "CE-ViT (Aware)", "-", "o", "#1E3A8A", 2.1),
        ("patch_mixer_posO_unaware", "PatchMixer pos_O (Unaware)", "--", "s", "#F87171", 1.5),
        ("patch_mixer_posO_aware", "PatchMixer pos_O (Aware)", "-", "s", "#B91C1C", 2.1),
        ("patch_mixer_posX_unaware", "PatchMixer pos_X (Unaware)", "--", "^", "#34D399", 1.5),
        ("patch_mixer_posX_aware", "PatchMixer pos_X (Aware)", "-", "^", "#047857", 2.1),
        (CLS_LMMSE, "Practical 2D LMMSE (Unaligned)", "-.", "v", "#92400E", 1.5),
        (CLS_LMMSE_ALIGNED, "Practical 2D LMMSE (Aligned)", "-.", "D", "#D97706", 1.8),
    ]

    by_est: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in sweep_rows:
        by_est[str(row["Estimator"])].append(row)

    fig = Figure(figsize=(14.0, 5.6))
    FigureCanvasAgg(fig)
    ax_bler = fig.add_subplot(1, 2, 1)
    ax_evm = fig.add_subplot(1, 2, 2)

    mdr_plotted = False
    for est_key, label, ls, marker, color, lw in curve_specs:
        rows = sorted(by_est.get(est_key, []), key=lambda r: float(r["SNR_dB"]))
        if not rows:
            continue
        xs = [float(r["SNR_dB"]) for r in rows]
        c_bler = [float(r["Conditional_BLER_Pct"]) for r in rows]
        evms = [float(r["EVM_Pct"]) for r in rows]

        ax_bler.plot(
            xs,
            c_bler,
            linestyle=ls,
            marker=marker,
            color=color,
            markersize=5.0,
            linewidth=lw,
            label=label,
        )
        ax_evm.plot(
            xs,
            evms,
            linestyle=ls,
            marker=marker,
            color=color,
            markersize=5.0,
            linewidth=lw,
            label=label,
        )
        if not mdr_plotted:
            mdrs = [float(r["PSS_SSS_MDR_Strict_Pct"]) for r in rows]
            ax_bler.plot(
                xs,
                mdrs,
                linestyle=":",
                marker="x",
                color="#111827",
                markersize=5.0,
                linewidth=1.5,
                label="PSS/SSS Strict MDR (%)",
            )
            mdr_plotted = True

    ax_bler.set_title("Real NRdump: Conditional PBCH BLER vs. SNR", fontsize=11, fontweight="bold")
    ax_bler.set_xlabel("Target AWGN Noise-Loading SNR (dB)")
    ax_bler.set_ylabel("Conditional BLER / Strict MDR (%) [Lower is Better]")
    ax_bler.set_ylim(-2.0, 105.0)
    ax_bler.grid(True, linestyle="--", alpha=0.45)
    ax_bler.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    ax_evm.set_title("Real NRdump: Equalized PBCH EVM vs. SNR", fontsize=11, fontweight="bold")
    ax_evm.set_xlabel("Target AWGN Noise-Loading SNR (dB)")
    ax_evm.set_ylabel("PBCH EVM (%) [Lower is Better]")
    ax_evm.grid(True, linestyle="--", alpha=0.45)
    ax_evm.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        "run_05_dump_aware: Shared-Sync USRP B210 NRdump AWGN Noise-Loading Sweep",
        fontsize=12.5,
        y=1.01,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------
# CLI & Pipeline Orchestration
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Execute Experiment 05 (run_05_dump_aware): CE-ViT vs. PatchMixer "
            "(pos_embed=True/False) under (Un)Aware x (Un)Like synthetic regimes "
            "and Real USRP B210 NRdump (Raw & AWGN Noise-Loading Sweep)."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help=f"Output root directory for run_05_dump_aware artifacts (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET_H5,
        help=f"Read-only path to run_01 master HDF5 dataset (default: {DEFAULT_DATASET_H5}).",
    )
    parser.add_argument(
        "--nrdump-root",
        type=str,
        default=DEFAULT_NRDUMP_ROOT,
        help=f"Read-only path to NRdump directory (default: {DEFAULT_NRDUMP_ROOT}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=300,
        help="Training epochs for all 6 models (default: 300).",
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
        default=RUN05_SEED,
        help=f"Global random seed (default: {RUN05_SEED}).",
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
        "--nrdump-snr-grid",
        type=str,
        default=DEFAULT_NRDUMP_SNR_GRID,
        help=f"Comma-separated NRdump AWGN noise-loading SNR grid in dB (default: {DEFAULT_NRDUMP_SNR_GRID}).",
    )
    parser.add_argument(
        "--nrdump-repeats",
        type=int,
        default=3,
        help="Number of AWGN repeats per NRdump window & SNR point (default: 3).",
    )
    parser.add_argument(
        "--max-test-samples",
        type=int,
        default=None,
        help="Optional cap on synthetic test samples (default: full N=2000 test split).",
    )
    parser.add_argument(
        "--max-nrdump-captures",
        type=int,
        default=None,
        help="Optional cap on NRdump captures evaluated (default: all captures).",
    )
    parser.add_argument(
        "--skip-nrdump",
        action="store_true",
        default=False,
        help="Skip Stage 3 Real NRdump evaluation (synthetic-only debug mode).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    dev = resolve_device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    run05_dir = Path(args.out_dir)
    if not run05_dir.is_absolute():
        run05_dir = REPO_ROOT / run05_dir
    summary_dir = run05_dir / "ablation_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    master_h5 = Path(args.dataset)
    if not master_h5.is_absolute():
        master_h5 = REPO_ROOT / master_h5
    if not master_h5.is_file():
        raise FileNotFoundError(f"Required HDF5 dataset not found: {master_h5}")

    nrdump_root = Path(args.nrdump_root)
    if not nrdump_root.is_absolute():
        nrdump_root = REPO_ROOT / nrdump_root

    snr_grid = _parse_snr_grid(args.nrdump_snr_grid)

    # Lazy feature caches for Unaware (rms_only) and Aware (blind_align) regimes
    unaware_cache: dict[str, dict[str, torch.Tensor]] | None = None
    aware_cache: dict[str, dict[str, torch.Tensor]] | None = None

    def _get_cache(regime: str) -> dict[str, dict[str, torch.Tensor]]:
        nonlocal unaware_cache, aware_cache
        if regime == "Unaware":
            if unaware_cache is None:
                t_fc = time.perf_counter()
                print(
                    "[Feature Cache] Precomputing Unaware cache "
                    f"({PILOT_MODE}, {INPUT_REPR}, rms_only) for train/val..."
                )
                unaware_cache = {
                    "train": build_split_feature_tensors(
                        h5_path=master_h5,
                        split="train",
                        pilot_mode=PILOT_MODE,
                        input_repr=INPUT_REPR,
                        norm_mode="rms_only",
                        target_burst_idx=TARGET_BURST_IDX,
                    ),
                    "val": build_split_feature_tensors(
                        h5_path=master_h5,
                        split="val",
                        pilot_mode=PILOT_MODE,
                        input_repr=INPUT_REPR,
                        norm_mode="rms_only",
                        target_burst_idx=TARGET_BURST_IDX,
                    ),
                }
                print(f"[Feature Cache] Unaware ready in {time.perf_counter() - t_fc:.2f}s")
            return unaware_cache

        if regime == "Aware":
            if aware_cache is None:
                t_fc = time.perf_counter()
                print(
                    "[Feature Cache] Precomputing Aware cache "
                    f"(Dump-Aware train impairments, {PILOT_MODE}, {INPUT_REPR}, blind_align) "
                    "for train/val..."
                )
                aware_cache = {
                    "train": build_aware_split_feature_tensors(
                        h5_path=master_h5,
                        split="train",
                        seed=args.seed,
                        pilot_mode=PILOT_MODE,
                        input_repr=INPUT_REPR,
                        norm_mode="blind_align",
                        target_burst_idx=TARGET_BURST_IDX,
                    ),
                    "val": build_aware_split_feature_tensors(
                        h5_path=master_h5,
                        split="val",
                        seed=args.seed,
                        pilot_mode=PILOT_MODE,
                        input_repr=INPUT_REPR,
                        norm_mode="blind_align",
                        target_burst_idx=TARGET_BURST_IDX,
                    ),
                }
                print(f"[Feature Cache] Aware ready in {time.perf_counter() - t_fc:.2f}s")
            return aware_cache

        raise ValueError(f"Unknown regime: {regime!r}")

    # ------------------------------------------------------------------
    # Stage 1: Train 6 Models (300 epochs, GPU VRAM-resident batching)
    # ------------------------------------------------------------------
    print(f"\n=== Stage 1: Train 6 Models ({args.epochs} Epochs, Unaware vs. Aware) ===")
    train_meta: dict[str, dict[str, Any]] = {}
    ckpt_paths: dict[str, Path] = {}

    for idx, spec in enumerate(ALL_6_SPECS, 1):
        run_out = run05_dir / spec.run_name
        best_pt = run_out / "best.pt"
        hist_csv = run_out / "train_history.csv"
        ckpt_paths[spec.run_name] = best_pt

        needs_run = not (args.resume and best_pt.is_file() and hist_csv.is_file())
        f_cache = _get_cache(spec.regime) if needs_run else None

        print(
            f"\n--- [{idx}/{len(ALL_6_SPECS)}] {spec.run_name} "
            f"({spec.model_name}, kwargs={spec.kwargs_dict()}, "
            f"{spec.regime}/{spec.norm_mode}) ---"
        )
        train_meta[spec.run_name] = _train_single_model(
            spec=spec,
            out_dir=run_out,
            h5_path=master_h5,
            feature_cache=f_cache,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            device=dev,
            resume=args.resume,
        )

    # Free training caches before Stage 2 evaluation
    unaware_cache = None
    aware_cache = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 2: Synthetic Evaluation (Dump-Unlike + Dump-Like) & Profiling
    # ------------------------------------------------------------------
    print("\n=== Stage 2: Synthetic NMSE Evaluation (Dump-Unlike & Dump-Like) + Profiling ===")
    dl_estimators: dict[str, EstimatorFn] = {}
    model_meta: dict[str, dict[str, Any]] = {}
    complexity_map: dict[str, dict[str, Any]] = {}

    for spec in ALL_6_SPECS:
        model, est_fn, info = _load_dl_model_and_estimator(
            ckpt_paths[spec.run_name], device=dev
        )
        dl_estimators[spec.run_name] = est_fn
        prof = _profile_model_both_devices(
            model, in_channels=int(info["in_channels"]), eval_device=dev
        )
        complexity_map[spec.run_name] = prof
        tm = train_meta.get(spec.run_name, {})
        model_meta[spec.run_name] = {
            "architecture": spec.arch_label,
            "model_name": spec.model_name,
            "pos_embed": spec.pos_embed_label,
            "regime": spec.regime,
            "norm_mode": spec.norm_mode,
            "pilot": "398 RE",
            "epochs": args.epochs,
            "best_epoch": info["best_epoch"],
            "best_val_nmse_db": info["best_val_nmse_db"],
            "train_time_sec": tm.get("train_time_sec"),
        }

    cevit_params = max(int(complexity_map["ce_vit_unaware"]["params"]), 1)
    cevit_flops = max(int(complexity_map["ce_vit_unaware"]["flops"]), 1)

    # Classical 398-RE Baselines
    cls_398 = make_classical_estimators(pilot_mode=PILOT_MODE, include_oracle=False)
    practical_lmmse_aligned_fn = _make_practical_lmmse_aligned_estimator(pilot_mode=PILOT_MODE)
    cov_bank = _build_train_empirical_cov_bank(master_h5)

    classical_meta_specs = [
        (CLS_LS, "Classical LS", "-", "Unaware", "none"),
        (CLS_LMMSE, "Classical 2D LMMSE", "-", "Unaware", "none"),
        (CLS_LMMSE_ALIGNED, "Classical 2D LMMSE", "-", "Aware (Aligned)", "blind_align"),
        (CLS_ORACLE, "Empirical Oracle", "-", "Oracle Bound", "genie_aligned"),
    ]
    for c_name, arch_l, pos_l, reg_l, norm_l in classical_meta_specs:
        model_meta[c_name] = {
            "architecture": arch_l,
            "model_name": c_name,
            "pos_embed": pos_l,
            "regime": reg_l,
            "norm_mode": norm_l,
            "pilot": "398 RE",
            "epochs": None,
            "best_epoch": None,
            "best_val_nmse_db": None,
            "train_time_sec": None,
        }

    # Build Dump-Unlike (clean test) and Dump-Like (impaired test) sets
    clean_dict_samples = _load_test_samples(master_h5, max_test_samples=args.max_test_samples)
    clean_real_samples = _dict_samples_to_realization_samples(clean_dict_samples)

    _, build_dump_like_samples = _import_dump_aware()
    try:
        dump_like_samples = build_dump_like_samples(clean_real_samples, seed=args.seed)
    except TypeError:
        dump_like_samples = build_dump_like_samples(clean_dict_samples, seed=args.seed)

    dump_like_oracle_lookup = _build_dump_like_oracle_lookup(
        clean_real_samples, dump_like_samples
    )

    base_synth_estimators: dict[str, EstimatorFn] = {
        **dl_estimators,
        CLS_LS: cls_398["LS + 2D Interp"],
        CLS_LMMSE: cls_398["Practical 2D LMMSE"],
        CLS_LMMSE_ALIGNED: practical_lmmse_aligned_fn,
    }

    # 2a. Dump-Unlike
    t_ul = time.perf_counter()
    unlike_estimators = dict(base_synth_estimators)
    unlike_estimators[CLS_ORACLE] = _make_emp_oracle_estimator(
        cov_bank=cov_bank, dump_like_lookup=None
    )
    print(
        f"Evaluating {len(unlike_estimators)} estimators on Dump-Unlike "
        f"(Clean run_01 Test, N={len(clean_real_samples)})..."
    )
    trials_unlike, _ = evaluate_synthetic(
        samples=clean_real_samples,
        estimators=unlike_estimators,
        out_dir=summary_dir / "eval_dump_unlike",
        eval_bler=False,
    )
    agg_unlike = _aggregate_nmse_by_estimator(trials_unlike)
    print(f"  Completed Dump-Unlike in {time.perf_counter() - t_ul:.1f}s")

    # 2b. Dump-Like
    t_dl = time.perf_counter()
    like_estimators = dict(base_synth_estimators)
    like_estimators[CLS_ORACLE] = _make_emp_oracle_estimator(
        cov_bank=cov_bank, dump_like_lookup=dump_like_oracle_lookup
    )
    print(
        f"Evaluating {len(like_estimators)} estimators on Dump-Like "
        f"(Impaired Test, N={len(dump_like_samples)})..."
    )
    trials_like, _ = evaluate_synthetic(
        samples=dump_like_samples,
        estimators=like_estimators,
        out_dir=summary_dir / "eval_dump_like",
        eval_bler=False,
    )
    agg_like = _aggregate_nmse_by_estimator(trials_like)
    print(f"  Completed Dump-Like in {time.perf_counter() - t_dl:.1f}s")

    # ------------------------------------------------------------------
    # Stage 3: Real NRdump 100% Hold-Out Evaluation (Raw + AWGN Sweep)
    # ------------------------------------------------------------------
    nrdump_estimator_order: list[str] = [s.run_name for s in ALL_6_SPECS] + [
        CLS_LMMSE,
        CLS_LMMSE_ALIGNED,
    ]
    nrdump_estimators: dict[str, EstimatorFn] = {
        **dl_estimators,
        CLS_LMMSE: cls_398["Practical 2D LMMSE"],
        CLS_LMMSE_ALIGNED: practical_lmmse_aligned_fn,
    }

    raw_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    nrdump_raw_agg: dict[str, dict[str, Any]] = {}
    sweep_map: dict[tuple[str, float], dict[str, Any]] = {}

    if not args.skip_nrdump:
        print(
            "\n=== Stage 3: Real NRdump Hold-Out Evaluation "
            f"(Raw 26-Window + Shared-Sync AWGN Sweep {snr_grid} dB, repeats={args.nrdump_repeats}) ==="
        )
        t_nr = time.perf_counter()
        raw_rows, sweep_rows = evaluate_nrdump(
            nrdump_root=nrdump_root,
            estimators=nrdump_estimators,
            snr_grid_db=snr_grid,
            repeats=int(args.nrdump_repeats),
            out_dir=summary_dir / "nrdump_eval",
            seed=args.seed,
            max_captures=args.max_nrdump_captures,
        )
        nrdump_raw_agg = _aggregate_nrdump_raw(raw_rows)
        for row in sweep_rows:
            sweep_map[(str(row["Estimator"]), round(float(row["SNR_dB"]), 1))] = row
        print(f"Completed Real NRdump evaluation in {time.perf_counter() - t_nr:.1f}s")
    else:
        print("\n=== Stage 3: Skipped Real NRdump evaluation (--skip-nrdump) ===")

    # ------------------------------------------------------------------
    # Stage 4: CSVs, Markdown Report, and 4 Figures
    # ------------------------------------------------------------------
    print("\n=== Stage 4: Writing Reports, Summary CSVs, and Figures ===")
    ordered_keys: list[str] = [s.run_name for s in ALL_6_SPECS] + [
        CLS_LS,
        CLS_LMMSE,
        CLS_LMMSE_ALIGNED,
        CLS_ORACLE,
    ]

    summary_rows: list[dict[str, Any]] = []
    for key in ordered_keys:
        m = model_meta[key]
        prof = complexity_map.get(key)
        ul = agg_unlike[key]
        lk = agg_like[key]
        nr = nrdump_raw_agg.get(key)
        sw_m5 = sweep_map.get((key, -5.0))
        sw_0 = sweep_map.get((key, 0.0))

        ul_pbch = float(ul["NMSE_PBCH_dB"])
        lk_pbch = float(lk["NMSE_PBCH_dB"])
        delta_like = (
            lk_pbch - ul_pbch
            if (math.isfinite(ul_pbch) and math.isfinite(lk_pbch))
            else float("nan")
        )

        params = prof["params"] if prof else None
        macs = prof["macs"] if prof else None
        flops = prof["flops"] if prof else None

        summary_rows.append(
            {
                "Estimator": key,
                "Architecture": m["architecture"],
                "Model": m["model_name"],
                "Pos_Embed": m["pos_embed"],
                "Regime": m["regime"],
                "Norm_Mode": m["norm_mode"],
                "Pilot": m["pilot"],
                "Epochs": m["epochs"] if m["epochs"] is not None else "",
                "Params": params if params is not None else "",
                "MACs": macs if macs is not None else "",
                "FLOPs": flops if flops is not None else "",
                "MFLOPs": _fmt_mflops(flops) if flops is not None else "",
                "GPU_Latency_ms": _fmt(prof["gpu_latency_ms"], 3) if prof else "",
                "CPU_Latency_ms": _fmt(prof["cpu_latency_ms"], 3) if prof else "",
                "Best_Epoch": m["best_epoch"] if m["best_epoch"] is not None else "",
                "Val_PBCH_NMSE_dB": _fmt(m["best_val_nmse_db"], 3)
                if m["best_val_nmse_db"] is not None
                else "",
                "DumpUnlike_NMSE_PBCH_dB": _fmt(ul_pbch, 3),
                "DumpUnlike_NMSE_Full_dB": _fmt(ul["NMSE_Full_dB"], 3),
                "DumpLike_NMSE_PBCH_dB": _fmt(lk_pbch, 3),
                "DumpLike_NMSE_Full_dB": _fmt(lk["NMSE_Full_dB"], 3),
                "Delta_Like_vs_Unlike_PBCH_dB": _fmt_signed(delta_like, 3),
                "NRdump_N_Windows": nr["N_Windows"] if nr else "",
                "NRdump_N_Detected": nr["N_Detected"] if nr else "",
                "NRdump_N_CRC_Pass": nr["N_CRC_Pass"] if nr else "",
                "NRdump_CRC_Pass_Pct": _fmt(nr["CRC_Pass_Pct"], 2) if nr else "",
                "NRdump_EVM_Pct": _fmt(nr["EVM_Pct"], 2) if nr else "",
                "NRdump_m5dB_Cond_BLER_Pct": _fmt(sw_m5["Conditional_BLER_Pct"], 2)
                if sw_m5
                else "",
                "NRdump_m5dB_Overall_BLER_Pct": _fmt(sw_m5["Overall_BLER_Pct"], 2)
                if sw_m5
                else "",
                "NRdump_m5dB_EVM_Pct": _fmt(sw_m5["EVM_Pct"], 2) if sw_m5 else "",
                "NRdump_0dB_Cond_BLER_Pct": _fmt(sw_0["Conditional_BLER_Pct"], 2)
                if sw_0
                else "",
                "NRdump_0dB_Overall_BLER_Pct": _fmt(sw_0["Overall_BLER_Pct"], 2)
                if sw_0
                else "",
                "NRdump_0dB_EVM_Pct": _fmt(sw_0["EVM_Pct"], 2) if sw_0 else "",
                "Train_Time_s": _fmt(m["train_time_sec"], 1)
                if m["train_time_sec"] is not None
                else "",
            }
        )

    # 1. run05_summary.csv
    summary_csv_path = summary_dir / "run05_summary.csv"
    with summary_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # 2. run05_nrdump_sweep.csv
    sweep_csv_path = summary_dir / "run05_nrdump_sweep.csv"
    sweep_fields = [
        "Estimator",
        "SNR_dB",
        "N_Trials",
        "N_Detected",
        "Conditional_BLER_Pct",
        "Overall_BLER_Pct",
        "PSS_SSS_MDR_Strict_Pct",
        "PSS_SSS_MDR_NoDetect_Pct",
        "EVM_Pct",
    ]
    ordered_sweep_rows: list[dict[str, Any]] = []
    for key in nrdump_estimator_order:
        for snr_v in snr_grid:
            row = sweep_map.get((key, round(snr_v, 1)))
            if row is not None:
                ordered_sweep_rows.append({f: row.get(f, "") for f in sweep_fields})

    with sweep_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=sweep_fields)
        writer.writeheader()
        writer.writerows(ordered_sweep_rows)

    # 3. Figures
    fig1_path = summary_dir / "fig_run05_aware_vs_unaware_nmse.png"
    fig2_path = summary_dir / "fig_run05_pos_embed_and_2x2_bar.png"
    fig3_path = summary_dir / "fig_run05_val_convergence.png"
    fig4_path = summary_dir / "fig_run05_nrdump_sweep.png"

    _plot_aware_vs_unaware_nmse(trials_unlike, trials_like, fig1_path)
    _plot_pos_embed_and_2x2_bar(agg_unlike, agg_like, fig2_path)
    _plot_val_convergence(run05_dir, args.epochs, fig3_path)
    if ordered_sweep_rows:
        _plot_nrdump_sweep(ordered_sweep_rows, fig4_path)

    # 4. run05_report.md
    elapsed_total = time.perf_counter() - t_start
    lines: list[str] = [
        "# Experiment 05 (`run_05_dump_aware`): Dump-Aware Channel Estimation & Positional Embedding Ablation Report",
        "",
        "## Experiment Setup",
        "",
        f"- **Dataset (Synthetic, Read-Only)**: `{master_h5}` (Zero-Leakage 16k/2k/2k, `0~100 Hz`, `pilot_mode={PILOT_MODE}` 398 RE, `input_repr={INPUT_REPR}` `C=3`, `target_burst_idx={TARGET_BURST_IDX}`).",
        "- **Training Regimes**:",
        "  - **Unaware (`rms_only`)**: Clean `rx_grid`/`h_true` with RMS-only normalization.",
        "  - **Aware (`blind_align`)**: `apply_dump_aware_impairments(..., mode='train')` + blind linear-phase/scale alignment (`norm_mode='blind_align'`), with target `y` normalized by the exact noisy-pilot `norm_state`.",
        f"- **Common Hyperparameters (All 6 DL Models)**: `epochs={args.epochs}`, `batch_size={args.batch_size}`, `AdamW(lr={args.lr}, weight_decay={args.weight_decay})`, `CosineAnnealingLR(T_max={args.epochs}, eta_min=1e-6)`, `MSE loss`, `seed={args.seed}`.",
        f"- **Synthetic Test Evaluation (`eval_bler=False`)**: `Dump-Unlike` (clean `run_01` test, `N={len(clean_real_samples)}`) & `Dump-Like` (`build_dump_like_samples(..., seed={args.seed})`, `N={len(dump_like_samples)}`).",
        f"- **Real `NRdump` 100% Hold-Out (Read-Only)**: Raw 26-window EVM/CRC-24C + Shared-Sync AWGN Noise-Loading Sweep (`SNR={snr_grid} dB`, `repeats={args.nrdump_repeats}`, `seed={args.seed}`).",
        f"- **Total Pipeline Elapsed**: `{elapsed_total:.1f}s`",
        "",
        "## Table 1. `(Un)Aware x (Un)Like` 2x2 PBCH & Full NMSE Matrix (398 RE)",
        "",
        "Lower (more negative) NMSE (dB) is better. `Δ(Like - Unlike)` measures robustness to Dump-Like RF impairments (STO, CFO, RX gain, global phase); values near `0.00 dB` indicate strong invariance.",
        "",
        "| Estimator | Architecture | Regime | Norm | Best Ep | Val PBCH (dB) | Dump-Unlike PBCH (dB) | Dump-Unlike Full (dB) | Dump-Like PBCH (dB) | Dump-Like Full (dB) | Δ(Like - Unlike) PBCH (dB) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key in ordered_keys:
        m = model_meta[key]
        ul = agg_unlike[key]
        lk = agg_like[key]
        ul_p = float(ul["NMSE_PBCH_dB"])
        lk_p = float(lk["NMSE_PBCH_dB"])
        d_lu = lk_p - ul_p if (math.isfinite(ul_p) and math.isfinite(lk_p)) else float("nan")
        best_ep_s = str(m["best_epoch"]) if m["best_epoch"] is not None else "-"
        val_s = _fmt(m["best_val_nmse_db"], 2) if m["best_val_nmse_db"] is not None else "-"
        lines.append(
            f"| `{key}` | {m['architecture']} | {m['regime']} | `{m['norm_mode']}` | "
            f"{best_ep_s} | {val_s} | {_fmt(ul_p, 2)} | {_fmt(ul['NMSE_Full_dB'], 2)} | "
            f"{_fmt(lk_p, 2)} | {_fmt(lk['NMSE_Full_dB'], 2)} | {_fmt_signed(d_lu, 2)} |"
        )

    # Paired Aware vs Unaware summary note under Table 1
    lines.extend(
        [
            "",
            "### Aware vs. Unaware Direct Gain (`Δ_Aware = Aware - Unaware`, Negative = Aware Better)",
            "",
            "| Architecture | Dump-Unlike Δ_Aware PBCH (dB) | Dump-Like Δ_Aware PBCH (dB) | NRdump Raw Δ_Aware EVM (%pt) |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    aware_pairs = [
        ("CE-ViT", "ce_vit_unaware", "ce_vit_aware"),
        ("PatchMixer (`pos_embed=True`)", "patch_mixer_posO_unaware", "patch_mixer_posO_aware"),
        ("PatchMixer (`pos_embed=False`)", "patch_mixer_posX_unaware", "patch_mixer_posX_aware"),
        ("Practical 2D LMMSE (398 RE)", CLS_LMMSE, CLS_LMMSE_ALIGNED),
    ]
    for label, u_key, a_key in aware_pairs:
        d_ul = float(agg_unlike[a_key]["NMSE_PBCH_dB"]) - float(agg_unlike[u_key]["NMSE_PBCH_dB"])
        d_lk = float(agg_like[a_key]["NMSE_PBCH_dB"]) - float(agg_like[u_key]["NMSE_PBCH_dB"])
        if u_key in nrdump_raw_agg and a_key in nrdump_raw_agg:
            d_evm = float(nrdump_raw_agg[a_key]["EVM_Pct"]) - float(
                nrdump_raw_agg[u_key]["EVM_Pct"]
            )
        else:
            d_evm = float("nan")
        lines.append(
            f"| {label} | {_fmt_signed(d_ul, 2)} | {_fmt_signed(d_lk, 2)} | {_fmt_signed(d_evm, 2)} |"
        )

    # Table 2: PatchMixer pos_embed=True vs False + CE-ViT vs PatchMixer gap
    lines.extend(
        [
            "",
            "## Table 2. `PatchMixer pos_embed=True vs. False` Direct Delta & `CE-ViT vs. PatchMixer` Gap",
            "",
            "`Δ_pos = pos_X - pos_O` (positive means `pos_embed=True` outperforms `pos_embed=False`; negative means removing `pos_embed` improves NMSE). `Gap_to_CEViT = PatchMixer - CE-ViT` (negative means `PatchMixer` surpasses `CE-ViT`).",
            "",
            "| Regime | Test Domain | CE-ViT PBCH (dB) | PM pos_O PBCH (dB) | PM pos_X PBCH (dB) | Δ_pos (`posX - posO`, dB) | Gap `pos_O - CE-ViT` (dB) | Gap `pos_X - CE-ViT` (dB) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    table2_rows = [
        ("Unaware", "Dump-Unlike", agg_unlike, "ce_vit_unaware", "patch_mixer_posO_unaware", "patch_mixer_posX_unaware"),
        ("Unaware", "Dump-Like", agg_like, "ce_vit_unaware", "patch_mixer_posO_unaware", "patch_mixer_posX_unaware"),
        ("Aware", "Dump-Unlike", agg_unlike, "ce_vit_aware", "patch_mixer_posO_aware", "patch_mixer_posX_aware"),
        ("Aware", "Dump-Like", agg_like, "ce_vit_aware", "patch_mixer_posO_aware", "patch_mixer_posX_aware"),
    ]
    for reg_l, dom_l, agg_src, k_vit, k_po, k_px in table2_rows:
        v_vit = float(agg_src[k_vit]["NMSE_PBCH_dB"])
        v_po = float(agg_src[k_po]["NMSE_PBCH_dB"])
        v_px = float(agg_src[k_px]["NMSE_PBCH_dB"])
        lines.append(
            f"| {reg_l} | {dom_l} | {_fmt(v_vit, 2)} | {_fmt(v_po, 2)} | {_fmt(v_px, 2)} | "
            f"{_fmt_signed(v_px - v_po, 2)} | {_fmt_signed(v_po - v_vit, 2)} | "
            f"{_fmt_signed(v_px - v_vit, 2)} |"
        )

    # Table 3: Complexity + Real NRdump Raw 26-Window
    lines.extend(
        [
            "",
            "## Table 3. Model Complexity & Real `NRdump` Raw 26-Window Evaluation (Read-Only)",
            "",
            "| Estimator | Model | Pos Embed | Regime | Params | Param Comp. | MFLOPs | FLOPs Comp. | GPU (ms) | CPU (ms) | NRdump Det. | CRC Pass | CRC Pass (%) | EVM (%) |",
            "| :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
        ]
    )
    for key in nrdump_estimator_order:
        m = model_meta[key]
        prof = complexity_map.get(key)
        nr = nrdump_raw_agg.get(key)
        if prof is not None:
            p_comp = cevit_params / max(int(prof["params"]), 1)
            f_comp = cevit_flops / max(int(prof["flops"]), 1)
            comp_str = (
                f"{_fmt_int(prof['params'])} | {p_comp:.2f}x | "
                f"{_fmt_mflops(prof['flops'])} | {f_comp:.2f}x | "
                f"{_fmt(prof['gpu_latency_ms'], 3)} | {_fmt(prof['cpu_latency_ms'], 3)}"
            )
        else:
            comp_str = "- | - | - | - | - | -"

        if nr is not None:
            nr_str = (
                f"{nr['N_Detected']} | {nr['N_CRC_Pass']}/{nr['N_Windows']} | "
                f"{_fmt(nr['CRC_Pass_Pct'], 2)} | {_fmt(nr['EVM_Pct'], 2)}"
            )
        else:
            nr_str = "- | - | - | -"

        lines.append(
            f"| `{key}` | `{m['model_name']}` | {m['pos_embed']} | {m['regime']} | "
            f"{comp_str} | {nr_str} |"
        )

    # Table 4: Real NRdump AWGN Noise-Loading Sweep
    lines.extend(
        [
            "",
            "## Table 4. Real `NRdump` Shared-Sync AWGN Noise-Loading Sweep (`-10..+10 dB`)",
            "",
        ]
    )
    if ordered_sweep_rows:
        lines.extend(
            [
                "### 4a. Side-by-Side Key Operating Points (`-5 dB`, `0 dB`, `+5 dB`)",
                "",
                "| Estimator | -5 dB Cond. BLER (%) | -5 dB Overall BLER (%) | -5 dB EVM (%) | 0 dB Cond. BLER (%) | 0 dB Overall BLER (%) | 0 dB EVM (%) | +5 dB Cond. BLER (%) | +5 dB EVM (%) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for key in nrdump_estimator_order:
            r_m5 = sweep_map.get((key, -5.0), {})
            r_0 = sweep_map.get((key, 0.0), {})
            r_p5 = sweep_map.get((key, 5.0), {})
            lines.append(
                f"| `{key}` | "
                f"{_fmt(r_m5.get('Conditional_BLER_Pct'), 2)} | {_fmt(r_m5.get('Overall_BLER_Pct'), 2)} | "
                f"{_fmt(r_m5.get('EVM_Pct'), 2)} | "
                f"{_fmt(r_0.get('Conditional_BLER_Pct'), 2)} | {_fmt(r_0.get('Overall_BLER_Pct'), 2)} | "
                f"{_fmt(r_0.get('EVM_Pct'), 2)} | "
                f"{_fmt(r_p5.get('Conditional_BLER_Pct'), 2)} | {_fmt(r_p5.get('EVM_Pct'), 2)} |"
            )

        lines.extend(
            [
                "",
                f"### 4b. Full Noise-Loading SNR Sweep (`{snr_grid}` dB, `repeats={args.nrdump_repeats}`)",
                "",
                "| Estimator | SNR (dB) | N | Det | Cond. BLER (%) | Overall BLER (%) | Strict MDR (%) | NoDet MDR (%) | EVM (%) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in ordered_sweep_rows:
            lines.append(
                f"| `{r['Estimator']}` | {float(r['SNR_dB']):.1f} | {int(r['N_Trials'])} | "
                f"{int(r['N_Detected'])} | {_fmt(r['Conditional_BLER_Pct'], 2)} | "
                f"{_fmt(r['Overall_BLER_Pct'], 2)} | {_fmt(r['PSS_SSS_MDR_Strict_Pct'], 2)} | "
                f"{_fmt(r['PSS_SSS_MDR_NoDetect_Pct'], 2)} | {_fmt(r['EVM_Pct'], 2)} |"
            )
    else:
        lines.append("_Skipped (`--skip-nrdump` or empty SNR grid)._")

    lines.extend(
        [
            "",
            "## Generated Artifacts",
            "",
            "- `run05_summary.csv`",
            "- `run05_nrdump_sweep.csv`",
            "- `run05_report.md`",
            "- `fig_run05_aware_vs_unaware_nmse.png`",
            "- `fig_run05_pos_embed_and_2x2_bar.png`",
            "- `fig_run05_val_convergence.png`",
            "- `fig_run05_nrdump_sweep.png`",
            "",
        ]
    )

    report_path = summary_dir / "run05_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Saved Summary CSV -> {summary_csv_path.resolve()}")
    print(f"Saved Sweep CSV   -> {sweep_csv_path.resolve()}")
    print(f"Saved Report      -> {report_path.resolve()}")
    print(f"Saved Plots       -> {summary_dir.resolve()}")
    print(f"Total elapsed: {elapsed_total:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
