"""Offline Knowledge Distillation (KD) training script for 5G NR SSB Students.

Supports:
- Precomputing frozen Teacher (``CEViT``) predictions and intermediate token features
  once per dataset split (``precompute_teacher_cache``).
- Exact physical-channel scale alignment for both Same-Pilot (``398 -> 398 RE``) and
  Cross-Pilot (``398 -> 144 RE``) distillation under ``rms_only`` normalization:
      ``h_t_phys = h_t_norm * scale_t``
      ``h_t_for_student = h_t_phys / scale_s``
- Training all 3 lightweight Student architectures (``flat_resmlp``, ``patch_mixer``,
  ``compact_yednn``) with ``CombinedKDLoss(alpha, beta)``, ``AdamW``, and
  ``CosineAnnealingLR`` on the Zero-Leakage ``dataset_master.h5`` splits.
- Checkpoint saving (``best.pt``, ``train_history.csv``, ``kd_meta.json``) with
  ``--resume`` support and full compatibility with ``scripts/evaluate.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import SSBChannelDataset
from src.features.multiburst import build_multiburst_features
from src.features.pilots import (
    channels_per_burst_for_input_repr,
    num_pilots_for_mode,
    validate_input_repr,
)
from src.features.preprocessing import resolve_target_burst_idx
from src.models.factory import build_model, count_parameters
from src.models.kd_loss import CombinedKDLoss
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS, pbch_indices

_EPS: float = 1e-12
STUDENT_MODELS: tuple[str, ...] = ("flat_resmlp", "patch_mixer", "compact_yednn")
DEFAULT_TEACHER_CKPT: str = "results/run_02/dmrs398_single_interp3/ce_vit/best.pt"
DEFAULT_DATASET_H5: str = "results/run_02/dataset_master.h5"


def set_seed(seed: int) -> None:
    """Set deterministic Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str | torch.device) -> torch.device:
    """Resolve ``'auto'`` or device string to a ``torch.device``."""
    if isinstance(device_arg, torch.device):
        return device_arg
    if str(device_arg).strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device_arg))


def _pbch_mask_for_pci(pci: int, cache: dict[int, np.ndarray]) -> np.ndarray:
    """Return float32 ``(1, 240, 4)`` binary mask for 432 3GPP PBCH data REs."""
    v = int(pci) % 4
    if v not in cache:
        k_pbch, l_pbch = pbch_indices(v)
        mask = np.zeros((1, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32)
        mask[0, k_pbch, l_pbch] = 1.0
        cache[v] = mask
    return cache[v]


def build_split_feature_tensors(
    h5_path: str | Path,
    split: str,
    pilot_mode: str = "dmrs_pss_sss",
    input_repr: str = "interp_mask_3ch",
    norm_mode: str = "rms_only",
    target_burst_idx: int = -1,
) -> dict[str, torch.Tensor]:
    """Precompute normalized ``single_ssb`` tensors, RMS scales, and PBCH masks for a split.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with CPU float32 tensors:
        - ``"x"``: ``[N, C_in, 240, 4]``
        - ``"y"``: ``[N, 2, 240, 4]`` (ground truth in ``norm_mode`` frame)
        - ``"scale"``: ``[N]`` (per-sample RMS scale from ``NormState.scale``)
        - ``"pbch_mask"``: ``[N, 1, 240, 4]`` (432 PBCH data REs = 1.0)
    """
    dataset_path = Path(h5_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset HDF5 file not found: {dataset_path}")

    repr_mode = validate_input_repr(input_repr)
    with h5py.File(dataset_path, "r") as h5f:
        num_bursts = int(h5f["rx"].shape[1])
    resolved_burst_idx = resolve_target_burst_idx(num_bursts, target_burst_idx)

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
            feats = build_multiburst_features(
                rx_grid=sample["rx"],
                pci=pci,
                ssb_index=int(sample["ssb_index"]),
                h_true=sample["h_true"],
                pilot_mode=pilot_mode,
                norm_mode=norm_mode,
                temporal_mode="single_ssb",
                target_burst_idx=target_burst_idx,
                include_conjugate_diff=False,
                input_repr=repr_mode,
            )
            xc = np.ascontiguousarray(feats["concat"], dtype=np.float32)
            yc = np.ascontiguousarray(feats["target_norm"], dtype=np.float32)
            if x_arr is None:
                x_arr = np.empty((n_samples, *xc.shape), dtype=np.float32)
                y_arr = np.empty((n_samples, *yc.shape), dtype=np.float32)
            x_arr[idx] = xc
            y_arr[idx] = yc
            scales[idx] = float(feats["norm_state"].scale)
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


def precompute_teacher_cache(
    teacher_ckpt_path: str | Path,
    h5_path: str | Path,
    splits: Sequence[str] = ("train", "val"),
    batch_size: int = 256,
    device: str | torch.device = "cuda:0",
) -> dict[str, dict[str, torch.Tensor]]:
    """Run one frozen ``CEViT`` forward pass per split to cache ``h_t`` and ``f_t``.

    Loads the frozen Teacher ``CEViT(in_channels=3)`` from ``teacher_ckpt_path``,
    builds Teacher inputs (``pilot_mode="dmrs_pss_sss"``,
    ``input_repr="interp_mask_3ch"``, ``norm_mode="rms_only"``), and caches:
      - ``"h_t"``: ``[N, 2, 240, 4]`` Teacher prediction in Teacher's normalized frame
      - ``"h_t_phys"``: ``[N, 2, 240, 4]`` Teacher prediction denormalized to physical
        channel scale (``h_t * scale_t``) for exact Cross-Pilot (``398 -> 144``)
        re-normalization into the Student's ``rms_only`` frame
      - ``"f_t"``: ``[N, 48, 128]`` Teacher intermediate Transformer tokens
      - ``"scale_t"``: ``[N]`` Teacher per-sample RMS scale
    """
    ckpt_path = Path(teacher_ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")

    dev = resolve_device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    in_channels = int(ckpt.get("in_channels", 3))
    model_name = str(ckpt.get("model_name", "ce_vit"))
    pilot_mode = str(ckpt.get("pilot_mode", "dmrs_pss_sss"))
    input_repr = str(ckpt.get("input_repr", "interp_mask_3ch"))
    norm_mode = str(ckpt.get("norm_mode", "rms_only"))
    target_burst_idx = int(ckpt.get("target_burst_idx", -1))

    teacher = build_model(model_name, in_channels=in_channels).to(dev)
    teacher.load_state_dict(ckpt["model_state_dict"])
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    if not hasattr(teacher, "forward_with_features"):
        raise AttributeError(
            f"Teacher model '{model_name}' does not implement forward_with_features(x)."
        )

    cache: dict[str, dict[str, torch.Tensor]] = {}
    t_all = time.perf_counter()

    for split in splits:
        t0 = time.perf_counter()
        split_feats = build_split_feature_tensors(
            h5_path=h5_path,
            split=split,
            pilot_mode=pilot_mode,
            input_repr=input_repr,
            norm_mode=norm_mode,
            target_burst_idx=target_burst_idx,
        )
        x_all = split_feats["x"]
        scale_t = split_feats["scale"]  # [N]
        n_samples = int(x_all.shape[0])

        h_t_chunks: list[torch.Tensor] = []
        f_t_chunks: list[torch.Tensor] = []

        with torch.no_grad():
            for start in range(0, n_samples, batch_size):
                x_batch = x_all[start : start + batch_size].to(dev, non_blocking=True)
                h_est, tokens = teacher.forward_with_features(x_batch)
                h_t_chunks.append(h_est.detach().cpu().to(torch.float32))
                f_t_chunks.append(tokens.detach().cpu().to(torch.float32))

        h_t_norm = torch.cat(h_t_chunks, dim=0)
        f_t = torch.cat(f_t_chunks, dim=0)
        h_t_phys = h_t_norm * scale_t.view(-1, 1, 1, 1)

        cache[split] = {
            "h_t": h_t_norm,
            "h_t_phys": h_t_phys,
            "f_t": f_t,
            "scale_t": scale_t,
        }
        print(
            f"[Teacher Cache] split='{split}' N={n_samples} | "
            f"h_t={tuple(h_t_norm.shape)} f_t={tuple(f_t.shape)} | "
            f"{time.perf_counter() - t0:.2f}s"
        )

    print(
        f"[Teacher Cache] Completed {len(splits)} split(s) from {ckpt_path.name} "
        f"on {dev} in {time.perf_counter() - t_all:.2f}s"
    )
    return cache


class KDDataset(Dataset):
    """In-memory dataset pairing Student inputs/targets with aligned Teacher targets."""

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        pbch_mask: torch.Tensor,
        h_t_aligned: torch.Tensor | None = None,
        f_t: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.x = x
        self.y = y
        self.pbch_mask = pbch_mask
        self.h_t_aligned = h_t_aligned
        self.f_t = f_t

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item: dict[str, torch.Tensor] = {
            "x": self.x[idx],
            "y": self.y[idx],
            "pbch_mask": self.pbch_mask[idx],
        }
        if self.h_t_aligned is not None:
            item["h_t"] = self.h_t_aligned[idx]
        if self.f_t is not None:
            item["f_t"] = self.f_t[idx]
        return item


def _align_teacher_prediction_to_student(
    teacher_split: Mapping[str, torch.Tensor],
    student_scale: torch.Tensor,
) -> torch.Tensor:
    """Re-normalize Teacher physical prediction into Student's ``rms_only`` frame.

    Guarantees exact physical channel equivalence for both Same-Pilot (``398->398``,
    where ``scale_t == scale_s``) and Cross-Pilot (``398->144``, where ``scale_t``
    and ``scale_s`` are computed over 398 vs 144 pilots respectively):
        ``h_t_phys = h_t_norm * scale_t``
        ``h_t_for_student = h_t_phys / scale_s``
    """
    if "h_t_phys" in teacher_split:
        h_t_phys = teacher_split["h_t_phys"]
    else:
        scale_t = teacher_split["scale_t"].view(-1, 1, 1, 1)
        h_t_phys = teacher_split["h_t"] * scale_t
    scale_s = student_scale.view(-1, 1, 1, 1).clamp_min(_EPS)
    return (h_t_phys / scale_s).to(torch.float32)


def _evaluate_student_val(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: CombinedKDLoss,
    device: torch.device,
    use_response_kd: bool,
    use_feature_kd: bool,
) -> dict[str, float]:
    """Evaluate validation GT MSE, KD total loss, PBCH NMSE (dB), and Full NMSE (dB)."""
    model.eval()
    total_loss_sum = 0.0
    gt_mse_sum = 0.0
    pbch_nmse_db_sum = 0.0
    full_nmse_db_sum = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            pbch_mask = batch["pbch_mask"].to(device, non_blocking=True)
            h_t = batch["h_t"].to(device, non_blocking=True) if use_response_kd and "h_t" in batch else None
            f_t = batch["f_t"].to(device, non_blocking=True) if use_feature_kd and "f_t" in batch else None

            if use_feature_kd and hasattr(model, "forward_with_features"):
                h_s, f_s_proj = model.forward_with_features(x)
            else:
                h_s = model(x)
                f_s_proj = None

            loss, _metrics = criterion(h_s, y, h_t=h_t, f_s_proj=f_s_proj, f_t=f_t)
            gt_mse = torch.mean((h_s - y) ** 2)

            bs = int(x.shape[0])
            total_loss_sum += float(loss.item()) * bs
            gt_mse_sum += float(gt_mse.item()) * bs

            sq_err = (h_s - y) ** 2
            sq_ref = y ** 2

            # Full-grid per-sample NMSE (scale-invariant)
            full_err = torch.sum(sq_err, dim=(1, 2, 3))
            full_ref = torch.sum(sq_ref, dim=(1, 2, 3)).clamp_min(_EPS)
            full_nmse_db = 10.0 * torch.log10((full_err / full_ref).clamp_min(_EPS))
            full_nmse_db_sum += float(full_nmse_db.sum().item())

            # 432-RE PBCH per-sample NMSE (scale-invariant)
            pbch_err = torch.sum(sq_err * pbch_mask, dim=(1, 2, 3))
            pbch_ref = torch.sum(sq_ref * pbch_mask, dim=(1, 2, 3)).clamp_min(_EPS)
            pbch_nmse_db = 10.0 * torch.log10((pbch_err / pbch_ref).clamp_min(_EPS))
            pbch_nmse_db_sum += float(pbch_nmse_db.sum().item())

            total_samples += bs

    if total_samples == 0:
        return {
            "val_loss": float("nan"),
            "val_gt_mse": float("nan"),
            "val_pbch_nmse_db": float("nan"),
            "val_full_nmse_db": float("nan"),
        }

    return {
        "val_loss": total_loss_sum / total_samples,
        "val_gt_mse": gt_mse_sum / total_samples,
        "val_pbch_nmse_db": pbch_nmse_db_sum / total_samples,
        "val_full_nmse_db": full_nmse_db_sum / total_samples,
    }


def _evaluate_student_val_tensors(
    model: torch.nn.Module,
    va_x: torch.Tensor,
    va_y: torch.Tensor,
    va_pbch_mask: torch.Tensor,
    criterion: CombinedKDLoss,
    *,
    va_h_t: torch.Tensor | None = None,
    va_f_t: torch.Tensor | None = None,
    use_response_kd: bool = False,
    use_feature_kd: bool = False,
    batch_size: int = 512,
) -> dict[str, float]:
    """Evaluate validation loss and scale-invariant PBCH/Full NMSE directly on GPU tensors."""
    model.eval()
    n_val = int(va_x.shape[0])
    if n_val == 0:
        return {
            "val_loss": float("nan"),
            "val_gt_mse": float("nan"),
            "val_pbch_nmse_db": float("nan"),
            "val_full_nmse_db": float("nan"),
        }

    dev = va_x.device
    total_loss_sum = torch.zeros((), dtype=torch.float64, device=dev)
    gt_mse_sum = torch.zeros((), dtype=torch.float64, device=dev)
    pbch_nmse_db_sum = torch.zeros((), dtype=torch.float64, device=dev)
    full_nmse_db_sum = torch.zeros((), dtype=torch.float64, device=dev)

    with torch.no_grad():
        for start in range(0, n_val, batch_size):
            end = min(start + batch_size, n_val)
            x = va_x[start:end]
            y = va_y[start:end]
            pbch_mask = va_pbch_mask[start:end]
            h_t = va_h_t[start:end] if (use_response_kd and va_h_t is not None) else None
            f_t = va_f_t[start:end] if (use_feature_kd and va_f_t is not None) else None

            if use_feature_kd and hasattr(model, "forward_with_features"):
                h_s, f_s_proj = model.forward_with_features(x)
            else:
                h_s = model(x)
                f_s_proj = None

            loss, _metrics = criterion(h_s, y, h_t=h_t, f_s_proj=f_s_proj, f_t=f_t)
            sq_err = (h_s - y) ** 2
            sq_ref = y ** 2
            gt_mse = torch.mean(sq_err)

            bs = end - start
            total_loss_sum += loss.detach().to(torch.float64) * bs
            gt_mse_sum += gt_mse.detach().to(torch.float64) * bs

            full_err = torch.sum(sq_err, dim=(1, 2, 3))
            full_ref = torch.sum(sq_ref, dim=(1, 2, 3)).clamp_min(_EPS)
            full_nmse_db_sum += torch.sum(
                10.0 * torch.log10((full_err / full_ref).clamp_min(_EPS))
            ).to(torch.float64)

            pbch_err = torch.sum(sq_err * pbch_mask, dim=(1, 2, 3))
            pbch_ref = torch.sum(sq_ref * pbch_mask, dim=(1, 2, 3)).clamp_min(_EPS)
            pbch_nmse_db_sum += torch.sum(
                10.0 * torch.log10((pbch_err / pbch_ref).clamp_min(_EPS))
            ).to(torch.float64)

    return {
        "val_loss": float((total_loss_sum / n_val).item()),
        "val_gt_mse": float((gt_mse_sum / n_val).item()),
        "val_pbch_nmse_db": float((pbch_nmse_db_sum / n_val).item()),
        "val_full_nmse_db": float((full_nmse_db_sum / n_val).item()),
    }


def train_kd_student(
    model_name: str,
    out_dir: str | Path,
    h5_path: str | Path = DEFAULT_DATASET_H5,
    teacher_ckpt: str | Path | None = DEFAULT_TEACHER_CKPT,
    teacher_cache: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    student_feature_cache: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    pilot_mode: str = "dmrs_pss_sss",
    input_repr: str = "interp_mask_3ch",
    norm_mode: str = "rms_only",
    alpha: float = 0.5,
    beta: float = 0.0,
    epochs: int = 100,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 20261203,
    device: str | torch.device = "auto",
    resume: bool = False,
    run_name: str | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a Student channel estimation model with optional Offline KD.

    Saves ``best.pt``, ``train_history.csv``, and ``kd_meta.json`` inside ``out_dir``.
    If ``resume=True`` and both ``best.pt`` and ``train_history.csv`` already exist,
    training is skipped and existing metadata is returned.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_path / "best.pt"
    history_csv_path = out_path / "train_history.csv"
    meta_json_path = out_path / "kd_meta.json"

    if resume and best_ckpt_path.is_file() and history_csv_path.is_file():
        print(f"[Resume] Skipping {run_name or out_path.name}: found {best_ckpt_path}")
        if meta_json_path.is_file():
            with meta_json_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        return {
            "run_name": run_name or out_path.name,
            "model_name": str(ckpt.get("model_name", model_name)),
            "pilot_mode": str(ckpt.get("pilot_mode", pilot_mode)),
            "input_repr": str(ckpt.get("input_repr", input_repr)),
            "alpha": float(ckpt.get("alpha", alpha)),
            "beta": float(ckpt.get("beta", beta)),
            "teacher_ckpt": str(ckpt.get("teacher_ckpt", teacher_ckpt or "")),
            "best_epoch": ckpt.get("best_epoch"),
            "best_val_pbch_nmse_db": ckpt.get("best_val_nmse_db"),
            "best_val_full_nmse_db": ckpt.get("best_val_full_nmse_db"),
            "best_val_gt_mse": ckpt.get("best_val_gt_mse"),
            "best_ckpt": str(best_ckpt_path),
            "resumed": True,
        }

    if model_name not in STUDENT_MODELS:
        raise ValueError(
            f"Unsupported Student model '{model_name}'. Expected one of {STUDENT_MODELS}."
        )
    if norm_mode != "rms_only":
        raise ValueError(
            f"train_kd_student requires norm_mode='rms_only' for exact scale alignment, got {norm_mode!r}"
        )

    set_seed(seed)
    dev = resolve_device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    repr_mode = validate_input_repr(input_repr)
    in_channels = channels_per_burst_for_input_repr(repr_mode)
    extra_kwargs = dict(model_kwargs) if model_kwargs else {}

    use_response_kd = float(alpha) > 0.0
    use_feature_kd = float(beta) > 0.0
    needs_teacher = use_response_kd or use_feature_kd

    resolved_teacher_cache = teacher_cache
    if needs_teacher and resolved_teacher_cache is None:
        if teacher_ckpt is None:
            raise ValueError(
                "teacher_ckpt or teacher_cache is required when alpha > 0 or beta > 0."
            )
        resolved_teacher_cache = precompute_teacher_cache(
            teacher_ckpt_path=teacher_ckpt,
            h5_path=h5_path,
            splits=("train", "val"),
            batch_size=max(batch_size, 256),
            device=dev,
        )

    # Load or reuse precomputed Student feature tensors
    if student_feature_cache is not None and "train" in student_feature_cache and "val" in student_feature_cache:
        tr_feats = student_feature_cache["train"]
        va_feats = student_feature_cache["val"]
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

    # Align Teacher physical predictions into Student's rms_only frame
    tr_h_t: torch.Tensor | None = None
    va_h_t: torch.Tensor | None = None
    tr_f_t: torch.Tensor | None = None
    va_f_t: torch.Tensor | None = None

    if needs_teacher:
        assert resolved_teacher_cache is not None
        if use_response_kd:
            tr_h_t = _align_teacher_prediction_to_student(
                resolved_teacher_cache["train"], tr_feats["scale"]
            )
            va_h_t = _align_teacher_prediction_to_student(
                resolved_teacher_cache["val"], va_feats["scale"]
            )
        if use_feature_kd:
            tr_f_t = resolved_teacher_cache["train"]["f_t"]
            va_f_t = resolved_teacher_cache["val"]["f_t"]

    # Preload tensors onto target device (GPU VRAM-resident batching avoids CPU DataLoader bottleneck)
    tr_x_dev = tr_feats["x"].to(dev, non_blocking=True)
    tr_y_dev = tr_feats["y"].to(dev, non_blocking=True)
    tr_h_t_dev = tr_h_t.to(dev, non_blocking=True) if (use_response_kd and tr_h_t is not None) else None
    tr_f_t_dev = tr_f_t.to(dev, non_blocking=True) if (use_feature_kd and tr_f_t is not None) else None

    va_x_dev = va_feats["x"].to(dev, non_blocking=True)
    va_y_dev = va_feats["y"].to(dev, non_blocking=True)
    va_pbch_dev = va_feats["pbch_mask"].to(dev, non_blocking=True)
    va_h_t_dev = va_h_t.to(dev, non_blocking=True) if (use_response_kd and va_h_t is not None) else None
    va_f_t_dev = va_f_t.to(dev, non_blocking=True) if (use_feature_kd and va_f_t is not None) else None

    n_train = int(tr_x_dev.shape[0])

    extra_kwargs = dict(extra_kwargs)
    if model_name == "flat_resmlp" and "num_pilots" not in extra_kwargs:
        extra_kwargs["num_pilots"] = num_pilots_for_mode(pilot_mode)

    model = build_model(model_name, in_channels=in_channels, **extra_kwargs).to(dev)
    if use_feature_kd and not hasattr(model, "forward_with_features"):
        raise ValueError(
            f"beta={beta} > 0 requires model '{model_name}' to implement forward_with_features(x)."
        )

    n_params = count_parameters(model)
    criterion = CombinedKDLoss(alpha=float(alpha), beta=float(beta))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )

    tag = run_name or out_path.name
    print(
        f"\n[Train KD] {tag} | model={model_name} (params={n_params:,}) | "
        f"pilot={pilot_mode} repr={repr_mode} | alpha={alpha} beta={beta} | "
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

        running_total = torch.zeros((), dtype=torch.float64, device=dev)
        running_gt = 0.0
        running_resp = 0.0
        running_feat = 0.0
        seen = 0

        perm = torch.randperm(n_train, device=dev)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            x = tr_x_dev[idx]
            y = tr_y_dev[idx]
            h_t = tr_h_t_dev[idx] if tr_h_t_dev is not None else None
            f_t = tr_f_t_dev[idx] if tr_f_t_dev is not None else None

            optimizer.zero_grad(set_to_none=True)
            if use_feature_kd:
                h_s, f_s_proj = model.forward_with_features(x)
            else:
                h_s = model(x)
                f_s_proj = None

            loss, metrics = criterion(h_s, y, h_t=h_t, f_s_proj=f_s_proj, f_t=f_t)
            loss.backward()
            optimizer.step()

            bs = int(idx.shape[0])
            running_total += loss.detach().to(torch.float64) * bs
            running_gt += float(metrics.get("loss_gt", metrics.get("gt_loss", 0.0))) * bs
            running_resp += float(metrics.get("loss_resp", metrics.get("resp_loss", 0.0))) * bs
            running_feat += float(metrics.get("loss_feat", metrics.get("feat_loss", 0.0))) * bs
            seen += bs

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = float((running_total / max(seen, 1)).item())
        train_gt_loss = running_gt / max(seen, 1)
        train_resp_loss = running_resp / max(seen, 1)
        train_feat_loss = running_feat / max(seen, 1)

        val_metrics = _evaluate_student_val_tensors(
            model=model,
            va_x=va_x_dev,
            va_y=va_y_dev,
            va_pbch_mask=va_pbch_dev,
            criterion=criterion,
            va_h_t=va_h_t_dev,
            va_f_t=va_f_t_dev,
            use_response_kd=use_response_kd,
            use_feature_kd=use_feature_kd,
            batch_size=max(batch_size * 4, 512),
        )
        val_pbch_nmse_db = val_metrics["val_pbch_nmse_db"]
        val_full_nmse_db = val_metrics["val_full_nmse_db"]
        val_gt_mse = val_metrics["val_gt_mse"]
        val_loss = val_metrics["val_loss"]
        elapsed_s = time.perf_counter() - t_ep

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_gt_loss": train_gt_loss,
                "train_resp_loss": train_resp_loss,
                "train_feat_loss": train_feat_loss,
                "val_loss": val_loss,
                "val_gt_mse": val_gt_mse,
                "val_pbch_nmse_db": val_pbch_nmse_db,
                "val_full_nmse_db": val_full_nmse_db,
                "lr": current_lr,
                "elapsed_s": elapsed_s,
            }
        )

        improved = math.isfinite(val_pbch_nmse_db) and val_pbch_nmse_db < best_val_pbch_nmse_db
        if improved:
            best_val_pbch_nmse_db = val_pbch_nmse_db
            best_val_full_nmse_db = val_full_nmse_db
            best_val_gt_mse = val_gt_mse
            best_epoch = epoch
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_name": model_name,
                "model_kwargs": extra_kwargs,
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
                "alpha": float(alpha),
                "beta": float(beta),
                "teacher_ckpt": str(teacher_ckpt) if teacher_ckpt is not None else "",
                "seed": int(seed),
            }
            torch.save(checkpoint, best_ckpt_path)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs or improved:
            print(
                f"  Epoch {epoch:03d}/{epochs:03d} | "
                f"tr_loss={train_loss:.5f} | val_gt={val_gt_mse:.5f} | "
                f"val_pbch={val_pbch_nmse_db:.3f} dB | lr={current_lr:.2e} | "
                f"{elapsed_s:.2f}s" + (" *" if improved else "")
            )

    train_time_sec = time.perf_counter() - t_train_start

    del tr_x_dev, tr_y_dev, tr_h_t_dev, tr_f_t_dev, va_x_dev, va_y_dev, va_pbch_dev, va_h_t_dev, va_f_t_dev
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    with history_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_gt_loss",
                "train_resp_loss",
                "train_feat_loss",
                "val_loss",
                "val_gt_mse",
                "val_pbch_nmse_db",
                "val_full_nmse_db",
                "lr",
                "elapsed_s",
            ],
        )
        writer.writeheader()
        writer.writerows(history_rows)

    meta: dict[str, Any] = {
        "run_name": tag,
        "model_name": model_name,
        "model_kwargs": extra_kwargs,
        "in_channels": in_channels,
        "pilot_mode": pilot_mode,
        "input_repr": repr_mode,
        "norm_mode": norm_mode,
        "temporal_mode": "single_ssb",
        "alpha": float(alpha),
        "beta": float(beta),
        "teacher_ckpt": str(teacher_ckpt) if teacher_ckpt is not None else "",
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
        f"[Done] {tag} | best_val_pbch={best_val_pbch_nmse_db:.3f} dB (ep {best_epoch}) | "
        f"time={train_time_sec:.1f}s -> {best_ckpt_path}"
    )
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a lightweight 5G NR SSB Student with Offline Knowledge Distillation."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=STUDENT_MODELS,
        help="Student architecture name.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for best.pt, train_history.csv, and kd_meta.json.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET_H5,
        help="Path to master HDF5 dataset (default: results/run_02/dataset_master.h5).",
    )
    parser.add_argument(
        "--teacher-ckpt",
        type=str,
        default=DEFAULT_TEACHER_CKPT,
        help="Path to frozen CE-ViT Teacher checkpoint.",
    )
    parser.add_argument(
        "--pilot-mode",
        type=str,
        default="dmrs_pss_sss",
        choices=("dmrs_pss_sss", "dmrs_only"),
        help="Student pilot mode: 'dmrs_pss_sss' (398 RE) or 'dmrs_only' (144 RE).",
    )
    parser.add_argument(
        "--input-repr",
        type=str,
        default="interp_mask_3ch",
        choices=("interp_mask_3ch", "zero_filled", "interp_2ch"),
        help="Student input representation (default: interp_mask_3ch).",
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="Response KD weight.")
    parser.add_argument("--beta", type=float, default=0.0, help="Feature KD weight.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--seed", type=int, default=20261203, help="Random seed.")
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
        help="Skip training if best.pt and train_history.csv already exist in out-dir.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional display/run name recorded in kd_meta.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_kd_student(
        model_name=args.model,
        out_dir=args.out_dir,
        h5_path=args.dataset,
        teacher_ckpt=args.teacher_ckpt,
        pilot_mode=args.pilot_mode,
        input_repr=args.input_repr,
        alpha=args.alpha,
        beta=args.beta,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
        resume=args.resume,
        run_name=args.run_name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
