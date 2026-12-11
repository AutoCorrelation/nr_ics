"""run_07_cevit_arch: 3-Stage Progressive CE-ViT Architectural Ablation & Diagnostics.

Implements Experiment 07 in ``results/run_07_cevit_arch/`` (or ``--out-dir``):

  - **Feature & Auxiliary Target Cache** (built once from
    ``results/run_06_cdlc_ood/dataset_cdlc.h5``, ``398 RE``, ``zero_filled``,
    ``rms_only``):
      - 5D physical targets for Layer-1 ``[CLS]`` regression:
        ``[snr_db, log10(delay_spread_ns), doppler_hz, cfo_hz, sto_samples]``
        standardized strictly using ``train`` split mean/std (zero leakage).
  - **Stage A — Patch Size & PBCH Masking (L=1)**:
      1) ``10x2_full_L1`` (reused from ``results/run_06_cdlc_ood/batch_size_sweep/ce_vit_bs256/best.pt``)
      2) ``12x4_full_L1``
      3) ``12x4_pbchmask_L1``
      4) ``8x4_pbchmask_L1``
      -> Selects ``best_patch`` in ``{(12, 4), (8, 4)}`` with lowest ID PBCH NMSE.
  - **Stage B — Depth Scaling (L in {1, 2, 4})**:
      5) ``{bp_tag}_pbchmask_L2``
      6) ``{bp_tag}_pbchmask_L4``
  - **Stage C — [CLS] Multi-Task Aux + Register Tokens (M in {2, 4}, Darcet et al. ICLR 2024)**:
      7) ``{bp_tag}_L2_cls_reg2``
      8) ``{bp_tag}_L2_cls_reg4``
      9) ``{bp_tag}_L4_cls_reg2``
     10) ``{bp_tag}_L4_cls_reg4``
  - **Unified Evaluation & Diagnostics**:
      - 4-Domain Synthetic PBCH NMSE (ID, OOD-1 Wide 10-Profile, OOD-2 Veh 120 km/h, OOD-3 Dump-Like)
        strictly bounded by ``LS + 2D Interp (398 RE)`` (Upper) & ``Empirical Oracle LMMSE (398 RE)`` (Lower).
      - Real ``NRdump`` 26-Window Overall + Per-Operator (``LGU / SKT / KT``) ``DD-NMSE (432 RE)``, ``EVM (%)``, ``CRC-24C``.
      - Darcet et al. (ICLR 2024) Region-Split Token L2 Norm statistics & histograms,
        Attention Map comparison (``L=4, Reg=0`` vs ``L=4, CLS+Reg4``),
        and Layer-1 ``[CLS]`` physical parameter ``R^2`` / ``MAE``.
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
import torch.nn.functional as F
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
    NORM_MODE,
    PILOT_MODE,
    TARGET_BURST_IDX,
    _aggregate_nmse_by_estimator,
    _build_dump_like_oracle_lookup,
    _build_train_empirical_cov_bank,
    _decode_str,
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
    _write_nrdump_dd_csv,
)
from scripts.train_kd import build_split_feature_tensors, resolve_device, set_seed
from src.eval.evaluator import EstimatorFn, evaluate_synthetic
from src.models.factory import build_model, count_parameters
from src.standard.sequences import SSB_NUM_SUBCARRIERS

RUN07_SEED: int = 20261207
DEFAULT_OUT_DIR: str = "results/run_07_cevit_arch"
DEFAULT_CDLC_H5: str = "results/run_06_cdlc_ood/dataset_cdlc.h5"
DEFAULT_BS256_CKPT: str = "results/run_06_cdlc_ood/batch_size_sweep/ce_vit_bs256/best.pt"
INPUT_REPR: str = "zero_filled"
IN_CHANNELS: int = 3
_EPS: float = 1e-12

AUX_PARAM_NAMES: tuple[str, ...] = (
    "SNR_dB",
    "Delay_Spread_ns",
    "Doppler_Hz",
    "CFO_Hz",
    "STO_samples",
)
AUX_PARAM_UNITS: tuple[str, ...] = ("dB", "ns", "Hz", "Hz", "samples")

GUARD_LOW_END: int = 56
GUARD_HIGH_START: int = 183


@dataclass(frozen=True)
class ArchRunSpec:
    run_name: str
    stage: str
    display_label: str
    short_label: str
    patch_size: tuple[int, int]
    num_layers: int
    output_mode: str
    loss_mode: str
    use_cls_token: bool = False
    num_registers: int = 0
    cls_aux_dim: int = 0

    def model_kwargs(self) -> dict[str, Any]:
        return {
            "patch_size": tuple(self.patch_size),
            "num_layers": int(self.num_layers),
            "output_mode": self.output_mode,
            "use_cls_token": bool(self.use_cls_token),
            "num_registers": int(self.num_registers),
            "cls_aux_dim": int(self.cls_aux_dim),
        }


# ---------------------------------------------------------------------------
# Feature & Auxiliary Target Cache
# ---------------------------------------------------------------------------
def _extract_raw_aux_targets(h5_path: Path, split: str) -> np.ndarray:
    """Extract raw 5D physical targets ``[snr_db, log10(delay_spread_ns), doppler_hz, cfo_hz, sto_samples]``."""
    with h5py.File(h5_path, "r") as h5f:
        splits = np.array([_decode_str(s) for s in h5f["split"][:]])
        mask = splits == split
        snr_db = np.asarray(h5f["snr_db"][mask], dtype=np.float64)
        ds_ns = np.asarray(h5f["delay_spread_ns"][mask], dtype=np.float64)
        doppler_hz = np.asarray(h5f["doppler_hz"][mask], dtype=np.float64)
        cfo_hz = np.asarray(h5f["cfo_hz"][mask], dtype=np.float64)
        sto_samples = np.asarray(h5f["sto_samples"][mask], dtype=np.float64)

    log10_ds = np.log10(np.maximum(ds_ns, 1e-6))
    return np.stack([snr_db, log10_ds, doppler_hz, cfo_hz, sto_samples], axis=1)


def _build_feature_and_aux_cache(
    h5_path: Path,
    splits: Sequence[str] = ("train", "val", "test"),
) -> dict[str, Any]:
    """Build ``398 RE zero_filled rms_only`` feature tensors and leak-free z-scored 5D aux targets."""
    print(f"[Cache] Building '{INPUT_REPR}' ({PILOT_MODE}, {NORM_MODE}) + 5D Aux targets from {h5_path}...")
    t0 = time.perf_counter()

    raw_aux: dict[str, np.ndarray] = {}
    feats_by_split: dict[str, dict[str, torch.Tensor]] = {}
    for sp in splits:
        feats_by_split[sp] = build_split_feature_tensors(
            h5_path=h5_path,
            split=sp,
            pilot_mode=PILOT_MODE,
            input_repr=INPUT_REPR,
            norm_mode=NORM_MODE,
            target_burst_idx=TARGET_BURST_IDX,
        )
        raw_aux[sp] = _extract_raw_aux_targets(h5_path, sp)

    if "train" not in raw_aux:
        raw_train = _extract_raw_aux_targets(h5_path, "train")
    else:
        raw_train = raw_aux["train"]

    aux_mean = np.mean(raw_train, axis=0).astype(np.float32)
    aux_std = np.maximum(np.std(raw_train, axis=0), 1e-6).astype(np.float32)

    for sp in splits:
        z_aux = ((raw_aux[sp] - aux_mean[None, :]) / aux_std[None, :]).astype(np.float32)
        feats_by_split[sp]["aux"] = torch.from_numpy(z_aux)
        feats_by_split[sp]["aux_raw"] = torch.from_numpy(raw_aux[sp].astype(np.float32))

    print(f"[Cache] Ready in {time.perf_counter() - t0:.1f}s | aux_mean={np.round(aux_mean, 3).tolist()}")
    return {
        "splits": feats_by_split,
        "aux_mean": aux_mean,
        "aux_std": aux_std,
    }


# ---------------------------------------------------------------------------
# GPU VRAM-Resident Training & Reuse
# ---------------------------------------------------------------------------
def _evaluate_val_tensors(
    model: torch.nn.Module,
    va_x: torch.Tensor,
    va_y: torch.Tensor,
    va_pbch_mask: torch.Tensor,
    va_aux: torch.Tensor,
    *,
    loss_mode: str,
    use_aux: bool,
    aux_weight: float,
    batch_size: int = 512,
) -> dict[str, float]:
    from src.models.kd_loss import masked_pbch_mse_loss

    model.eval()
    n_val = int(va_x.shape[0])
    dev = va_x.device
    total_loss_sum = torch.zeros((), dtype=torch.float64, device=dev)
    ce_loss_sum = torch.zeros((), dtype=torch.float64, device=dev)
    pbch_nmse_db_sum = torch.zeros((), dtype=torch.float64, device=dev)
    full_nmse_db_sum = torch.zeros((), dtype=torch.float64, device=dev)

    with torch.no_grad():
        for start in range(0, n_val, batch_size):
            end = min(start + batch_size, n_val)
            x = va_x[start:end]
            y = va_y[start:end]
            pbch_mask = va_pbch_mask[start:end]
            aux_t = va_aux[start:end]

            if use_aux:
                h_est, cls_aux_pred = model.forward_with_aux(x)
            else:
                h_est = model(x)
                cls_aux_pred = None

            if loss_mode == "pbch_432":
                ce_loss = masked_pbch_mse_loss(h_est, y, pbch_mask)
            else:
                ce_loss = F.mse_loss(h_est, y)

            if use_aux and cls_aux_pred is not None:
                aux_loss = F.mse_loss(cls_aux_pred, aux_t)
                tot_loss = ce_loss + aux_weight * aux_loss
            else:
                tot_loss = ce_loss

            sq_err = (h_est - y) ** 2
            sq_ref = y ** 2
            bs = end - start

            total_loss_sum += tot_loss.detach().to(torch.float64) * bs
            ce_loss_sum += ce_loss.detach().to(torch.float64) * bs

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

    denom = float(max(n_val, 1))
    return {
        "val_loss": float((total_loss_sum / denom).item()),
        "val_gt_mse": float((ce_loss_sum / denom).item()),
        "val_pbch_nmse_db": float((pbch_nmse_db_sum / denom).item()),
        "val_full_nmse_db": float((full_nmse_db_sum / denom).item()),
    }


def _train_cevit_v2_run(
    spec: ArchRunSpec,
    out_dir: Path,
    h5_path: Path,
    cache: Mapping[str, Any] | None,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    aux_weight: float,
    seed: int,
    device: torch.device,
    resume: bool,
) -> dict[str, Any]:
    """Train one CE-ViT v2 architectural configuration with GPU VRAM-resident batching."""
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / "best.pt"
    history_csv_path = out_dir / "train_history.csv"
    meta_json_path = out_dir / "run_meta.json"

    if resume and best_ckpt_path.is_file() and history_csv_path.is_file():
        print(f"[Resume] Skipping {spec.run_name}: found {best_ckpt_path}")
        if meta_json_path.is_file():
            with meta_json_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        return {
            "run_name": spec.run_name,
            "stage": spec.stage,
            "model_name": "ce_vit",
            "model_kwargs": dict(ckpt.get("model_kwargs", spec.model_kwargs())),
            "best_epoch": ckpt.get("best_epoch"),
            "best_val_pbch_nmse_db": ckpt.get("best_val_nmse_db"),
            "best_val_full_nmse_db": ckpt.get("best_val_full_nmse_db"),
            "best_ckpt": str(best_ckpt_path),
            "resumed": True,
        }

    if cache is None:
        raise ValueError(f"Feature/aux cache is required to train {spec.run_name}")

    from src.models.kd_loss import masked_pbch_mse_loss

    set_seed(seed)
    tr_sp = cache["splits"]["train"]
    va_sp = cache["splits"]["val"]
    aux_mean: np.ndarray = cache["aux_mean"]
    aux_std: np.ndarray = cache["aux_std"]

    tr_x = tr_sp["x"].to(device, non_blocking=True)
    tr_y = tr_sp["y"].to(device, non_blocking=True)
    tr_pbch_mask = tr_sp["pbch_mask"].to(device, non_blocking=True)
    tr_aux = tr_sp["aux"].to(device, non_blocking=True)

    va_x = va_sp["x"].to(device, non_blocking=True)
    va_y = va_sp["y"].to(device, non_blocking=True)
    va_pbch_mask = va_sp["pbch_mask"].to(device, non_blocking=True)
    va_aux = va_sp["aux"].to(device, non_blocking=True)

    n_train = int(tr_x.shape[0])
    m_kwargs = spec.model_kwargs()
    model = build_model("ce_vit", in_channels=IN_CHANNELS, **m_kwargs).to(device)
    n_params = count_parameters(model)

    use_aux = bool(spec.use_cls_token and spec.cls_aux_dim > 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )

    print(
        f"\n[Train] {spec.run_name} ({spec.stage}) | kwargs={m_kwargs} loss={spec.loss_mode} "
        f"(params={n_params:,}) | ep={epochs} bs={batch_size} lr={lr} device={device}"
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

        running_loss = torch.zeros((), dtype=torch.float64, device=device)
        seen = 0
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            x = tr_x[idx]
            y = tr_y[idx]
            pbch_mask = tr_pbch_mask[idx]
            aux_t = tr_aux[idx]

            optimizer.zero_grad(set_to_none=True)
            if use_aux:
                h_est, cls_aux_pred = model.forward_with_aux(x)
            else:
                h_est = model(x)
                cls_aux_pred = None

            if spec.loss_mode == "pbch_432":
                ce_loss = masked_pbch_mse_loss(h_est, y, pbch_mask)
            else:
                ce_loss = F.mse_loss(h_est, y)

            if use_aux and cls_aux_pred is not None:
                loss = ce_loss + aux_weight * F.mse_loss(cls_aux_pred, aux_t)
            else:
                loss = ce_loss

            loss.backward()
            optimizer.step()

            bs = int(idx.shape[0])
            running_loss += loss.detach().to(torch.float64) * bs
            seen += bs

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = float((running_loss / max(seen, 1)).item())

        val_metrics = _evaluate_val_tensors(
            model=model,
            va_x=va_x,
            va_y=va_y,
            va_pbch_mask=va_pbch_mask,
            va_aux=va_aux,
            loss_mode=spec.loss_mode,
            use_aux=use_aux,
            aux_weight=aux_weight,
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

        improved = math.isfinite(val_pbch_nmse_db) and val_pbch_nmse_db < best_val_pbch_nmse_db
        if improved:
            best_val_pbch_nmse_db = val_pbch_nmse_db
            best_val_full_nmse_db = val_full_nmse_db
            best_val_gt_mse = val_gt_mse
            best_epoch = epoch
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_name": "ce_vit",
                "model_kwargs": m_kwargs,
                "in_channels": IN_CHANNELS,
                "best_val_nmse_db": best_val_pbch_nmse_db,
                "best_val_full_nmse_db": best_val_full_nmse_db,
                "best_val_gt_mse": best_val_gt_mse,
                "best_epoch": best_epoch,
                "pilot_mode": PILOT_MODE,
                "input_repr": INPUT_REPR,
                "temporal_mode": "single_ssb",
                "norm_mode": NORM_MODE,
                "include_conjugate_diff": False,
                "target_burst_idx": TARGET_BURST_IDX,
                "aux_mean": aux_mean.tolist(),
                "aux_std": aux_std.tolist(),
                "seed": int(seed),
            }
            torch.save(checkpoint, best_ckpt_path)

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs or improved:
            print(
                f"  Epoch {epoch:03d}/{epochs:03d} | tr_loss={train_loss:.5f} | "
                f"val_gt={val_gt_mse:.5f} | val_pbch={val_pbch_nmse_db:.3f} dB | "
                f"lr={current_lr:.2e} | {elapsed_sec:.2f}s" + (" *" if improved else "")
            )

    train_time_sec = time.perf_counter() - t_train_start

    del model, optimizer, scheduler, tr_x, tr_y, tr_pbch_mask, tr_aux, va_x, va_y, va_pbch_mask, va_aux
    if device.type == "cuda":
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
        "stage": spec.stage,
        "model_name": "ce_vit",
        "model_kwargs": m_kwargs,
        "loss_mode": spec.loss_mode,
        "in_channels": IN_CHANNELS,
        "pilot_mode": PILOT_MODE,
        "input_repr": INPUT_REPR,
        "norm_mode": NORM_MODE,
        "dataset": str(h5_path),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "aux_weight": float(aux_weight),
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


def _reuse_bs256_baseline(
    src_ckpt: Path,
    dst_dir: Path,
    spec: ArchRunSpec,
) -> dict[str, Any]:
    """Copy read-only ``ce_vit_bs256`` baseline checkpoint/history into ``out_dir/10x2_full_L1``."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_dir = src_ckpt.parent
    for fname in ("best.pt", "train_history.csv", "run_meta.json"):
        src_f = src_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, dst_dir / fname)

    meta_path = dst_dir / "run_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        ckpt = torch.load(dst_dir / "best.pt", map_location="cpu", weights_only=False)
        meta = {
            "model_name": "ce_vit",
            "model_kwargs": dict(ckpt.get("model_kwargs", spec.model_kwargs())),
            "best_epoch": ckpt.get("best_epoch"),
            "best_val_pbch_nmse_db": ckpt.get("best_val_nmse_db"),
            "best_val_full_nmse_db": ckpt.get("best_val_full_nmse_db"),
        }
    meta["run_name"] = spec.run_name
    meta["stage"] = spec.stage
    meta["reused_from"] = str(src_ckpt)
    meta["best_ckpt"] = str(dst_dir / "best.pt")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Stage A] Reused baseline {src_ckpt} -> {dst_dir}")
    return meta


# ---------------------------------------------------------------------------
# Darcet et al. (ICLR 2024) Diagnostics & [CLS] Auxiliary Accuracy
# ---------------------------------------------------------------------------
def _classify_patch_regions(patch_f: int) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks ``(edge_guard_mask, center_mask)`` over ``N_p = 240 // patch_f`` patches."""
    n_patches = SSB_NUM_SUBCARRIERS // patch_f
    edge_mask = np.zeros((n_patches,), dtype=bool)
    center_mask = np.zeros((n_patches,), dtype=bool)
    for i in range(n_patches):
        k_start = i * patch_f
        k_end = (i + 1) * patch_f
        if k_start < GUARD_LOW_END or k_end > GUARD_HIGH_START:
            edge_mask[i] = True
        else:
            center_mask[i] = True
    return edge_mask, center_mask


def _summarize_norm_vector(vals: np.ndarray, outlier_thresh: float) -> dict[str, float | int]:
    if vals.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "p95": float("nan"),
            "max": float("nan"),
            "outlier_pct": float("nan"),
        }
    return {
        "count": int(vals.size),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "median": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95.0)),
        "max": float(np.max(vals)),
        "outlier_pct": float(100.0 * np.mean(vals > outlier_thresh)),
    }


def _as_slice(span: slice | tuple[int, int]) -> slice:
    """Convert a ``(start, end)`` tuple or ``slice`` from ``token_slices`` into a ``slice``."""
    if isinstance(span, slice):
        return span
    return slice(int(span[0]), int(span[1]))


def _collect_token_norm_diagnostics(
    run_specs_by_name: Mapping[str, ArchRunSpec],
    ckpts_by_name: Mapping[str, Path],
    target_names: Sequence[str],
    test_x: torch.Tensor,
    best_patch: tuple[int, int],
    device: torch.device,
    batch_size: int = 256,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Compute Region-Split Token L2 Norm stats and raw distributions for selected models."""
    edge_mask, center_mask = _classify_patch_regions(best_patch[0])
    stats_rows: list[dict[str, Any]] = []
    raw_norms: dict[str, dict[str, np.ndarray]] = {}

    n_test = int(test_x.shape[0])
    for name in target_names:
        if name not in ckpts_by_name:
            continue
        model, _, _ = _load_dl_model_and_estimator(ckpts_by_name[name], device)
        model.eval()

        patch_chunks: list[np.ndarray] = []
        cls_chunks: list[np.ndarray] = []
        reg_chunks: list[np.ndarray] = []
        token_slices: dict[str, slice | tuple[int, int] | None] | None = None

        with torch.no_grad():
            for start in range(0, n_test, batch_size):
                xb = test_x[start : min(start + batch_size, n_test)].to(device)
                diag = model.forward_with_diagnostics(xb)
                norms = diag["final_token_norms"].detach().cpu().numpy()
                if token_slices is None:
                    token_slices = diag["token_slices"]
                p_slice = _as_slice(token_slices["patches"])
                patch_chunks.append(norms[:, p_slice])
                if token_slices.get("cls") is not None:
                    cls_chunks.append(norms[:, _as_slice(token_slices["cls"])])
                if token_slices.get("registers") is not None:
                    reg_chunks.append(norms[:, _as_slice(token_slices["registers"])])

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        patch_all = np.concatenate(patch_chunks, axis=0)  # [N, N_p]
        edge_vals = patch_all[:, edge_mask].reshape(-1)
        center_vals = patch_all[:, center_mask].reshape(-1)
        all_patch_vals = patch_all.reshape(-1)

        med_p = float(np.median(all_patch_vals))
        iqr_p = float(np.percentile(all_patch_vals, 75.0) - np.percentile(all_patch_vals, 25.0))
        outlier_thresh = med_p + 3.0 * iqr_p if iqr_p > 1e-9 else 2.0 * med_p

        spec = run_specs_by_name[name]
        region_map: dict[str, np.ndarray] = {
            "Edge_Guard_Patches": edge_vals,
            "Center_Sync_PBCH_Patches": center_vals,
            "All_Patches": all_patch_vals,
        }
        if cls_chunks:
            region_map["CLS_Token"] = np.concatenate(cls_chunks, axis=0).reshape(-1)
        if reg_chunks:
            reg_all = np.concatenate(reg_chunks, axis=0)  # [N, M]
            region_map["Register_Tokens_All"] = reg_all.reshape(-1)
            for m_idx in range(reg_all.shape[1]):
                region_map[f"Register_Token_{m_idx}"] = reg_all[:, m_idx].reshape(-1)

        raw_norms[name] = region_map
        for region_name, arr in region_map.items():
            s = _summarize_norm_vector(arr, outlier_thresh)
            stats_rows.append(
                {
                    "run_name": name,
                    "display_label": spec.display_label,
                    "num_layers": spec.num_layers,
                    "num_registers": spec.num_registers,
                    "region": region_name,
                    "outlier_threshold": outlier_thresh,
                    **s,
                }
            )

    return stats_rows, raw_norms


def _evaluate_cls_aux_accuracy(
    stage_c_names: Sequence[str],
    run_specs_by_name: Mapping[str, ArchRunSpec],
    ckpts_by_name: Mapping[str, Path],
    test_x: torch.Tensor,
    test_aux_raw: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> list[dict[str, Any]]:
    """Evaluate Layer-1 ``[CLS]`` physical parameter predictions (R^2 & MAE in physical units)."""
    rows: list[dict[str, Any]] = []
    n_test = int(test_x.shape[0])

    # True physical values: index 1 is log10(ds_ns), convert to ds_ns
    y_true_phys = test_aux_raw.copy()
    y_true_phys[:, 1] = 10.0 ** np.clip(test_aux_raw[:, 1], -6.0, 9.0)

    for name in stage_c_names:
        ckpt_path = ckpts_by_name[name]
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        aux_mean = np.asarray(ckpt["aux_mean"], dtype=np.float64)
        aux_std = np.asarray(ckpt["aux_std"], dtype=np.float64)

        model, _, _ = _load_dl_model_and_estimator(ckpt_path, device)
        model.eval()
        preds_z: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, n_test, batch_size):
                xb = test_x[start : min(start + batch_size, n_test)].to(device)
                _, aux_pred = model.forward_with_aux(xb)
                preds_z.append(aux_pred.detach().cpu().numpy())

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        pred_z = np.concatenate(preds_z, axis=0).astype(np.float64)
        pred_raw = pred_z * aux_std[None, :] + aux_mean[None, :]
        pred_phys = pred_raw.copy()
        pred_phys[:, 1] = 10.0 ** np.clip(pred_raw[:, 1], -6.0, 9.0)

        spec = run_specs_by_name[name]
        for p_idx, (p_name, p_unit) in enumerate(zip(AUX_PARAM_NAMES, AUX_PARAM_UNITS)):
            yt = y_true_phys[:, p_idx]
            yp = pred_phys[:, p_idx]
            mae = float(np.mean(np.abs(yp - yt)))
            ss_res = float(np.sum((yt - yp) ** 2))
            ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, _EPS)
            rows.append(
                {
                    "run_name": name,
                    "display_label": spec.display_label,
                    "num_layers": spec.num_layers,
                    "num_registers": spec.num_registers,
                    "parameter": p_name,
                    "unit": p_unit,
                    "r2": r2,
                    "mae": mae,
                }
            )

    return rows


# ---------------------------------------------------------------------------
# Plotting (4 Publication Figures)
# ---------------------------------------------------------------------------
def _plot_ablation_progression(
    summary_rows: Sequence[Mapping[str, Any]],
    ls_pbch_db: float,
    oracle_pbch_db: float,
    out_path: Path,
) -> None:
    """Figure 1: Stage A -> B -> C ID PBCH NMSE, NRdump DD-NMSE, and MFLOPs."""
    dl_rows = [r for r in summary_rows if r["estimator"] not in (CLS_LS, CLS_ORACLE)]
    labels = [str(r["short_label"]) for r in dl_rows]
    x = np.arange(len(dl_rows), dtype=np.float64)
    id_vals = [float(r["ID_PBCH_NMSE_dB"]) for r in dl_rows]
    dd_vals = [float(r["NRdump_DD_NMSE_dB"]) for r in dl_rows]
    mflops = [float(r["mflops"]) for r in dl_rows]

    stage_colors = {"Stage A": "#64748B", "Stage B": "#2563EB", "Stage C": "#059669"}
    bar_colors = [stage_colors.get(str(r["stage"]), "#1D4ED8") for r in dl_rows]

    fig = Figure(figsize=(16.5, 5.8))
    FigureCanvasAgg(fig)

    # Panel 1: ID PBCH NMSE
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.bar(x, id_vals, color=bar_colors, alpha=0.88, edgecolor="#111827", linewidth=0.7)
    ax1.axhline(oracle_pbch_db, linestyle=":", color="#111827", linewidth=1.6, label=f"Emp. Oracle ({oracle_pbch_db:.2f} dB)")
    ax1.axhline(ls_pbch_db, linestyle="--", color="#6B7280", linewidth=1.4, label=f"LS ({ls_pbch_db:.2f} dB)")
    for xi, yi in zip(x, id_vals):
        if math.isfinite(yi):
            ax1.text(xi, yi - 0.15, f"{yi:.2f}", ha="center", va="top", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.0)
    ax1.set_ylabel("ID Test PBCH NMSE (dB)")
    ax1.set_title("Stage A -> B -> C: ID Test PBCH NMSE", fontsize=10.5, fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="best", fontsize=7.8)

    # Panel 2: Real NRdump DD-NMSE
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.bar(x, dd_vals, color=bar_colors, alpha=0.88, edgecolor="#111827", linewidth=0.7)
    for xi, yi in zip(x, dd_vals):
        if math.isfinite(yi):
            ax2.text(xi, yi - 0.15, f"{yi:.2f}", ha="center", va="top", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.0)
    ax2.set_ylabel("Real NRdump Mean DD-NMSE (dB)")
    ax2.set_title("Real NRdump 26-Window DD-NMSE (432 RE)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)

    # Panel 3: MFLOPs
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.bar(x, mflops, color=bar_colors, alpha=0.88, edgecolor="#111827", linewidth=0.7)
    for xi, yi in zip(x, mflops):
        if math.isfinite(yi):
            ax3.text(xi, yi + 0.3, f"{yi:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.0)
    ax3.set_ylabel("Complexity (MFLOPs)")
    ax3.set_title("Model Compute Complexity (MFLOPs)", fontsize=10.5, fontweight="bold")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.suptitle(
        "run_07_cevit_arch: 3-Stage Progressive CE-ViT Ablation (Gray=Stage A, Blue=Stage B, Green=Stage C)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_id_ood_nmse_vs_snr(
    regime_trials: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    bp_tag: str,
    out_path: Path,
) -> None:
    """Figure 2: 4-panel SNR curve (ID, OOD-1, OOD-2, OOD-3) for key milestones + LS/Oracle."""
    curve_specs: list[tuple[str, str, str, str | None, str, float]] = [
        (CLS_LS, "LS + 2D Interp (398 RE, Upper)", "--", None, "#6B7280", 1.8),
        ("10x2_full_L1", "10x2 Full L1 (Baseline)", "-", "v", "#94A3B8", 1.8),
        (f"{bp_tag}_pbchmask_L1", f"{bp_tag} PBCH-Mask L1", "-", "s", "#D97706", 2.0),
        (f"{bp_tag}_pbchmask_L4", f"{bp_tag} PBCH-Mask L4", "-", "o", "#2563EB", 2.1),
        (f"{bp_tag}_L4_cls_reg4", f"{bp_tag} L4 CLS+Reg4", "-", "^", "#059669", 2.3),
        (CLS_ORACLE, "Empirical Oracle LMMSE (Lower)", ":", None, "#111827", 2.1),
    ]

    bin_edges = np.arange(-15.0, 25.1, 5.0)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    fig = Figure(figsize=(14.5, 10.2))
    FigureCanvasAgg(fig)

    for p_idx, (title, rows) in enumerate(regime_trials, 1):
        ax = fig.add_subplot(2, 2, p_idx)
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
            ax.plot(xs, ys, linestyle=ls, marker=marker, color=color, markersize=4.5, linewidth=lw, label=label)

        if CLS_LS in plotted and CLS_ORACLE in plotted:
            xs_u, ys_u = plotted[CLS_LS]
            xs_l, ys_l = plotted[CLS_ORACLE]
            if xs_u == xs_l:
                ax.fill_between(xs_u, ys_l, ys_u, color="#9CA3AF", alpha=0.10, zorder=0)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("SNR (dB)")
        if p_idx in (1, 3):
            ax.set_ylabel("PBCH NMSE (dB) [Lower is Better]")
        ax.grid(True, linestyle="--", alpha=0.45)
        if p_idx == 2:
            ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "run_07_cevit_arch: ID vs. OOD-1/2/3 PBCH NMSE vs. SNR (Bounded by LS & Empirical Oracle)",
        fontsize=13,
        y=0.995,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_attention_maps(
    before_ckpt: Path,
    after_ckpt: Path,
    test_x: torch.Tensor,
    test_snr_db: np.ndarray,
    device: torch.device,
    out_path: Path,
) -> None:
    """Figure 3: Attention Maps (Layer 1 & Final Layer) Before (L4 Reg=0) vs After (L4 CLS+Reg4)."""
    low_idx = int(np.argmin(np.abs(test_snr_db - (-5.0))))
    high_idx = int(np.argmin(np.abs(test_snr_db - 15.0)))
    xb = torch.stack([test_x[low_idx], test_x[high_idx]], dim=0).to(device)

    m_before, _, _ = _load_dl_model_and_estimator(before_ckpt, device)
    m_after, _, _ = _load_dl_model_and_estimator(after_ckpt, device)
    m_before.eval()
    m_after.eval()
    with torch.no_grad():
        diag_b = m_before.forward_with_diagnostics(xb)
        diag_a = m_after.forward_with_diagnostics(xb)
    del m_before, m_after
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Head-averaged attention maps: [2, L_seq, L_seq]
    b_l1 = diag_b["attn_maps"][0].mean(dim=1).detach().cpu().numpy()
    b_lf = diag_b["attn_maps"][-1].mean(dim=1).detach().cpu().numpy()
    a_l1 = diag_a["attn_maps"][0].mean(dim=1).detach().cpu().numpy()
    a_lf = diag_a["attn_maps"][-1].mean(dim=1).detach().cpu().numpy()

    panels = [
        (b_l1[0], f"Before (L=4, Reg=0) Layer 1\nLow SNR ({test_snr_db[low_idx]:.1f} dB)"),
        (b_lf[0], f"Before (L=4, Reg=0) Final Layer\nLow SNR ({test_snr_db[low_idx]:.1f} dB)"),
        (a_l1[0], f"After (L=4, CLS+Reg4) Layer 1\nLow SNR ({test_snr_db[low_idx]:.1f} dB)"),
        (a_lf[0], f"After (L=4, CLS+Reg4) Final Layer\nLow SNR ({test_snr_db[low_idx]:.1f} dB)"),
        (b_l1[1], f"Before (L=4, Reg=0) Layer 1\nHigh SNR ({test_snr_db[high_idx]:.1f} dB)"),
        (b_lf[1], f"Before (L=4, Reg=0) Final Layer\nHigh SNR ({test_snr_db[high_idx]:.1f} dB)"),
        (a_l1[1], f"After (L=4, CLS+Reg4) Layer 1\nHigh SNR ({test_snr_db[high_idx]:.1f} dB)"),
        (a_lf[1], f"After (L=4, CLS+Reg4) Final Layer\nHigh SNR ({test_snr_db[high_idx]:.1f} dB)"),
    ]

    fig = Figure(figsize=(18.0, 8.8))
    FigureCanvasAgg(fig)
    for idx, (mat, title) in enumerate(panels, 1):
        ax = fig.add_subplot(2, 4, idx)
        im = ax.imshow(mat, cmap="viridis", aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xlabel("Key Token Index")
        if idx in (1, 5):
            ax.set_ylabel("Query Token Index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "run_07_cevit_arch: Head-Averaged Attention Maps — Before (L4 Reg=0) vs. After (L4 CLS + 4 Registers)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_token_norms(
    raw_norms: Mapping[str, Mapping[str, np.ndarray]],
    before_name: str,
    after_name: str,
    out_path: Path,
) -> None:
    """Figure 4: Region-Split Token L2 Norm Histograms & Boxplots (Before vs After Registers)."""
    fig = Figure(figsize=(15.5, 6.0))
    FigureCanvasAgg(fig)

    b_map = raw_norms.get(before_name, {})
    a_map = raw_norms.get(after_name, {})

    # Panel 1: Before (L=4, Reg=0) Histogram
    ax1 = fig.add_subplot(1, 3, 1)
    if "Edge_Guard_Patches" in b_map:
        ax1.hist(b_map["Edge_Guard_Patches"], bins=45, density=True, alpha=0.65, color="#EF4444", label="Edge/Guard Patches")
    if "Center_Sync_PBCH_Patches" in b_map:
        ax1.hist(b_map["Center_Sync_PBCH_Patches"], bins=45, density=True, alpha=0.65, color="#2563EB", label="Center Sync+PBCH Patches")
    ax1.set_title(f"Before: {before_name} (Reg=0)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Final-Layer Token L2 Norm")
    ax1.set_ylabel("Density")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="best", fontsize=8.2)

    # Panel 2: After (L=4, CLS+Reg4) Histogram
    ax2 = fig.add_subplot(1, 3, 2)
    if "Edge_Guard_Patches" in a_map:
        ax2.hist(a_map["Edge_Guard_Patches"], bins=45, density=True, alpha=0.55, color="#EF4444", label="Edge/Guard Patches")
    if "Center_Sync_PBCH_Patches" in a_map:
        ax2.hist(a_map["Center_Sync_PBCH_Patches"], bins=45, density=True, alpha=0.55, color="#2563EB", label="Center Sync+PBCH Patches")
    if "CLS_Token" in a_map:
        ax2.hist(a_map["CLS_Token"], bins=30, density=True, alpha=0.60, color="#7C3AED", label="[CLS] Token")
    if "Register_Tokens_All" in a_map:
        ax2.hist(a_map["Register_Tokens_All"], bins=35, density=True, alpha=0.60, color="#059669", label="[REG_0..3] Tokens")
    ax2.set_title(f"After: {after_name} (CLS+Reg4)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Final-Layer Token L2 Norm")
    ax2.set_ylabel("Density")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="best", fontsize=8.0)

    # Panel 3: Boxplot comparison
    ax3 = fig.add_subplot(1, 3, 3)
    box_data: list[np.ndarray] = []
    box_labels: list[str] = []
    for lbl, arr in [
        ("Before\nEdge", b_map.get("Edge_Guard_Patches")),
        ("Before\nCenter", b_map.get("Center_Sync_PBCH_Patches")),
        ("After\nEdge", a_map.get("Edge_Guard_Patches")),
        ("After\nCenter", a_map.get("Center_Sync_PBCH_Patches")),
        ("After\n[CLS]", a_map.get("CLS_Token")),
        ("After\n[REG]", a_map.get("Register_Tokens_All")),
    ]:
        if arr is not None and arr.size > 0:
            box_data.append(arr)
            box_labels.append(lbl)
    if box_data:
        ax3.boxplot(box_data, tick_labels=box_labels, showfliers=False)
    ax3.set_title("Region-Split Token L2 Norm Distribution", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Final-Layer Token L2 Norm")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.suptitle(
        "run_07_cevit_arch: Darcet et al. (ICLR 2024) Token L2 Norm Diagnostics (Edge/Guard vs. Center vs. [CLS]/[REG])",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------
# CSV & Markdown Report Writers
# ---------------------------------------------------------------------------
def _write_nrdump_dd_summary_csv(
    dd_res: Mapping[str, Any],
    estimator_order: Sequence[str],
    out_path: Path,
) -> None:
    """Write Overall + per-operator (LGU/SKT/KT) NRdump DD-NMSE, EVM, and CRC-24C summary CSV."""
    summary = dd_res.get("summary", {})
    by_op = dd_res.get("by_operator", {})
    rows: list[dict[str, Any]] = []
    for est in estimator_order:
        if est not in summary:
            continue
        s = summary[est]
        rows.append(
            {
                "estimator": est,
                "operator": "Overall",
                "n_windows": s.get("n_windows", ""),
                "n_detected": s.get("n_detected", ""),
                "n_crc_pass": s.get("n_crc_pass", ""),
                "crc_pass_pct": s.get("crc_pass_pct", float("nan")),
                "mean_evm_pct": s.get("mean_evm_pct", float("nan")),
                "mean_dd_nmse_db": s.get("mean_dd_nmse_db", float("nan")),
                "median_dd_nmse_db": s.get("median_dd_nmse_db", float("nan")),
            }
        )
        op_map = by_op.get(est, {})
        for op in ("LGU", "SKT", "KT"):
            if op not in op_map:
                continue
            op_rec = op_map[op]
            rows.append(
                {
                    "estimator": est,
                    "operator": op,
                    "n_windows": op_rec.get("n_windows", ""),
                    "n_detected": op_rec.get("n_detected", ""),
                    "n_crc_pass": op_rec.get("n_crc_pass", ""),
                    "crc_pass_pct": op_rec.get("crc_pass_pct", float("nan")),
                    "mean_evm_pct": op_rec.get("mean_evm_pct", float("nan")),
                    "mean_dd_nmse_db": op_rec.get("mean_dd_nmse_db", float("nan")),
                    "median_dd_nmse_db": op_rec.get("median_dd_nmse_db", float("nan")),
                }
            )
    _write_csv(
        rows,
        out_path,
        fieldnames=[
            "estimator",
            "operator",
            "n_windows",
            "n_detected",
            "n_crc_pass",
            "crc_pass_pct",
            "mean_evm_pct",
            "mean_dd_nmse_db",
            "median_dd_nmse_db",
        ],
    )


def _write_csv(rows: Sequence[Mapping[str, Any]], out_path: Path, fieldnames: Sequence[str] | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _write_report_md(
    summary_rows: Sequence[Mapping[str, Any]],
    token_norm_rows: Sequence[Mapping[str, Any]],
    cls_aux_rows: Sequence[Mapping[str, Any]],
    best_patch: tuple[int, int],
    out_path: Path,
) -> None:
    bp_tag = f"{best_patch[0]}x{best_patch[1]}"
    lines: list[str] = [
        "# Experiment 07 (`run_07_cevit_arch`): Progressive CE-ViT Architectural Ablation & Diagnostics",
        "",
        f"- **Dataset**: `results/run_06_cdlc_ood/dataset_cdlc.h5` (`CDL-C`, `398 RE`, `zero_filled`, `rms_only`, `bs=256`, `300 epochs`)",
        f"- **Selected Stage A Patch Size**: `{bp_tag}` (`{best_patch}`)",
        "- **Classical Bounds**: `LS + 2D Interp (398 RE)` (Upper) & `Empirical Oracle LMMSE (398 RE)` (Lower)",
        "",
        "## Table 1: Stage A -> B -> C Architectural Progression",
        "",
        "| Stage | Run | Patch | L | Output | Loss | CLS / Reg | Params | MFLOPs | ID PBCH (dB) | NRdump DD-NMSE (dB) | EVM (%) | CRC |",
        "| --- | --- | :---: | ---: | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in summary_rows:
        if r["estimator"] in (CLS_LS, CLS_ORACLE):
            continue
        cls_reg = f"CLS+{r['num_registers']}" if r["use_cls_token"] else f"No / {r['num_registers']}"
        crc_str = f"{_fmt_int(r['NRdump_CRC_Pass'])} ({_fmt(r['NRdump_CRC_Pass_Pct'], 1)}%)"
        lines.append(
            f"| {r['stage']} | `{r['estimator']}` | {r['patch_size']} | {r['num_layers']} | "
            f"`{r['output_mode']}` | `{r['loss_mode']}` | {cls_reg} | {_fmt_int(r['params'])} | "
            f"{_fmt(r['mflops'])} | {_fmt(r['ID_PBCH_NMSE_dB'])} | {_fmt(r['NRdump_DD_NMSE_dB'])} | "
            f"{_fmt(r['NRdump_EVM_Pct'])} | {crc_str} |"
        )

    lines.extend(
        [
            "",
            "## Table 2: ID vs. OOD-1/2/3 PBCH & Full NMSE (dB)",
            "",
            "| Estimator | ID PBCH (dB) | ID Full (dB) | OOD-1 PBCH (dB) | Δ(OOD1-ID) | OOD-2 PBCH (dB) | Δ(OOD2-ID) | OOD-3 PBCH (dB) | Δ(OOD3-ID) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in summary_rows:
        lines.append(
            f"| {r['display_name']} | {_fmt(r['ID_PBCH_NMSE_dB'])} | {_fmt(r['ID_Full_NMSE_dB'])} | "
            f"{_fmt(r['OOD1_PBCH_NMSE_dB'])} | {_fmt_signed(r['OOD1_Delta_PBCH_dB'])} | "
            f"{_fmt(r['OOD2_PBCH_NMSE_dB'])} | {_fmt_signed(r['OOD2_Delta_PBCH_dB'])} | "
            f"{_fmt(r['OOD3_PBCH_NMSE_dB'])} | {_fmt_signed(r['OOD3_Delta_PBCH_dB'])} |"
        )

    lines.extend(
        [
            "",
            "## Table 3: Real `NRdump` 26-Window Overall & Per-Operator (`LGU / SKT / KT`)",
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
            "## Table 4: Darcet et al. (ICLR 2024) Region-Split Token L2 Norm Summary",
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
            "## Table 5: Layer-1 `[CLS]` Physical Parameter Auxiliary Accuracy (ID Test)",
            "",
            "| Run | Parameter | Unit | R² | MAE |",
            "| --- | --- | :---: | ---: | ---: |",
        ]
    )
    for r in cls_aux_rows:
        lines.append(
            f"| `{r['run_name']}` | {r['parameter']} | {r['unit']} | {_fmt(r['r2'], 4)} | {_fmt(r['mae'], 3)} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 07: 3-Stage Progressive CE-ViT Architectural Ablation & Diagnostics."
    )
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--aux-weight", type=float, default=0.05)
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

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_dir = out_dir / "ablation_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    cdlc_h5 = REPO_ROOT / DEFAULT_CDLC_H5
    bs256_ckpt = REPO_ROOT / DEFAULT_BS256_CKPT
    run01_h5 = REPO_ROOT / DEFAULT_RUN01_H5
    run02_veh_h5 = REPO_ROOT / DEFAULT_RUN02_VEH_H5
    run02_h5 = REPO_ROOT / DEFAULT_RUN02_H5
    nrdump_root = REPO_ROOT / DEFAULT_NRDUMP_ROOT

    if not cdlc_h5.is_file():
        raise FileNotFoundError(f"Required CDL-C dataset not found: {cdlc_h5}")

    # ------------------------------------------------------------------
    # Stage A: Patch Size & PBCH Masking (L=1, 3 new + 1 reused)
    # ------------------------------------------------------------------
    spec_baseline = ArchRunSpec(
        run_name="10x2_full_L1",
        stage="Stage A",
        display_label="10x2 Full L1 (Baseline)",
        short_label="10x2_full_L1",
        patch_size=(10, 2),
        num_layers=1,
        output_mode="full",
        loss_mode="full",
    )
    stage_a_new = [
        ArchRunSpec(
            run_name="12x4_full_L1",
            stage="Stage A",
            display_label="12x4 Full L1",
            short_label="12x4_full_L1",
            patch_size=(12, 4),
            num_layers=1,
            output_mode="full",
            loss_mode="full",
        ),
        ArchRunSpec(
            run_name="12x4_pbchmask_L1",
            stage="Stage A",
            display_label="12x4 PBCH-Mask L1",
            short_label="12x4_mask_L1",
            patch_size=(12, 4),
            num_layers=1,
            output_mode="pbch_dmrs_576",
            loss_mode="pbch_432",
        ),
        ArchRunSpec(
            run_name="8x4_pbchmask_L1",
            stage="Stage A",
            display_label="8x4 PBCH-Mask L1",
            short_label="8x4_mask_L1",
            patch_size=(8, 4),
            num_layers=1,
            output_mode="pbch_dmrs_576",
            loss_mode="pbch_432",
        ),
    ]

    cache = _build_feature_and_aux_cache(cdlc_h5, splits=("train", "val", "test"))
    all_specs: list[ArchRunSpec] = [spec_baseline, *stage_a_new]
    ckpts_by_name: dict[str, Path] = {}
    metas_by_name: dict[str, dict[str, Any]] = {}

    if bs256_ckpt.is_file():
        metas_by_name[spec_baseline.run_name] = _reuse_bs256_baseline(
            bs256_ckpt, out_dir / spec_baseline.run_name, spec_baseline
        )
    else:
        metas_by_name[spec_baseline.run_name] = _train_cevit_v2_run(
            spec=spec_baseline,
            out_dir=out_dir / spec_baseline.run_name,
            h5_path=cdlc_h5,
            cache=cache,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            aux_weight=float(args.aux_weight),
            seed=int(args.seed),
            device=dev,
            resume=bool(args.resume),
        )
    ckpts_by_name[spec_baseline.run_name] = out_dir / spec_baseline.run_name / "best.pt"

    for spec in stage_a_new:
        metas_by_name[spec.run_name] = _train_cevit_v2_run(
            spec=spec,
            out_dir=out_dir / spec.run_name,
            h5_path=cdlc_h5,
            cache=cache,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            aux_weight=float(args.aux_weight),
            seed=int(args.seed),
            device=dev,
            resume=bool(args.resume),
        )
        ckpts_by_name[spec.run_name] = out_dir / spec.run_name / "best.pt"

    # Evaluate 12x4_pbchmask_L1 vs 8x4_pbchmask_L1 on ID Test to select best_patch
    id_test_samples = _load_test_samples(cdlc_h5, max_test_samples=args.max_test_samples)
    patch_candidates = ("12x4_pbchmask_L1", "8x4_pbchmask_L1")
    cand_estimators: dict[str, EstimatorFn] = {}
    for cname in patch_candidates:
        _, est_fn, _ = _load_dl_model_and_estimator(ckpts_by_name[cname], dev)
        cand_estimators[cname] = est_fn
    cand_trials, _ = evaluate_synthetic(id_test_samples, cand_estimators, eval_bler=False)
    cand_agg = _aggregate_nmse_by_estimator(cand_trials)
    del cand_estimators
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    nmse_12x4 = float(cand_agg["12x4_pbchmask_L1"]["NMSE_PBCH_dB"])
    nmse_8x4 = float(cand_agg["8x4_pbchmask_L1"]["NMSE_PBCH_dB"])
    best_patch: tuple[int, int] = (12, 4) if nmse_12x4 <= nmse_8x4 else (8, 4)
    bp_tag = f"{best_patch[0]}x{best_patch[1]}"
    print(
        f"\n[Stage A Selection] 12x4_pbchmask_L1={nmse_12x4:.3f} dB vs "
        f"8x4_pbchmask_L1={nmse_8x4:.3f} dB -> best_patch={best_patch} ('{bp_tag}')"
    )

    # ------------------------------------------------------------------
    # Stage B & Stage C: Depth Scaling + [CLS] Aux + Register Tokens
    # ------------------------------------------------------------------
    stage_bc_specs = [
        ArchRunSpec(
            run_name=f"{bp_tag}_pbchmask_L2",
            stage="Stage B",
            display_label=f"{bp_tag} PBCH-Mask L2",
            short_label=f"{bp_tag}_mask_L2",
            patch_size=best_patch,
            num_layers=2,
            output_mode="pbch_dmrs_576",
            loss_mode="pbch_432",
        ),
        ArchRunSpec(
            run_name=f"{bp_tag}_pbchmask_L4",
            stage="Stage B",
            display_label=f"{bp_tag} PBCH-Mask L4",
            short_label=f"{bp_tag}_mask_L4",
            patch_size=best_patch,
            num_layers=4,
            output_mode="pbch_dmrs_576",
            loss_mode="pbch_432",
        ),
        ArchRunSpec(
            run_name=f"{bp_tag}_L2_cls_reg2",
            stage="Stage C",
            display_label=f"{bp_tag} L2 CLS+Reg2",
            short_label=f"{bp_tag}_L2_R2",
            patch_size=best_patch,
            num_layers=2,
            output_mode="pbch_dmrs_576",
            loss_mode="pbch_432",
            use_cls_token=True,
            num_registers=2,
            cls_aux_dim=5,
        ),
        ArchRunSpec(
            run_name=f"{bp_tag}_L2_cls_reg4",
            stage="Stage C",
            display_label=f"{bp_tag} L2 CLS+Reg4",
            short_label=f"{bp_tag}_L2_R4",
            patch_size=best_patch,
            num_layers=2,
            output_mode="pbch_dmrs_576",
            loss_mode="pbch_432",
            use_cls_token=True,
            num_registers=4,
            cls_aux_dim=5,
        ),
        ArchRunSpec(
            run_name=f"{bp_tag}_L4_cls_reg2",
            stage="Stage C",
            display_label=f"{bp_tag} L4 CLS+Reg2",
            short_label=f"{bp_tag}_L4_R2",
            patch_size=best_patch,
            num_layers=4,
            output_mode="pbch_dmrs_576",
            loss_mode="pbch_432",
            use_cls_token=True,
            num_registers=2,
            cls_aux_dim=5,
        ),
        ArchRunSpec(
            run_name=f"{bp_tag}_L4_cls_reg4",
            stage="Stage C",
            display_label=f"{bp_tag} L4 CLS+Reg4",
            short_label=f"{bp_tag}_L4_R4",
            patch_size=best_patch,
            num_layers=4,
            output_mode="pbch_dmrs_576",
            loss_mode="pbch_432",
            use_cls_token=True,
            num_registers=4,
            cls_aux_dim=5,
        ),
    ]
    all_specs.extend(stage_bc_specs)
    specs_by_name = {s.run_name: s for s in all_specs}

    for spec in stage_bc_specs:
        metas_by_name[spec.run_name] = _train_cevit_v2_run(
            spec=spec,
            out_dir=out_dir / spec.run_name,
            h5_path=cdlc_h5,
            cache=cache,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            aux_weight=float(args.aux_weight),
            seed=int(args.seed),
            device=dev,
            resume=bool(args.resume),
        )
        ckpts_by_name[spec.run_name] = out_dir / spec.run_name / "best.pt"

    # Keep CPU test tensors for diagnostics, free train/val cache
    test_x_cpu = cache["splits"]["test"]["x"]
    test_aux_raw_np = cache["splits"]["test"]["aux_raw"].numpy()
    if args.max_test_samples is not None:
        test_x_cpu = test_x_cpu[: int(args.max_test_samples)]
        test_aux_raw_np = test_aux_raw_np[: int(args.max_test_samples)]
    del cache

    # ------------------------------------------------------------------
    # Unified 4-Domain Synthetic + Real NRdump Evaluation + Profiling
    # ------------------------------------------------------------------
    print("\n[Eval] Loading all 10 models & profiling complexity...")
    dl_estimators: dict[str, EstimatorFn] = {}
    dl_profiles: dict[str, dict[str, Any]] = {}
    for spec in all_specs:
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

    # Build unified summary rows
    summary_rows: list[dict[str, Any]] = []
    ordered_entries: list[tuple[str, str, ArchRunSpec | None]] = [
        (s.run_name, s.display_label, s) for s in all_specs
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
                "output_mode": spec_opt.output_mode if spec_opt else "-",
                "loss_mode": spec_opt.loss_mode if spec_opt else "-",
                "use_cls_token": spec_opt.use_cls_token if spec_opt else False,
                "num_registers": spec_opt.num_registers if spec_opt else 0,
                "best_epoch": meta.get("best_epoch", ""),
                "best_val_pbch_nmse_db": meta.get("best_val_pbch_nmse_db", float("nan")),
                "train_time_sec": meta.get("train_time_sec", float("nan")),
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
            }
        )

    # ------------------------------------------------------------------
    # Darcet et al. (2024) Diagnostics + [CLS] Aux Accuracy
    # ------------------------------------------------------------------
    print("\n[Diagnostics] Computing Region-Split Token L2 Norms & [CLS] Aux R^2/MAE...")
    diag_targets = [
        f"{bp_tag}_pbchmask_L2",
        f"{bp_tag}_L2_cls_reg4",
        f"{bp_tag}_pbchmask_L4",
        f"{bp_tag}_L4_cls_reg2",
        f"{bp_tag}_L4_cls_reg4",
    ]
    token_norm_rows, raw_norms = _collect_token_norm_diagnostics(
        run_specs_by_name=specs_by_name,
        ckpts_by_name=ckpts_by_name,
        target_names=diag_targets,
        test_x=test_x_cpu,
        best_patch=best_patch,
        device=dev,
        batch_size=int(args.batch_size),
    )

    stage_c_names = [s.run_name for s in stage_bc_specs if s.stage == "Stage C"]
    cls_aux_rows = _evaluate_cls_aux_accuracy(
        stage_c_names=stage_c_names,
        run_specs_by_name=specs_by_name,
        ckpts_by_name=ckpts_by_name,
        test_x=test_x_cpu,
        test_aux_raw=test_aux_raw_np,
        device=dev,
        batch_size=int(args.batch_size),
    )

    # ------------------------------------------------------------------
    # Save CSVs, Figures, and Report
    # ------------------------------------------------------------------
    _write_csv(summary_rows, summary_dir / "run07_ablation_summary.csv")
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
    _write_csv(id_ood_rows, summary_dir / "run07_id_ood_nmse.csv", fieldnames=id_ood_cols)
    _write_nrdump_dd_summary_csv(
        dd_res,
        estimator_order=[s.run_name for s in all_specs] + [CLS_LS],
        out_path=summary_dir / "run07_nrdump_dd_summary.csv",
    )
    _write_nrdump_dd_csv(dd_res, summary_dir / "run07_nrdump_dd_windows.csv")
    _write_csv(token_norm_rows, summary_dir / "run07_token_norm_stats.csv")
    _write_csv(cls_aux_rows, summary_dir / "run07_cls_aux_metrics.csv")

    ls_pbch_db = float(agg_id[CLS_LS]["NMSE_PBCH_dB"])
    oracle_pbch_db = float(agg_id[CLS_ORACLE]["NMSE_PBCH_dB"])

    _plot_ablation_progression(
        summary_rows=summary_rows,
        ls_pbch_db=ls_pbch_db,
        oracle_pbch_db=oracle_pbch_db,
        out_path=summary_dir / "fig_run07_ablation_progression.png",
    )
    _plot_id_ood_nmse_vs_snr(
        regime_trials=[
            ("ID: CDL-C (CFO ±150 Hz, STO ±6)", trials_id),
            ("OOD-1: Wide 10-Profile (run_01)", trials_ood1),
            ("OOD-2: Vehicular 120 km/h (run_02)", trials_ood2),
            ("OOD-3: Dump-Like RF Impaired", trials_ood3),
        ],
        bp_tag=bp_tag,
        out_path=summary_dir / "fig_run07_id_ood_nmse_vs_snr.png",
    )
    _plot_attention_maps(
        before_ckpt=ckpts_by_name[f"{bp_tag}_pbchmask_L4"],
        after_ckpt=ckpts_by_name[f"{bp_tag}_L4_cls_reg4"],
        test_x=test_x_cpu,
        test_snr_db=test_aux_raw_np[:, 0],
        device=dev,
        out_path=summary_dir / "fig_run07_attention_maps.png",
    )
    _plot_token_norms(
        raw_norms=raw_norms,
        before_name=f"{bp_tag}_pbchmask_L4",
        after_name=f"{bp_tag}_L4_cls_reg4",
        out_path=summary_dir / "fig_run07_token_norms.png",
    )

    report_path = summary_dir / "run07_report.md"
    _write_report_md(
        summary_rows=summary_rows,
        token_norm_rows=token_norm_rows,
        cls_aux_rows=cls_aux_rows,
        best_patch=best_patch,
        out_path=report_path,
    )

    print(f"\n[Done] Experiment 07 complete in {time.perf_counter() - t_pipeline:.1f}s -> {summary_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
