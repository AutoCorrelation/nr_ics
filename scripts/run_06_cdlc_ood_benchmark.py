"""run_06_cdlc_ood: CDL-C OOD Generalization & Pilot Input Representation Benchmark.

Implements Experiment 06 in ``results/run_06_cdlc_ood/`` (or ``--out-dir``):

  Stage 0: Generate ``dataset_cdlc.h5`` (20,000 realizations, Zero-Leakage 16k/2k/2k,
           CDL-C, 50~120 ns, 0~100 Hz, 3.55 GHz, num_bursts=1, rf_impairments=False)
           with deterministic per-realization Residual CFO in [-150, +150] Hz and
           Residual STO in [-6, +6] samples applied via ``apply_residual_cfo_sto``.
           Stores ``rx_imp``, ``h_imp``, ``cfo_hz``, and ``sto_samples`` in HDF5.
  Stage 1: Pilot Input Representation Ablation (3 runs x 300 epochs, GPU VRAM-resident,
           ``rms_only``, ``dmrs_pss_sss`` 398 RE) with anchor ``patch_mixer``
           (``use_pos_embed=True``):
             1) ``pilot_ablation_zero_filled``     (``zero_filled``,     3 ch)
             2) ``pilot_ablation_interp_2ch``      (``interp_2ch``,      2 ch)
             3) ``pilot_ablation_interp_mask_3ch`` (``interp_mask_3ch``, 3 ch)
           Evaluates ID Test + Real ``NRdump`` 26-window DD-NMSE and selects
           ``best_input_repr`` with lowest ID Test PBCH NMSE (dB).
  Stage 2: Main ``run_06_cdlc_ood`` models using ``best_input_repr`` (300 epochs,
           ``rms_only``, GPU VRAM-resident):
             1) ``cdlc_ce_vit``             (``ce_vit``)
             2) ``cdlc_patch_mixer_posO``   (reused/copied from winning Stage 1 run)
             3) ``cdlc_patch_mixer_posX``   (``patch_mixer``, ``use_pos_embed=False``)
  Stage 3: Full ID + OOD-1/2/3 + Real ``NRdump`` DD-NMSE evaluation alongside
           ONLY two classical 398-RE bounds:
             - ``LS + 2D Interp (398 RE)`` (Upper Bound)
             - ``Empirical Oracle LMMSE (398 RE)`` (Lower Bound, leak-free train
               covariance; genie-aligned on ID & OOD-3 Dump-Like)
  Stage 4: Write CSVs, Markdown report, and 4 publication figures under
           ``<out_dir>/ablation_summary/``.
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
from scripts.generate_data import make_3gpp_tx_grid_fn
from scripts.train_kd import (
    _evaluate_student_val_tensors,
    build_split_feature_tensors,
    resolve_device,
    set_seed,
)
from src.baselines.lmmse import (
    compute_empirical_covariance,
    estimate_lmmse_empirical_oracle,
)
from src.baselines.ls import estimate_ls_interp
from src.data.channel import ChannelConfig, SionnaSSBChannelGenerator
from src.data.dataset import verify_no_data_leakage, write_dataset_hdf5
from src.eval.evaluator import EstimatorFn, evaluate_synthetic
from src.eval.metrics import profile_model_complexity
from src.features.pilots import channels_per_burst_for_input_repr, validate_input_repr
from src.models.factory import build_model, count_parameters
from src.models.kd_loss import CombinedKDLoss
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS

RUN06_SEED: int = 20261206
DEFAULT_OUT_DIR: str = "results/run_06_cdlc_ood"
DEFAULT_RUN01_H5: str = "results/run_01/dataset_master.h5"
DEFAULT_RUN02_VEH_H5: str = "results/run_02/test_slice_veh_120kmh.h5"
DEFAULT_RUN02_H5: str = "results/run_02/dataset_master.h5"
DEFAULT_NRDUMP_ROOT: str = "NRdump"

PILOT_MODE: str = "dmrs_pss_sss"
NORM_MODE: str = "rms_only"
TARGET_BURST_IDX: int = -1
SCS_HZ: float = 30e3
N_FFT: int = 1024

CLS_LS: str = "LS + 2D Interp (398 RE)"
CLS_ORACLE: str = "Empirical Oracle LMMSE (398 RE)"

PILOT_REPRS: tuple[str, ...] = ("zero_filled", "interp_2ch", "interp_mask_3ch")
PILOT_REPR_LABELS: dict[str, str] = {
    "zero_filled": "Zero-Filled (3 ch)",
    "interp_2ch": "2D Interp (2 ch)",
    "interp_mask_3ch": "2D Interp + Mask (3 ch)",
}


@dataclass(frozen=True)
class ModelRunSpec:
    run_name: str
    display_label: str
    short_label: str
    model_name: str
    input_repr: str
    model_kwargs: tuple[tuple[str, Any], ...] = ()

    def kwargs_dict(self) -> dict[str, Any]:
        return dict(self.model_kwargs)


def _import_dump_aware() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Lazily import shared RF impairment helpers from ``src.features.dump_aware``."""
    from src.features.dump_aware import apply_residual_cfo_sto, build_dump_like_samples

    return apply_residual_cfo_sto, build_dump_like_samples


def _import_nrdump_dd() -> Callable[..., dict[str, Any]]:
    """Lazily import ``evaluate_nrdump_dd_nmse`` from ``src.eval.nrdump_dd``."""
    from src.eval.nrdump_dd import evaluate_nrdump_dd_nmse

    return evaluate_nrdump_dd_nmse


def _decode_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    return str(val)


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


# ---------------------------------------------------------------------------
# Stage 0: Generate CDL-C Dataset with Residual CFO & STO
# ---------------------------------------------------------------------------
def generate_cdlc_dataset(
    h5_path: Path,
    num_samples: int,
    seed: int,
    device: str,
    resume: bool,
) -> Path:
    """Generate ``dataset_cdlc.h5`` with zero-leakage splits and residual CFO/STO."""
    if resume and h5_path.is_file():
        with h5py.File(h5_path, "r") as h5f:
            if "cfo_hz" in h5f and "sto_samples" in h5f:
                rids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
                splits = np.asarray([_decode_str(s) for s in h5f["split"][:]], dtype=object)
                verify_no_data_leakage(rids, splits)
                print(
                    f"[Stage 0][Resume] Reusing existing {h5_path} "
                    f"(N={len(rids)}, zero-leakage verified)"
                )
                return h5_path
            print(
                f"[Stage 0][Resume] {h5_path} missing cfo_hz/sto_samples; regenerating..."
            )

    apply_residual_cfo_sto, _ = _import_dump_aware()

    if device.strip().lower() == "auto":
        ch_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        ch_device = str(device)
        if ch_device.startswith("cuda") and not torch.cuda.is_available():
            ch_device = "cpu"

    channel_cfg = ChannelConfig(
        carrier_frequency_hz=3.55e9,
        subcarrier_spacing_hz=SCS_HZ,
        models=("CDL-C",),
        delay_spread_ns_range=(50.0, 120.0),
        doppler_hz_range=(0.0, 100.0),
        snr_db_range=(-15.0, 25.0),
        num_bursts=1,
        rf_impairments=False,
        device=ch_device,
        seed=int(seed),
    )

    print(
        f"\n[Stage 0] Generating CDL-C dataset: N={num_samples}, 50~120 ns, "
        f"0~100 Hz, 3.55 GHz, num_bursts=1, device={ch_device}, seed={seed}"
    )
    t0 = time.perf_counter()
    tx_grid_fn = make_3gpp_tx_grid_fn(seed=int(seed))
    generator = SionnaSSBChannelGenerator(config=channel_cfg)
    samples = generator.generate_batch(
        num_realizations=int(num_samples),
        start_id=0,
        tx_grid_fn=tx_grid_fn,
        batch_size=256,
    )

    imp_rng = np.random.default_rng(int(seed) + 777)
    cfo_arr = np.empty((len(samples),), dtype=np.float32)
    sto_arr = np.empty((len(samples),), dtype=np.float32)

    for idx, sample in enumerate(samples):
        cfo_hz = float(imp_rng.uniform(-150.0, 150.0))
        sto_samples = float(imp_rng.uniform(-6.0, 6.0))
        rx_imp, h_imp = apply_residual_cfo_sto(
            sample.rx,
            sample.h_true,
            cfo_hz,
            sto_samples,
            scs_hz=SCS_HZ,
            n_fft=N_FFT,
        )
        sample.rx = np.asarray(rx_imp, dtype=np.complex64)
        sample.h_true = np.asarray(h_imp, dtype=np.complex64)
        cfo_arr[idx] = np.float32(cfo_hz)
        sto_arr[idx] = np.float32(sto_samples)

    write_dataset_hdf5(
        output_path=h5_path,
        samples=samples,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        split_seed=int(seed),
        metadata={
            "experiment": "run_06_cdlc_ood",
            "carrier_frequency_hz": 3.55e9,
            "residual_cfo_hz_range": "[-150.0, +150.0]",
            "residual_sto_samples_range": "[-6.0, +6.0]",
            "impairment_seed": int(seed) + 777,
        },
    )

    with h5py.File(h5_path, "a") as h5f:
        h5f.create_dataset("cfo_hz", data=cfo_arr, dtype=np.float32)
        h5f.create_dataset("sto_samples", data=sto_arr, dtype=np.float32)

    with h5py.File(h5_path, "r") as h5f:
        rids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
        splits = np.asarray([_decode_str(s) for s in h5f["split"][:]], dtype=object)
    verify_no_data_leakage(rids, splits)

    n_tr = int(np.sum(splits == "train"))
    n_va = int(np.sum(splits == "val"))
    n_te = int(np.sum(splits == "test"))
    print(
        f"[Stage 0] Saved {h5_path} in {time.perf_counter() - t0:.1f}s | "
        f"train={n_tr}, val={n_va}, test={n_te} (zero-leakage verified)"
    )
    return h5_path


# ---------------------------------------------------------------------------
# Stage 1 & 2: GPU VRAM-Resident Training Loop
# ---------------------------------------------------------------------------
def _train_single_model(
    spec: ModelRunSpec,
    out_dir: Path,
    h5_path: Path,
    feature_cache: Mapping[str, Mapping[str, torch.Tensor]] | None,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: str | torch.device,
    resume: bool,
) -> dict[str, Any]:
    """Train one Run 06 model with GPU VRAM-resident batching and MSE loss."""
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
            "model_name": str(ckpt.get("model_name", spec.model_name)),
            "model_kwargs": dict(ckpt.get("model_kwargs", spec.kwargs_dict())),
            "pilot_mode": str(ckpt.get("pilot_mode", PILOT_MODE)),
            "input_repr": str(ckpt.get("input_repr", spec.input_repr)),
            "norm_mode": str(ckpt.get("norm_mode", NORM_MODE)),
            "in_channels": int(ckpt.get("in_channels", 3)),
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

    repr_mode = validate_input_repr(spec.input_repr)
    in_channels = channels_per_burst_for_input_repr(repr_mode)
    model_kwargs = spec.kwargs_dict()

    tr_feats = feature_cache["train"]
    va_feats = feature_cache["val"]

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
        f"(params={n_params:,}) | repr={repr_mode} ({in_channels} ch) | "
        f"norm={NORM_MODE} | epochs={epochs} bs={batch_size} lr={lr} "
        f"wd={weight_decay} device={dev}"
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
                "norm_mode": NORM_MODE,
                "include_conjugate_diff": False,
                "target_burst_idx": TARGET_BURST_IDX,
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

    del model, optimizer, scheduler, tr_x_dev, tr_y_dev, va_x_dev, va_y_dev, va_pbch_dev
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
        "in_channels": in_channels,
        "pilot_mode": PILOT_MODE,
        "input_repr": repr_mode,
        "norm_mode": NORM_MODE,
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


def _reuse_pilot_ablation_winner(
    src_dir: Path,
    dst_dir: Path,
    dst_spec: ModelRunSpec,
) -> dict[str, Any]:
    """Copy winning Stage 1 ``patch_mixer`` checkpoint/history to Stage 2 directory."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("best.pt", "train_history.csv", "run_meta.json"):
        src_f = src_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, dst_dir / fname)

    meta_path = dst_dir / "run_meta.json"
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
    else:
        ckpt = torch.load(dst_dir / "best.pt", map_location="cpu", weights_only=False)
        meta = {
            "model_name": str(ckpt.get("model_name", dst_spec.model_name)),
            "model_kwargs": dict(ckpt.get("model_kwargs", dst_spec.kwargs_dict())),
            "in_channels": int(ckpt.get("in_channels", 3)),
            "input_repr": str(ckpt.get("input_repr", dst_spec.input_repr)),
            "best_epoch": ckpt.get("best_epoch"),
            "best_val_pbch_nmse_db": ckpt.get("best_val_nmse_db"),
            "best_val_full_nmse_db": ckpt.get("best_val_full_nmse_db"),
        }
    meta["run_name"] = dst_spec.run_name
    meta["reused_from"] = str(src_dir)
    meta["best_ckpt"] = str(dst_dir / "best.pt")
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[Stage 2] Reused Stage 1 winner {src_dir.name} -> {dst_dir}")
    return meta


# ---------------------------------------------------------------------------
# Evaluation & Classical Baseline Helpers (LS + Empirical Oracle Only)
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
    norm_mode_ckpt = str(ckpt.get("norm_mode", NORM_MODE))
    input_repr_ckpt = str(ckpt.get("input_repr", "interp_mask_3ch"))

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
        "input_repr": input_repr_ckpt,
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


def _make_ls_estimator(pilot_mode: str = PILOT_MODE) -> EstimatorFn:
    """Classical Upper Bound: ``LS + 2D Interp (398 RE)``."""

    def _ls_est(rx_grid: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
        return estimate_ls_interp(
            rx_grid=rx_grid,
            pci=int(meta["pci"]),
            ssb_index=int(meta["ssb_index"]),
            pilot_mode=pilot_mode,
        )

    return _ls_est


def _build_train_empirical_cov_bank(
    h5_path: Path,
    derotate_cfo_sto: bool = False,
) -> dict[str, np.ndarray]:
    """Build strictly leak-free empirical covariance bank from ``train`` split only."""
    print(f"Building leak-free Empirical Oracle covariance bank from {h5_path.name}...")
    t_cov = time.perf_counter()
    cov_bank: dict[str, np.ndarray] = {}
    with h5py.File(h5_path, "r") as h5f:
        splits_m = np.array([_decode_str(s) for s in h5f["split"][:]])
        train_mask = splits_m == "train"
        h_train = np.asarray(h5f["h_true"][train_mask], dtype=np.complex128)
        ch_train = np.array([_decode_str(s) for s in h5f["channel_model"][train_mask]])
        if derotate_cfo_sto and "cfo_hz" in h5f and "sto_samples" in h5f:
            apply_residual_cfo_sto, _ = _import_dump_aware()
            cfo_tr = np.asarray(h5f["cfo_hz"][train_mask], dtype=np.float64)
            sto_tr = np.asarray(h5f["sto_samples"][train_mask], dtype=np.float64)
            for idx in range(h_train.shape[0]):
                _, h_clean_i = apply_residual_cfo_sto(
                    h_train[idx],
                    h_train[idx],
                    -float(cfo_tr[idx]),
                    -float(sto_tr[idx]),
                    scs_hz=SCS_HZ,
                    n_fft=N_FFT,
                )
                h_train[idx] = h_clean_i

    cov_bank["__all__"] = compute_empirical_covariance(h_train)
    for cm in np.unique(ch_train):
        cov_bank[str(cm)] = compute_empirical_covariance(h_train[ch_train == cm])
    print(
        f"  Covariance bank ready ({len(cov_bank) - 1} models) "
        f"in {time.perf_counter() - t_cov:.2f}s"
    )
    return cov_bank


def _load_cdlc_cfo_sto_lookup(h5_path: Path) -> dict[int, tuple[float, float]]:
    """Load ``realization_id -> (cfo_hz, sto_samples)`` for ``test`` split."""
    lookup: dict[int, tuple[float, float]] = {}
    with h5py.File(h5_path, "r") as h5f:
        splits = np.array([_decode_str(s) for s in h5f["split"][:]])
        test_mask = splits == "test"
        rids = np.asarray(h5f["realization_id"][test_mask], dtype=np.int64)
        cfos = np.asarray(h5f["cfo_hz"][test_mask], dtype=np.float64)
        stos = np.asarray(h5f["sto_samples"][test_mask], dtype=np.float64)
    for rid, cfo_hz, sto_samples in zip(rids, cfos, stos):
        lookup[int(rid)] = (float(cfo_hz), float(sto_samples))
    return lookup


def _extract_h_true_2d_and_rid(
    sample: Mapping[str, Any],
    fallback_idx: int,
) -> tuple[int, np.ndarray, float]:
    h_arr = np.asarray(sample["h_true"], dtype=np.complex128)
    h_2d = h_arr[-1] if h_arr.ndim == 3 else h_arr
    return (
        int(sample.get("realization_id", fallback_idx)),
        h_2d,
        float(sample["nv_true"]),
    )


def _build_dump_like_oracle_lookup(
    clean_samples: Sequence[Mapping[str, Any]],
    dump_like_samples: Sequence[Mapping[str, Any]],
) -> dict[int, tuple[np.ndarray, float]]:
    """Precompute exact genie impairment factor ``M = h_imp / h_clean`` per ``realization_id``."""
    clean_by_rid: dict[int, tuple[np.ndarray, float]] = {}
    for idx, s in enumerate(clean_samples):
        rid, h_clean, nv_clean = _extract_h_true_2d_and_rid(s, idx)
        clean_by_rid[rid] = (h_clean, nv_clean)

    lookup: dict[int, tuple[np.ndarray, float]] = {}
    for idx, s_imp in enumerate(dump_like_samples):
        rid, h_imp, nv_imp = _extract_h_true_2d_and_rid(s_imp, idx)
        h_clean, nv_clean = clean_by_rid.get(
            rid, _extract_h_true_2d_and_rid(clean_samples[idx], idx)[1:]
        )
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
    cfo_sto_lookup: Mapping[int, tuple[float, float]] | None = None,
    dump_like_lookup: Mapping[int, tuple[np.ndarray, float]] | None = None,
) -> EstimatorFn:
    """Create leak-free Empirical Oracle LMMSE (clean, ID CFO/STO-genie, or Dump-Like genie)."""
    apply_residual_cfo_sto, _ = _import_dump_aware()

    def _fn(rx_grid: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
        cm = str(meta.get("channel_model", "__all__"))
        cov = cov_bank.get(cm, cov_bank["__all__"])
        pci = int(meta["pci"])
        ssb_index = int(meta["ssb_index"])

        if cfo_sto_lookup is not None:
            rid = int(meta["realization_id"])
            cfo_hz, sto_samples = cfo_sto_lookup[rid]
            rx_derot, _ = apply_residual_cfo_sto(
                rx_grid,
                rx_grid,
                -cfo_hz,
                -sto_samples,
                scs_hz=SCS_HZ,
                n_fft=N_FFT,
            )
            h_est_clean = estimate_lmmse_empirical_oracle(
                rx_grid=rx_derot,
                pci=pci,
                ssb_index=ssb_index,
                cov_full=cov,
                noise_var=float(meta["nv_true"]),
                pilot_mode=PILOT_MODE,
            )
            _, h_est_imp = apply_residual_cfo_sto(
                h_est_clean,
                h_est_clean,
                cfo_hz,
                sto_samples,
                scs_hz=SCS_HZ,
                n_fft=N_FFT,
            )
            return np.asarray(h_est_imp, dtype=np.complex128)

        if dump_like_lookup is not None:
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

        return estimate_lmmse_empirical_oracle(
            rx_grid=rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            cov_full=cov,
            noise_var=float(meta["nv_true"]),
            pilot_mode=PILOT_MODE,
        )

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


# ---------------------------------------------------------------------------
# Stage 4: Publication Figures
# ---------------------------------------------------------------------------
def _plot_pilot_repr_ablation(
    ablation_rows: Sequence[Mapping[str, Any]],
    trials_by_repr: Mapping[str, Sequence[Mapping[str, Any]]],
    out_path: Path,
) -> None:
    """Figure 1: Stage 1 Pilot Input Representation Ablation (SNR curve + NRdump bar)."""
    colors = {
        "zero_filled": "#EF4444",
        "interp_2ch": "#2563EB",
        "interp_mask_3ch": "#059669",
    }
    markers = {
        "zero_filled": "s",
        "interp_2ch": "^",
        "interp_mask_3ch": "o",
    }

    bin_edges = np.arange(-15.0, 25.1, 5.0)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    fig = Figure(figsize=(14.0, 5.6))
    FigureCanvasAgg(fig)

    # Panel 1: ID Test PBCH NMSE vs SNR
    ax1 = fig.add_subplot(1, 2, 1)
    for repr_name in PILOT_REPRS:
        rows = trials_by_repr.get(repr_name, [])
        if not rows:
            continue
        snrs = np.array([float(r["snr_db"]) for r in rows], dtype=np.float64)
        nmses = np.array([float(r["nmse_pbch_db"]) for r in rows], dtype=np.float64)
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
        row_meta = next((r for r in ablation_rows if r["input_repr"] == repr_name), {})
        win_tag = " [WINNER]" if row_meta.get("is_winner") else ""
        ax1.plot(
            xs,
            ys,
            marker=markers[repr_name],
            color=colors[repr_name],
            linewidth=2.0,
            markersize=5.0,
            label=f"{PILOT_REPR_LABELS[repr_name]}{win_tag}",
        )
    ax1.set_title("ID Test (CDL-C + CFO/STO): PBCH NMSE vs. SNR", fontsize=11, fontweight="bold")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("PBCH NMSE (dB) [Lower is Better]")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Panel 2: Real NRdump DD-NMSE & EVM Bar
    ax2 = fig.add_subplot(1, 2, 2)
    x = np.arange(len(ablation_rows), dtype=np.float64)
    width = 0.36
    dd_vals = [float(r["NRdump_DD_NMSE_dB"]) for r in ablation_rows]
    evm_vals = [float(r["NRdump_EVM_Pct"]) for r in ablation_rows]

    bars1 = ax2.bar(
        x - width / 2.0,
        dd_vals,
        width=width,
        color=[colors[str(r["input_repr"])] for r in ablation_rows],
        alpha=0.88,
        label="NRdump DD-NMSE (dB)",
    )
    ax2.set_ylabel("NRdump Mean DD-NMSE (dB) [Lower is Better]")
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [
            f"{PILOT_REPR_LABELS[str(r['input_repr'])]}"
            + ("\n[WINNER]" if r.get("is_winner") else "")
            for r in ablation_rows
        ],
        fontsize=8.8,
    )
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)

    ax2_r = ax2.twinx()
    bars2 = ax2_r.bar(
        x + width / 2.0,
        evm_vals,
        width=width,
        color="#F59E0B",
        alpha=0.75,
        edgecolor="#92400E",
        label="NRdump Mean EVM (%)",
    )
    ax2_r.set_ylabel("NRdump Mean EVM (%) [Lower is Better]")
    ax2.set_title("Real NRdump 26-Window: DD-NMSE & EVM", fontsize=11, fontweight="bold")

    for b, v in zip(bars1, dd_vals):
        if math.isfinite(v):
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v,
                f"{v:.2f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8.0,
                fontweight="bold",
            )
    for b, v in zip(bars2, evm_vals):
        if math.isfinite(v):
            ax2_r.text(
                b.get_x() + b.get_width() / 2.0,
                v,
                f"{v:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "run_06_cdlc_ood Stage 1: Pilot Input Representation Ablation (PatchMixer pos_O, 398 RE)",
        fontsize=12.5,
        y=1.01,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_id_ood_nmse_vs_snr(
    regime_trials: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    out_path: Path,
) -> None:
    """Figure 2: 4-panel SNR curve (ID + OOD-1/2/3), strictly bounded by LS & Empirical Oracle."""
    curve_specs: list[tuple[str, str, str, str | None, str, float]] = [
        (CLS_LS, "LS + 2D Interp (398 RE, Upper)", "--", None, "#6B7280", 1.8),
        ("cdlc_ce_vit", "CE-ViT (CDL-C)", "-", "o", "#1D4ED8", 2.1),
        ("cdlc_patch_mixer_posO", "PatchMixer pos_O (CDL-C)", "-", "s", "#DC2626", 2.1),
        ("cdlc_patch_mixer_posX", "PatchMixer pos_X (CDL-C)", "-", "^", "#059669", 2.1),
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
        if p_idx in (1, 3):
            ax.set_ylabel("PBCH NMSE (dB) [Lower is Better]")
        ax.grid(True, linestyle="--", alpha=0.45)
        if p_idx == 2:
            ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "run_06_cdlc_ood: ID vs. OOD-1/2/3 PBCH NMSE vs. SNR (Bounded by LS & Empirical Oracle)",
        fontsize=13,
        y=0.995,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_id_vs_ood_bar(
    agg_by_regime: Mapping[str, Mapping[str, Mapping[str, Any]]],
    out_path: Path,
) -> None:
    """Figure 3: Grouped bar chart across ID and OOD-1/2/3 for 3 DL models."""
    regimes = [
        ("ID (CDL-C)", "ID"),
        ("OOD-1 (Wide 10-Prof)", "OOD1"),
        ("OOD-2 (Veh 120 km/h)", "OOD2"),
        ("OOD-3 (Dump-Like)", "OOD3"),
    ]
    models = [
        ("cdlc_ce_vit", "CE-ViT", "#1D4ED8"),
        ("cdlc_patch_mixer_posO", "PatchMixer pos_O", "#DC2626"),
        ("cdlc_patch_mixer_posX", "PatchMixer pos_X", "#059669"),
    ]

    fig = Figure(figsize=(12.5, 5.8))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    x = np.arange(len(regimes), dtype=np.float64)
    width = 0.24
    offsets = [-width, 0.0, width]

    all_vals: list[float] = []
    for _, r_key in regimes:
        for m_key, _, _ in models:
            v = float(agg_by_regime[r_key][m_key]["NMSE_PBCH_dB"])
            if math.isfinite(v):
                all_vals.append(v)

    y_base = math.ceil(max(all_vals)) + 2.0 if all_vals else 5.0
    y_top = math.floor(min(all_vals)) - 2.5 if all_vals else -20.0

    for idx, (m_key, m_label, color) in enumerate(models):
        vals = [float(agg_by_regime[r_key][m_key]["NMSE_PBCH_dB"]) for _, r_key in regimes]
        heights = [(v - y_base) if math.isfinite(v) else 0.0 for v in vals]
        ax.bar(
            x + offsets[idx],
            heights,
            width=width,
            bottom=y_base,
            color=color,
            alpha=0.88,
            edgecolor="#111827",
            linewidth=0.7,
            label=m_label,
            zorder=3,
        )
        span = abs(y_base - y_top)
        for j, v in enumerate(vals):
            if math.isfinite(v):
                ax.text(
                    x[j] + offsets[idx],
                    v - 0.015 * span,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#111827",
                    zorder=5,
                )

    ax.set_ylim(y_base, y_top)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in regimes], fontsize=10.0)
    ax.set_ylabel("PBCH NMSE (dB) [Lower / Taller is Better]")
    ax.set_title("run_06_cdlc_ood: ID vs. OOD-1/2/3 Generalization Comparison", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.legend(loc="lower right", fontsize=9.0, framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_nrdump_dd_nmse(
    dd_res: Mapping[str, Any],
    out_path: Path,
) -> None:
    """Figure 4: Real NRdump 26-window DD-NMSE (dB) & EVM (%) overall + per-operator."""
    est_order = [
        ("cdlc_ce_vit", "CE-ViT", "#1D4ED8"),
        ("cdlc_patch_mixer_posO", "PM pos_O", "#DC2626"),
        ("cdlc_patch_mixer_posX", "PM pos_X", "#059669"),
        (CLS_LS, "LS + 2D Interp", "#6B7280"),
    ]
    groups = [("Overall", None), ("LGU", "LGU"), ("SKT", "SKT"), ("KT", "KT")]

    summary = dd_res.get("summary", {})
    by_op = dd_res.get("by_operator", {})

    fig = Figure(figsize=(14.5, 5.8))
    FigureCanvasAgg(fig)
    x = np.arange(len(groups), dtype=np.float64)
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    for p_idx, (metric_key, ylabel, title) in enumerate(
        [
            ("mean_dd_nmse_db", "Mean DD-NMSE (dB) [Lower is Better]", "Real NRdump: DD-NMSE (432 RE)"),
            ("mean_evm_pct", "Mean PBCH EVM (%) [Lower is Better]", "Real NRdump: PBCH EVM (%)"),
        ],
        1,
    ):
        ax = fig.add_subplot(1, 2, p_idx)
        for i, (est_key, label, color) in enumerate(est_order):
            vals: list[float] = []
            for _, op_key in groups:
                if op_key is None:
                    rec = summary.get(est_key, {})
                else:
                    rec = by_op.get(est_key, {}).get(op_key, {})
                v = rec.get(metric_key, float("nan"))
                vals.append(float(v) if v is not None else float("nan"))
            plot_vals = [v if math.isfinite(v) else 0.0 for v in vals]
            bars = ax.bar(
                x + offsets[i],
                plot_vals,
                width=width,
                color=color,
                alpha=0.88,
                edgecolor="#111827",
                linewidth=0.6,
                label=label,
                zorder=3,
            )
            for b, v in zip(bars, vals):
                if math.isfinite(v):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom" if v >= 0 else "top",
                        fontsize=7.2,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=9.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.45, zorder=0)
        if p_idx == 2:
            ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    fig.suptitle(
        "run_06_cdlc_ood: Real NRdump 26-Window DD-NMSE & EVM (Overall + LGU / SKT / KT)",
        fontsize=12.5,
        y=1.01,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Stage 4: CSV & Markdown Report Writers
# ---------------------------------------------------------------------------
def _write_pilot_ablation_csv(
    ablation_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_name",
        "input_repr",
        "in_channels",
        "params",
        "flops",
        "mflops",
        "best_epoch",
        "best_val_pbch_nmse_db",
        "ID_PBCH_NMSE_dB",
        "ID_Full_NMSE_dB",
        "NRdump_DD_NMSE_dB",
        "NRdump_Median_DD_NMSE_dB",
        "NRdump_EVM_Pct",
        "NRdump_CRC_Pass",
        "NRdump_CRC_Pass_Pct",
        "is_winner",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ablation_rows)


def _write_summary_csv(
    summary_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "estimator",
        "display_name",
        "input_repr",
        "params",
        "mflops",
        "cpu_latency_ms",
        "gpu_latency_ms",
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
        "NRdump_DD_NMSE_dB",
        "NRdump_Median_DD_NMSE_dB",
        "NRdump_EVM_Pct",
        "NRdump_CRC_Pass",
        "NRdump_CRC_Pass_Pct",
        "LGU_DD_NMSE_dB",
        "LGU_EVM_Pct",
        "SKT_DD_NMSE_dB",
        "SKT_EVM_Pct",
        "KT_DD_NMSE_dB",
        "KT_EVM_Pct",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def _write_nrdump_dd_csv(
    dd_res: Mapping[str, Any],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(dd_res.get("rows", []))
    if rows:
        fieldnames = list(rows[0].keys())
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return

    # Fallback: write operator-level summary if rows is empty
    summary = dd_res.get("summary", {})
    by_op = dd_res.get("by_operator", {})
    fieldnames = [
        "estimator",
        "operator",
        "n_windows",
        "n_detected",
        "n_crc_pass",
        "crc_pass_pct",
        "mean_evm_pct",
        "mean_dd_nmse_db",
        "median_dd_nmse_db",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for est, s in summary.items():
            writer.writerow({"estimator": est, "operator": "ALL", **s})
            for op, op_rec in by_op.get(est, {}).items():
                writer.writerow({"estimator": est, "operator": op, **op_rec})


def _write_report_md(
    ablation_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
    best_input_repr: str,
    out_path: Path,
) -> None:
    lines: list[str] = [
        "# Experiment 06 (`run_06_cdlc_ood`): CDL-C OOD & Pilot Representation Benchmark",
        "",
        f"- **Channel**: `CDL-C` (`50~120 ns`, `0~100 Hz`, `3.55 GHz`, Residual CFO `±150 Hz`, Residual STO `±6 samples`)",
        f"- **Selected Pilot Representation**: `{best_input_repr}` (lowest ID Test PBCH NMSE)",
        "- **Classical Bounds**: `LS + 2D Interp (398 RE)` (Upper) & `Empirical Oracle LMMSE (398 RE)` (Lower)",
        "",
        "## Table 1: Stage 1 Pilot Input Representation Ablation (`patch_mixer` pos_O, 398 RE)",
        "",
        "| Input Repr | In Ch | Params | MFLOPs | ID PBCH NMSE (dB) | ID Full NMSE (dB) | NRdump DD-NMSE (dB) | NRdump EVM (%) | CRC Pass | Winner |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in ablation_rows:
        win_str = "**YES**" if r.get("is_winner") else "-"
        crc_str = f"{int(r['NRdump_CRC_Pass'])} ({_fmt(r['NRdump_CRC_Pass_Pct'], 1)}%)"
        lines.append(
            f"| `{r['input_repr']}` | {r['in_channels']} | {_fmt_int(r['params'])} | "
            f"{_fmt(r['mflops'])} | {_fmt(r['ID_PBCH_NMSE_dB'])} | {_fmt(r['ID_Full_NMSE_dB'])} | "
            f"{_fmt(r['NRdump_DD_NMSE_dB'])} | {_fmt(r['NRdump_EVM_Pct'])} | {crc_str} | {win_str} |"
        )

    lines.extend(
        [
            "",
            "## Table 2: Stage 2–3 ID vs. OOD-1/2/3 PBCH & Full NMSE Matrix",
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
            "## Table 3: Complexity & Real `NRdump` 26-Window `DD-NMSE (432 RE)`, `EVM (%)`, `CRC-24C`",
            "",
            "| Estimator | Params | MFLOPs | CPU (ms) | GPU (ms) | Overall DD-NMSE (dB) | Overall EVM (%) | CRC Pass | LGU DD-NMSE | SKT DD-NMSE | KT DD-NMSE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in summary_rows:
        if r["estimator"] == CLS_ORACLE:
            continue
        crc_str = f"{_fmt_int(r['NRdump_CRC_Pass'])} ({_fmt(r['NRdump_CRC_Pass_Pct'], 1)}%)"
        lines.append(
            f"| {r['display_name']} | {_fmt_int(r['params'])} | {_fmt(r['mflops'])} | "
            f"{_fmt(r['cpu_latency_ms'], 3)} | {_fmt(r['gpu_latency_ms'], 3)} | "
            f"{_fmt(r['NRdump_DD_NMSE_dB'])} | {_fmt(r['NRdump_EVM_Pct'])} | {crc_str} | "
            f"{_fmt(r['LGU_DD_NMSE_dB'])} | {_fmt(r['SKT_DD_NMSE_dB'])} | {_fmt(r['KT_DD_NMSE_dB'])} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 06: CDL-C OOD Generalization & Pilot Input Repr Ablation."
    )
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--num-samples", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=RUN06_SEED)
    parser.add_argument("--device", type=str, default="auto")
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

    run01_h5 = REPO_ROOT / DEFAULT_RUN01_H5
    run02_veh_h5 = REPO_ROOT / DEFAULT_RUN02_VEH_H5
    run02_h5 = REPO_ROOT / DEFAULT_RUN02_H5
    nrdump_root = REPO_ROOT / DEFAULT_NRDUMP_ROOT

    # ------------------------------------------------------------------
    # Stage 0: Generate CDL-C Dataset (20k, Residual CFO +-150 Hz, STO +-6)
    # ------------------------------------------------------------------
    cdlc_h5 = generate_cdlc_dataset(
        h5_path=out_dir / "dataset_cdlc.h5",
        num_samples=int(args.num_samples),
        seed=int(args.seed),
        device=str(args.device),
        resume=bool(args.resume),
    )

    # Load ID Test samples once for Stage 1 & Stage 3
    id_test_samples = _load_test_samples(cdlc_h5, max_test_samples=args.max_test_samples)
    evaluate_nrdump_dd_nmse = _import_nrdump_dd()

    # ------------------------------------------------------------------
    # Stage 1: Pilot Input Representation Ablation (3 runs x 300 ep)
    # ------------------------------------------------------------------
    print("\n[Stage 1] Pilot Input Representation Ablation (398 RE, rms_only)...")
    stage1_specs = [
        ModelRunSpec(
            run_name=f"pilot_ablation_{r}",
            display_label=f"PatchMixer pos_O ({r})",
            short_label=r,
            model_name="patch_mixer",
            input_repr=r,
            model_kwargs=(("use_pos_embed", True),),
        )
        for r in PILOT_REPRS
    ]

    stage1_ckpts: dict[str, Path] = {}
    stage1_metas: dict[str, dict[str, Any]] = {}
    for spec in stage1_specs:
        run_dir = out_dir / spec.run_name
        ckpt_p = run_dir / "best.pt"
        hist_p = run_dir / "train_history.csv"
        if args.resume and ckpt_p.is_file() and hist_p.is_file():
            feat_cache = None
        else:
            feat_cache = {
                "train": build_split_feature_tensors(
                    h5_path=cdlc_h5,
                    split="train",
                    pilot_mode=PILOT_MODE,
                    input_repr=spec.input_repr,
                    norm_mode=NORM_MODE,
                    target_burst_idx=TARGET_BURST_IDX,
                ),
                "val": build_split_feature_tensors(
                    h5_path=cdlc_h5,
                    split="val",
                    pilot_mode=PILOT_MODE,
                    input_repr=spec.input_repr,
                    norm_mode=NORM_MODE,
                    target_burst_idx=TARGET_BURST_IDX,
                ),
            }
        meta = _train_single_model(
            spec=spec,
            out_dir=run_dir,
            h5_path=cdlc_h5,
            feature_cache=feat_cache,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            seed=int(args.seed),
            device=dev,
            resume=bool(args.resume),
        )
        stage1_ckpts[spec.input_repr] = run_dir / "best.pt"
        stage1_metas[spec.input_repr] = meta
        del feat_cache

    # Evaluate Stage 1 models on ID Test + NRdump DD-NMSE
    s1_estimators: dict[str, EstimatorFn] = {}
    s1_profiles: dict[str, dict[str, Any]] = {}
    for r in PILOT_REPRS:
        model, est_fn, info = _load_dl_model_and_estimator(stage1_ckpts[r], dev)
        s1_estimators[r] = est_fn
        s1_profiles[r] = _profile_model_both_devices(model, int(info["in_channels"]), dev)

    s1_trials, _ = evaluate_synthetic(
        samples=id_test_samples,
        estimators=s1_estimators,
        eval_bler=False,
    )
    s1_agg = _aggregate_nmse_by_estimator(s1_trials)
    s1_trials_by_repr: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in s1_trials:
        s1_trials_by_repr[str(row["estimator"])].append(row)

    s1_dd_res = evaluate_nrdump_dd_nmse(
        estimators=s1_estimators,
        nrdump_root=nrdump_root,
        max_captures=args.max_nrdump_captures,
    )
    s1_dd_summary = s1_dd_res.get("summary", {})
    del s1_estimators
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    best_input_repr = min(
        PILOT_REPRS,
        key=lambda r: float(s1_agg[r]["NMSE_PBCH_dB"]),
    )
    print(f"\n[Stage 1 Winner] best_input_repr = '{best_input_repr}' "
          f"(ID PBCH NMSE = {s1_agg[best_input_repr]['NMSE_PBCH_dB']:.3f} dB)")

    ablation_rows: list[dict[str, Any]] = []
    for r in PILOT_REPRS:
        prof = s1_profiles[r]
        meta = stage1_metas[r]
        dd_rec = s1_dd_summary.get(r, {})
        ablation_rows.append(
            {
                "run_name": f"pilot_ablation_{r}",
                "input_repr": r,
                "in_channels": channels_per_burst_for_input_repr(r),
                "params": prof["params"],
                "flops": prof["flops"],
                "mflops": float(prof["flops"]) / 1e6,
                "best_epoch": meta.get("best_epoch"),
                "best_val_pbch_nmse_db": meta.get("best_val_pbch_nmse_db"),
                "ID_PBCH_NMSE_dB": s1_agg[r]["NMSE_PBCH_dB"],
                "ID_Full_NMSE_dB": s1_agg[r]["NMSE_Full_dB"],
                "NRdump_DD_NMSE_dB": dd_rec.get("mean_dd_nmse_db", float("nan")),
                "NRdump_Median_DD_NMSE_dB": dd_rec.get("median_dd_nmse_db", float("nan")),
                "NRdump_EVM_Pct": dd_rec.get("mean_evm_pct", float("nan")),
                "NRdump_CRC_Pass": dd_rec.get("n_crc_pass", 0),
                "NRdump_CRC_Pass_Pct": dd_rec.get("crc_pass_pct", float("nan")),
                "is_winner": (r == best_input_repr),
            }
        )

    # ------------------------------------------------------------------
    # Stage 2: Main Models Using best_input_repr (2 new + reuse winner)
    # ------------------------------------------------------------------
    print(f"\n[Stage 2] Training main models with best_input_repr='{best_input_repr}'...")
    main_specs = (
        ModelRunSpec(
            run_name="cdlc_ce_vit",
            display_label="CE-ViT (CDL-C)",
            short_label="CE-ViT",
            model_name="ce_vit",
            input_repr=best_input_repr,
        ),
        ModelRunSpec(
            run_name="cdlc_patch_mixer_posO",
            display_label="PatchMixer pos_O (CDL-C)",
            short_label="PM pos_O",
            model_name="patch_mixer",
            input_repr=best_input_repr,
            model_kwargs=(("use_pos_embed", True),),
        ),
        ModelRunSpec(
            run_name="cdlc_patch_mixer_posX",
            display_label="PatchMixer pos_X (CDL-C)",
            short_label="PM pos_X",
            model_name="patch_mixer",
            input_repr=best_input_repr,
            model_kwargs=(("use_pos_embed", False),),
        ),
    )

    main_ckpts: dict[str, Path] = {}
    # Reuse Stage 1 winner for cdlc_patch_mixer_posO
    winner_src_dir = out_dir / f"pilot_ablation_{best_input_repr}"
    posO_dir = out_dir / "cdlc_patch_mixer_posO"
    _reuse_pilot_ablation_winner(winner_src_dir, posO_dir, main_specs[1])
    main_ckpts["cdlc_patch_mixer_posO"] = posO_dir / "best.pt"

    # Build feature cache once for the 2 remaining models (if needed)
    shared_win_cache: dict[str, dict[str, torch.Tensor]] | None = None
    for spec in (main_specs[0], main_specs[2]):
        run_dir = out_dir / spec.run_name
        ckpt_p = run_dir / "best.pt"
        hist_p = run_dir / "train_history.csv"
        if not (args.resume and ckpt_p.is_file() and hist_p.is_file()):
            if shared_win_cache is None:
                shared_win_cache = {
                    "train": build_split_feature_tensors(
                        h5_path=cdlc_h5,
                        split="train",
                        pilot_mode=PILOT_MODE,
                        input_repr=best_input_repr,
                        norm_mode=NORM_MODE,
                        target_burst_idx=TARGET_BURST_IDX,
                    ),
                    "val": build_split_feature_tensors(
                        h5_path=cdlc_h5,
                        split="val",
                        pilot_mode=PILOT_MODE,
                        input_repr=best_input_repr,
                        norm_mode=NORM_MODE,
                        target_burst_idx=TARGET_BURST_IDX,
                    ),
                }
        _train_single_model(
            spec=spec,
            out_dir=run_dir,
            h5_path=cdlc_h5,
            feature_cache=shared_win_cache,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            seed=int(args.seed),
            device=dev,
            resume=bool(args.resume),
        )
        main_ckpts[spec.run_name] = run_dir / "best.pt"
    del shared_win_cache

    # ------------------------------------------------------------------
    # Stage 3: Full ID + OOD-1/2/3 + Real NRdump DD-NMSE Evaluation
    # ------------------------------------------------------------------
    print("\n[Stage 3] Loading models & profiling complexity...")
    dl_estimators: dict[str, EstimatorFn] = {}
    dl_profiles: dict[str, dict[str, Any]] = {}
    for spec in main_specs:
        model, est_fn, info = _load_dl_model_and_estimator(main_ckpts[spec.run_name], dev)
        dl_estimators[spec.run_name] = est_fn
        dl_profiles[spec.run_name] = _profile_model_both_devices(
            model, int(info["in_channels"]), dev
        )

    ls_est = _make_ls_estimator(PILOT_MODE)

    # Covariance banks (strictly leak-free from train splits)
    cov_cdlc = _build_train_empirical_cov_bank(cdlc_h5, derotate_cfo_sto=True)
    cfo_sto_lookup = _load_cdlc_cfo_sto_lookup(cdlc_h5)

    cov_run01 = _build_train_empirical_cov_bank(run01_h5, derotate_cfo_sto=False)
    cov_run02 = (
        _build_train_empirical_cov_bank(run02_h5, derotate_cfo_sto=False)
        if run02_h5.is_file()
        else cov_run01
    )

    # 1) ID Test (CDL-C + CFO/STO)
    print("\n[Stage 3.1] Evaluating ID Test (CDL-C, CFO ±150 Hz, STO ±6)...")
    id_estimators: dict[str, EstimatorFn] = {
        **dl_estimators,
        CLS_LS: ls_est,
        CLS_ORACLE: _make_emp_oracle_estimator(cov_cdlc, cfo_sto_lookup=cfo_sto_lookup),
    }
    trials_id, _ = evaluate_synthetic(id_test_samples, id_estimators, eval_bler=False)
    agg_id = _aggregate_nmse_by_estimator(trials_id)

    # 2) OOD-1 (Wide 10-Profile Clean)
    print("\n[Stage 3.2] Evaluating OOD-1 (run_01 Wide 10-Profile Clean)...")
    ood1_samples = _load_test_samples(run01_h5, max_test_samples=args.max_test_samples)
    ood1_estimators: dict[str, EstimatorFn] = {
        **dl_estimators,
        CLS_LS: ls_est,
        CLS_ORACLE: _make_emp_oracle_estimator(cov_run01),
    }
    trials_ood1, _ = evaluate_synthetic(ood1_samples, ood1_estimators, eval_bler=False)
    agg_ood1 = _aggregate_nmse_by_estimator(trials_ood1)

    # 3) OOD-2 (High-Speed Vehicular 120 km/h)
    print("\n[Stage 3.3] Evaluating OOD-2 (Vehicular 120 km/h, 388.89 Hz)...")
    ood2_samples = _load_test_samples(run02_veh_h5, max_test_samples=args.max_test_samples)
    ood2_estimators: dict[str, EstimatorFn] = {
        **dl_estimators,
        CLS_LS: ls_est,
        CLS_ORACLE: _make_emp_oracle_estimator(cov_run02),
    }
    trials_ood2, _ = evaluate_synthetic(ood2_samples, ood2_estimators, eval_bler=False)
    agg_ood2 = _aggregate_nmse_by_estimator(trials_ood2)

    # 4) OOD-3 (Strong RF Dump-Like)
    print("\n[Stage 3.4] Evaluating OOD-3 (Dump-Like RF Impaired)...")
    _, build_dump_like_samples = _import_dump_aware()
    ood3_samples = build_dump_like_samples(ood1_samples, seed=int(args.seed))
    dump_like_lookup = _build_dump_like_oracle_lookup(ood1_samples, ood3_samples)
    ood3_estimators: dict[str, EstimatorFn] = {
        **dl_estimators,
        CLS_LS: ls_est,
        CLS_ORACLE: _make_emp_oracle_estimator(cov_run01, dump_like_lookup=dump_like_lookup),
    }
    trials_ood3, _ = evaluate_synthetic(ood3_samples, ood3_estimators, eval_bler=False)
    agg_ood3 = _aggregate_nmse_by_estimator(trials_ood3)

    # 5) Real NRdump 26-window DD-NMSE
    print("\n[Stage 3.5] Evaluating Real NRdump 26-Window DD-NMSE...")
    nrdump_estimators: dict[str, EstimatorFn] = {
        **dl_estimators,
        CLS_LS: ls_est,
    }
    dd_res = evaluate_nrdump_dd_nmse(
        estimators=nrdump_estimators,
        nrdump_root=nrdump_root,
        max_captures=args.max_nrdump_captures,
    )
    dd_summary = dd_res.get("summary", {})
    dd_by_op = dd_res.get("by_operator", {})

    # ------------------------------------------------------------------
    # Stage 4: Build Summary Rows, Save CSVs, Report & 4 Figures
    # ------------------------------------------------------------------
    all_est_order: list[tuple[str, str, str]] = [
        ("cdlc_ce_vit", "CE-ViT (CDL-C)", best_input_repr),
        ("cdlc_patch_mixer_posO", "PatchMixer pos_O (CDL-C)", best_input_repr),
        ("cdlc_patch_mixer_posX", "PatchMixer pos_X (CDL-C)", best_input_repr),
        (CLS_LS, CLS_LS, "398 RE"),
        (CLS_ORACLE, CLS_ORACLE, "398 RE"),
    ]
    summary_rows: list[dict[str, Any]] = []
    for est_key, disp, repr_tag in all_est_order:
        prof = dl_profiles.get(est_key, {})
        id_pbch = float(agg_id[est_key]["NMSE_PBCH_dB"])
        ood1_pbch = float(agg_ood1[est_key]["NMSE_PBCH_dB"])
        ood2_pbch = float(agg_ood2[est_key]["NMSE_PBCH_dB"])
        ood3_pbch = float(agg_ood3[est_key]["NMSE_PBCH_dB"])
        dd_rec = dd_summary.get(est_key, {})
        op_map = dd_by_op.get(est_key, {})
        summary_rows.append(
            {
                "estimator": est_key,
                "display_name": disp,
                "input_repr": repr_tag,
                "params": prof.get("params", ""),
                "mflops": (float(prof["flops"]) / 1e6) if "flops" in prof else "",
                "cpu_latency_ms": prof.get("cpu_latency_ms", ""),
                "gpu_latency_ms": prof.get("gpu_latency_ms", ""),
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
                "LGU_DD_NMSE_dB": op_map.get("LGU", {}).get("mean_dd_nmse_db", float("nan")),
                "LGU_EVM_Pct": op_map.get("LGU", {}).get("mean_evm_pct", float("nan")),
                "SKT_DD_NMSE_dB": op_map.get("SKT", {}).get("mean_dd_nmse_db", float("nan")),
                "SKT_EVM_Pct": op_map.get("SKT", {}).get("mean_evm_pct", float("nan")),
                "KT_DD_NMSE_dB": op_map.get("KT", {}).get("mean_dd_nmse_db", float("nan")),
                "KT_EVM_Pct": op_map.get("KT", {}).get("mean_evm_pct", float("nan")),
            }
        )

    _write_pilot_ablation_csv(ablation_rows, summary_dir / "run06_pilot_ablation.csv")
    _write_summary_csv(summary_rows, summary_dir / "run06_summary.csv")
    _write_nrdump_dd_csv(dd_res, summary_dir / "run06_nrdump_dd_nmse.csv")
    _write_report_md(ablation_rows, summary_rows, best_input_repr, summary_dir / "run06_report.md")

    _plot_pilot_repr_ablation(
        ablation_rows,
        s1_trials_by_repr,
        summary_dir / "fig_run06_pilot_repr_ablation.png",
    )
    _plot_id_ood_nmse_vs_snr(
        [
            ("ID: CDL-C (50~120 ns, CFO ±150 Hz, STO ±6)", trials_id),
            ("OOD-1: Wide 10-Profile Clean (TDL/CDL A~E)", trials_ood1),
            ("OOD-2: High-Speed Vehicular 120 km/h (388.89 Hz)", trials_ood2),
            ("OOD-3: Strong RF Dump-Like (Impaired)", trials_ood3),
        ],
        summary_dir / "fig_run06_id_ood_nmse_vs_snr.png",
    )
    _plot_id_vs_ood_bar(
        {"ID": agg_id, "OOD1": agg_ood1, "OOD2": agg_ood2, "OOD3": agg_ood3},
        summary_dir / "fig_run06_id_vs_ood_bar.png",
    )
    _plot_nrdump_dd_nmse(dd_res, summary_dir / "fig_run06_nrdump_dd_nmse.png")

    print(
        f"\n[Complete] run_06_cdlc_ood finished in {time.perf_counter() - t_pipeline:.1f}s "
        f"-> {summary_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
