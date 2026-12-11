"""3GPP 3.5 GHz 144-RE DL Channel Estimation Benchmark (MLP-Mixer vs Blind ViT vs Token CE-ViT).

End-to-end training, complexity profiling, Test Split evaluation, controlled 3GPP
parametric sweeps, and publication-quality overlay plots against verified classical
baselines (``LS + 1D Freq Interp`` and ``Genie-Aligned Empirical Oracle``).

Confirmed Design (``configs/benchmark_3gpp_3p5g_144re.json``):
  - Dataset: ``results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5`` (20,000 samples,
    ``rf_impairments_baked=True``, Train 16k / Val 2k / Test 2k, zero leakage).
  - Pilot mode: ``dmrs_only`` (144 PBCH DM-RS REs).
  - Input representation: pure 576-RE PBCH+DM-RS ``LS + 1D Freq Linear Interp``
    (``I/Q`` 2 channels, ``rms_only`` normalization, exact 3,456 LS FLOPs).
  - Tokenization: PBCH 48-RB tokens only (``S = 48``, ``patch_size=(12, 1)``,
    I/O shape ``[B, 2, 576, 1]``, zero wasted compute on the 32 non-PBCH RBs).
  - Models:
      1. ``MLP-Mixer (L=1, C=64, drop=0.0)`` (49,096 params)
      2. ``ViT (Blind, L=1, d=128)``         (144,920 params)
      3. ``CE-ViT (Token, L=1, d=128)``      (146,264 params)
  - Loss: Standard 576-RE PBCH+DM-RS MSE (``F.mse_loss`` on ``[B, 2, 576, 1]``).
  - Training: ``seed=42``, ``AdamW(lr=1e-3, wd=1e-4)``, 10-epoch linear warmup +
    ``CosineAnnealingLR(eta_min=1e-6)``, ``grad_clip=1.0``, ``batch_size=256``,
    ``300 epochs``, best validation checkpoint (``val_mean_nmse_576_db``).
  - Evaluation: Test Split (N=2,000) + 3GPP sweeps (``MSE vs SNR``,
    ``MSE vs Delay Spread at SNR=0 dB``, ``MSE vs Max Doppler at SNR=0 dB``) +
    exact ``Params``, ``MFLOPs`` (incl. LS preproc & attention ``QK^T``/``Attn@V``),
    and ``GPU ms/SSB`` (``CPU ms/SSB`` omitted per specification).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.generate_data import make_3gpp_tx_grid_fn
from scripts.train_kd import resolve_device, set_seed
from scripts.verify_classical_baselines_3gpp import (
    _build_td_generator,
    _format_snr_label,
    _get_or_build_oracle_cov,
    _sample_fixed_operating_params,
)
from src.baselines.complexity import estimate_classical_flops
from src.baselines.lmmse import (
    compute_empirical_covariance,
    derotate_channel_grids,
    estimate_lmmse_empirical_oracle,
)
from src.baselines.ls import estimate_ls_interp
from src.data.dataset import SSBChannelDataset, verify_no_data_leakage
from src.data.td_channel import (
    SPEED_OF_LIGHT_MPS,
    TDRealizationParams,
    kmh_to_mps,
    speed_mps_to_doppler_hz,
)
from src.eval.metrics import (
    nmse_pbch,
    nmse_pbch_dmrs_576,
    pbch_evm_percent,
    profile_model_complexity,
)
from src.features.pilots import (
    PBCH_DMRS_NUM_RE,
    build_pbch_576_ls_1d_interp_features,
    extract_pbch_576_from_grid,
    scatter_pbch_576_to_grid,
)
from src.models.factory import build_model, count_parameters
from src.standard.sequences import pbch_indices

_EPS: float = 1e-12
PILOT_MODE: str = "dmrs_only"
IN_CHANNELS: int = 2
IO_SHAPE_SINGLE: Tuple[int, int, int, int] = (1, IN_CHANNELS, PBCH_DMRS_NUM_RE, 1)


@dataclass(frozen=True)
class DLModelSpec:
    run_name: str
    method_key: str
    display_label: str
    short_label: str
    model_name: str
    use_channel_tokens: bool
    model_kwargs: Dict[str, Any]


DL_MODEL_SPECS: Tuple[DLModelSpec, ...] = (
    DLModelSpec(
        run_name="mlp_mixer_l1_s48",
        method_key="mlp_mixer_l1_s48",
        display_label="MLP-Mixer (L=1, C=64, drop=0.0)",
        short_label="MLP-Mixer (L=1)",
        model_name="mlp_mixer",
        use_channel_tokens=False,
        model_kwargs={
            "in_channels": 2,
            "grid_freq": PBCH_DMRS_NUM_RE,
            "grid_time": 1,
            "patch_size": (12, 1),
            "d_model": 64,
            "num_layers": 1,
            "token_mlp_dim": 128,
            "channel_mlp_dim": 256,
            "dropout": 0.0,
        },
    ),
    DLModelSpec(
        run_name="vit_blind_l1_s48",
        method_key="vit_blind_l1_s48",
        display_label="ViT (Blind, L=1, d=128)",
        short_label="ViT (Blind)",
        model_name="ce_vit",
        use_channel_tokens=False,
        model_kwargs={
            "in_channels": 2,
            "grid_freq": PBCH_DMRS_NUM_RE,
            "grid_time": 1,
            "patch_size": (12, 1),
            "d_model": 128,
            "num_heads": 4,
            "num_layers": 1,
            "mlp_ratio": 2.0,
            "use_channel_tokens": False,
            "output_mode": "full",
            "use_cls_token": False,
            "num_registers": 0,
        },
    ),
    DLModelSpec(
        run_name="ce_vit_token_l1_s48",
        method_key="ce_vit_token_l1_s48",
        display_label="CE-ViT (Token, L=1, d=128)",
        short_label="CE-ViT (Token)",
        model_name="ce_vit",
        use_channel_tokens=True,
        model_kwargs={
            "in_channels": 2,
            "grid_freq": PBCH_DMRS_NUM_RE,
            "grid_time": 1,
            "patch_size": (12, 1),
            "d_model": 128,
            "num_heads": 4,
            "num_layers": 1,
            "mlp_ratio": 2.0,
            "use_channel_tokens": True,
            "output_mode": "full",
            "use_cls_token": False,
            "num_registers": 0,
        },
    ),
)

ALL_METHODS: Tuple[Tuple[str, str], ...] = (
    ("ls_interp", "LS + 1D Freq Interp"),
    ("mlp_mixer_l1_s48", "MLP-Mixer (L=1, C=64, drop=0.0)"),
    ("vit_blind_l1_s48", "ViT (Blind, L=1, d=128)"),
    ("ce_vit_token_l1_s48", "CE-ViT (Token, L=1, d=128)"),
    ("empirical_oracle_lmmse", "Genie-Aligned Empirical Oracle"),
)

METHOD_STYLE: Dict[str, Dict[str, Any]] = {
    "ls_interp": {"color": "#7f7f7f", "marker": "x", "linestyle": "--", "linewidth": 1.8},
    "mlp_mixer_l1_s48": {"color": "#d62728", "marker": "o", "linestyle": "-", "linewidth": 2.1},
    "vit_blind_l1_s48": {"color": "#1f77b4", "marker": "s", "linestyle": "-", "linewidth": 2.1},
    "ce_vit_token_l1_s48": {"color": "#ff7f0e", "marker": "D", "linestyle": "-", "linewidth": 2.1},
    "empirical_oracle_lmmse": {"color": "#2ca02c", "marker": "^", "linestyle": "-.", "linewidth": 1.9},
}


# ---------------------------------------------------------------------------
# I/O & Metric Helpers
# ---------------------------------------------------------------------------


def _decode_str_array(arr: np.ndarray) -> np.ndarray:
    return np.array(
        [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in arr],
        dtype=object,
    )


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _write_json_strict(path: Path, payload: Any) -> None:
    """Write strict RFC 8259 JSON (``allow_nan=False``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_for_json(payload)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, allow_nan=False)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _compute_pbch_evm_from_grid(
    rx_grid: np.ndarray,
    h_est_grid: np.ndarray,
    pci: int,
    noise_var: float,
) -> float:
    k_pbch, l_pbch = pbch_indices(int(pci))
    y_pbch = rx_grid[k_pbch, l_pbch]
    h_pbch = h_est_grid[k_pbch, l_pbch]
    nv = max(float(noise_var), _EPS)
    eq = (np.conj(h_pbch) * y_pbch) / (np.abs(h_pbch) ** 2 + nv)
    return float(pbch_evm_percent(eq))


def _compute_per_sample_metrics(
    h_est_576: np.ndarray,
    h_true_grid: np.ndarray,
    rx_grid: np.ndarray,
    pci: int,
    noise_var: float,
) -> Dict[str, float]:
    """Compute exact 576-RE MSE/NMSE, 432-RE PBCH NMSE, and QPSK EVM (%) for one SSB."""
    h_est_grid = scatter_pbch_576_to_grid(h_est_576).astype(np.complex128, copy=False)
    h_true_576 = extract_pbch_576_from_grid(h_true_grid).astype(np.complex128, copy=False)
    h_est_576_c = np.asarray(h_est_576, dtype=np.complex128).reshape(PBCH_DMRS_NUM_RE)

    mse_576_lin = float(np.mean(np.abs(h_est_576_c - h_true_576) ** 2))
    nmse_576_lin, nmse_576_db = nmse_pbch_dmrs_576(h_est_grid, h_true_grid)
    _, nmse_pbch_432_db = nmse_pbch(h_est_grid, h_true_grid, pci=int(pci))
    evm_pct = _compute_pbch_evm_from_grid(rx_grid, h_est_grid, pci=int(pci), noise_var=noise_var)
    return {
        "mse_576_lin": mse_576_lin,
        "nmse_576_lin": float(nmse_576_lin),
        "nmse_576_db": float(nmse_576_db),
        "nmse_pbch_432_db": float(nmse_pbch_432_db),
        "evm_pct": evm_pct,
    }


def _aggregate_records(recs: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    """Aggregate per-sample metric dicts identically to ``verify_classical_baselines_3gpp.py``."""
    if not recs:
        return {}
    mean_mse_576_lin = float(np.mean([r["mse_576_lin"] for r in recs]))
    mean_nmse_576_lin = float(np.mean([r["nmse_576_lin"] for r in recs]))
    mean_nmse_576_db = float(np.mean([r["nmse_576_db"] for r in recs]))
    lin_mean_nmse_576_db = 10.0 * math.log10(max(mean_nmse_576_lin, _EPS))
    mean_nmse_pbch_432_db = float(np.mean([r["nmse_pbch_432_db"] for r in recs]))
    mean_evm_pct = float(np.mean([r["evm_pct"] for r in recs]))
    return {
        "n_samples": float(len(recs)),
        "mean_mse_576_lin": mean_mse_576_lin,
        "mean_nmse_576_db": mean_nmse_576_db,
        "lin_mean_nmse_576_db": lin_mean_nmse_576_db,
        "mean_nmse_pbch_432_db": mean_nmse_pbch_432_db,
        "mean_evm_pct": mean_evm_pct,
    }


def _attach_relative_deltas(methods_dict: Dict[str, Dict[str, float]]) -> None:
    """Attach ``delta_vs_oracle_db`` and ``gain_vs_ls_db`` to each method dict in place."""
    oracle_db = methods_dict.get("empirical_oracle_lmmse", {}).get("mean_nmse_576_db", float("nan"))
    ls_db = methods_dict.get("ls_interp", {}).get("mean_nmse_576_db", float("nan"))
    for entry in methods_dict.values():
        if not entry:
            continue
        m_db = entry["mean_nmse_576_db"]
        entry["delta_vs_oracle_db"] = m_db - oracle_db if math.isfinite(oracle_db) else float("nan")
        entry["gain_vs_ls_db"] = ls_db - m_db if math.isfinite(ls_db) else float("nan")


# ---------------------------------------------------------------------------
# Stage 0: Zero-Leakage Pure 576-RE Feature Tensor Loading
# ---------------------------------------------------------------------------


def load_split_576_tensors(
    dataset_path: Path,
    split: str,
    *,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Load HDF5 split with ``rf_impairments_baked=True`` and build pure 576-RE tensors."""
    with h5py.File(dataset_path, "r") as h5f:
        rf_baked = bool(h5f.attrs.get("rf_impairments_baked", False))
        if not rf_baked:
            raise ValueError(
                f"Expected rf_impairments_baked=True on {dataset_path}, got {rf_baked!r}."
            )
        n_fft = int(h5f.attrs.get("n_fft", 1024))
        n_cp = int(h5f.attrs.get("n_cp", 72))
        fs_hz = float(h5f.attrs.get("fs_hz", 30.72e6))
        fc_hz = float(h5f.attrs.get("carrier_frequency_hz", 3.5e9))

        all_splits = _decode_str_array(h5f["split"][:])
        all_ids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
        verify_no_data_leakage(all_ids, all_splits)

        split_idx = np.flatnonzero(all_splits == split)
        if max_samples is not None:
            split_idx = split_idx[: min(int(max_samples), len(split_idx))]

        has_speed = "ue_speed_kmh" in h5f
        ue_speed_kmh = (
            np.asarray(h5f["ue_speed_kmh"][split_idx], dtype=np.float32)
            if has_speed
            else None
        )

    with SSBChannelDataset(
        hdf5_path=dataset_path,
        split=split,
        mode="single_ssb",
        burst_index=0,
        load_in_memory=True,
        apply_rf_impairment=False,
    ) as ds:
        n = len(ds) if max_samples is None else min(int(max_samples), len(ds))
        x_arr = np.empty((n, IN_CHANNELS, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
        y_arr = np.empty((n, IN_CHANNELS, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
        h_true_576 = np.empty((n, PBCH_DMRS_NUM_RE), dtype=np.complex128)
        h_true_grid = np.empty((n, 240, 4), dtype=np.complex64)
        rx_grid = np.empty((n, 240, 4), dtype=np.complex64)
        scales = np.empty((n,), dtype=np.float32)
        pcis = np.empty((n,), dtype=np.int64)
        ssb_indices = np.empty((n,), dtype=np.int64)
        raw_params = np.empty((n, 3), dtype=np.float32)  # [snr_db, doppler_hz, delay_spread_ns]
        nv_true = np.empty((n,), dtype=np.float32)
        cfo_hz = np.empty((n,), dtype=np.float32)
        sto_samples = np.empty((n,), dtype=np.float32)
        realization_ids = np.empty((n,), dtype=np.int64)
        channel_models: List[str] = []

        for idx in range(n):
            item = ds[idx]
            rx_np = item["rx"].numpy()
            ht_np = item["h_true"].numpy()
            pci = int(item["pci"])
            ssb_idx = int(item["ssb_index"])

            feat = build_pbch_576_ls_1d_interp_features(
                rx_grid=rx_np,
                pci=pci,
                ssb_index=ssb_idx,
                h_true=ht_np,
                norm_mode="rms_only",
            )
            x_arr[idx] = feat["x"]
            y_arr[idx] = feat["y"]
            h_true_576[idx] = extract_pbch_576_from_grid(ht_np).astype(np.complex128)
            h_true_grid[idx] = ht_np
            rx_grid[idx] = rx_np
            scales[idx] = float(feat["scale"])
            pcis[idx] = pci
            ssb_indices[idx] = ssb_idx
            raw_params[idx, 0] = float(item["snr_db"])
            raw_params[idx, 1] = float(item["doppler_hz"])
            raw_params[idx, 2] = float(item["delay_spread_ns"])
            nv_true[idx] = float(item["nv_true"])
            cfo_hz[idx] = float(item.get("cfo_hz", 0.0))
            sto_samples[idx] = float(item.get("sto_samples", 0.0))
            realization_ids[idx] = int(item["realization_id"])
            channel_models.append(str(item["channel_model"]))

    if ue_speed_kmh is None:
        ue_speed_kmh = (raw_params[:, 1] * (SPEED_OF_LIGHT_MPS / fc_hz) * 3.6).astype(np.float32)

    return {
        "x": torch.from_numpy(x_arr),
        "y": torch.from_numpy(y_arr),
        "h_true_576": h_true_576,
        "h_true_grid": h_true_grid,
        "rx_grid": rx_grid,
        "scales": scales,
        "pcis": pcis,
        "ssb_indices": ssb_indices,
        "raw_params": raw_params,
        "nv_true": nv_true,
        "ue_speed_kmh": ue_speed_kmh,
        "cfo_hz": cfo_hz,
        "sto_samples": sto_samples,
        "realization_ids": realization_ids,
        "channel_models": np.array(channel_models, dtype=object),
        "n_fft": n_fft,
        "n_cp": n_cp,
        "fs_hz": fs_hz,
    }


def compute_train_zscore_stats(train_raw_params: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit Z-score standardization strictly on the Train split (zero leakage)."""
    mean = np.mean(train_raw_params, axis=0).astype(np.float32)
    std = np.maximum(np.std(train_raw_params, axis=0), 1e-6).astype(np.float32)
    return mean, std


def standardize_params(
    raw_params: np.ndarray,
    param_mean: np.ndarray,
    param_std: np.ndarray,
) -> torch.Tensor:
    z = (np.asarray(raw_params, dtype=np.float32) - param_mean[None, :]) / param_std[None, :]
    return torch.from_numpy(z.astype(np.float32, copy=False))


# ---------------------------------------------------------------------------
# Stage 1: Model Training & Validation
# ---------------------------------------------------------------------------


def _eval_validation_epoch(
    model: torch.nn.Module,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    val_params_z: torch.Tensor,
    val_h_true_576: np.ndarray,
    val_h_true_grid: np.ndarray,
    val_scales: np.ndarray,
    val_pcis: np.ndarray,
    *,
    use_channel_tokens: bool,
    device: torch.device,
    batch_size: int = 512,
    compute_pbch_432: bool = False,
) -> Dict[str, float]:
    """Evaluate normalized 576-RE MSE loss and restored 576-RE (and optional 432-RE) NMSE."""
    model.eval()
    preds: List[np.ndarray] = []
    val_loss_sum = 0.0
    n_total = 0

    with torch.no_grad():
        for start in range(0, val_x.shape[0], batch_size):
            xb = val_x[start : start + batch_size].to(device, non_blocking=True)
            yb = val_y[start : start + batch_size].to(device, non_blocking=True)
            if use_channel_tokens:
                pb = val_params_z[start : start + batch_size].to(device, non_blocking=True)
                out = model(xb, channel_params=pb)
            else:
                out = model(xb)
            bs = xb.shape[0]
            val_loss_sum += float(F.mse_loss(out, yb).item()) * bs
            n_total += bs
            preds.append(out.detach().cpu().numpy())

    pred_np = np.concatenate(preds, axis=0)  # [N, 2, 576, 1]
    pred_c = (
        pred_np[:, 0, :, 0].astype(np.float64) + 1j * pred_np[:, 1, :, 0].astype(np.float64)
    ) * val_scales[:, None].astype(np.float64)

    err_pow = np.sum(np.abs(pred_c - val_h_true_576) ** 2, axis=1)
    ref_pow = np.sum(np.abs(val_h_true_576) ** 2, axis=1)
    nmse_576_lin = err_pow / np.maximum(ref_pow, _EPS)
    nmse_576_db = 10.0 * np.log10(np.maximum(nmse_576_lin, _EPS))

    out_metrics: Dict[str, float] = {
        "val_loss": val_loss_sum / max(n_total, 1),
        "val_mean_nmse_576_db": float(np.mean(nmse_576_db)),
        "val_lin_nmse_576_db": float(10.0 * math.log10(max(float(np.mean(nmse_576_lin)), _EPS))),
    }

    if compute_pbch_432:
        pbch_dbs: List[float] = []
        for i in range(pred_c.shape[0]):
            g = scatter_pbch_576_to_grid(pred_c[i])
            _, db432 = nmse_pbch(g, val_h_true_grid[i], pci=int(val_pcis[i]))
            pbch_dbs.append(db432)
        out_metrics["val_mean_nmse_pbch_432_db"] = float(np.mean(pbch_dbs))

    return out_metrics


def train_single_model(
    spec: DLModelSpec,
    *,
    train_data: Mapping[str, Any],
    val_data: Mapping[str, Any],
    train_params_z: torch.Tensor,
    val_params_z: torch.Tensor,
    param_mean: np.ndarray,
    param_std: np.ndarray,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    resume: bool,
    lr: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.999),
    weight_decay: float = 1e-4,
    warmup_epochs: int = 10,
    eta_min: float = 1e-6,
    grad_clip_norm: float = 1.0,
) -> Path:
    """Train one 48-RB DL channel estimator with AdamW + Warmup Cosine and best val ckpt."""
    run_dir = out_dir / spec.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"
    hist_path = run_dir / "history.csv"
    meta_path = run_dir / "train_meta.json"

    if resume and ckpt_path.is_file() and hist_path.is_file():
        print(f"[Stage 1][Resume] Reusing existing {ckpt_path}")
        return ckpt_path

    set_seed(seed)
    model = build_model(spec.model_name, **spec.model_kwargs).to(device)
    n_params = count_parameters(model)
    print(
        f"\n[Stage 1] Training {spec.display_label} | params={n_params:,} | "
        f"S=48 (576 RE) | epochs={epochs} | bs={batch_size} | seed={seed} | device={device}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(lr), betas=betas, weight_decay=float(weight_decay)
    )
    eff_warmup = int(warmup_epochs) if epochs >= int(warmup_epochs) else max(1, epochs // 2)
    if eff_warmup > 0 and epochs > eff_warmup:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=eff_warmup
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - eff_warmup, eta_min=float(eta_min)
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[eff_warmup]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=float(eta_min)
        )

    train_x_dev = train_data["x"].to(device)
    train_y_dev = train_data["y"].to(device)
    train_p_dev = train_params_z.to(device)
    loader = DataLoader(
        TensorDataset(train_x_dev, train_y_dev, train_p_dev),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    best_val_nmse_576_db = float("inf")
    best_epoch = -1
    history_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_samples = 0
        for xb, yb, pb in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, channel_params=pb) if spec.use_channel_tokens else model(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            optimizer.step()
            bs_cur = int(xb.shape[0])
            loss_sum += float(loss.detach().item()) * bs_cur
            n_samples += bs_cur

        lr_cur = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = loss_sum / max(1, n_samples)

        val_m = _eval_validation_epoch(
            model,
            val_data["x"],
            val_data["y"],
            val_params_z,
            val_data["h_true_576"],
            val_data["h_true_grid"],
            val_data["scales"],
            val_data["pcis"],
            use_channel_tokens=spec.use_channel_tokens,
            device=device,
            compute_pbch_432=(ep == 1 or ep == epochs),
        )
        val_576_db = val_m["val_mean_nmse_576_db"]
        val_lin_db = val_m["val_lin_nmse_576_db"]
        val_loss = val_m["val_loss"]

        history_rows.append(
            {
                "epoch": ep,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mean_nmse_576_db": val_576_db,
                "val_lin_nmse_576_db": val_lin_db,
                "lr": lr_cur,
            }
        )

        if val_576_db < best_val_nmse_576_db:
            best_val_nmse_576_db = val_576_db
            best_epoch = ep
            torch.save(
                {
                    "run_name": spec.run_name,
                    "method_key": spec.method_key,
                    "display_label": spec.display_label,
                    "model_name": spec.model_name,
                    "model_kwargs": spec.model_kwargs,
                    "use_channel_tokens": spec.use_channel_tokens,
                    "pilot_mode": PILOT_MODE,
                    "norm_mode": "rms_only",
                    "token_layout": "pbch_48rb_only",
                    "param_mean": param_mean.tolist(),
                    "param_std": param_std.tolist(),
                    "seed": int(seed),
                    "epoch": ep,
                    "best_val_mean_nmse_576_db": best_val_nmse_576_db,
                    "best_val_lin_nmse_576_db": val_lin_db,
                    "best_val_loss": val_loss,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

        if ep == 1 or ep % 50 == 0 or ep == epochs:
            print(
                f"  [{spec.run_name}] ep {ep:3d}/{epochs} | train_mse={train_loss:.6f} | "
                f"val_mse={val_loss:.6f} | val_576={val_576_db:+.3f} dB | "
                f"best={best_val_nmse_576_db:+.3f} dB (ep {best_epoch}) | "
                f"lr={lr_cur:.2e} | {time.perf_counter() - t0:.1f}s"
            )

    train_elapsed_s = time.perf_counter() - t0
    _write_csv(
        hist_path,
        history_rows,
        ["epoch", "train_loss", "val_loss", "val_mean_nmse_576_db", "val_lin_nmse_576_db", "lr"],
    )
    _write_json_strict(
        meta_path,
        {
            "run_name": spec.run_name,
            "display_label": spec.display_label,
            "params": int(n_params),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "best_val_mean_nmse_576_db": float(best_val_nmse_576_db),
            "train_elapsed_s": float(train_elapsed_s),
            "param_mean": param_mean.tolist(),
            "param_std": param_std.tolist(),
        },
    )
    return ckpt_path


def _load_model_from_ckpt(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def predict_dl_576(
    model: torch.nn.Module,
    ckpt: Mapping[str, Any],
    x_tensor: torch.Tensor,
    scales: np.ndarray,
    raw_params: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Run batched DL inference and restore complex 576-RE channel estimates ``[N, 576]``."""
    use_tokens = bool(ckpt.get("use_channel_tokens", False))
    params_z: Optional[torch.Tensor] = None
    if use_tokens:
        p_mean = np.asarray(ckpt["param_mean"], dtype=np.float32)
        p_std = np.asarray(ckpt["param_std"], dtype=np.float32)
        params_z = standardize_params(raw_params, p_mean, p_std)

    preds: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, x_tensor.shape[0], batch_size):
            xb = x_tensor[start : start + batch_size].to(device)
            if use_tokens and params_z is not None:
                pb = params_z[start : start + batch_size].to(device)
                out = model(xb, channel_params=pb)
            else:
                out = model(xb)
            preds.append(out.detach().cpu().numpy())

    pred_np = np.concatenate(preds, axis=0)  # [N, 2, 576, 1]
    scales_f64 = np.asarray(scales, dtype=np.float64)[:, None]
    return (
        pred_np[:, 0, :, 0].astype(np.float64) + 1j * pred_np[:, 1, :, 0].astype(np.float64)
    ) * scales_f64


# ---------------------------------------------------------------------------
# Stage 2: Exact Complexity Profiling (Params, MFLOPs incl. LS & Attn, GPU ms/SSB)
# ---------------------------------------------------------------------------


def profile_all_methods_complexity(
    output_dir: Path,
    *,
    device: torch.device,
    model_specs: Sequence[DLModelSpec] = DL_MODEL_SPECS,
    warmup: int = 50,
    runs: int = 300,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Compute exact Params, FLOPs/MFLOPs (incl. LS + Attention), and GPU ms/SSB (no CPU ms)."""
    ls_576 = estimate_classical_flops("ls_interp", pilot_mode=PILOT_MODE, n_out=PBCH_DMRS_NUM_RE)
    oracle_576 = estimate_classical_flops(
        "empirical_oracle_lmmse",
        pilot_mode=PILOT_MODE,
        n_out=PBCH_DMRS_NUM_RE,
        include_cholesky=True,
    )
    ls_preproc_flops = int(ls_576["total_flops"])  # 3,456 FLOPs

    rows: List[Dict[str, Any]] = [
        {
            "method_key": "ls_interp",
            "method": "LS + 1D Freq Interp",
            "params": 0,
            "nn_linear_flops": 0,
            "nn_attn_flops": 0,
            "nn_total_flops": 0,
            "ls_preproc_flops": ls_preproc_flops,
            "total_flops": ls_preproc_flops,
            "total_mflops": float(ls_preproc_flops / 1e6),
            "gpu_ms_per_ssb": "",
        },
        {
            "method_key": "empirical_oracle_lmmse",
            "method": "Genie-Aligned Empirical Oracle",
            "params": 0,
            "nn_linear_flops": 0,
            "nn_attn_flops": 0,
            "nn_total_flops": 0,
            "ls_preproc_flops": 0,
            "total_flops": int(oracle_576["total_flops"]),
            "total_mflops": float(oracle_576["mflops"]),
            "gpu_ms_per_ssb": "",
        },
    ]

    use_gpu = device.type == "cuda"
    prof_device = str(device) if use_gpu else "cpu"

    for spec in model_specs:
        model = build_model(spec.model_name, **spec.model_kwargs)
        fwd_kw = {"channel_params": torch.zeros(1, 3, dtype=torch.float32)} if spec.use_channel_tokens else None
        prof = profile_model_complexity(
            model,
            input_shape=IO_SHAPE_SINGLE,
            device=prof_device,
            warmup=warmup if use_gpu else 2,
            runs=runs if use_gpu else 5,
            forward_kwargs=fwd_kw,
        )
        nn_total_flops = int(prof["flops"])
        nn_attn_flops = int(prof["attn_flops"])
        nn_linear_flops = nn_total_flops - nn_attn_flops
        total_flops = nn_total_flops + ls_preproc_flops
        gpu_ms: Any = round(float(prof["latency_ms"]), 4) if use_gpu else ""
        rows.append(
            {
                "method_key": spec.method_key,
                "method": spec.display_label,
                "params": int(prof["params"]),
                "nn_linear_flops": nn_linear_flops,
                "nn_attn_flops": nn_attn_flops,
                "nn_total_flops": nn_total_flops,
                "ls_preproc_flops": ls_preproc_flops,
                "total_flops": total_flops,
                "total_mflops": float(total_flops / 1e6),
                "gpu_ms_per_ssb": gpu_ms,
            }
        )

    order_map = {mk: idx for idx, (mk, _) in enumerate(ALL_METHODS)}
    rows.sort(key=lambda r: order_map[r["method_key"]])

    fieldnames = [
        "method_key",
        "method",
        "params",
        "nn_linear_flops",
        "nn_attn_flops",
        "nn_total_flops",
        "ls_preproc_flops",
        "total_flops",
        "total_mflops",
        "gpu_ms_per_ssb",
    ]
    _write_csv(output_dir / "complexity_comparison.csv", rows, fieldnames)

    by_key = {r["method_key"]: r for r in rows}

    print("\n=== Stage 2: Exact Complexity Comparison (576 PBCH+DM-RS REs, GPU only) ===")
    hdr = (
        f"{'Method':<34} | {'Params':>9} | {'NN Lin FLOPs':>12} | "
        f"{'Attn FLOPs':>10} | {'LS Pre':>6} | {'Total MFLOPs':>12} | {'GPU ms/SSB':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        gpu_str = (
            f"{float(r['gpu_ms_per_ssb']):>10.4f}"
            if r["gpu_ms_per_ssb"] != "" and math.isfinite(float(r["gpu_ms_per_ssb"]))
            else f"{'N/A':>10}"
        )
        print(
            f"{r['method']:<34} | {r['params']:>9,d} | {r['nn_linear_flops']:>12,d} | "
            f"{r['nn_attn_flops']:>10,d} | {r['ls_preproc_flops']:>6,d} | "
            f"{r['total_mflops']:>12.4f} | {gpu_str}"
        )
    return rows, by_key


# ---------------------------------------------------------------------------
# Stage 3: Test Split Evaluation (N = 2,000) & Classical Baseline Alignment
# ---------------------------------------------------------------------------


def _build_train_oracle_cov_by_profile(dataset_path: Path) -> Dict[str, np.ndarray]:
    """Build Train-only per-profile Genie-Aligned covariance (fallback when baselines_dir absent)."""
    with h5py.File(dataset_path, "r") as f:
        n_fft = int(f.attrs.get("n_fft", 1024))
        n_cp = int(f.attrs.get("n_cp", 72))
        fs_hz = float(f.attrs.get("fs_hz", 30.72e6))
        split_arr = _decode_str_array(f["split"][:])
        model_arr = _decode_str_array(f["channel_model"][:])
        train_idx = np.flatnonzero(split_arr == "train")
        h_tr = f["h_true"][train_idx, 0, :, :]
        cfo_tr = f["cfo_hz"][train_idx] if "cfo_hz" in f else np.zeros(len(train_idx))
        sto_tr = f["sto_samples"][train_idx] if "sto_samples" in f else np.zeros(len(train_idx))
        m_tr = model_arr[train_idx]

    cov_by_profile: Dict[str, np.ndarray] = {}
    for prof in sorted(set(m_tr.tolist())):
        pm = m_tr == prof
        h_derot = derotate_channel_grids(
            h_tr[pm],
            cfo_hz=cfo_tr[pm],
            sto_samples=sto_tr[pm],
            n_fft=n_fft,
            n_cp=n_cp,
            fs_hz=fs_hz,
        )
        cov_by_profile[prof] = compute_empirical_covariance(h_derot)
    return cov_by_profile


def evaluate_test_split(
    dataset_path: Path,
    test_data: Mapping[str, Any],
    ckpt_paths: Mapping[str, Path],
    complexity_by_key: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    *,
    baselines_dir: Optional[Path],
    device: torch.device,
    model_specs: Sequence[DLModelSpec] = DL_MODEL_SPECS,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Evaluate all 3 DL models on Test Split and overlay verified classical baselines."""
    n_test = int(test_data["h_true_576"].shape[0])
    rx_all = test_data["rx_grid"]
    ht_grid_all = test_data["h_true_grid"]
    pcis = test_data["pcis"]
    ssb_indices = test_data["ssb_indices"]
    nv_all = test_data["nv_true"]
    snr_all = test_data["raw_params"][:, 0]
    ds_all = test_data["raw_params"][:, 2]
    speed_all = test_data["ue_speed_kmh"]
    cfo_all = test_data["cfo_hz"]
    sto_all = test_data["sto_samples"]
    models_all = test_data["channel_models"]

    per_sample: Dict[str, List[Dict[str, float]]] = {mk: [] for mk, _ in ALL_METHODS}

    # 1. DL predictions (batched GPU inference)
    for spec in model_specs:
        model, ckpt = _load_model_from_ckpt(ckpt_paths[spec.run_name], device=device)
        preds_576 = predict_dl_576(
            model,
            ckpt,
            test_data["x"],
            test_data["scales"],
            test_data["raw_params"],
            device=device,
        )
        for i in range(n_test):
            per_sample[spec.method_key].append(
                _compute_per_sample_metrics(
                    preds_576[i],
                    ht_grid_all[i],
                    rx_all[i],
                    pci=int(pcis[i]),
                    noise_var=float(nv_all[i]),
                )
            )

    # 2. Always compute LS locally (fast) to verify exact alignment with baselines_dir
    for i in range(n_test):
        h_ls = estimate_ls_interp(
            rx_all[i], pci=int(pcis[i]), ssb_index=int(ssb_indices[i]), pilot_mode=PILOT_MODE
        )
        per_sample["ls_interp"].append(
            _compute_per_sample_metrics(
                extract_pbch_576_from_grid(h_ls),
                ht_grid_all[i],
                rx_all[i],
                pci=int(pcis[i]),
                noise_var=float(nv_all[i]),
            )
        )

    # 3. Load verified classical baselines if matching N, otherwise compute Oracle locally
    ref_summary_path = (baselines_dir / "summary.json") if baselines_dir is not None else None
    loaded_ref_baselines = False
    ref_baselines_data: Optional[Dict[str, Any]] = None
    ls_alignment_diff_db: Optional[float] = None

    if ref_summary_path is not None and ref_summary_path.is_file():
        with ref_summary_path.open("r", encoding="utf-8") as fh:
            cand = json.load(fh)
        if int(cand.get("test_split_breakdowns", {}).get("n_test_samples", -1)) == n_test:
            ref_baselines_data = cand
            loaded_ref_baselines = True
            local_ls_db = float(np.mean([r["nmse_576_db"] for r in per_sample["ls_interp"]]))
            ref_ls_rows = [
                r for r in cand["test_split_summary"] if r["method_key"] == "ls_interp"
            ]
            if ref_ls_rows:
                ls_alignment_diff_db = abs(local_ls_db - float(ref_ls_rows[0]["mean_nmse_576_db"]))
                if ls_alignment_diff_db > 1e-4:
                    raise RuntimeError(
                        f"LS alignment mismatch vs {ref_summary_path}: "
                        f"local={local_ls_db:.6f} dB vs ref={ref_ls_rows[0]['mean_nmse_576_db']:.6f} dB"
                    )

    if not loaded_ref_baselines:
        cov_by_profile = _build_train_oracle_cov_by_profile(dataset_path)
        for i in range(n_test):
            prof = str(models_all[i])
            h_oracle = estimate_lmmse_empirical_oracle(
                rx_all[i],
                pci=int(pcis[i]),
                ssb_index=int(ssb_indices[i]),
                cov_full=cov_by_profile[prof],
                noise_var=float(nv_all[i]),
                pilot_mode=PILOT_MODE,
                cfo_hz=float(cfo_all[i]),
                sto_samples=float(sto_all[i]),
                n_fft=int(test_data["n_fft"]),
                n_cp=int(test_data["n_cp"]),
                fs_hz=float(test_data["fs_hz"]),
            )
            per_sample["empirical_oracle_lmmse"].append(
                _compute_per_sample_metrics(
                    extract_pbch_576_from_grid(h_oracle),
                    ht_grid_all[i],
                    rx_all[i],
                    pci=int(pcis[i]),
                    noise_var=float(nv_all[i]),
                )
            )

    # Assemble overall metrics
    overall_by_method: Dict[str, Dict[str, float]] = {}
    for mk, _ in ALL_METHODS:
        if mk == "empirical_oracle_lmmse" and loaded_ref_baselines and ref_baselines_data is not None:
            ref_o = [
                r for r in ref_baselines_data["test_split_summary"]
                if r["method_key"] == "empirical_oracle_lmmse"
            ][0]
            overall_by_method[mk] = {
                "n_samples": float(ref_o["n_samples"]),
                "mean_mse_576_lin": float(ref_o["mean_mse_576_lin"]),
                "mean_nmse_576_db": float(ref_o["mean_nmse_576_db"]),
                "lin_mean_nmse_576_db": float(ref_o["lin_mean_nmse_576_db"]),
                "mean_nmse_pbch_432_db": float(ref_o["mean_nmse_pbch_432_db"]),
                "mean_evm_pct": float(ref_o["mean_evm_pct"]),
            }
        else:
            overall_by_method[mk] = _aggregate_records(per_sample[mk])
    _attach_relative_deltas(overall_by_method)

    summary_rows: List[Dict[str, Any]] = []
    for mk, label in ALL_METHODS:
        m = overall_by_method[mk]
        c = complexity_by_key[mk]
        summary_rows.append(
            {
                "method_key": mk,
                "method": label,
                "n_samples": int(m["n_samples"]),
                "mean_nmse_576_db": m["mean_nmse_576_db"],
                "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                "gain_vs_ls_db": m["gain_vs_ls_db"],
                "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                "mean_mse_576_lin": m["mean_mse_576_lin"],
                "mean_nmse_pbch_432_db": m["mean_nmse_pbch_432_db"],
                "mean_evm_pct": m["mean_evm_pct"],
                "params": int(c["params"]),
                "total_mflops": float(c["total_mflops"]),
                "gpu_ms_per_ssb": c["gpu_ms_per_ssb"],
            }
        )

    _write_csv(output_dir / "test_split_summary.csv", summary_rows, list(summary_rows[0].keys()))

    # Breakdowns matching results/baselines_3gpp_3p5g/test_split_breakdowns.json
    def _compute_breakdown(
        group_name: str,
        masks: List[Tuple[str, np.ndarray]],
    ) -> Dict[str, Any]:
        bd: Dict[str, Any] = {}
        ref_group = (
            ref_baselines_data["test_split_breakdowns"].get(group_name, {})
            if (loaded_ref_baselines and ref_baselines_data is not None)
            else {}
        )
        for bin_label, bmask in masks:
            idx_list = np.flatnonzero(bmask)
            if len(idx_list) == 0:
                continue
            methods_agg: Dict[str, Dict[str, float]] = {}
            for mk, _ in ALL_METHODS:
                if mk == "empirical_oracle_lmmse" and bin_label in ref_group:
                    ref_m = ref_group[bin_label]["methods"]["empirical_oracle_lmmse"]
                    methods_agg[mk] = {
                        "n_samples": float(ref_m["n_samples"]),
                        "mean_mse_576_lin": float(ref_m["mean_mse_576_lin"]),
                        "mean_nmse_576_db": float(ref_m["mean_nmse_576_db"]),
                        "lin_mean_nmse_576_db": float(ref_m["lin_mean_nmse_576_db"]),
                        "mean_nmse_pbch_432_db": float(ref_m["mean_nmse_pbch_432_db"]),
                        "mean_evm_pct": float(ref_m["mean_evm_pct"]),
                    }
                else:
                    methods_agg[mk] = _aggregate_records([per_sample[mk][j] for j in idx_list])
            _attach_relative_deltas(methods_agg)
            bd[bin_label] = {
                "n_samples": int(len(idx_list)),
                "methods": methods_agg,
            }
        return bd

    snr_masks = [
        ("[-15,-10)", (snr_all >= -15.0) & (snr_all < -10.0)),
        ("[-10,-5)", (snr_all >= -10.0) & (snr_all < -5.0)),
        ("[-5,0)", (snr_all >= -5.0) & (snr_all < 0.0)),
        ("[0,5)", (snr_all >= 0.0) & (snr_all < 5.0)),
        ("[5,10]", (snr_all >= 5.0) & (snr_all <= 10.0)),
    ]
    ds_masks = [
        ("[50,100)", (ds_all >= 50.0) & (ds_all < 100.0)),
        ("[100,200)", (ds_all >= 100.0) & (ds_all < 200.0)),
        ("[200,300)", (ds_all >= 200.0) & (ds_all < 300.0)),
        ("[300,400]", (ds_all >= 300.0) & (ds_all <= 400.0)),
    ]
    speed_masks = [
        ("[0,10)", (speed_all >= 0.0) & (speed_all < 10.0)),
        ("[10,50)", (speed_all >= 10.0) & (speed_all < 50.0)),
        ("[50,150]", (speed_all >= 50.0) & (speed_all <= 150.0)),
    ]
    profile_masks = [(p, models_all == p) for p in ("CDL-C", "CDL-D")]
    sto_masks = [
        ("Early STO (<0)", sto_all < 0.0),
        ("Late STO (>=0)", sto_all >= 0.0),
    ]

    breakdowns: Dict[str, Any] = {
        "n_test_samples": int(n_test),
        "by_profile": _compute_breakdown("by_profile", profile_masks),
        "by_snr_db": _compute_breakdown("by_snr_db", snr_masks),
        "by_delay_spread_ns": _compute_breakdown("by_delay_spread_ns", ds_masks),
        "by_ue_speed_kmh": _compute_breakdown("by_ue_speed_kmh", speed_masks),
        "by_sto_sign": _compute_breakdown("by_sto_sign", sto_masks),
    }
    _write_json_strict(output_dir / "test_split_breakdowns.json", breakdowns)

    print(f"\n=== Stage 3: Test Split Evaluation (N={n_test}) ===")
    if ls_alignment_diff_db is not None:
        print(f"  [Alignment check] LS vs verified baselines_3gpp_3p5g diff = {ls_alignment_diff_db:.2e} dB")
    hdr = (
        f"{'Method':<34} | {'NMSE_576(dB)':>12} | {'vs LS(dB)':>9} | "
        f"{'dOracle(dB)':>11} | {'EVM(%)':>7} | {'MFLOPs':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in summary_rows:
        print(
            f"{r['method']:<34} | {r['mean_nmse_576_db']:>+12.3f} | "
            f"{r['gain_vs_ls_db']:>+9.3f} | {r['delta_vs_oracle_db']:>+11.3f} | "
            f"{r['mean_evm_pct']:>7.2f} | {r['total_mflops']:>8.4f}"
        )

    alignment_meta = {
        "loaded_ref_baselines": loaded_ref_baselines,
        "ls_alignment_diff_db": ls_alignment_diff_db,
    }
    return summary_rows, breakdowns, alignment_meta


# ---------------------------------------------------------------------------
# Stage 4: Controlled 3GPP 3.5 GHz Parametric Sweeps (DL + Classical Overlay)
# ---------------------------------------------------------------------------


def _eval_dl_and_ls_on_sweep_chunk(
    chunk: Sequence[Any],
    loaded_models: Mapping[str, Tuple[torch.nn.Module, Dict[str, Any]]],
    device: torch.device,
    model_specs: Sequence[DLModelSpec] = DL_MODEL_SPECS,
) -> Dict[str, Dict[str, float]]:
    """Evaluate all 3 DL models + LS verification on a sweep chunk of TDRealizationSamples."""
    n = len(chunk)
    x_arr = np.empty((n, IN_CHANNELS, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
    scales = np.empty((n,), dtype=np.float32)
    raw_params = np.empty((n, 3), dtype=np.float32)
    ls_recs: List[Dict[str, float]] = []

    for i, s in enumerate(chunk):
        p = s.params
        rx_g = s.rx[0]
        ht_g = s.h_true[0]
        feat = build_pbch_576_ls_1d_interp_features(
            rx_grid=rx_g, pci=p.pci, ssb_index=p.ssb_index, h_true=None, norm_mode="rms_only"
        )
        x_arr[i] = feat["x"]
        scales[i] = float(feat["scale"])
        raw_params[i, 0] = float(p.snr_db)
        raw_params[i, 1] = float(p.doppler_hz)
        raw_params[i, 2] = float(p.delay_spread_ns)
        ls_recs.append(
            _compute_per_sample_metrics(
                feat["h_interp_576"], ht_g, rx_g, pci=p.pci, noise_var=float(s.nv_true)
            )
        )

    x_tensor = torch.from_numpy(x_arr)
    out: Dict[str, Dict[str, float]] = {"ls_interp": _aggregate_records(ls_recs)}

    for spec in model_specs:
        model, ckpt = loaded_models[spec.run_name]
        preds_576 = predict_dl_576(model, ckpt, x_tensor, scales, raw_params, device=device)
        recs = [
            _compute_per_sample_metrics(
                preds_576[i],
                chunk[i].h_true[0],
                chunk[i].rx[0],
                pci=chunk[i].params.pci,
                noise_var=float(chunk[i].nv_true),
            )
            for i in range(n)
        ]
        out[spec.method_key] = _aggregate_records(recs)
    return out


def _sync_cal_gen_rng_state(
    seen_keys: set[Tuple[str, float, float]],
    channel_model: str,
    delay_spread_ns: float,
    ue_speed_kmh: float,
    cal_trials: int,
    base_seed: int,
    batch_size: int,
    device: str,
) -> None:
    """Advance Sionna/PyTorch global RNG identically to ``_get_or_build_oracle_cov``.

    Reproduces exact bit-for-bit sample pairing against ``verify_classical_baselines_3gpp.py``
    without redoing CPU covariance assembly or per-sample Cholesky solves.
    """
    key = (str(channel_model), float(delay_spread_ns), float(ue_speed_kmh))
    if key in seen_keys:
        return

    offset = len(seen_keys) * 1000
    cal_seed = int(base_seed) + 100000 + offset
    cal_gen = _build_td_generator(seed=cal_seed, device=device)
    tx_fn = make_3gpp_tx_grid_fn(seed=cal_seed)
    cal_params = [
        _sample_fixed_operating_params(
            cal_gen,
            channel_model=channel_model,
            delay_spread_ns=delay_spread_ns,
            ue_speed_kmh=ue_speed_kmh,
            snr_db=0.0,
            realization_id=cal_seed + i,
        )
        for i in range(cal_trials)
    ]
    _ = cal_gen.generate_batch(
        params_list=cal_params,
        tx_grid_fn=tx_fn,
        batch_size=batch_size,
        add_noise=False,
    )
    seen_keys.add(key)


def _eval_oracle_on_sweep_chunk(
    chunk: Sequence[Any],
    cov_full: np.ndarray,
    n_fft: int,
    n_cp: int,
    fs_hz: float,
) -> Dict[str, float]:
    recs: List[Dict[str, float]] = []
    for s in chunk:
        p = s.params
        h_o = estimate_lmmse_empirical_oracle(
            s.rx[0],
            pci=p.pci,
            ssb_index=p.ssb_index,
            cov_full=cov_full,
            noise_var=float(s.nv_true),
            pilot_mode=PILOT_MODE,
            cfo_hz=p.cfo_hz,
            sto_samples=p.sto_samples,
            n_fft=n_fft,
            n_cp=n_cp,
            fs_hz=fs_hz,
        )
        recs.append(
            _compute_per_sample_metrics(
                extract_pbch_576_from_grid(h_o),
                s.h_true[0],
                s.rx[0],
                pci=p.pci,
                noise_var=float(s.nv_true),
            )
        )
    return _aggregate_records(recs)


def _index_ref_sweep_csv(
    csv_path: Path,
    key_fields: Sequence[str],
) -> Dict[Tuple[Any, ...], Dict[str, Dict[str, float]]]:
    """Index verified classical baseline sweep CSV rows by operating-point key."""
    indexed: Dict[Tuple[Any, ...], Dict[str, Dict[str, float]]] = {}
    label_to_key = {
        "LS + 1D Freq Interp": "ls_interp",
        "Genie-Aligned Empirical Oracle": "empirical_oracle_lmmse",
    }
    for row in _read_csv_rows(csv_path):
        mk = label_to_key.get(row["method"])
        if mk is None:
            continue
        k_tuple = tuple(
            round(float(row[f]), 4) if f in ("delay_spread_ns", "ue_speed_kmh", "snr_db") else str(row[f])
            for f in key_fields
        )
        indexed.setdefault(k_tuple, {})[mk] = {
            "mean_mse_576_lin": float(row["mean_mse_576_lin"]),
            "mean_nmse_576_db": float(row["mean_nmse_576_db"]),
            "lin_mean_nmse_576_db": float(row["lin_mean_nmse_576_db"]),
            "mean_evm_pct": float(row["mean_evm_pct"]),
        }
    return indexed


def run_parametric_sweeps(
    args: argparse.Namespace,
    ckpt_paths: Mapping[str, Path],
    output_dir: Path,
    *,
    baselines_dir: Optional[Path],
    device: torch.device,
    model_specs: Sequence[DLModelSpec] = DL_MODEL_SPECS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Run all 3 controlled 3GPP 3.5 GHz sweeps with exact sample-paired baseline overlay."""
    suite_trials = 5 if args.fast_smoke else int(args.suite_trials)
    sweep_trials = 5 if args.fast_smoke else int(args.sweep_trials)
    cal_trials = 20 if args.fast_smoke else int(args.cal_trials)

    loaded_models = {
        spec.run_name: _load_model_from_ckpt(ckpt_paths[spec.run_name], device=device)
        for spec in model_specs
    }

    # Check if verified classical sweep CSVs exist and match full non-smoke settings
    use_ref_sweeps = (
        not args.fast_smoke
        and baselines_dir is not None
        and (baselines_dir / "sweep_vs_snr.csv").is_file()
        and (baselines_dir / "sweep_vs_delay_spread.csv").is_file()
        and (baselines_dir / "sweep_vs_doppler.csv").is_file()
        and int(args.suite_trials) == 40
        and int(args.sweep_trials) == 80
        and int(args.cal_trials) == 300
        and int(args.sweep_batch_size) == 64
        and int(args.sweep_seed) == 42
    )
    ref_s1 = (
        _index_ref_sweep_csv(
            baselines_dir / "sweep_vs_snr.csv",
            ("channel_model", "delay_spread_ns", "ue_speed_kmh", "snr_db"),
        )
        if use_ref_sweeps and baselines_dir is not None
        else {}
    )
    ref_s2 = (
        _index_ref_sweep_csv(
            baselines_dir / "sweep_vs_delay_spread.csv",
            ("channel_model", "delay_spread_ns", "snr_db"),
        )
        if use_ref_sweeps and baselines_dir is not None
        else {}
    )
    ref_s3 = (
        _index_ref_sweep_csv(
            baselines_dir / "sweep_vs_doppler.csv",
            ("delay_spread_ns", "ue_speed_kmh", "snr_db"),
        )
        if use_ref_sweeps and baselines_dir is not None
        else {}
    )

    gen = _build_td_generator(seed=int(args.sweep_seed), device=args.device)
    tx_fn = make_3gpp_tx_grid_fn(seed=int(args.sweep_seed))
    n_fft = gen.config.n_fft
    n_cp = gen.config.n_cp
    fs_hz = gen.config.sampling_frequency_hz
    cov_cache: Dict[Tuple[str, float, float], np.ndarray] = {}
    synced_cal_keys: set[Tuple[str, float, float]] = set()
    realization_counter = 0
    ls_diffs_s1: List[float] = []
    ls_diffs_s2: List[float] = []
    ls_diffs_s3: List[float] = []

    # --- Sweep 1: NMSE vs SNR (9 scenarios) ---
    snr_grid = (
        [-12.0, -5.0, 2.0]
        if args.fast_smoke
        else [float(round(x, 2)) for x in np.arange(-12.0, 2.0 + 0.25, 0.5)]
    )
    scenarios_s1 = [
        (model, ds, spd)
        for (model, ds) in (("CDL-C", 300.0), ("CDL-C", 100.0), ("CDL-D", 100.0))
        for spd in (3.0, 30.0, 120.0)
    ]

    print(
        f"\n=== Stage 4 / Sweep 1: NMSE vs SNR ({len(scenarios_s1)} scenarios x "
        f"{len(snr_grid)} SNRs x {suite_trials} trials, use_ref_classical={use_ref_sweeps}) ==="
    )
    sweep1_rows: List[Dict[str, Any]] = []
    for model_name, ds_ns, spd_kmh in scenarios_s1:
        scenario_name = f"{model_name}_DS{int(ds_ns)}ns_{int(spd_kmh)}kmh"
        cov_full: Optional[np.ndarray] = None
        if use_ref_sweeps:
            _sync_cal_gen_rng_state(
                synced_cal_keys,
                model_name,
                ds_ns,
                spd_kmh,
                cal_trials,
                int(args.sweep_seed),
                int(args.sweep_batch_size),
                args.device,
            )
        else:
            cov_full = _get_or_build_oracle_cov(
                cov_cache,
                model_name,
                ds_ns,
                spd_kmh,
                cal_trials,
                int(args.sweep_seed),
                int(args.sweep_batch_size),
                args.device,
            )
        params_all: List[TDRealizationParams] = []
        for snr_db in snr_grid:
            for _ in range(suite_trials):
                params_all.append(
                    _sample_fixed_operating_params(
                        gen, model_name, ds_ns, spd_kmh, snr_db, realization_counter
                    )
                )
                realization_counter += 1

        samples_all = gen.generate_batch(
            params_list=params_all,
            tx_grid_fn=tx_fn,
            batch_size=int(args.sweep_batch_size),
            add_noise=True,
        )
        doppler_hz = speed_mps_to_doppler_hz(kmh_to_mps(spd_kmh), gen.config.carrier_frequency_hz)
        for s_idx, snr_db in enumerate(snr_grid):
            chunk = samples_all[s_idx * suite_trials : (s_idx + 1) * suite_trials]
            agg = _eval_dl_and_ls_on_sweep_chunk(
                chunk, loaded_models, device=device, model_specs=model_specs
            )
            pt_key = (model_name, round(ds_ns, 4), round(spd_kmh, 4), round(snr_db, 4))
            if use_ref_sweeps and pt_key in ref_s1:
                diff_db = abs(
                    agg["ls_interp"]["mean_nmse_576_db"]
                    - ref_s1[pt_key]["ls_interp"]["mean_nmse_576_db"]
                )
                ls_diffs_s1.append(diff_db)
                if diff_db > 1e-4:
                    raise RuntimeError(
                        f"Sweep 1 sample-pairing mismatch at {pt_key}: "
                        f"LS_local={agg['ls_interp']['mean_nmse_576_db']:.6f} dB vs "
                        f"LS_ref={ref_s1[pt_key]['ls_interp']['mean_nmse_576_db']:.6f} dB "
                        f"(diff={diff_db:.6e} dB). Re-run with --baselines-dir '' to recompute paired."
                    )
                agg["ls_interp"] = ref_s1[pt_key]["ls_interp"]
                agg["empirical_oracle_lmmse"] = ref_s1[pt_key]["empirical_oracle_lmmse"]
            else:
                assert cov_full is not None
                agg["empirical_oracle_lmmse"] = _eval_oracle_on_sweep_chunk(
                    chunk, cov_full, n_fft, n_cp, fs_hz
                )
            _attach_relative_deltas(agg)

            for mk, label in ALL_METHODS:
                m = agg[mk]
                sweep1_rows.append(
                    {
                        "scenario": scenario_name,
                        "channel_model": model_name,
                        "delay_spread_ns": ds_ns,
                        "ue_speed_kmh": spd_kmh,
                        "doppler_hz": doppler_hz,
                        "snr_db": snr_db,
                        "method_key": mk,
                        "method": label,
                        "n_trials": suite_trials,
                        "mean_mse_576_lin": m["mean_mse_576_lin"],
                        "mean_nmse_576_db": m["mean_nmse_576_db"],
                        "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                        "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                        "gain_vs_ls_db": m["gain_vs_ls_db"],
                        "mean_evm_pct": m["mean_evm_pct"],
                    }
                )

    _write_csv(output_dir / "sweep_vs_snr.csv", sweep1_rows, list(sweep1_rows[0].keys()))

    # --- Sweep 2: NMSE vs Delay Spread ---
    ds_list = [50.0, 300.0] if args.fast_smoke else [30.0, 50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 500.0]
    snr_s2 = [-5.0, 0.0, 10.0]
    spd_s2 = 30.0
    doppler_s2 = speed_mps_to_doppler_hz(kmh_to_mps(spd_s2), gen.config.carrier_frequency_hz)

    print(
        f"=== Stage 4 / Sweep 2: NMSE vs Delay Spread (2 profiles x {len(ds_list)} DS x "
        f"{len(snr_s2)} SNRs x {sweep_trials} trials) ==="
    )
    sweep2_rows: List[Dict[str, Any]] = []
    for model_name in ("CDL-C", "CDL-D"):
        for ds_ns in ds_list:
            cov_full = None
            if use_ref_sweeps:
                _sync_cal_gen_rng_state(
                    synced_cal_keys,
                    model_name,
                    ds_ns,
                    spd_s2,
                    cal_trials,
                    int(args.sweep_seed),
                    int(args.sweep_batch_size),
                    args.device,
                )
            else:
                cov_full = _get_or_build_oracle_cov(
                    cov_cache,
                    model_name,
                    ds_ns,
                    spd_s2,
                    cal_trials,
                    int(args.sweep_seed),
                    int(args.sweep_batch_size),
                    args.device,
                )
            params_all = []
            for snr_db in snr_s2:
                for _ in range(sweep_trials):
                    params_all.append(
                        _sample_fixed_operating_params(
                            gen, model_name, ds_ns, spd_s2, snr_db, realization_counter
                        )
                    )
                    realization_counter += 1
            samples_all = gen.generate_batch(
                params_list=params_all,
                tx_grid_fn=tx_fn,
                batch_size=int(args.sweep_batch_size),
                add_noise=True,
            )
            for s_idx, snr_db in enumerate(snr_s2):
                chunk = samples_all[s_idx * sweep_trials : (s_idx + 1) * sweep_trials]
                agg = _eval_dl_and_ls_on_sweep_chunk(
                    chunk, loaded_models, device=device, model_specs=model_specs
                )
                pt_key = (model_name, round(ds_ns, 4), round(snr_db, 4))
                if use_ref_sweeps and pt_key in ref_s2:
                    diff_db = abs(
                        agg["ls_interp"]["mean_nmse_576_db"]
                        - ref_s2[pt_key]["ls_interp"]["mean_nmse_576_db"]
                    )
                    ls_diffs_s2.append(diff_db)
                    if diff_db > 1e-4:
                        raise RuntimeError(
                            f"Sweep 2 sample-pairing mismatch at {pt_key}: "
                            f"LS_local={agg['ls_interp']['mean_nmse_576_db']:.6f} dB vs "
                            f"LS_ref={ref_s2[pt_key]['ls_interp']['mean_nmse_576_db']:.6f} dB "
                            f"(diff={diff_db:.6e} dB)."
                        )
                    agg["ls_interp"] = ref_s2[pt_key]["ls_interp"]
                    agg["empirical_oracle_lmmse"] = ref_s2[pt_key]["empirical_oracle_lmmse"]
                else:
                    assert cov_full is not None
                    agg["empirical_oracle_lmmse"] = _eval_oracle_on_sweep_chunk(
                        chunk, cov_full, n_fft, n_cp, fs_hz
                    )
                _attach_relative_deltas(agg)

                for mk, label in ALL_METHODS:
                    m = agg[mk]
                    sweep2_rows.append(
                        {
                            "channel_model": model_name,
                            "delay_spread_ns": ds_ns,
                            "ue_speed_kmh": spd_s2,
                            "doppler_hz": doppler_s2,
                            "snr_db": snr_db,
                            "method_key": mk,
                            "method": label,
                            "n_trials": sweep_trials,
                            "mean_mse_576_lin": m["mean_mse_576_lin"],
                            "mean_nmse_576_db": m["mean_nmse_576_db"],
                            "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                            "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                            "gain_vs_ls_db": m["gain_vs_ls_db"],
                            "mean_evm_pct": m["mean_evm_pct"],
                        }
                    )

    _write_csv(output_dir / "sweep_vs_delay_spread.csv", sweep2_rows, list(sweep2_rows[0].keys()))

    # --- Sweep 3: NMSE vs Maximum Doppler Shift ---
    speed_list = [3.0, 120.0] if args.fast_smoke else [0.0, 3.0, 15.0, 30.0, 60.0, 120.0, 150.0, 200.0]
    ds_s3_list = [100.0, 300.0]
    snr_s3 = [-5.0, 0.0, 10.0]

    print(
        f"=== Stage 4 / Sweep 3: NMSE vs Max Doppler (CDL-C, {len(ds_s3_list)} DS x "
        f"{len(speed_list)} speeds x {len(snr_s3)} SNRs x {sweep_trials} trials) ==="
    )
    sweep3_rows: List[Dict[str, Any]] = []
    for ds_ns in ds_s3_list:
        for spd_kmh in speed_list:
            cov_full = None
            if use_ref_sweeps:
                _sync_cal_gen_rng_state(
                    synced_cal_keys,
                    "CDL-C",
                    ds_ns,
                    spd_kmh,
                    cal_trials,
                    int(args.sweep_seed),
                    int(args.sweep_batch_size),
                    args.device,
                )
            else:
                cov_full = _get_or_build_oracle_cov(
                    cov_cache,
                    "CDL-C",
                    ds_ns,
                    spd_kmh,
                    cal_trials,
                    int(args.sweep_seed),
                    int(args.sweep_batch_size),
                    args.device,
                )
            doppler_hz = speed_mps_to_doppler_hz(kmh_to_mps(spd_kmh), gen.config.carrier_frequency_hz)
            params_all = []
            for snr_db in snr_s3:
                for _ in range(sweep_trials):
                    params_all.append(
                        _sample_fixed_operating_params(
                            gen, "CDL-C", ds_ns, spd_kmh, snr_db, realization_counter
                        )
                    )
                    realization_counter += 1
            samples_all = gen.generate_batch(
                params_list=params_all,
                tx_grid_fn=tx_fn,
                batch_size=int(args.sweep_batch_size),
                add_noise=True,
            )
            for s_idx, snr_db in enumerate(snr_s3):
                chunk = samples_all[s_idx * sweep_trials : (s_idx + 1) * sweep_trials]
                agg = _eval_dl_and_ls_on_sweep_chunk(
                    chunk, loaded_models, device=device, model_specs=model_specs
                )
                pt_key = (round(ds_ns, 4), round(spd_kmh, 4), round(snr_db, 4))
                if use_ref_sweeps and pt_key in ref_s3:
                    diff_db = abs(
                        agg["ls_interp"]["mean_nmse_576_db"]
                        - ref_s3[pt_key]["ls_interp"]["mean_nmse_576_db"]
                    )
                    ls_diffs_s3.append(diff_db)
                    if diff_db > 1e-4:
                        raise RuntimeError(
                            f"Sweep 3 sample-pairing mismatch at {pt_key}: "
                            f"LS_local={agg['ls_interp']['mean_nmse_576_db']:.6f} dB vs "
                            f"LS_ref={ref_s3[pt_key]['ls_interp']['mean_nmse_576_db']:.6f} dB "
                            f"(diff={diff_db:.6e} dB)."
                        )
                    agg["ls_interp"] = ref_s3[pt_key]["ls_interp"]
                    agg["empirical_oracle_lmmse"] = ref_s3[pt_key]["empirical_oracle_lmmse"]
                else:
                    assert cov_full is not None
                    agg["empirical_oracle_lmmse"] = _eval_oracle_on_sweep_chunk(
                        chunk, cov_full, n_fft, n_cp, fs_hz
                    )
                _attach_relative_deltas(agg)

                for mk, label in ALL_METHODS:
                    m = agg[mk]
                    sweep3_rows.append(
                        {
                            "channel_model": "CDL-C",
                            "delay_spread_ns": ds_ns,
                            "ue_speed_kmh": spd_kmh,
                            "doppler_hz": doppler_hz,
                            "snr_db": snr_db,
                            "method_key": mk,
                            "method": label,
                            "n_trials": sweep_trials,
                            "mean_mse_576_lin": m["mean_mse_576_lin"],
                            "mean_nmse_576_db": m["mean_nmse_576_db"],
                            "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                            "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                            "gain_vs_ls_db": m["gain_vs_ls_db"],
                            "mean_evm_pct": m["mean_evm_pct"],
                        }
                    )

    _write_csv(output_dir / "sweep_vs_doppler.csv", sweep3_rows, list(sweep3_rows[0].keys()))

    sweep_alignment = {
        "used_ref_classical_sweeps": use_ref_sweeps,
        "sample_paired": True,
        "sweep1_ls_max_abs_diff_db": max(ls_diffs_s1) if ls_diffs_s1 else None,
        "sweep2_ls_max_abs_diff_db": max(ls_diffs_s2) if ls_diffs_s2 else None,
        "sweep3_ls_max_abs_diff_db": max(ls_diffs_s3) if ls_diffs_s3 else None,
    }
    if use_ref_sweeps:
        print(
            "  [Sweep Pairing Check] PASSED (exact sample-for-sample pairing) | "
            "Max |LS_local - LS_ref| dB: "
            f"S1={sweep_alignment['sweep1_ls_max_abs_diff_db']:.2e}, "
            f"S2={sweep_alignment['sweep2_ls_max_abs_diff_db']:.2e}, "
            f"S3={sweep_alignment['sweep3_ls_max_abs_diff_db']:.2e}"
        )
    return sweep1_rows, sweep2_rows, sweep3_rows, sweep_alignment


# ---------------------------------------------------------------------------
# Stage 5: Publication-Quality Overlay Plots & Report
# ---------------------------------------------------------------------------


def plot_training_curves(output_dir: Path) -> Path:
    """Plot Train 576-RE MSE loss and Validation 576-RE Mean NMSE [dB] across epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=200)
    for spec in DL_MODEL_SPECS:
        hist_path = output_dir / spec.run_name / "history.csv"
        if not hist_path.is_file():
            continue
        rows = _read_csv_rows(hist_path)
        eps = [int(r["epoch"]) for r in rows]
        tr_loss = [float(r["train_loss"]) for r in rows]
        val_db = [float(r["val_mean_nmse_576_db"]) for r in rows]
        st = METHOD_STYLE[spec.method_key]

        axes[0].plot(eps, tr_loss, label=spec.display_label, color=st["color"], linewidth=1.8)
        axes[1].plot(eps, val_db, label=spec.display_label, color=st["color"], linewidth=1.8)

        best_idx = int(np.argmin(val_db))
        axes[1].scatter(
            [eps[best_idx]],
            [val_db[best_idx]],
            color=st["color"],
            marker="*",
            s=110,
            zorder=5,
        )

    axes[0].set_title("Training Loss (576-RE PBCH+DM-RS MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Normalized 576-RE MSE")
    axes[0].set_yscale("log")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Validation Mean NMSE (576 RE, Best Checkpoint Starred)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean NMSE (576 RE) [dB]")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    out_path = output_dir / "plot_training_curves.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_test_split_overview(
    output_dir: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    breakdowns: Mapping[str, Any],
) -> Path:
    """Create 3-panel Test Split overview overlaying all 3 DL models and 2 classical baselines."""
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), dpi=200)

    # Panel 1: NMSE vs SNR Bin
    ax = axes[0]
    snr_bins = list(breakdowns["by_snr_db"].keys())
    x_pos = np.arange(len(snr_bins))
    for mk, label in ALL_METHODS:
        st = METHOD_STYLE[mk]
        vals = [
            breakdowns["by_snr_db"][b]["methods"][mk]["mean_nmse_576_db"]
            for b in snr_bins
        ]
        ax.plot(
            x_pos,
            vals,
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            markersize=5.5,
            label=label,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(snr_bins, rotation=20, fontsize=8.5)
    ax.set_xlabel("SNR Bin [dB]")
    ax.set_ylabel("Mean NMSE (576 RE) [dB]")
    ax.set_title("Test Split: NMSE vs SNR Bin")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel 2: Early vs Late STO grouped bar chart
    ax = axes[1]
    sto_bins = list(breakdowns["by_sto_sign"].keys())
    x_sto = np.arange(len(sto_bins))
    n_m = len(ALL_METHODS)
    width = 0.80 / n_m
    for idx, (mk, label) in enumerate(ALL_METHODS):
        vals = [
            breakdowns["by_sto_sign"][b]["methods"][mk]["mean_nmse_576_db"]
            for b in sto_bins
        ]
        ax.bar(
            x_sto + (idx - 0.5 * (n_m - 1)) * width,
            vals,
            width=width,
            color=METHOD_STYLE[mk]["color"],
            label=label,
        )
    ax.set_xticks(x_sto)
    ax.set_xticklabels(sto_bins, fontsize=9)
    ax.set_ylabel("Mean NMSE (576 RE) [dB]")
    ax.set_title("Test Split: Early vs Late STO")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    all_sto_vals = [
        breakdowns["by_sto_sign"][b]["methods"][mk]["mean_nmse_576_db"]
        for b in sto_bins
        for mk, _ in ALL_METHODS
    ]
    if all_sto_vals:
        ax.set_ylim(bottom=min(all_sto_vals) - 6.8, top=max(all_sto_vals) + 1.5)
    ax.legend(fontsize=7.2, loc="lower center", ncol=1, framealpha=0.92)

    # Panel 3: Analytical Complexity (MFLOPs) vs Mean NMSE Pareto chart
    ax = axes[2]
    annot_offsets = {
        "ls_interp": (7, 0),
        "mlp_mixer_l1_s48": (-58, 3),
        "empirical_oracle_lmmse": (7, -2),
        "vit_blind_l1_s48": (7, 5),
        "ce_vit_token_l1_s48": (7, -10),
    }
    max_x = max(float(r["total_mflops"]) for r in summary_rows)
    for row in summary_rows:
        mk = row["method_key"]
        st = METHOD_STYLE[mk]
        ax.scatter(
            row["total_mflops"],
            row["mean_nmse_576_db"],
            color=st["color"],
            marker=st["marker"],
            s=115,
            zorder=4,
            label=row["method"],
        )
        dx, dy = annot_offsets.get(mk, (6, 4))
        ax.annotate(
            f"{row['mean_nmse_576_db']:+.2f} dB",
            (row["total_mflops"], row["mean_nmse_576_db"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlim(right=max_x * 6.0)
    ax.set_xlabel("Total Complexity [MFLOPs / SSB, 576 RE]")
    ax.set_ylabel("Mean NMSE (576 RE) [dB]")
    ax.set_title("Accuracy vs Complexity Pareto (144 RE)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    out_path = output_dir / "plot_test_split_overview.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_sweep_vs_snr(output_dir: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Create clean 3x3 NMSE vs SNR overlay grid (3 (profile, DS) rows x 3 speeds)."""
    row_specs = [("CDL-C", 300.0), ("CDL-C", 100.0), ("CDL-D", 100.0)]
    col_speeds = [3.0, 30.0, 120.0]

    fig, axes = plt.subplots(3, 3, figsize=(16.0, 12.0), dpi=200, sharex=True, sharey=True)
    for r_idx, (model_name, ds_ns) in enumerate(row_specs):
        for c_idx, spd_kmh in enumerate(col_speeds):
            ax = axes[r_idx, c_idx]
            for mk, label in ALL_METHODS:
                sub = [
                    r
                    for r in rows
                    if r["channel_model"] == model_name
                    and math.isclose(float(r["delay_spread_ns"]), ds_ns, abs_tol=1e-6)
                    and math.isclose(float(r["ue_speed_kmh"]), spd_kmh, abs_tol=1e-6)
                    and r["method"] == label
                ]
                if not sub:
                    continue
                sub.sort(key=lambda r: float(r["snr_db"]))
                xs = [float(r["snr_db"]) for r in sub]
                ys = [float(r["mean_nmse_576_db"]) for r in sub]
                st = METHOD_STYLE[mk]
                ax.plot(
                    xs,
                    ys,
                    color=st["color"],
                    linestyle=st["linestyle"],
                    marker=st["marker"],
                    markersize=4.2,
                    markevery=max(1, len(xs) // 7),
                    linewidth=st["linewidth"],
                    label=label,
                )
            ax.set_title(f"{model_name}, DS={int(ds_ns)} ns, {int(spd_kmh)} km/h", fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.4)
            if r_idx == 2:
                ax.set_xlabel("SNR [dB]")
            if c_idx == 0:
                ax.set_ylabel("Mean NMSE (576 RE) [dB]")
    axes[0, 0].legend(fontsize=8, loc="lower left")

    fig.suptitle(
        "3GPP 3.5 GHz (144-RE DM-RS): 576-RE NMSE vs SNR — DL Models vs Classical Baselines",
        fontsize=12.5,
        y=0.995,
    )
    fig.tight_layout()
    out_path = output_dir / "plot_mse_vs_snr.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_sweep_vs_delay_spread(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    snr_db: float = 0.0,
) -> Path:
    """Create 2-panel NMSE vs Delay Spread overlay at fixed SNR (default 0 dB)."""
    snr_lbl = _format_snr_label(float(snr_db))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=200, sharey=True)
    for ax, model_name in zip(axes, ("CDL-C", "CDL-D")):
        for mk, label in ALL_METHODS:
            sub = [
                r
                for r in rows
                if r["channel_model"] == model_name
                and math.isclose(float(r["snr_db"]), float(snr_db), abs_tol=1e-6)
                and r["method"] == label
            ]
            if not sub:
                continue
            sub.sort(key=lambda r: float(r["delay_spread_ns"]))
            xs = [float(r["delay_spread_ns"]) for r in sub]
            ys = [float(r["mean_nmse_576_db"]) for r in sub]
            st = METHOD_STYLE[mk]
            ax.plot(
                xs,
                ys,
                color=st["color"],
                linestyle=st["linestyle"],
                marker=st["marker"],
                markersize=5.5,
                linewidth=st["linewidth"],
                label=label,
            )
        ax.axvline(50.0, color="#555555", linestyle=":", linewidth=1.1, alpha=0.7)
        ax.axvline(400.0, color="#555555", linestyle=":", linewidth=1.1, alpha=0.7)
        ax.set_title(f"{model_name} (UE Speed = 30 km/h, SNR = {snr_lbl})")
        ax.set_xlabel("RMS Delay Spread [ns]  (dotted: train range [50, 400] ns)")
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Mean NMSE (576 RE) [dB]")
    axes[0].legend(fontsize=8.0, loc="center left", bbox_to_anchor=(0.03, 0.57), framealpha=0.92)

    fig.tight_layout()
    out_path = output_dir / "plot_mse_vs_delay_spread.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_sweep_vs_doppler(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    snr_db: float = 0.0,
) -> Path:
    """Create 2-panel NMSE vs Max Doppler Shift overlay at fixed SNR (default 0 dB)."""
    snr_lbl = _format_snr_label(float(snr_db))
    max_train_fd = speed_mps_to_doppler_hz(kmh_to_mps(150.0), 3.5e9)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=200, sharey=True)
    for ax, ds_ns in zip(axes, (100.0, 300.0)):
        for mk, label in ALL_METHODS:
            sub = [
                r
                for r in rows
                if math.isclose(float(r["delay_spread_ns"]), ds_ns, abs_tol=1e-6)
                and math.isclose(float(r["snr_db"]), float(snr_db), abs_tol=1e-6)
                and r["method"] == label
            ]
            if not sub:
                continue
            sub.sort(key=lambda r: float(r["doppler_hz"]))
            xs = [float(r["doppler_hz"]) for r in sub]
            ys = [float(r["mean_nmse_576_db"]) for r in sub]
            st = METHOD_STYLE[mk]
            ax.plot(
                xs,
                ys,
                color=st["color"],
                linestyle=st["linestyle"],
                marker=st["marker"],
                markersize=5.5,
                linewidth=st["linewidth"],
                label=label,
            )
        ax.axvline(max_train_fd, color="#555555", linestyle=":", linewidth=1.1, alpha=0.7)
        ax.set_title(f"CDL-C, DS = {int(ds_ns)} ns (SNR = {snr_lbl})")
        ax.set_xlabel("Maximum Doppler Shift $f_d$ [Hz]  (dotted: train max 150 km/h)")
        ax.grid(True, linestyle="--", alpha=0.4)

        secax = ax.secondary_xaxis(
            "top",
            functions=(
                lambda fd: fd * (SPEED_OF_LIGHT_MPS / 3.5e9) * 3.6,
                lambda kmh: (kmh / 3.6) * (3.5e9 / SPEED_OF_LIGHT_MPS),
            ),
        )
        secax.set_xlabel("UE Speed [km/h]")

    axes[0].set_ylabel("Mean NMSE (576 RE) [dB]")
    axes[0].legend(fontsize=8.0, loc="center left", bbox_to_anchor=(0.03, 0.57), framealpha=0.92)

    fig.tight_layout()
    out_path = output_dir / "plot_mse_vs_doppler.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def write_markdown_report(
    output_dir: Path,
    dataset_path: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    complexity_rows: Sequence[Mapping[str, Any]],
    breakdowns: Mapping[str, Any],
    epochs: int,
    seed: int,
    *,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 10,
    eta_min: float = 1e-6,
    grad_clip_norm: float = 1.0,
    plot_snr_db: float = 0.0,
    sweep1_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    sweep2_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    sweep3_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    sweep_alignment: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Generate consolidated Markdown benchmark report (GPU ms/SSB only; no CPU ms/SSB)."""
    n_test = int(summary_rows[0]["n_samples"]) if summary_rows else 0
    lines: List[str] = [
        f"# 3GPP 3.5 GHz 144-RE DL Channel Estimation Benchmark (`{output_dir.name}`)",
        "",
        f"- **Dataset**: `{dataset_path}` (`rf_impairments_baked=True`, `realization_id`-grouped split, Test `N = {n_test:,}`)",
        "- **Pilot Mode**: `dmrs_only` (144 PBCH DM-RS REs)",
        "- **Input Representation**: Pure 576-RE PBCH+DM-RS `LS + 1D Freq Linear Interp` (`I/Q` 2 ch, `rms_only`, 3,456 FLOPs)",
        "- **Tokenization**: PBCH 48-RB tokens only (`S = 48`, `patch_size=(12, 1)`, I/O `[B, 2, 576, 1]`, zero compute on 32 non-PBCH RBs)",
        (
            f"- **Training**: `seed={seed}`, `AdamW(lr={lr:g}, wd={weight_decay:g})`, "
            f"{warmup_epochs}-ep warmup + `CosineAnnealingLR(eta_min={eta_min:g})`, "
            f"`grad_clip={grad_clip_norm:g}`, `bs={batch_size}`, `{epochs}` epochs, standard 576-RE MSE"
        ),
        "- **Note**: `MLP-Mixer` and `ViT (Blind)` are strictly blind (no oracle channel side-info); `CE-ViT (Token)` receives Train-standardized `[SNR, Doppler, DelaySpread]` tokens (Liu et al., GLOBECOM 2023 Sec. III-A-3).",
        "",
        f"## 1. Test Split Overall Comparison (`N = {n_test:,}`)",
        "",
        "| Method | Mean NMSE 576 (dB) | Gain vs LS (dB) | Gap vs Oracle (dB) | Lin-Mean NMSE 576 (dB) | PBCH 432 NMSE (dB) | EVM (%) | Params | Total MFLOPs | GPU ms/SSB |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        gpu_str = (
            f"{float(r['gpu_ms_per_ssb']):.4f}"
            if r["gpu_ms_per_ssb"] != "" and math.isfinite(float(r["gpu_ms_per_ssb"]))
            else "N/A"
        )
        lines.append(
            f"| {r['method']} | {r['mean_nmse_576_db']:+.3f} | {r['gain_vs_ls_db']:+.3f} | "
            f"{r['delta_vs_oracle_db']:+.3f} | {r['lin_mean_nmse_576_db']:+.3f} | "
            f"{r['mean_nmse_pbch_432_db']:+.3f} | {r['mean_evm_pct']:.2f} | "
            f"{int(r['params']):,} | {float(r['total_mflops']):.4f} | {gpu_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Exact Analytical FLOPs & GPU Complexity Breakdown (576 PBCH+DM-RS REs)",
            "",
            "| Method | Params | NN Linear FLOPs | Attention QK^T+Attn@V FLOPs | LS Preproc FLOPs | Total FLOPs | Total MFLOPs | GPU ms/SSB |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in complexity_rows:
        gpu_str = (
            f"{float(c['gpu_ms_per_ssb']):.4f}"
            if c["gpu_ms_per_ssb"] != "" and math.isfinite(float(c["gpu_ms_per_ssb"]))
            else "N/A"
        )
        lines.append(
            f"| {c['method']} | {int(c['params']):,} | {int(c['nn_linear_flops']):,} | "
            f"{int(c['nn_attn_flops']):,} | {int(c['ls_preproc_flops']):,} | "
            f"{int(c['total_flops']):,} | {float(c['total_mflops']):.4f} | {gpu_str} |"
        )

    lines.extend(["", "## 3. Test Split Breakdowns (Mean NMSE 576-RE [dB])", ""])
    for section_title, group_key in (
        ("By Channel Profile", "by_profile"),
        ("By SNR Bin [dB]", "by_snr_db"),
        ("By RMS Delay Spread [ns]", "by_delay_spread_ns"),
        ("By UE Speed [km/h]", "by_ue_speed_kmh"),
        ("By STO Sign", "by_sto_sign"),
    ):
        group = breakdowns.get(group_key, {})
        if not group:
            continue
        lines.append(f"### {section_title}")
        lines.append("")
        header_cols = ["Bin", "N"] + [lbl for _, lbl in ALL_METHODS]
        lines.append("| " + " | ".join(header_cols) + " |")
        lines.append("| :--- | ---: |" + " ---: |" * len(ALL_METHODS))
        for bin_label, bdata in group.items():
            vals = [
                f"{bdata['methods'][mk]['mean_nmse_576_db']:+.2f}"
                for mk, _ in ALL_METHODS
            ]
            lines.append(f"| {bin_label} | {bdata['n_samples']} | " + " | ".join(vals) + " |")
        lines.append("")

    if sweep1_rows or sweep2_rows or sweep3_rows:
        snr_lbl = _format_snr_label(float(plot_snr_db))
        lines.extend(["## 4. Controlled 3GPP 3.5 GHz Parametric Sweeps (Sample-Paired)", ""])
        if sweep_alignment:
            s1_d = sweep_alignment.get("sweep1_ls_max_abs_diff_db")
            s2_d = sweep_alignment.get("sweep2_ls_max_abs_diff_db")
            s3_d = sweep_alignment.get("sweep3_ls_max_abs_diff_db")
            if s1_d is not None and s2_d is not None and s3_d is not None:
                lines.append(
                    f"- **Exact Pairing Check** (`Max |LS_local - LS_ref|`): "
                    f"Sweep 1 = `{s1_d:.2e} dB`, Sweep 2 = `{s2_d:.2e} dB`, Sweep 3 = `{s3_d:.2e} dB`"
                )
                lines.append("")
        lines.append(
            f"| Method | Sweep 1: SNR (-12..+2 dB, 9 scen) [dB] | "
            f"Sweep 2: Delay Spread (30..500 ns, {snr_lbl}) [dB] | "
            f"Sweep 3: Max Doppler (0..200 km/h, {snr_lbl}) [dB] |"
        )
        lines.append("| :--- | ---: | ---: | ---: |")
        for mk, label in ALL_METHODS:
            def _mean_for(
                rows_opt: Optional[Sequence[Mapping[str, Any]]],
                filter_snr: Optional[float] = None,
            ) -> str:
                if not rows_opt:
                    return "N/A"
                vals = [
                    float(r["mean_nmse_576_db"])
                    for r in rows_opt
                    if r["method_key"] == mk
                    and (
                        filter_snr is None
                        or math.isclose(float(r["snr_db"]), float(filter_snr), abs_tol=1e-6)
                    )
                ]
                return f"{float(np.mean(vals)):+.3f}" if vals else "N/A"

            lines.append(
                f"| {label} | {_mean_for(sweep1_rows)} | "
                f"{_mean_for(sweep2_rows, plot_snr_db)} | "
                f"{_mean_for(sweep3_rows, plot_snr_db)} |"
            )
        lines.append("")

    report_path = output_dir / "benchmark_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# Config Loading, CLI & Main
# ---------------------------------------------------------------------------


def load_benchmark_config(config_path: Path) -> Dict[str, Any]:
    """Load and validate a JSON benchmark config (e.g. ``configs/benchmark_3gpp_3p5g_144re.json``)."""
    with config_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {config_path}")

    models_raw = raw.get("models")
    specs: Tuple[DLModelSpec, ...]
    if models_raw:
        parsed: List[DLModelSpec] = []
        for entry in models_raw:
            mkw = dict(entry["model_kwargs"])
            if "patch_size" in mkw and isinstance(mkw["patch_size"], list):
                mkw["patch_size"] = tuple(int(v) for v in mkw["patch_size"])
            run_name = str(entry["run_name"])
            parsed.append(
                DLModelSpec(
                    run_name=run_name,
                    method_key=str(entry.get("method_key", run_name)),
                    display_label=str(entry["display_label"]),
                    short_label=str(entry.get("short_label", entry["display_label"])),
                    model_name=str(entry["model_name"]),
                    use_channel_tokens=bool(entry.get("use_channel_tokens", False)),
                    model_kwargs=mkw,
                )
            )
        specs = tuple(parsed)
    else:
        specs = DL_MODEL_SPECS

    tr = raw.get("training", {})
    ev = raw.get("evaluation", {})
    betas_raw = tr.get("betas", [0.9, 0.999])
    return {
        "dataset": raw.get("dataset_path", "results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5"),
        "baselines_dir": raw.get("baselines_dir", "results/baselines_3gpp_3p5g"),
        "out_dir": raw.get("output_dir", "results/run_11_3gpp_3p5g_144re"),
        "epochs": int(tr.get("epochs", 300)),
        "batch_size": int(tr.get("batch_size", 256)),
        "seed": int(tr.get("seed", 42)),
        "lr": float(tr.get("lr", 1e-3)),
        "betas": (float(betas_raw[0]), float(betas_raw[1])),
        "weight_decay": float(tr.get("weight_decay", 1e-4)),
        "warmup_epochs": int(tr.get("warmup_epochs", 10)),
        "eta_min": float(tr.get("eta_min", 1e-6)),
        "grad_clip_norm": float(tr.get("grad_clip_norm", 1.0)),
        "sweep_seed": int(ev.get("sweep_seed", 42)),
        "suite_trials": int(ev.get("suite_trials", 40)),
        "sweep_trials": int(ev.get("sweep_trials", 80)),
        "cal_trials": int(ev.get("cal_trials", 300)),
        "sweep_batch_size": int(ev.get("sweep_batch_size", 64)),
        "plot_snr": float(ev.get("plot_snr_db", 0.0)),
        "model_specs": specs,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3GPP 3.5 GHz 144-RE DL Channel Estimation Benchmark (48-RB PBCH tokens)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional JSON config (e.g. configs/benchmark_3gpp_3p5g_144re.json); CLI flags override config.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to dataset_3gpp_3p5g.h5.",
    )
    parser.add_argument(
        "--baselines-dir",
        type=str,
        default=None,
        help="Directory with verified classical baseline CSV/JSON files (empty string to recompute).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for checkpoints, CSVs, JSON, report, and overlay PNGs.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs (default: 300).")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size (default: 256).")
    parser.add_argument("--seed", type=int, default=None, help="Training seed (default: 42).")
    parser.add_argument("--sweep-seed", type=int, default=None, help="3GPP sweep seed (default: 42).")
    parser.add_argument("--suite-trials", type=int, default=None, help="Trials/point for Sweep 1.")
    parser.add_argument("--sweep-trials", type=int, default=None, help="Trials/point for Sweeps 2 & 3.")
    parser.add_argument("--cal-trials", type=int, default=None, help="Oracle calibration trials.")
    parser.add_argument("--sweep-batch-size", type=int, default=None, help="Sionna sweep batch size.")
    parser.add_argument("--plot-snr", type=float, default=None, help="Fixed SNR [dB] for DS/Doppler plots.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda:0').")
    parser.add_argument("--resume", action="store_true", help="Reuse existing best.pt checkpoints.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate existing checkpoints.")
    parser.add_argument("--skip-sweeps", action="store_true", help="Skip Stage 4 parametric sweeps.")
    parser.add_argument("--replot-only", action="store_true", help="Regenerate PNGs from existing CSV/JSON.")
    parser.add_argument("--fast-smoke", action="store_true", help="Tiny smoke counts for rapid verification.")
    args = parser.parse_args(argv)

    # Resolve defaults from --config (if provided) or confirmed Q1-Q5 defaults; CLI overrides config.
    defaults: Dict[str, Any] = {
        "dataset": "results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5",
        "baselines_dir": "results/baselines_3gpp_3p5g",
        "out_dir": "results/run_11_3gpp_3p5g_144re",
        "epochs": 300,
        "batch_size": 256,
        "seed": 42,
        "lr": 1e-3,
        "betas": (0.9, 0.999),
        "weight_decay": 1e-4,
        "warmup_epochs": 10,
        "eta_min": 1e-6,
        "grad_clip_norm": 1.0,
        "sweep_seed": 42,
        "suite_trials": 40,
        "sweep_trials": 80,
        "cal_trials": 300,
        "sweep_batch_size": 64,
        "plot_snr": 0.0,
        "model_specs": DL_MODEL_SPECS,
    }
    if args.config is not None:
        defaults.update(load_benchmark_config(Path(args.config)))

    for key in (
        "dataset",
        "baselines_dir",
        "out_dir",
        "epochs",
        "batch_size",
        "seed",
        "sweep_seed",
        "suite_trials",
        "sweep_trials",
        "cal_trials",
        "sweep_batch_size",
        "plot_snr",
    ):
        if getattr(args, key) is None:
            setattr(args, key, defaults[key])

    args.lr = float(defaults["lr"])
    args.betas = tuple(defaults["betas"])
    args.weight_decay = float(defaults["weight_decay"])
    args.warmup_epochs = int(defaults["warmup_epochs"])
    args.eta_min = float(defaults["eta_min"])
    args.grad_clip_norm = float(defaults["grad_clip_norm"])
    args.model_specs = tuple(defaults["model_specs"])
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    model_specs: Tuple[DLModelSpec, ...] = args.model_specs
    dataset_path = Path(args.dataset)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir = Path(args.baselines_dir) if args.baselines_dir else None

    if args.replot_only:
        summary_path = out_dir / "summary.json"
        if summary_path.is_file():
            with summary_path.open("r", encoding="utf-8") as fh:
                sdata = json.load(fh)
            plot_training_curves(out_dir)
            plot_test_split_overview(
                out_dir, sdata["test_split_summary"], sdata["test_split_breakdowns"]
            )
        if (out_dir / "sweep_vs_snr.csv").is_file():
            plot_sweep_vs_snr(out_dir, _read_csv_rows(out_dir / "sweep_vs_snr.csv"))
        if (out_dir / "sweep_vs_delay_spread.csv").is_file():
            plot_sweep_vs_delay_spread(
                out_dir, _read_csv_rows(out_dir / "sweep_vs_delay_spread.csv"), snr_db=args.plot_snr
            )
        if (out_dir / "sweep_vs_doppler.csv").is_file():
            plot_sweep_vs_doppler(
                out_dir, _read_csv_rows(out_dir / "sweep_vs_doppler.csv"), snr_db=args.plot_snr
            )
        print(f"Replotted figures in {out_dir} (plot_snr={_format_snr_label(args.plot_snr)}).")
        return 0

    device = resolve_device(args.device)
    print(f"[Benchmark] dataset={dataset_path} | out_dir={out_dir} | device={device} | seed={args.seed}")

    # Stage 0: Load Train/Val/Test pure 576-RE tensors (zero leakage)
    max_n_train = 64 if args.fast_smoke else None
    max_n_val = 20 if args.fast_smoke else None
    max_n_test = 20 if args.fast_smoke else None

    t0 = time.perf_counter()
    ckpt_paths: Dict[str, Path] = {}
    if not args.eval_only:
        print("[Stage 0] Loading Train & Val splits (144-RE DM-RS -> pure 576-RE LS + 1D Freq Interp)...")
        train_data = load_split_576_tensors(dataset_path, "train", max_samples=max_n_train)
        val_data = load_split_576_tensors(dataset_path, "val", max_samples=max_n_val)
        assert set(train_data["realization_ids"].tolist()).isdisjoint(
            set(val_data["realization_ids"].tolist())
        )
        param_mean, param_std = compute_train_zscore_stats(train_data["raw_params"])
        train_params_z = standardize_params(train_data["raw_params"], param_mean, param_std)
        val_params_z = standardize_params(val_data["raw_params"], param_mean, param_std)
        print(
            f"[Stage 0] Loaded Train={len(train_data['scales'])}, Val={len(val_data['scales'])} | "
            f"Train Z-score mean={np.round(param_mean, 3).tolist()}, "
            f"std={np.round(param_std, 3).tolist()} ({time.perf_counter() - t0:.1f}s)"
        )

        # Stage 1: Train all 3 DL models
        for spec in model_specs:
            ckpt_paths[spec.run_name] = train_single_model(
                spec,
                train_data=train_data,
                val_data=val_data,
                train_params_z=train_params_z,
                val_params_z=val_params_z,
                param_mean=param_mean,
                param_std=param_std,
                out_dir=out_dir,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                device=device,
                seed=int(args.seed),
                resume=bool(args.resume),
                lr=float(args.lr),
                betas=args.betas,
                weight_decay=float(args.weight_decay),
                warmup_epochs=int(args.warmup_epochs),
                eta_min=float(args.eta_min),
                grad_clip_norm=float(args.grad_clip_norm),
            )

        del train_data, val_data, train_params_z, val_params_z
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        for spec in model_specs:
            p = out_dir / spec.run_name / "best.pt"
            if not p.is_file():
                raise FileNotFoundError(f"--eval-only specified but missing checkpoint: {p}")
            ckpt_paths[spec.run_name] = p

    # Stage 2: Exact Complexity Profiling (GPU only; no CPU ms/SSB)
    complexity_rows, complexity_by_key = profile_all_methods_complexity(
        out_dir,
        device=device,
        model_specs=model_specs,
        warmup=5 if args.fast_smoke else 50,
        runs=10 if args.fast_smoke else 300,
    )

    # Stage 3: Test Split Evaluation (N = 2,000)
    print("\n[Stage 3] Loading Test split...")
    test_data = load_split_576_tensors(dataset_path, "test", max_samples=max_n_test)
    test_summary, test_breakdowns, test_alignment = evaluate_test_split(
        dataset_path=dataset_path,
        test_data=test_data,
        ckpt_paths=ckpt_paths,
        complexity_by_key=complexity_by_key,
        output_dir=out_dir,
        baselines_dir=None if args.fast_smoke else baselines_dir,
        device=device,
        model_specs=model_specs,
    )

    artifacts: Dict[str, str] = {
        "complexity_comparison_csv": str(out_dir / "complexity_comparison.csv"),
        "test_split_summary_csv": str(out_dir / "test_split_summary.csv"),
        "test_split_breakdowns_json": str(out_dir / "test_split_breakdowns.json"),
        "plot_training_curves_png": str(plot_training_curves(out_dir)),
        "plot_test_split_overview_png": str(
            plot_test_split_overview(out_dir, test_summary, test_breakdowns)
        ),
    }

    s1_rows: Optional[List[Dict[str, Any]]] = None
    s2_rows: Optional[List[Dict[str, Any]]] = None
    s3_rows: Optional[List[Dict[str, Any]]] = None
    sweep_alignment: Dict[str, Any] = {}
    if not args.skip_sweeps:
        s1_rows, s2_rows, s3_rows, sweep_alignment = run_parametric_sweeps(
            args,
            ckpt_paths=ckpt_paths,
            output_dir=out_dir,
            baselines_dir=None if args.fast_smoke else baselines_dir,
            device=device,
            model_specs=model_specs,
        )
        artifacts.update(
            {
                "sweep_vs_snr_csv": str(out_dir / "sweep_vs_snr.csv"),
                "sweep_vs_delay_spread_csv": str(out_dir / "sweep_vs_delay_spread.csv"),
                "sweep_vs_doppler_csv": str(out_dir / "sweep_vs_doppler.csv"),
                "plot_mse_vs_snr_png": str(plot_sweep_vs_snr(out_dir, s1_rows)),
                "plot_mse_vs_delay_spread_png": str(
                    plot_sweep_vs_delay_spread(out_dir, s2_rows, snr_db=args.plot_snr)
                ),
                "plot_mse_vs_doppler_png": str(
                    plot_sweep_vs_doppler(out_dir, s3_rows, snr_db=args.plot_snr)
                ),
            }
        )

    report_path = write_markdown_report(
        out_dir,
        dataset_path=dataset_path,
        summary_rows=test_summary,
        complexity_rows=complexity_rows,
        breakdowns=test_breakdowns,
        epochs=int(args.epochs),
        seed=int(args.seed),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        warmup_epochs=int(args.warmup_epochs),
        eta_min=float(args.eta_min),
        grad_clip_norm=float(args.grad_clip_norm),
        plot_snr_db=float(args.plot_snr),
        sweep1_rows=s1_rows,
        sweep2_rows=s2_rows,
        sweep3_rows=s3_rows,
        sweep_alignment=sweep_alignment,
    )
    artifacts["benchmark_report_md"] = str(report_path)

    # Collect per-model training metadata
    train_meta: Dict[str, Any] = {}
    for spec in model_specs:
        mp = out_dir / spec.run_name / "train_meta.json"
        if mp.is_file():
            with mp.open("r", encoding="utf-8") as fh:
                train_meta[spec.run_name] = json.load(fh)

    summary_payload = {
        "config": {
            "config_file": str(args.config) if args.config else None,
            "dataset": str(dataset_path),
            "baselines_dir": str(baselines_dir) if baselines_dir is not None else None,
            "out_dir": str(out_dir),
            "pilot_mode": PILOT_MODE,
            "input_representation": "pbch_576_ls_1d_freq_interp_2ch",
            "norm_mode": "rms_only",
            "token_layout": "pbch_48rb_only",
            "patch_size": [12, 1],
            "num_tokens": 48,
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "betas": list(args.betas),
            "weight_decay": float(args.weight_decay),
            "warmup_epochs": int(args.warmup_epochs),
            "eta_min": float(args.eta_min),
            "grad_clip_norm": float(args.grad_clip_norm),
            "seed": int(args.seed),
            "sweep_seed": int(args.sweep_seed),
            "plot_snr_db": float(args.plot_snr),
            "fast_smoke": bool(args.fast_smoke),
            "skip_sweeps": bool(args.skip_sweeps),
            "device": str(device),
        },
        "train_meta": train_meta,
        "complexity_table": complexity_rows,
        "test_split_alignment": test_alignment,
        "test_split_summary": test_summary,
        "test_split_breakdowns": test_breakdowns,
        "sweep_alignment": sweep_alignment,
        "artifacts": artifacts,
    }
    summary_path = out_dir / "summary.json"
    _write_json_strict(summary_path, summary_payload)
    print(f"\n[Done] Consolidated summary saved to: {summary_path}")
    print(f"[Done] Markdown report saved to:      {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
