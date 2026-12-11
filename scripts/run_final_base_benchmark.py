"""Final Base Model Benchmark (MLPMixer vs Blind ViT vs Token CE-ViT, 271 RE dmrs_sss).

Implements the approved benchmark on ``results/dataset_final/dataset_final.h5``:
  - Stage 0: Zero-Leakage feature tensor build (271 RE dmrs_sss, interp_mask_3ch,
             rms_only, 100% apply_rf_impairment=True for Train/Val) + Train-only
             Z-score standardization for Token CE-ViT + Train-only per-profile
             960x960 empirical covariance banks (Impaired & Clean).
  - Stage 1: Train MLPMixer (166.2K), Blind ViT (150.6K), and Token CE-ViT (152.3K)
             for 300 epochs with 576-RE PBCH+DM-RS Masked MSE, AdamW, 10-ep Warmup
             + CosineAnnealingLR, grad clip 1.0, bs=256.
  - Stage 2: Evaluate all 3 DL models + 271-RE LS + 271-RE Empirical Oracle LMMSE
             on Impaired_Test and Clean_Test (PBCH NMSE, 576-RE NMSE, BLER, EVM,
             MDR, SNR/Profile/Doppler breakdowns, Complexity/Latency).
  - Stage 3: Save CSVs, Markdown report, and 5 publication PNG figures under
             ``results/run_10_final_base/summary/``.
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

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_kd import resolve_device, set_seed
from src.baselines.lmmse import (
    compute_empirical_covariance,
    estimate_lmmse_empirical_oracle,
)
from src.baselines.ls import estimate_ls_interp
from src.data.channel import SUPPORTED_CHANNEL_MODELS
from src.data.dataset import SSBChannelDataset
from src.eval.metrics import (
    decode_pbch_with_ce,
    nmse_pbch,
    nmse_pbch_dmrs_576,
    pbch_evm_percent,
    profile_model_complexity,
    summarize_bler_mdr,
)
from src.features.multiburst import build_multiburst_features, complex_grid_to_two_channel
from src.features.preprocessing import restore
from src.models.factory import build_model, count_parameters
from src.models.kd_loss import build_pbch_dmrs_576_mask, masked_pbch_mse_loss
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS, pbch_indices

PILOT_MODE: str = "dmrs_sss"
INPUT_REPR: str = "interp_mask_3ch"
NORM_MODE: str = "rms_only"
TEMPORAL_MODE: str = "single_ssb"
IN_CHANNELS: int = 3
_EPS: float = 1e-12

SNR_BINS: tuple[tuple[float, float], ...] = (
    (-15.0, -10.0),
    (-10.0, -5.0),
    (-5.0, 0.0),
    (0.0, 5.0),
    (5.0, 10.0),
    (10.0, 15.0),
    (15.0, 20.0),
    (20.0, 25.0),
)
DOPPLER_BINS: tuple[tuple[float, float, str], ...] = (
    (0.0, 30.0, "0-30 Hz"),
    (30.0, 100.0, "30-100 Hz"),
    (100.0, 200.0, "100-200 Hz"),
    (200.0, 400.0, "200-400 Hz"),
)


@dataclass(frozen=True)
class ModelSpec:
    run_name: str
    display_label: str
    short_label: str
    model_name: str
    use_channel_tokens: bool
    seed_offset: int
    model_kwargs: dict[str, Any]


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        run_name="mlp_mixer",
        display_label="MLP-Mixer (N=3, C=64, S=80)",
        short_label="MLP-Mixer",
        model_name="mlp_mixer",
        use_channel_tokens=False,
        seed_offset=1,
        model_kwargs={
            "patch_size": (12, 1),
            "d_model": 64,
            "num_layers": 3,
            "token_mlp_dim": 128,
            "channel_mlp_dim": 256,
            "dropout": 0.0,
        },
    ),
    ModelSpec(
        run_name="mlp_mixer_L1_d01",
        display_label="MLP-Mixer (L=1, C=64, drop=0.1)",
        short_label="MLP-Mixer L1 d0.1",
        model_name="mlp_mixer",
        use_channel_tokens=False,
        seed_offset=4,
        model_kwargs={
            "patch_size": (12, 1),
            "d_model": 64,
            "num_layers": 1,
            "token_mlp_dim": 128,
            "channel_mlp_dim": 256,
            "dropout": 0.1,
        },
    ),
    ModelSpec(
        run_name="mlp_mixer_L1_d00",
        display_label="MLP-Mixer (L=1, C=64, drop=0.0)",
        short_label="MLP-Mixer L1 d0.0",
        model_name="mlp_mixer",
        use_channel_tokens=False,
        seed_offset=5,
        model_kwargs={
            "patch_size": (12, 1),
            "d_model": 64,
            "num_layers": 1,
            "token_mlp_dim": 128,
            "channel_mlp_dim": 256,
            "dropout": 0.0,
        },
    ),
    ModelSpec(
        run_name="vit_blind",
        display_label="ViT (Blind, L=1, d=128, S=80)",
        short_label="ViT (Blind)",
        model_name="ce_vit",
        use_channel_tokens=False,
        seed_offset=2,
        model_kwargs={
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
    ModelSpec(
        run_name="ce_vit_token",
        display_label="CE-ViT (Token, L=1, d=128, S=80)",
        short_label="CE-ViT (Token)",
        model_name="ce_vit",
        use_channel_tokens=True,
        seed_offset=3,
        model_kwargs={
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

ESTIMATOR_ORDER: tuple[str, ...] = (
    "MLP-Mixer (N=3, C=64, S=80)",
    "MLP-Mixer (L=1, C=64, drop=0.1)",
    "MLP-Mixer (L=1, C=64, drop=0.0)",
    "ViT (Blind, L=1, d=128, S=80)",
    "CE-ViT (Token, L=1, d=128, S=80)",
    "LS + 2D Interp (271 RE)",
    "Empirical Oracle 2D LMMSE (271 RE)",
)


def _load_split_tensors(
    dataset_path: Path,
    split: str,
    *,
    apply_rf_impairment: bool,
) -> dict[str, Any]:
    """Load split from HDF5 and build 271-RE ``interp_mask_3ch`` feature tensors."""
    with SSBChannelDataset(
        hdf5_path=dataset_path,
        split=split,
        mode="single_ssb",
        burst_index=0,
        load_in_memory=True,
        apply_rf_impairment=apply_rf_impairment,
    ) as ds:
        n = len(ds)
        x_arr = np.empty((n, IN_CHANNELS, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32)
        y_arr = np.empty((n, 2, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32)
        h_true_c = np.empty((n, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex64)
        rx_c = np.empty((n, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex64)
        scales = np.empty((n,), dtype=np.float32)
        pcis = np.empty((n,), dtype=np.int64)
        ssb_indices = np.empty((n,), dtype=np.int64)
        raw_params = np.empty((n, 3), dtype=np.float32)  # [snr_db, doppler_hz, delay_spread_ns]
        nv_true = np.empty((n,), dtype=np.float32)
        channel_models: list[str] = []

        for idx in range(n):
            item = ds[idx]
            rx_np = item["rx"].numpy()
            ht_np = item["h_true"].numpy()
            pci = int(item["pci"])
            ssb_idx = int(item["ssb_index"])

            feat = build_multiburst_features(
                rx_grid=rx_np,
                pci=pci,
                ssb_index=ssb_idx,
                h_true=ht_np,
                pilot_mode=PILOT_MODE,
                temporal_mode=TEMPORAL_MODE,
                norm_mode=NORM_MODE,
                input_repr=INPUT_REPR,
            )
            x_arr[idx] = feat["concat"]
            y_arr[idx] = feat["target_norm"]
            h_true_c[idx] = ht_np
            rx_c[idx] = rx_np
            scales[idx] = float(feat["norm_state"].scale)
            pcis[idx] = pci
            ssb_indices[idx] = ssb_idx
            raw_params[idx, 0] = float(item["snr_db"])
            raw_params[idx, 1] = float(item["doppler_hz"])
            raw_params[idx, 2] = float(item["delay_spread_ns"])
            nv_true[idx] = float(item["nv_true"])
            channel_models.append(str(item["channel_model"]))

    return {
        "x": torch.from_numpy(x_arr),
        "y": torch.from_numpy(y_arr),
        "h_true_c": h_true_c,
        "rx_c": rx_c,
        "scales": scales,
        "pcis": pcis,
        "ssb_indices": ssb_indices,
        "raw_params": raw_params,
        "nv_true": nv_true,
        "channel_models": channel_models,
    }


def _build_cov_bank(
    dataset_path: Path,
    *,
    apply_rf_impairment: bool,
) -> dict[str, np.ndarray]:
    """Compute per-profile 960x960 empirical covariance strictly from Train split."""
    by_profile: dict[str, list[np.ndarray]] = defaultdict(list)
    with SSBChannelDataset(
        hdf5_path=dataset_path,
        split="train",
        mode="single_ssb",
        burst_index=0,
        load_in_memory=True,
        apply_rf_impairment=apply_rf_impairment,
    ) as ds:
        for idx in range(len(ds)):
            item = ds[idx]
            by_profile[str(item["channel_model"])].append(item["h_true"].numpy())

    cov_bank: dict[str, np.ndarray] = {}
    for prof, grids in by_profile.items():
        cov_bank[prof] = compute_empirical_covariance(np.stack(grids, axis=0))
    return cov_bank


def _eval_val_nmse(
    model: torch.nn.Module,
    val_x: torch.Tensor,
    val_params_z: torch.Tensor,
    val_h_true_c: np.ndarray,
    val_scales: np.ndarray,
    val_pcis: np.ndarray,
    *,
    use_channel_tokens: bool,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[float, float]:
    """Evaluate restored Val PBCH (432 RE) NMSE dB and 576-RE NMSE dB."""
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, val_x.shape[0], batch_size):
            xb = val_x[start : start + batch_size].to(device, non_blocking=True)
            if use_channel_tokens:
                pb = val_params_z[start : start + batch_size].to(device, non_blocking=True)
                out = model(xb, channel_params=pb)
            else:
                out = model(xb)
            preds.append(out.detach().cpu().numpy())
    pred_np = np.concatenate(preds, axis=0)  # [N, 2, 240, 4]
    pred_c = (pred_np[:, 0] + 1j * pred_np[:, 1]) * val_scales[:, None, None]

    pbch_lin_list: list[float] = []
    m576_lin_list: list[float] = []
    for i in range(pred_c.shape[0]):
        lin_pbch, _ = nmse_pbch(pred_c[i], val_h_true_c[i], int(val_pcis[i]))
        lin_576, _ = nmse_pbch_dmrs_576(pred_c[i], val_h_true_c[i])
        pbch_lin_list.append(lin_pbch)
        m576_lin_list.append(lin_576)

    mean_pbch_db = 10.0 * math.log10(max(float(np.mean(pbch_lin_list)), _EPS))
    mean_576_db = 10.0 * math.log10(max(float(np.mean(m576_lin_list)), _EPS))
    return mean_pbch_db, mean_576_db


def _train_single_model(
    spec: ModelSpec,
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
) -> Path:
    run_dir = out_dir / spec.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"
    hist_path = run_dir / "history.csv"

    if resume and ckpt_path.is_file() and hist_path.is_file():
        print(f"[Stage 1][Resume] Reusing existing {ckpt_path}")
        return ckpt_path

    set_seed(seed + spec.seed_offset)
    model = build_model(spec.model_name, in_channels=IN_CHANNELS, **spec.model_kwargs).to(device)
    n_params = count_parameters(model)
    print(
        f"\n[Stage 1] Training {spec.display_label} | params={n_params:,} | "
        f"epochs={epochs} | bs={batch_size} | device={device}"
    )

    mask_576 = build_pbch_dmrs_576_mask().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4
    )
    warmup_epochs = min(10, max(1, epochs // 10))
    if epochs > warmup_epochs:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=1e-6
        )

    train_x_gpu = train_data["x"].to(device)
    train_y_gpu = train_data["y"].to(device)
    train_p_gpu = train_params_z.to(device)
    loader = DataLoader(
        TensorDataset(train_x_gpu, train_y_gpu, train_p_gpu),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    best_val_pbch_db = float("inf")
    best_epoch = -1
    history_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for xb, yb, pb in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, channel_params=pb) if spec.use_channel_tokens else model(xb)
            loss = masked_pbch_mse_loss(pred, yb, mask_576)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().item())
            n_batches += 1

        lr_cur = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = loss_sum / max(1, n_batches)

        val_pbch_db, val_576_db = _eval_val_nmse(
            model,
            val_data["x"],
            val_params_z,
            val_data["h_true_c"],
            val_data["scales"],
            val_data["pcis"],
            use_channel_tokens=spec.use_channel_tokens,
            device=device,
        )
        history_rows.append(
            {
                "epoch": ep,
                "train_loss": train_loss,
                "val_pbch_nmse_db": val_pbch_db,
                "val_576_nmse_db": val_576_db,
                "lr": lr_cur,
            }
        )
        if val_pbch_db < best_val_pbch_db:
            best_val_pbch_db = val_pbch_db
            best_epoch = ep
            torch.save(
                {
                    "model_name": spec.model_name,
                    "run_name": spec.run_name,
                    "display_label": spec.display_label,
                    "in_channels": IN_CHANNELS,
                    "model_kwargs": spec.model_kwargs,
                    "use_channel_tokens": spec.use_channel_tokens,
                    "param_mean": param_mean.tolist(),
                    "param_std": param_std.tolist(),
                    "epoch": ep,
                    "best_val_pbch_nmse_db": best_val_pbch_db,
                    "val_576_nmse_db": val_576_db,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

        if ep == 1 or ep % 50 == 0 or ep == epochs:
            print(
                f"  [{spec.run_name}] ep {ep:3d}/{epochs} | train_loss={train_loss:.6f} | "
                f"val_pbch={val_pbch_db:+.2f} dB | val_576={val_576_db:+.2f} dB | "
                f"best={best_val_pbch_db:+.2f} dB (ep {best_epoch}) | {time.perf_counter() - t0:.1f}s"
            )

    with hist_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["epoch", "train_loss", "val_pbch_nmse_db", "val_576_nmse_db", "lr"]
        )
        writer.writeheader()
        writer.writerows(history_rows)

    return ckpt_path


def _predict_dl_batch(
    ckpt_path: Path,
    data: Mapping[str, Any],
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Load checkpoint and predict restored complex channels ``[N, 240, 4]``."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(
        ckpt["model_name"],
        in_channels=int(ckpt["in_channels"]),
        **ckpt["model_kwargs"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    use_tokens = bool(ckpt.get("use_channel_tokens", False))
    p_mean = np.asarray(ckpt["param_mean"], dtype=np.float32)
    p_std = np.asarray(ckpt["param_std"], dtype=np.float32)
    params_z = torch.from_numpy((data["raw_params"] - p_mean[None, :]) / p_std[None, :])
    x_tensor = data["x"]

    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_tensor.shape[0], batch_size):
            xb = x_tensor[start : start + batch_size].to(device)
            if use_tokens:
                pb = params_z[start : start + batch_size].to(device)
                out = model(xb, channel_params=pb)
            else:
                out = model(xb)
            preds.append(out.detach().cpu().numpy())
    pred_np = np.concatenate(preds, axis=0)
    scales = data["scales"][:, None, None]
    return ((pred_np[:, 0] + 1j * pred_np[:, 1]) * scales).astype(np.complex128)


def _evaluate_regime(
    regime_name: str,
    data: Mapping[str, Any],
    cov_bank: Mapping[str, np.ndarray],
    ckpt_paths: Mapping[str, Path],
    device: torch.device,
    *,
    skip_bler: bool = False,
) -> list[dict[str, Any]]:
    """Run all 5 estimators on a test split and collect per-trial metric rows."""
    n = int(data["h_true_c"].shape[0])
    rx_all = data["rx_c"]
    ht_all = data["h_true_c"]
    pcis = data["pcis"]
    ssb_indices = data["ssb_indices"]
    nv_true = data["nv_true"]
    raw_params = data["raw_params"]
    profiles = data["channel_models"]

    dl_preds: dict[str, np.ndarray] = {}
    for spec in MODEL_SPECS:
        dl_preds[spec.display_label] = _predict_dl_batch(
            ckpt_paths[spec.run_name], data, device=device
        )

    trial_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i in range(n):
        rx_i = np.asarray(rx_all[i], dtype=np.complex128)
        ht_i = np.asarray(ht_all[i], dtype=np.complex128)
        pci = int(pcis[i])
        ssb_idx = int(ssb_indices[i])
        nv = float(nv_true[i])
        snr_db = float(raw_params[i, 0])
        doppler_hz = float(raw_params[i, 1])
        ds_ns = float(raw_params[i, 2])
        prof = profiles[i]

        ests: dict[str, np.ndarray] = {
            label: dl_preds[label][i] for label in dl_preds
        }
        ests["LS + 2D Interp (271 RE)"] = estimate_ls_interp(
            rx_i, pci=pci, ssb_index=ssb_idx, pilot_mode=PILOT_MODE
        )
        ests["Empirical Oracle 2D LMMSE (271 RE)"] = estimate_lmmse_empirical_oracle(
            rx_i,
            pci=pci,
            ssb_index=ssb_idx,
            cov_full=cov_bank[prof],
            noise_var=nv,
            pilot_mode=PILOT_MODE,
        )

        for est_name, h_est in ests.items():
            lin_pbch, db_pbch = nmse_pbch(h_est, ht_i, pci)
            lin_576, db_576 = nmse_pbch_dmrs_576(h_est, ht_i)
            if skip_bler:
                k_pbch, l_pbch = pbch_indices(pci)
                h_p = h_est[k_pbch, l_pbch]
                y_p = rx_i[k_pbch, l_pbch]
                eq = np.conj(h_p) * y_p / (np.abs(h_p) ** 2 + max(nv, 1e-12))
                evm_pct = float(pbch_evm_percent(eq))
                crc_ok = False
            else:
                dec = decode_pbch_with_ce(
                    rx_grid=rx_i,
                    h_est=h_est,
                    pci=pci,
                    ssb_index=ssb_idx,
                    noise_var=nv,
                )
                evm_pct = float(dec["evm_percent"])
                crc_ok = bool(dec["crc_ok"])
            trial_rows.append(
                {
                    "regime": regime_name,
                    "estimator": est_name,
                    "sample_idx": i,
                    "snr_db": snr_db,
                    "doppler_hz": doppler_hz,
                    "delay_spread_ns": ds_ns,
                    "channel_model": prof,
                    "nmse_pbch_lin": lin_pbch,
                    "nmse_pbch_db": db_pbch,
                    "nmse_576_lin": lin_576,
                    "nmse_576_db": db_576,
                    "evm_percent": evm_pct,
                    "crc_ok": crc_ok,
                    "detected": True,
                    "pss_detected": True,
                    "sss_detected": True,
                }
            )
        if (i + 1) % 500 == 0 or (i + 1) == n:
            print(f"  [{regime_name}] evaluated {i + 1}/{n} samples ({time.perf_counter() - t0:.1f}s)")

    return trial_rows


def _aggregate_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    skip_bler: bool = False,
) -> dict[str, Any]:
    if not rows:
        return {}
    agg = summarize_bler_mdr(rows)
    mean_576_lin = float(np.mean([float(r["nmse_576_lin"]) for r in rows]))
    mean_576_db = 10.0 * math.log10(max(mean_576_lin, _EPS))
    return {
        "n_trials": int(agg["n_trials"]),
        "nmse_pbch_db": float(agg["mean_nmse_pbch_db"]),
        "nmse_576_db": float(mean_576_db),
        "overall_bler_pct": float("nan") if skip_bler else float(agg["overall_bler_pct"]),
        "conditional_bler_pct": float("nan") if skip_bler else float(agg["conditional_bler_pct"]),
        "evm_pct": float(agg["mean_evm_pct"]),
        "pss_sss_mdr_pct": float(agg["pss_sss_mdr_strict_pct"]),
    }


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_figures(
    summary_dir: Path,
    out_dir: Path,
    snr_rows: Sequence[Mapping[str, Any]],
    profile_rows: Sequence[Mapping[str, Any]],
    doppler_rows: Sequence[Mapping[str, Any]],
    *,
    skip_bler: bool = False,
) -> None:
    colors = {
        "MLP-Mixer (N=3, C=64, S=80)": "#d62728",
        "MLP-Mixer (L=1, C=64, drop=0.1)": "#ff7f0e",
        "MLP-Mixer (L=1, C=64, drop=0.0)": "#9467bd",
        "ViT (Blind, L=1, d=128, S=80)": "#1f77b4",
        "CE-ViT (Token, L=1, d=128, S=80)": "#2ca02c",
        "LS + 2D Interp (271 RE)": "#7f7f7f",
        "Empirical Oracle 2D LMMSE (271 RE)": "#111111",
    }
    markers = {
        "MLP-Mixer (N=3, C=64, S=80)": "o",
        "MLP-Mixer (L=1, C=64, drop=0.1)": "v",
        "MLP-Mixer (L=1, C=64, drop=0.0)": "P",
        "ViT (Blind, L=1, d=128, S=80)": "s",
        "CE-ViT (Token, L=1, d=128, S=80)": "^",
        "LS + 2D Interp (271 RE)": "x",
        "Empirical Oracle 2D LMMSE (271 RE)": "D",
    }

    # 1. NMSE vs SNR & 2. BLER vs SNR (Impaired & Clean side-by-side)
    plot_specs = [
        ("nmse_pbch_db", "PBCH 432-RE NMSE (dB)", "PBCH NMSE vs SNR", "nmse_vs_snr.png"),
    ]
    if not skip_bler:
        plot_specs.append(
            ("overall_bler_pct", "Overall PBCH BLER (%)", "PBCH BLER vs SNR", "bler_vs_snr.png")
        )
    for metric_key, ylabel, title_prefix, fname in plot_specs:
        fig = Figure(figsize=(12.5, 4.8), dpi=150)
        FigureCanvasAgg(fig)
        for ax_idx, regime in enumerate(("Impaired_Test", "Clean_Test"), start=1):
            ax = fig.add_subplot(1, 2, ax_idx)
            for est in ESTIMATOR_ORDER:
                sub = [
                    r for r in snr_rows
                    if r["regime"] == regime and r["estimator"] == est
                ]
                sub.sort(key=lambda r: float(r["snr_center"]))
                xs = [float(r["snr_center"]) for r in sub]
                ys = [float(r[metric_key]) for r in sub]
                ls_style = "--" if "LS" in est or "LMMSE" in est else "-"
                ax.plot(
                    xs, ys,
                    label=est,
                    color=colors[est],
                    marker=markers[est],
                    linestyle=ls_style,
                    linewidth=1.8,
                    markersize=5,
                )
            ax.set_title(f"{title_prefix} ({regime.replace('_', ' ')})")
            ax.set_xlabel("SNR Bin Center (dB)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            if ax_idx == 2:
                ax.legend(fontsize=7.5, loc="best")
        fig.tight_layout()
        fig.savefig(summary_dir / fname)

    # 3. Profile breakdown (Impaired Test)
    fig = Figure(figsize=(12.0, 5.0), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    x_pos = np.arange(len(SUPPORTED_CHANNEL_MODELS))
    n_est = len(ESTIMATOR_ORDER)
    width = 0.8 / n_est
    for idx_e, est in enumerate(ESTIMATOR_ORDER):
        ys = []
        for prof in SUPPORTED_CHANNEL_MODELS:
            match = [
                r for r in profile_rows
                if r["regime"] == "Impaired_Test" and r["estimator"] == est and r["profile"] == prof
            ]
            ys.append(float(match[0]["nmse_pbch_db"]) if match else float("nan"))
        ax.bar(
            x_pos + (idx_e - 0.5 * (n_est - 1)) * width,
            ys, width=width, label=est, color=colors[est],
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(SUPPORTED_CHANNEL_MODELS)
    ax.set_ylabel("PBCH 432-RE NMSE (dB)")
    ax.set_title("Impaired Test PBCH NMSE across 10 3GPP Channel Profiles (271 RE)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(summary_dir / "nmse_by_profile.png")

    # 4. Doppler breakdown (Impaired Test)
    fig = Figure(figsize=(9.5, 4.8), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    dop_labels = [d[2] for d in DOPPLER_BINS]
    x_d = np.arange(len(dop_labels))
    for est in ESTIMATOR_ORDER:
        ys = []
        for _, _, d_lbl in DOPPLER_BINS:
            match = [
                r for r in doppler_rows
                if r["regime"] == "Impaired_Test" and r["estimator"] == est and r["doppler_tier"] == d_lbl
            ]
            ys.append(float(match[0]["nmse_pbch_db"]) if match else float("nan"))
        ls_style = "--" if "LS" in est or "LMMSE" in est else "-"
        ax.plot(
            x_d, ys, label=est, color=colors[est], marker=markers[est],
            linestyle=ls_style, linewidth=1.8, markersize=6,
        )
    ax.set_xticks(x_d)
    ax.set_xticklabels(dop_labels)
    ax.set_ylabel("PBCH 432-RE NMSE (dB)")
    ax.set_title("Impaired Test PBCH NMSE by Doppler Tier (271 RE)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(summary_dir / "nmse_by_doppler.png")

    # 5. Training curves
    fig = Figure(figsize=(8.5, 4.6), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    for spec in MODEL_SPECS:
        hist_file = out_dir / spec.run_name / "history.csv"
        if not hist_file.is_file():
            continue
        with hist_file.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        eps = [int(r["epoch"]) for r in rows]
        vals = [float(r["val_pbch_nmse_db"]) for r in rows]
        ax.plot(eps, vals, label=spec.display_label, color=colors[spec.display_label], linewidth=1.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation PBCH 432-RE NMSE (dB)")
    ax.set_title("Validation PBCH NMSE Training Curves (300 Epochs, 271 RE)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(summary_dir / "training_curves.png")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Final Base Model Benchmark (MLPMixer vs Blind ViT vs Token CE-ViT, 271 RE)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="results/dataset_final/dataset_final.h5",
        help="Path to dataset_final.h5",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results/run_10_final_base",
        help="Output directory for checkpoints and reports.",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--eval-only", action="store_true", default=False)
    parser.add_argument("--skip-bler", action="store_true", default=False)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset_path = Path(args.dataset)
    out_dir = Path(args.out_dir)
    summary_dir = out_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    print(f"[Benchmark] dataset={dataset_path} | out_dir={out_dir} | device={device}")

    # Stage 0: Train-split Z-score stats & Train-split covariance banks
    t0 = time.perf_counter()
    print("[Stage 0] Loading Train (16k) and Val (2k) splits with apply_rf_impairment=True...")
    train_data = _load_split_tensors(dataset_path, "train", apply_rf_impairment=True)
    val_data = _load_split_tensors(dataset_path, "val", apply_rf_impairment=True)

    param_mean = np.mean(train_data["raw_params"], axis=0)
    param_std = np.maximum(np.std(train_data["raw_params"], axis=0), 1e-6)
    train_params_z = torch.from_numpy((train_data["raw_params"] - param_mean[None, :]) / param_std[None, :])
    val_params_z = torch.from_numpy((val_data["raw_params"] - param_mean[None, :]) / param_std[None, :])
    print(
        f"[Stage 0] Train Z-score stats (SNR, Doppler, DS): "
        f"mean={np.round(param_mean, 3).tolist()}, std={np.round(param_std, 3).tolist()} "
        f"({time.perf_counter() - t0:.1f}s)"
    )

    # Stage 1: Train 3 models
    ckpt_paths: dict[str, Path] = {}
    for spec in MODEL_SPECS:
        ckpt_path = out_dir / spec.run_name / "best.pt"
        if args.eval_only:
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"--eval-only specified but missing {ckpt_path}")
            ckpt_paths[spec.run_name] = ckpt_path
        else:
            ckpt_paths[spec.run_name] = _train_single_model(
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
            )

    # Free Train/Val GPU memory before Test evaluation
    del train_data, val_data, train_params_z, val_params_z
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 2: Evaluation on Impaired_Test and Clean_Test
    print("\n[Stage 2] Computing Train-only per-profile Empirical Oracle LMMSE covariance banks...")
    cov_bank_impaired = _build_cov_bank(dataset_path, apply_rf_impairment=True)
    cov_bank_clean = _build_cov_bank(dataset_path, apply_rf_impairment=False)

    print("[Stage 2] Loading Impaired_Test and Clean_Test (N=2,000 each)...")
    test_impaired = _load_split_tensors(dataset_path, "test", apply_rf_impairment=True)
    test_clean = _load_split_tensors(dataset_path, "test", apply_rf_impairment=False)

    all_trials: list[dict[str, Any]] = []
    all_trials.extend(
        _evaluate_regime(
            "Impaired_Test", test_impaired, cov_bank_impaired, ckpt_paths, device,
            skip_bler=bool(args.skip_bler),
        )
    )
    all_trials.extend(
        _evaluate_regime(
            "Clean_Test", test_clean, cov_bank_clean, ckpt_paths, device,
            skip_bler=bool(args.skip_bler),
        )
    )

    # Complexity profiling (GPU only; fallback to CPU if CUDA unavailable)
    complexity_rows: list[dict[str, Any]] = []
    prof_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    for spec in MODEL_SPECS:
        model_prof = build_model(spec.model_name, in_channels=IN_CHANNELS, **spec.model_kwargs)
        prof = profile_model_complexity(
            model_prof,
            (1, IN_CHANNELS, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS),
            device=prof_dev,
            warmup=10,
            runs=50,
        )
        gpu_lat = float(prof["latency_ms"]) if prof_dev.startswith("cuda") else float("nan")
        complexity_rows.append(
            {
                "run_name": spec.run_name,
                "estimator": spec.display_label,
                "params": int(prof["params"]),
                "macs": int(prof["macs"]),
                "flops": int(prof["flops"]),
                "mflops": round(float(prof["flops"]) / 1e6, 3),
                "gpu_latency_ms": round(gpu_lat, 4) if math.isfinite(gpu_lat) else "nan",
            }
        )

    # Stage 3: Aggregations, CSVs, Markdown report, and PNGs
    overall_rows: list[dict[str, Any]] = []
    snr_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    doppler_rows: list[dict[str, Any]] = []

    for regime in ("Impaired_Test", "Clean_Test"):
        for est in ESTIMATOR_ORDER:
            sub = [r for r in all_trials if r["regime"] == regime and r["estimator"] == est]
            agg = _aggregate_rows(sub, skip_bler=bool(args.skip_bler))
            overall_rows.append({"regime": regime, "estimator": est, **agg})

            for b_idx, (lo, hi) in enumerate(SNR_BINS):
                if b_idx == len(SNR_BINS) - 1:
                    b_rows = [r for r in sub if lo <= r["snr_db"] <= hi]
                else:
                    b_rows = [r for r in sub if lo <= r["snr_db"] < hi]
                if b_rows:
                    b_agg = _aggregate_rows(b_rows, skip_bler=bool(args.skip_bler))
                    snr_rows.append(
                        {
                            "regime": regime,
                            "estimator": est,
                            "snr_bin": f"[{lo:g},{hi:g}]",
                            "snr_center": 0.5 * (lo + hi),
                            **b_agg,
                        }
                    )

            for prof in SUPPORTED_CHANNEL_MODELS:
                p_rows = [r for r in sub if r["channel_model"] == prof]
                if p_rows:
                    profile_rows.append(
                        {"regime": regime, "estimator": est, "profile": prof, **_aggregate_rows(p_rows, skip_bler=bool(args.skip_bler))}
                    )

            for d_idx, (d_lo, d_hi, d_lbl) in enumerate(DOPPLER_BINS):
                if d_idx == 0:
                    d_rows = [r for r in sub if d_lo <= r["doppler_hz"] <= d_hi]
                else:
                    d_rows = [r for r in sub if d_lo < r["doppler_hz"] <= d_hi]
                if d_rows:
                    doppler_rows.append(
                        {"regime": regime, "estimator": est, "doppler_tier": d_lbl, **_aggregate_rows(d_rows, skip_bler=bool(args.skip_bler))}
                    )

    _write_csv(
        summary_dir / "overall_comparison.csv",
        ["regime", "estimator", "n_trials", "nmse_pbch_db", "nmse_576_db", "overall_bler_pct", "conditional_bler_pct", "evm_pct", "pss_sss_mdr_pct"],
        overall_rows,
    )
    _write_csv(
        summary_dir / "snr_breakdown.csv",
        ["regime", "estimator", "snr_bin", "snr_center", "n_trials", "nmse_pbch_db", "nmse_576_db", "overall_bler_pct", "conditional_bler_pct", "evm_pct", "pss_sss_mdr_pct"],
        snr_rows,
    )
    _write_csv(
        summary_dir / "profile_breakdown.csv",
        ["regime", "estimator", "profile", "n_trials", "nmse_pbch_db", "nmse_576_db", "overall_bler_pct", "conditional_bler_pct", "evm_pct", "pss_sss_mdr_pct"],
        profile_rows,
    )
    _write_csv(
        summary_dir / "doppler_breakdown.csv",
        ["regime", "estimator", "doppler_tier", "n_trials", "nmse_pbch_db", "nmse_576_db", "overall_bler_pct", "conditional_bler_pct", "evm_pct", "pss_sss_mdr_pct"],
        doppler_rows,
    )
    _write_csv(
        summary_dir / "complexity.csv",
        ["run_name", "estimator", "params", "macs", "flops", "mflops", "gpu_latency_ms"],
        complexity_rows,
    )

    _plot_figures(
        summary_dir, out_dir, snr_rows, profile_rows, doppler_rows,
        skip_bler=bool(args.skip_bler),
    )

    md_lines = [
        "# Final Base Model Benchmark Report (271 RE `dmrs_sss`)",
        "",
        f"- Dataset: `{dataset_path}` (Train 16,000 / Val 2,000 / Test 2,000)",
        f"- Pilot Mode: `{PILOT_MODE}` (271 RE = 144 DM-RS + 127 SSS, PSS excluded)",
        f"- Input Repr: `{INPUT_REPR}` (`[B, 3, 240, 4]`), Norm: `{NORM_MODE}`, Loss: `576-RE PBCH+DM-RS Masked MSE`",
        "",
        "## 1. Overall Synthetic Comparison",
        "",
        "| Regime | Estimator | PBCH NMSE (dB) | 576-RE NMSE (dB) | Overall BLER (%) | EVM (%) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in overall_rows:
        md_lines.append(
            f"| {r['regime']} | {r['estimator']} | {r['nmse_pbch_db']:.2f} | "
            f"{r['nmse_576_db']:.2f} | {r['overall_bler_pct']:.2f} | {r['evm_pct']:.2f} |"
        )
    md_lines.extend(
        [
            "",
            "## 2. Model Complexity",
            "",
            "| Estimator | Params | MFLOPs | GPU Latency (ms/SSB) |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for c in complexity_rows:
        md_lines.append(
            f"| {c['estimator']} | {c['params']:,} | {c['mflops']:.2f} | "
            f"{c['gpu_latency_ms']} |"
        )
    (summary_dir / "benchmark_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md_lines))
    print(f"\n[Stage 3] Summary artifacts saved under {summary_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
