"""Unified 1-Layer MLP Channel Estimation Benchmark (CDL-C/D & TDL-BCD -> TDL-AE).

Benchmarks 0-hidden (`linear`) and 1-hidden (`mlp1`, H=512, drop=0.1) 1-layer MLPs
across:
  - Input representations: ``flat_pilots``, ``flat_pilots_pci``, ``ls_interp``,
    ``zf_mask_grid``, Stage A ``stage_a_xsp``, ``stage_a_xsp_zsp``
  - Normalization / phase-alignment: ``none``, ``rms_only``, ``blind_align``
  - Output heads: ``out_576``, ``out_243_crop``, ``out_240x4``
  - Pilot modes: ``144-RE`` (``dmrs_only``) vs ``398-RE`` (``dmrs_pss_sss``)

Part A (``run_15_one_layer_mlp_cdl``): 44 models on ``dataset_3gpp_3p5g.h5`` (CDL-C/D),
overlaid with ``run_11``..``run_14`` references and ``LS + 1D Freq Interp`` /
``Ideal LMMSE (True R_HH, N_0)`` (144-RE & 398-RE).

Part B (``run_16_one_layer_mlp_tdl_bcd_ae``): 3 ``MLP-Mixer (L=1, C=64)`` references +
19 1-layer MLP contenders on ``dataset_tdl_bcd_ae.h5`` (train=TDL-B/C/D, val=TDL-A/E,
test=TDL-A/E OOD) and ``dataset_tdl_bcd_id_test.h5`` (test_id=TDL-B/C/D).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.run_3gpp_3p5g_dl_benchmark import (
    _aggregate_records,
    _compute_per_sample_metrics,
    _decode_str_array,
    _read_csv_rows,
    _write_csv,
    _write_json_strict,
)
from scripts.train_kd import resolve_device, set_seed
from src.baselines.complexity import estimate_classical_flops
from src.baselines.lmmse import (
    compute_empirical_covariance,
    derotate_channel_grids,
    estimate_lmmse_empirical_oracle,
)
from src.baselines.ls import estimate_ls_interp
from src.data.dataset import SSBChannelDataset, verify_no_data_leakage
from src.data.td_channel import SPEED_OF_LIGHT_MPS
from src.eval.metrics import profile_model_complexity
from src.features.pilots import (
    PBCH_DMRS_NUM_RE,
    build_one_layer_input_features,
    compute_one_layer_preproc_flops,
    extract_pbch_576_from_grid,
)
from src.features.sp_frontend import (
    STAGE_A_TOTAL_FLOPS,
    SPFrontendConfig,
    apply_sp_inverse_phase_torch,
    apply_sp_zscore,
    compute_sp_zscore_stats,
    extract_sp_frontend_sample,
)
from src.models.factory import build_model, count_parameters
from src.models.simple_mlp_243 import extract_pbch_576_torch

_EPS: float = 1e-12


# ---------------------------------------------------------------------------
# Data Loading & Zero-Leakage Covariance
# ---------------------------------------------------------------------------


def load_raw_split(
    dataset_path: Path,
    split: str,
    *,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Load an HDF5 split into memory once with strict zero-leakage verification."""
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

        ue_speed_kmh = (
            np.asarray(h5f["ue_speed_kmh"][split_idx], dtype=np.float32)
            if "ue_speed_kmh" in h5f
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
        rx_grid = np.empty((n, 240, 4), dtype=np.complex64)
        h_true_grid = np.empty((n, 240, 4), dtype=np.complex64)
        h_true_576 = np.empty((n, PBCH_DMRS_NUM_RE), dtype=np.complex128)
        pcis = np.empty((n,), dtype=np.int64)
        ssb_indices = np.empty((n,), dtype=np.int64)
        raw_params = np.empty((n, 3), dtype=np.float32)
        nv_true = np.empty((n,), dtype=np.float32)
        cfo_hz = np.empty((n,), dtype=np.float32)
        sto_samples = np.empty((n,), dtype=np.float32)
        realization_ids = np.empty((n,), dtype=np.int64)
        channel_models: List[str] = []

        for idx in range(n):
            item = ds[idx]
            rx_np = item["rx"].numpy()
            ht_np = item["h_true"].numpy()
            rx_grid[idx] = rx_np
            h_true_grid[idx] = ht_np
            h_true_576[idx] = extract_pbch_576_from_grid(ht_np).astype(np.complex128)
            pcis[idx] = int(item["pci"])
            ssb_indices[idx] = int(item["ssb_index"])
            raw_params[idx, 0] = float(item["snr_db"])
            raw_params[idx, 1] = float(item["doppler_hz"])
            raw_params[idx, 2] = float(item["delay_spread_ns"])
            nv_true[idx] = float(item["nv_true"])
            cfo_hz[idx] = float(item.get("cfo_hz", 0.0))
            sto_samples[idx] = float(item.get("sto_samples", 0.0))
            realization_ids[idx] = int(item["realization_id"])
            channel_models.append(str(item["channel_model"]))

    if ue_speed_kmh is None:
        ue_speed_kmh = (
            raw_params[:, 1] * (SPEED_OF_LIGHT_MPS / fc_hz) * 3.6
        ).astype(np.float32)

    return {
        "rx_grid": rx_grid,
        "h_true_grid": h_true_grid,
        "h_true_576": h_true_576,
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


def build_oracle_cov_by_profile_from_split(
    dataset_path: Path,
    source_split: str,
    *,
    disjoint_check_ids: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Build per-profile empirical R_HH strictly from ``source_split`` (zero leakage)."""
    with h5py.File(dataset_path, "r") as f:
        n_fft = int(f.attrs.get("n_fft", 1024))
        n_cp = int(f.attrs.get("n_cp", 72))
        fs_hz = float(f.attrs.get("fs_hz", 30.72e6))
        split_arr = _decode_str_array(f["split"][:])
        model_arr = _decode_str_array(f["channel_model"][:])
        ids_arr = np.asarray(f["realization_id"][:], dtype=np.int64)
        verify_no_data_leakage(ids_arr, split_arr)

        src_idx = np.flatnonzero(split_arr == source_split)
        if len(src_idx) == 0:
            raise ValueError(f"No samples found in split={source_split!r} of {dataset_path}")
        if disjoint_check_ids is not None:
            overlap = set(ids_arr[src_idx].tolist()) & set(
                np.asarray(disjoint_check_ids, dtype=np.int64).tolist()
            )
            if overlap:
                raise RuntimeError(
                    f"Realization ID leakage detected between {source_split} and test: {len(overlap)} IDs"
                )

        h_src = f["h_true"][src_idx, 0, :, :]
        cfo_src = f["cfo_hz"][src_idx] if "cfo_hz" in f else np.zeros(len(src_idx))
        sto_src = (
            f["sto_samples"][src_idx] if "sto_samples" in f else np.zeros(len(src_idx))
        )
        m_src = model_arr[src_idx]

    cov_by_profile: Dict[str, np.ndarray] = {}
    for prof in sorted(set(m_src.tolist())):
        pm = m_src == prof
        h_derot = derotate_channel_grids(
            h_src[pm],
            cfo_hz=cfo_src[pm],
            sto_samples=sto_src[pm],
            n_fft=n_fft,
            n_cp=n_cp,
            fs_hz=fs_hz,
        )
        cov_by_profile[prof] = compute_empirical_covariance(h_derot)
    return cov_by_profile


# ---------------------------------------------------------------------------
# Feature Extraction (Deduplicated per Feature Group)
# ---------------------------------------------------------------------------


def _complex_576_to_ri_2ch(h_c: np.ndarray) -> np.ndarray:
    out = np.empty((2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
    out[0, :, 0] = np.real(h_c).astype(np.float32)
    out[1, :, 0] = np.imag(h_c).astype(np.float32)
    return out


def extract_features_for_split(
    raw_split: Mapping[str, Any],
    *,
    pilot_mode: str,
    feat_input_mode: str,
    norm_mode: str,
    sp_cfg: Optional[SPFrontendConfig] = None,
) -> Dict[str, Any]:
    """Compute (x, y, p_576_ri, scales) once for a (pilot_mode, feat_input_mode, norm_mode) group."""
    rx_all = raw_split["rx_grid"]
    ht_all = raw_split["h_true_grid"]
    ht_576_all = raw_split["h_true_576"]
    pcis = raw_split["pcis"]
    ssb_indices = raw_split["ssb_indices"]
    n = int(rx_all.shape[0])

    if feat_input_mode == "stage_a":
        conf = SPFrontendConfig() if sp_cfg is None else sp_cfg
        x_arr = np.empty((n, 5 * PBCH_DMRS_NUM_RE), dtype=np.float32)
        z_arr = np.empty((n, 4), dtype=np.float32)
        y_arr = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
        p_arr = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
        scales = np.empty((n,), dtype=np.float32)

        for i in range(n):
            sp = extract_sp_frontend_sample(
                rx_all[i], pci=int(pcis[i]), ssb_index=int(ssb_indices[i]), cfg=conf
            )
            sc = max(float(sp["scale"]), float(conf.eps))
            x_arr[i] = sp["x_sp"].reshape(-1)
            z_arr[i] = sp["z_sp"]
            p_arr[i] = sp["p_576_ri"]
            scales[i] = sc
            y_arr[i] = _complex_576_to_ri_2ch(ht_576_all[i] / sc)

        return {
            "x": torch.from_numpy(x_arr),
            "z_sp": z_arr,
            "y": torch.from_numpy(y_arr),
            "p_576_ri": torch.from_numpy(p_arr),
            "scales": scales,
            "pcis": torch.from_numpy(pcis.astype(np.int64)),
        }

    # Standard 1-layer MLP features via build_one_layer_input_features
    sample0 = build_one_layer_input_features(
        rx_all[0],
        pci=int(pcis[0]),
        ssb_index=int(ssb_indices[0]),
        h_true=ht_all[0],
        pilot_mode=pilot_mode,
        input_mode=feat_input_mode,
        norm_mode=norm_mode,
    )
    in_dim = int(sample0["in_features"])
    x_arr = np.empty((n, in_dim), dtype=np.float32)
    y_arr = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
    p_arr = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
    scales = np.empty((n,), dtype=np.float32)

    x_arr[0] = sample0["x"]
    y_arr[0] = sample0["y"]
    p_arr[0] = sample0["p_576_ri"]
    scales[0] = float(sample0["scale"])

    for i in range(1, n):
        feat = build_one_layer_input_features(
            rx_all[i],
            pci=int(pcis[i]),
            ssb_index=int(ssb_indices[i]),
            h_true=ht_all[i],
            pilot_mode=pilot_mode,
            input_mode=feat_input_mode,
            norm_mode=norm_mode,
        )
        x_arr[i] = feat["x"]
        y_arr[i] = feat["y"]
        p_arr[i] = feat["p_576_ri"]
        scales[i] = float(feat["scale"])

    return {
        "x": torch.from_numpy(x_arr),
        "z_sp": None,
        "y": torch.from_numpy(y_arr),
        "p_576_ri": torch.from_numpy(p_arr),
        "scales": scales,
        "pcis": torch.from_numpy(pcis.astype(np.int64)),
    }


def _reshape_input_for_model(
    x: torch.Tensor,
    model_cfg: Mapping[str, Any],
) -> torch.Tensor:
    if model_cfg["model_family"] == "mlp_mixer":
        kw = model_cfg["model_kwargs"]
        return x.view(x.shape[0], int(kw["in_channels"]), int(kw["grid_freq"]), int(kw["grid_time"]))
    return x


def _model_forward_576(
    model: torch.nn.Module,
    xb: torch.Tensor,
    pci_b: torch.Tensor,
    p_576_ri_b: torch.Tensor,
    model_cfg: Mapping[str, Any],
) -> torch.Tensor:
    family = model_cfg["model_family"]
    out_mode = model_cfg["out_mode"]
    use_inv_phase = (
        model_cfg["norm_mode"] == "blind_align"
        or str(model_cfg["input_mode"]).startswith("stage_a")
    )

    if family == "simple_one_layer_mlp":
        pred_576 = model(xb, pci=pci_b)
    elif family == "mlp_mixer":
        raw_out = model(xb)
        if out_mode == "out_240x4":
            pred_576 = extract_pbch_576_torch(raw_out)
        else:
            pred_576 = raw_out
    else:
        raise ValueError(f"Unsupported model_family: {family!r}")

    if use_inv_phase:
        pred_576 = apply_sp_inverse_phase_torch(pred_576, p_576_ri_b)
    return pred_576


def _build_model_from_cfg(model_cfg: Mapping[str, Any]) -> torch.nn.Module:
    family = model_cfg["model_family"]
    if family == "simple_one_layer_mlp":
        return build_model(
            "simple_one_layer_mlp",
            in_features=int(model_cfg["in_features"]),
            arch_mode=str(model_cfg["arch_mode"]),
            out_mode=str(model_cfg["out_mode"]),
            hidden_dim=int(model_cfg.get("hidden_dim", 512)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    if family == "mlp_mixer":
        return build_model("mlp_mixer", **model_cfg["model_kwargs"])
    raise ValueError(f"Unsupported model_family: {family!r}")


def _compute_preproc_flops(model_cfg: Mapping[str, Any]) -> int:
    in_mode = str(model_cfg["input_mode"])
    if in_mode.startswith("stage_a"):
        return int(STAGE_A_TOTAL_FLOPS)
    return int(
        compute_one_layer_preproc_flops(
            pilot_mode=str(model_cfg["pilot_mode"]),
            input_mode=in_mode,
            norm_mode=str(model_cfg["norm_mode"]),
        )["total_flops"]
    )


# ---------------------------------------------------------------------------
# GPU-Resident Training, Validation, and Inference
# ---------------------------------------------------------------------------


def _eval_val_gpu(
    model: torch.nn.Module,
    val_x_dev: torch.Tensor,
    val_y_dev: torch.Tensor,
    val_pci_dev: torch.Tensor,
    val_p_dev: torch.Tensor,
    val_scales_dev: torch.Tensor,
    val_ht_576_ri_dev: torch.Tensor,
    model_cfg: Mapping[str, Any],
    batch_size: int = 512,
) -> Dict[str, float]:
    model.eval()
    n_val = int(val_x_dev.shape[0])
    loss_sum = 0.0
    nmse_lin_chunks: List[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, n_val, batch_size):
            end = min(start + batch_size, n_val)
            xb = val_x_dev[start:end]
            yb = val_y_dev[start:end]
            pb_pci = val_pci_dev[start:end]
            pb_p = val_p_dev[start:end]
            sc_b = val_scales_dev[start:end]
            ht_b = val_ht_576_ri_dev[start:end]

            pred_576 = _model_forward_576(model, xb, pb_pci, pb_p, model_cfg)
            bs = end - start
            loss_sum += float(F.mse_loss(pred_576, yb).item()) * bs

            pred_restored = pred_576 * sc_b[:, None, None, None]
            err_pow = torch.sum((pred_restored - ht_b) ** 2, dim=(1, 2, 3))
            ref_pow = torch.sum(ht_b ** 2, dim=(1, 2, 3))
            nmse_lin_b = err_pow / torch.clamp(ref_pow, min=_EPS)
            nmse_lin_chunks.append(nmse_lin_b)

    nmse_lin_all = torch.cat(nmse_lin_chunks, dim=0)
    nmse_db_all = 10.0 * torch.log10(torch.clamp(nmse_lin_all, min=_EPS))
    mean_nmse_lin = float(nmse_lin_all.mean().item())
    return {
        "val_loss": loss_sum / max(1, n_val),
        "val_mean_nmse_576_db": float(nmse_db_all.mean().item()),
        "val_lin_nmse_576_db": float(10.0 * math.log10(max(mean_nmse_lin, _EPS))),
    }


def train_model_gpu(
    model_cfg: Mapping[str, Any],
    *,
    train_x_dev: torch.Tensor,
    train_y_dev: torch.Tensor,
    train_pci_dev: torch.Tensor,
    train_p_dev: torch.Tensor,
    val_x_dev: torch.Tensor,
    val_y_dev: torch.Tensor,
    val_pci_dev: torch.Tensor,
    val_p_dev: torch.Tensor,
    val_scales_dev: torch.Tensor,
    val_ht_576_ri_dev: torch.Tensor,
    mu_sp: Optional[np.ndarray],
    std_sp: Optional[np.ndarray],
    out_dir: Path,
    train_cfg: Mapping[str, Any],
    epochs: int,
    device: torch.device,
    resume: bool,
) -> Path:
    """Train one model entirely on GPU tensors with AdamW + Warmup Cosine."""
    run_name = str(model_cfg["run_name"])
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"
    hist_path = run_dir / "history.csv"
    meta_path = run_dir / "train_meta.json"

    if resume and ckpt_path.is_file() and hist_path.is_file() and meta_path.is_file():
        print(f"  [Resume] Reusing {ckpt_path}")
        return ckpt_path

    seed = int(train_cfg["seed"])
    batch_size = int(train_cfg["batch_size"])
    lr = float(train_cfg["lr"])
    betas = (float(train_cfg["betas"][0]), float(train_cfg["betas"][1]))
    weight_decay = float(train_cfg["weight_decay"])
    warmup_epochs = int(train_cfg["warmup_epochs"])
    eta_min = float(train_cfg["eta_min"])
    grad_clip_norm = float(train_cfg["grad_clip_norm"])

    set_seed(seed)
    model = _build_model_from_cfg(model_cfg).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=betas, weight_decay=weight_decay
    )
    eff_warmup = warmup_epochs if epochs >= warmup_epochs else max(1, epochs // 2)
    if eff_warmup > 0 and epochs > eff_warmup:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=eff_warmup
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - eff_warmup, eta_min=eta_min
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = (
            torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[eff_warmup]
            )
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=eta_min
        )

    n_train = int(train_x_dev.shape[0])
    tx_in = _reshape_input_for_model(train_x_dev, model_cfg)
    vx_in = _reshape_input_for_model(val_x_dev, model_cfg)

    best_val_db = float("inf")
    best_epoch = -1
    history_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        loss_sum = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = tx_in[idx]
            yb = train_y_dev[idx]
            pb_pci = train_pci_dev[idx]
            pb_p = train_p_dev[idx]

            optimizer.zero_grad(set_to_none=True)
            pred_576 = _model_forward_576(model, xb, pb_pci, pb_p, model_cfg)
            loss = F.mse_loss(pred_576, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            loss_sum += float(loss.detach().item()) * int(idx.shape[0])

        lr_cur = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = loss_sum / max(1, n_train)

        val_m = _eval_val_gpu(
            model,
            vx_in,
            val_y_dev,
            val_pci_dev,
            val_p_dev,
            val_scales_dev,
            val_ht_576_ri_dev,
            model_cfg,
        )
        val_db = val_m["val_mean_nmse_576_db"]
        history_rows.append(
            {
                "epoch": ep,
                "train_loss": train_loss,
                "val_loss": val_m["val_loss"],
                "val_mean_nmse_576_db": val_db,
                "val_lin_nmse_576_db": val_m["val_lin_nmse_576_db"],
                "lr": lr_cur,
            }
        )

        if val_db < best_val_db:
            best_val_db = val_db
            best_epoch = ep
            torch.save(
                {
                    "run_name": run_name,
                    "method_key": model_cfg["method_key"],
                    "display_label": model_cfg["display_label"],
                    "model_cfg": dict(model_cfg),
                    "mu_sp": mu_sp.tolist() if mu_sp is not None else None,
                    "std_sp": std_sp.tolist() if std_sp is not None else None,
                    "best_epoch": best_epoch,
                    "best_val_mean_nmse_576_db": best_val_db,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

    elapsed_s = time.perf_counter() - t0
    _write_csv(
        hist_path,
        history_rows,
        ["epoch", "train_loss", "val_loss", "val_mean_nmse_576_db", "val_lin_nmse_576_db", "lr"],
    )
    _write_json_strict(
        meta_path,
        {
            "run_name": run_name,
            "display_label": model_cfg["display_label"],
            "params": int(n_params),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "best_val_mean_nmse_576_db": float(best_val_db),
            "train_elapsed_s": float(elapsed_s),
        },
    )
    print(
        f"  [Trained] {run_name:<48} | params={n_params:>9,d} | "
        f"best_ep={best_epoch:>3d} | val_nmse={best_val_db:>7.3f} dB | {elapsed_s:.1f}s"
    )
    return ckpt_path


def predict_from_ckpt(
    ckpt_path: Path,
    x_dev: torch.Tensor,
    pci_dev: torch.Tensor,
    p_dev: torch.Tensor,
    scales_np: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Load best checkpoint and return restored complex [N, 576] predictions."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = ckpt["model_cfg"]
    model = _build_model_from_cfg(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x_in = _reshape_input_for_model(x_dev, model_cfg)
    n = int(x_in.shape[0])
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            pred_576 = _model_forward_576(
                model, x_in[start:end], pci_dev[start:end], p_dev[start:end], model_cfg
            )
            preds.append(pred_576.detach().cpu().numpy())

    pred_np = np.concatenate(preds, axis=0)  # [N, 2, 576, 1]
    pred_c = (
        pred_np[:, 0, :, 0].astype(np.float64)
        + 1j * pred_np[:, 1, :, 0].astype(np.float64)
    ) * scales_np[:, None].astype(np.float64)
    return pred_c


def profile_model_entry(
    model_cfg: Mapping[str, Any],
    *,
    device: torch.device,
    fast_smoke: bool,
) -> Dict[str, Any]:
    """Profile params, exact NN FLOPs, preproc FLOPs, total MFLOPs, and GPU ms/SSB."""
    model = _build_model_from_cfg(model_cfg)
    use_gpu = device.type == "cuda"
    prof_device = device if use_gpu else torch.device("cpu")
    model = model.to(prof_device)

    if model_cfg["model_family"] == "mlp_mixer":
        kw = model_cfg["model_kwargs"]
        in_shape = (1, int(kw["in_channels"]), int(kw["grid_freq"]), int(kw["grid_time"]))
        fwd_kw = None
    else:
        in_shape = (1, int(model_cfg["in_features"]))
        fwd_kw = {"pci": 0} if model_cfg["out_mode"] == "out_243_crop" else None

    prof = profile_model_complexity(
        model,
        input_shape=in_shape,
        device=prof_device,
        warmup=3 if fast_smoke else 10,
        runs=10 if fast_smoke else 30,
        forward_kwargs=fwd_kw,
    )
    nn_total_flops = int(prof["flops"])
    nn_attn_flops = int(prof["attn_flops"])
    nn_linear_flops = nn_total_flops - nn_attn_flops
    preproc_flops = _compute_preproc_flops(model_cfg)
    total_flops = nn_total_flops + preproc_flops
    return {
        "method_key": model_cfg["method_key"],
        "method": model_cfg["display_label"],
        "model_family": model_cfg["model_family"],
        "pilot_mode": model_cfg["pilot_mode"],
        "input_mode": model_cfg["input_mode"],
        "norm_mode": model_cfg["norm_mode"],
        "arch_mode": model_cfg.get("arch_mode", "mlp_mixer"),
        "out_mode": model_cfg["out_mode"],
        "params": int(prof["params"]),
        "nn_linear_flops": nn_linear_flops,
        "nn_attn_flops": nn_attn_flops,
        "nn_total_flops": nn_total_flops,
        "preproc_flops": preproc_flops,
        "total_flops": total_flops,
        "total_mflops": float(total_flops / 1e6),
        "gpu_ms_per_ssb": round(float(prof["latency_ms"]), 4) if use_gpu else "",
    }


# ---------------------------------------------------------------------------
# Classical Baselines & Breakdowns
# ---------------------------------------------------------------------------


def evaluate_classical_baselines_on_split(
    raw_split: Mapping[str, Any],
    cov_by_profile: Mapping[str, np.ndarray],
) -> Tuple[Dict[str, List[Dict[str, float]]], List[Dict[str, Any]]]:
    """Compute LS + 1D Freq Interp and Ideal LMMSE (True R_HH, N_0) for 144-RE and 398-RE."""
    rx_all = raw_split["rx_grid"]
    ht_all = raw_split["h_true_grid"]
    pcis = raw_split["pcis"]
    ssb_indices = raw_split["ssb_indices"]
    nv_all = raw_split["nv_true"]
    cfo_all = raw_split["cfo_hz"]
    sto_all = raw_split["sto_samples"]
    models_all = raw_split["channel_models"]
    n_fft = int(raw_split["n_fft"])
    n_cp = int(raw_split["n_cp"])
    fs_hz = float(raw_split["fs_hz"])
    n = int(rx_all.shape[0])

    per_sample: Dict[str, List[Dict[str, float]]] = {}
    classical_complexity: List[Dict[str, Any]] = []

    for pilot_mode, pm_tag in (("dmrs_only", "144-RE"), ("dmrs_pss_sss", "398-RE")):
        ls_key = f"ls_interp_{pm_tag[:3]}"
        lmmse_key = f"ideal_lmmse_{pm_tag[:3]}"
        per_sample[ls_key] = []
        per_sample[lmmse_key] = []

        for i in range(n):
            h_ls = estimate_ls_interp(
                rx_all[i], pci=int(pcis[i]), ssb_index=int(ssb_indices[i]), pilot_mode=pilot_mode
            )
            per_sample[ls_key].append(
                _compute_per_sample_metrics(
                    extract_pbch_576_from_grid(h_ls),
                    ht_all[i],
                    rx_all[i],
                    pci=int(pcis[i]),
                    noise_var=float(nv_all[i]),
                )
            )
            prof = str(models_all[i])
            h_lmmse = estimate_lmmse_empirical_oracle(
                rx_all[i],
                pci=int(pcis[i]),
                ssb_index=int(ssb_indices[i]),
                cov_full=cov_by_profile[prof],
                noise_var=float(nv_all[i]),
                pilot_mode=pilot_mode,
                cfo_hz=float(cfo_all[i]),
                sto_samples=float(sto_all[i]),
                n_fft=n_fft,
                n_cp=n_cp,
                fs_hz=fs_hz,
            )
            per_sample[lmmse_key].append(
                _compute_per_sample_metrics(
                    extract_pbch_576_from_grid(h_lmmse),
                    ht_all[i],
                    rx_all[i],
                    pci=int(pcis[i]),
                    noise_var=float(nv_all[i]),
                )
            )

        ls_f = estimate_classical_flops("ls_interp", pilot_mode=pilot_mode, n_out=576)
        lmmse_f = estimate_classical_flops("empirical_oracle_lmmse", pilot_mode=pilot_mode, n_out=576)
        classical_complexity.append(
            {
                "method_key": ls_key,
                "method": f"LS + 1D Freq Interp ({pm_tag})",
                "model_family": "classical",
                "pilot_mode": pilot_mode,
                "input_mode": "ls_interp",
                "norm_mode": "none",
                "arch_mode": "classical",
                "out_mode": "out_576",
                "params": 0,
                "nn_linear_flops": 0,
                "nn_attn_flops": 0,
                "nn_total_flops": 0,
                "preproc_flops": int(ls_f["total_flops"]),
                "total_flops": int(ls_f["total_flops"]),
                "total_mflops": float(ls_f["mflops"]),
                "gpu_ms_per_ssb": "",
            }
        )
        classical_complexity.append(
            {
                "method_key": lmmse_key,
                "method": f"Ideal LMMSE (True R_HH, N_0) ({pm_tag})",
                "model_family": "classical",
                "pilot_mode": pilot_mode,
                "input_mode": "pilots",
                "norm_mode": "none",
                "arch_mode": "classical",
                "out_mode": "out_576",
                "params": 0,
                "nn_linear_flops": 0,
                "nn_attn_flops": 0,
                "nn_total_flops": 0,
                "preproc_flops": int(lmmse_f["total_flops"]),
                "total_flops": int(lmmse_f["total_flops"]),
                "total_mflops": float(lmmse_f["mflops"]),
                "gpu_ms_per_ssb": "",
            }
        )

    return per_sample, classical_complexity


def compute_split_breakdowns(
    per_sample: Mapping[str, Sequence[Mapping[str, float]]],
    raw_split: Mapping[str, Any],
    ordered_keys: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    """Compute overall, per-profile, per-SNR-bin, per-DS-bin, and per-speed-bin metrics."""
    snr_all = raw_split["raw_params"][:, 0]
    ds_all = raw_split["raw_params"][:, 2]
    speed_all = raw_split["ue_speed_kmh"]
    models_all = raw_split["channel_models"]

    snr_bins = [
        ("[-15,-10)", lambda v: (-15.0 <= v) & (v < -10.0)),
        ("[-10,-5)", lambda v: (-10.0 <= v) & (v < -5.0)),
        ("[-5,0)", lambda v: (-5.0 <= v) & (v < 0.0)),
        ("[0,5)", lambda v: (0.0 <= v) & (v < 5.0)),
        ("[5,10]", lambda v: (5.0 <= v) & (v <= 10.0)),
    ]
    ds_bins = [
        ("<100ns", lambda v: v < 100.0),
        ("[100,200)ns", lambda v: (100.0 <= v) & (v < 200.0)),
        (">=200ns", lambda v: v >= 200.0),
    ]
    speed_bins = [
        ("<15kmh", lambda v: v < 15.0),
        ("[15,60)kmh", lambda v: (15.0 <= v) & (v < 60.0)),
        (">=60kmh", lambda v: v >= 60.0),
    ]

    def _agg_mask(mask: np.ndarray) -> Dict[str, Dict[str, float]]:
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            return {}
        out: Dict[str, Dict[str, float]] = {}
        for mk, _ in ordered_keys:
            if mk not in per_sample:
                continue
            recs = [per_sample[mk][int(i)] for i in idxs]
            out[mk] = _aggregate_records(recs)
        return out

    by_profile = {
        prof: _agg_mask(models_all == prof)
        for prof in sorted(set(models_all.tolist()))
    }
    by_snr = {lbl: _agg_mask(fn(snr_all)) for lbl, fn in snr_bins}
    by_ds = {lbl: _agg_mask(fn(ds_all)) for lbl, fn in ds_bins}
    by_speed = {lbl: _agg_mask(fn(speed_all)) for lbl, fn in speed_bins}

    return {
        "n_samples": int(len(models_all)),
        "by_channel_model": by_profile,
        "by_snr_bin": by_snr,
        "by_delay_spread_bin": by_ds,
        "by_speed_bin": by_speed,
    }


def _load_cdl_reference_overlays(ref_runs: Mapping[str, str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load run_11..run_14 test summary and complexity rows (relabeling Oracle)."""
    targets = [
        ("run_11", "mlp_mixer_l1_s48", "MLP-Mixer (L=1, C=64) [run_11]"),
        ("run_11", "ce_vit_token_l1_s48", "CE-ViT (Token, L=1, d=128) [run_11]"),
        ("run_13", "sp_sepmixer_v2_l2", "SP-SepMixer v2-L2 (d=40) [run_13]"),
        ("run_14", "simple_mlp_243_drop01", "ExplicitCropMLP (288->1944, drop=0.1) [run_14]"),
    ]
    summary_overlays: List[Dict[str, Any]] = []
    comp_overlays: List[Dict[str, Any]] = []

    for run_tag, mk, label in targets:
        rdir = Path(ref_runs[run_tag])
        ts_path = rdir / "test_split_summary.csv"
        cc_path = rdir / "complexity_comparison.csv"
        if not ts_path.is_file() or not cc_path.is_file():
            continue
        for row in _read_csv_rows(ts_path):
            if row.get("method_key") == mk:
                summary_overlays.append(
                    {
                        "method_key": f"ref_{run_tag}_{mk}",
                        "method": label,
                        "model_family": "ref_overlay",
                        "pilot_mode": "dmrs_only",
                        "input_mode": "ref",
                        "norm_mode": "ref",
                        "arch_mode": "ref",
                        "out_mode": "ref",
                        "n_samples": int(float(row["n_samples"])),
                        "mean_nmse_576_db": float(row["mean_nmse_576_db"]),
                        "lin_mean_nmse_576_db": float(row["lin_mean_nmse_576_db"]),
                        "mean_mse_576_lin": float(row["mean_mse_576_lin"]),
                        "mean_nmse_pbch_432_db": float(row["mean_nmse_pbch_432_db"]),
                        "mean_evm_pct": float(row["mean_evm_pct"]),
                        "params": int(float(row["params"])),
                        "total_mflops": float(row["total_mflops"]),
                        "gpu_ms_per_ssb": row.get("gpu_ms_per_ssb", ""),
                    }
                )
                break
        for row in _read_csv_rows(cc_path):
            if row.get("method_key") == mk:
                comp_overlays.append(
                    {
                        "method_key": f"ref_{run_tag}_{mk}",
                        "method": label,
                        "model_family": "ref_overlay",
                        "pilot_mode": "dmrs_only",
                        "input_mode": "ref",
                        "norm_mode": "ref",
                        "arch_mode": "ref",
                        "out_mode": "ref",
                        "params": int(float(row["params"])),
                        "nn_linear_flops": int(float(row["nn_linear_flops"])),
                        "nn_attn_flops": int(float(row["nn_attn_flops"])),
                        "nn_total_flops": int(float(row["nn_total_flops"])),
                        "preproc_flops": int(float(row.get("ls_preproc_flops", row.get("preproc_flops", 0)))),
                        "total_flops": int(float(row["total_flops"])),
                        "total_mflops": float(row["total_mflops"]),
                        "gpu_ms_per_ssb": row.get("gpu_ms_per_ssb", ""),
                    }
                )
                break
    return summary_overlays, comp_overlays


# ---------------------------------------------------------------------------
# Plotting (Strict Policy: NO Perfect CSI / True Channel)
# ---------------------------------------------------------------------------


def _plot_cdl_io_norm_matrix(
    summary_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Plot 144-RE CDL-C/D NMSE across input_mode x norm_mode x arch_mode."""
    by_key = {r["method_key"]: r for r in summary_rows}
    input_modes = ["flat_pilots", "flat_pilots_pci", "ls_interp", "zf_mask_grid", "stage_a_xsp", "stage_a_xsp_zsp"]
    norm_modes = ["none", "rms_only", "blind_align"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, arch in zip(axes, ("linear", "mlp1")):
        mat = np.full((len(input_modes), len(norm_modes)), np.nan, dtype=np.float64)
        for i, im in enumerate(input_modes):
            for j, nm in enumerate(norm_modes):
                k = f"olp_144_{im}_{nm}_{arch}_out_576"
                if k in by_key:
                    mat[i, j] = float(by_key[k]["mean_nmse_576_db"])

        im_plot = ax.imshow(mat, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(norm_modes)))
        ax.set_xticklabels(norm_modes, rotation=20)
        ax.set_yticks(range(len(input_modes)))
        ax.set_yticklabels(input_modes)
        ax.set_title(f"144-RE CDL-C/D ({arch}, out_576)")
        for i in range(len(input_modes)):
            for j in range(len(norm_modes)):
                val = mat[i, j]
                txt = f"{val:.2f}" if math.isfinite(val) else "—"
                ax.text(j, i, txt, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        fig.colorbar(im_plot, ax=ax, label="Mean NMSE-576 (dB)")

    fig.suptitle("Part A (CDL-C/D): 1-Layer MLP Input x Norm Matrix (144-RE)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_cdl_snr_curves(
    breakdowns: Mapping[str, Any],
    summary_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Plot NMSE vs SNR bin on CDL-C/D for key 144-RE & 398-RE contenders + Classical Refs."""
    snr_bins = list(breakdowns["by_snr_bin"].keys())
    by_key = {r["method_key"]: r for r in summary_rows}
    candidates = [
        ("ls_interp_144", "LS + 1D Freq Interp (144-RE)", "--", "x", "#7f7f7f"),
        ("ls_interp_398", "LS + 1D Freq Interp (398-RE)", ":", "x", "#555555"),
        ("olp_144_flat_pilots_none_mlp1_out_576", "144-RE flat_pilots (none, MLP1)", "-", "o", "#1f77b4"),
        ("olp_144_flat_pilots_blind_align_mlp1_out_576", "144-RE flat_pilots (blind_align, MLP1)", "-", "s", "#ff7f0e"),
        ("olp_144_ls_interp_blind_align_mlp1_out_576", "144-RE ls_interp (blind_align, MLP1)", "-", "D", "#9467bd"),
        ("olp_144_stage_a_xsp_blind_align_mlp1_out_576", "144-RE stage_a_xsp (MLP1)", "-", "P", "#d62728"),
        ("olp_398_flat_pilots_blind_align_mlp1_out_576", "398-RE flat_pilots (blind_align, MLP1)", "-", "*", "#17becf"),
        ("ideal_lmmse_144", "Ideal LMMSE (True R_HH, N_0) (144-RE)", "-.", "^", "#2ca02c"),
        ("ideal_lmmse_398", "Ideal LMMSE (True R_HH, N_0) (398-RE)", "-.", "v", "#006400"),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    x_pos = np.arange(len(snr_bins))
    for mk, lbl, ls, marker, col in candidates:
        if mk not in by_key:
            continue
        ys = []
        for b in snr_bins:
            entry = breakdowns["by_snr_bin"][b].get(mk)
            ys.append(float(entry["mean_nmse_576_db"]) if entry else float("nan"))
        ax.plot(x_pos, ys, linestyle=ls, marker=marker, color=col, linewidth=1.9, label=lbl)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(snr_bins)
    ax.set_xlabel("SNR Bin (dB)")
    ax.set_ylabel("Mean 576-RE NMSE (dB)")
    ax.set_title("CDL-C/D Test Split: NMSE vs SNR Bin (144-RE & 398-RE)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_144_vs_398_and_outputs(
    summary_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Plot 144-RE vs 398-RE & output head comparison (out_576 vs out_243_crop vs out_240x4)."""
    by_key = {r["method_key"]: r for r in summary_rows}
    items = [
        ("144 flat (none, lin, 576)", "olp_144_flat_pilots_none_linear_out_576"),
        ("144 flat (none, mlp1, 576)", "olp_144_flat_pilots_none_mlp1_out_576"),
        ("144 flat (none, mlp1, 243crop)", "olp_144_flat_pilots_none_mlp1_out_243_crop"),
        ("144 flat (none, mlp1, 240x4)", "olp_144_flat_pilots_none_mlp1_out_240x4"),
        ("144 flat (align, mlp1, 576)", "olp_144_flat_pilots_blind_align_mlp1_out_576"),
        ("144 flat (align, mlp1, 243crop)", "olp_144_flat_pilots_blind_align_mlp1_out_243_crop"),
        ("398 flat (none, mlp1, 576)", "olp_398_flat_pilots_none_mlp1_out_576"),
        ("398 flat (none, mlp1, 243crop)", "olp_398_flat_pilots_none_mlp1_out_243_crop"),
        ("398 flat (none, mlp1, 240x4)", "olp_398_flat_pilots_none_mlp1_out_240x4"),
        ("398 flat (align, mlp1, 576)", "olp_398_flat_pilots_blind_align_mlp1_out_576"),
        ("Ideal LMMSE (144-RE)", "ideal_lmmse_144"),
        ("Ideal LMMSE (398-RE)", "ideal_lmmse_398"),
    ]
    labels, vals = [], []
    for lbl, mk in items:
        if mk in by_key:
            labels.append(lbl)
            vals.append(float(by_key[mk]["mean_nmse_576_db"]))

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    y_pos = np.arange(len(labels))
    colors = [
        "#2ca02c" if "Ideal LMMSE" in lbl else ("#17becf" if lbl.startswith("398") else "#1f77b4")
        for lbl in labels
    ]
    ax.barh(y_pos, vals, color=colors, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean 576-RE NMSE (dB) [lower is better]")
    ax.set_title("CDL-C/D: 144-RE vs 398-RE & Output Head Parameterization")
    ax.grid(True, axis="x", alpha=0.3)
    for idx, v in enumerate(vals):
        ax.text(v, idx, f" {v:.2f} dB", va="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_tdl_ood_vs_mlpmixer(
    ood_summary_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Plot TDL-AE OOD NMSE vs MFLOPs comparing 1-layer MLPs, MLP-Mixer, and Ideal LMMSE."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for r in ood_summary_rows:
        mk = str(r["method_key"])
        fam = str(r["model_family"])
        x = max(float(r["total_mflops"]), 1e-4)
        y = float(r["mean_nmse_576_db"])
        if fam == "mlp_mixer":
            ax.scatter(x, y, c="#d62728", marker="D", s=80, zorder=5)
            ax.annotate(r["method"], (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.5, color="#d62728")
        elif "ideal_lmmse" in mk:
            ax.scatter(x, y, c="#2ca02c", marker="^", s=90, zorder=5)
            ax.annotate(r["method"], (x, y), xytext=(5, -8), textcoords="offset points", fontsize=7.5, color="#2ca02c")
        elif "ls_interp" in mk and fam == "classical":
            ax.scatter(x, y, c="#7f7f7f", marker="x", s=70, zorder=4)
            ax.annotate(r["method"], (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.5, color="#555555")
        else:
            col = "#17becf" if r["pilot_mode"] == "dmrs_pss_sss" else "#1f77b4"
            ax.scatter(x, y, c=col, marker="o", s=55, alpha=0.85)
            if r["norm_mode"] == "blind_align" or "stage_a" in mk:
                ax.annotate(mk.replace("olp_", ""), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7)

    ax.set_xscale("log")
    ax.set_xlabel("Total Inference MFLOPs (log scale)")
    ax.set_ylabel("OOD Test (TDL-A/E) Mean 576-RE NMSE (dB)")
    ax.set_title("TDL-BCD -> TDL-AE OOD: 1-Layer MLPs vs MLP-Mixer (L=1, C=64) vs Ideal LMMSE")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_tdl_id_vs_ood_gap(
    ood_summary_rows: Sequence[Mapping[str, Any]],
    id_summary_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Plot ID (TDL-BCD) vs OOD (TDL-AE) NMSE comparison."""
    id_by_key = {r["method_key"]: r for r in id_summary_rows}
    labels, id_vals, ood_vals = [], [], []
    for r in ood_summary_rows:
        mk = str(r["method_key"])
        if mk not in id_by_key:
            continue
        labels.append(mk.replace("olp_", "").replace("mlpmixer_", "mixer_"))
        ood_vals.append(float(r["mean_nmse_576_db"]))
        id_vals.append(float(id_by_key[mk]["mean_nmse_576_db"]))

    y_pos = np.arange(len(labels))
    h = 0.38
    fig, ax = plt.subplots(figsize=(10.5, max(6.0, 0.32 * len(labels))))
    ax.barh(y_pos - h / 2, id_vals, height=h, color="#1f77b4", alpha=0.85, label="ID Test (TDL-B/C/D)")
    ax.barh(y_pos + h / 2, ood_vals, height=h, color="#ff7f0e", alpha=0.85, label="OOD Test (TDL-A/E)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean 576-RE NMSE (dB) [lower is better]")
    ax.set_title("TDL-BCD -> TDL-AE: In-Distribution vs Out-of-Distribution Generalization Gap")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experiment Runner (Shared for Part A & Part B)
# ---------------------------------------------------------------------------


def _run_suite(
    *,
    suite_name: str,
    models_cfg: Sequence[Mapping[str, Any]],
    train_cfg: Mapping[str, Any],
    dataset_path: Path,
    test_split_name: str,
    oracle_cov_split_for_test: str,
    id_test_dataset_path: Optional[Path],
    output_dir: Path,
    device: torch.device,
    epochs: int,
    max_samples: Optional[int],
    resume: bool,
    fast_smoke: bool,
    ref_runs: Optional[Mapping[str, str]] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print("\n======================================================================")
    print(f"Running {suite_name} -> {output_dir}")
    print(f"Dataset: {dataset_path} | epochs={epochs} | max_samples={max_samples} | device={device}")
    print("======================================================================")

    raw_train = load_raw_split(dataset_path, "train", max_samples=max_samples)
    raw_val = load_raw_split(dataset_path, "val", max_samples=max_samples)
    raw_test = load_raw_split(dataset_path, test_split_name, max_samples=max_samples)
    raw_test_id = (
        load_raw_split(id_test_dataset_path, "test", max_samples=max_samples)
        if id_test_dataset_path is not None
        else None
    )

    # Zero-leakage empirical covariances
    cov_test = build_oracle_cov_by_profile_from_split(
        dataset_path,
        oracle_cov_split_for_test,
        disjoint_check_ids=raw_test["realization_ids"],
    )
    cov_test_id = (
        build_oracle_cov_by_profile_from_split(
            dataset_path,
            "train",
            disjoint_check_ids=raw_test_id["realization_ids"],
        )
        if raw_test_id is not None
        else None
    )

    # Group models by (pilot_mode, feat_input_mode, norm_mode) to deduplicate feature extraction
    groups: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = {}
    for m in models_cfg:
        in_mode = str(m["input_mode"])
        feat_im = "stage_a" if in_mode.startswith("stage_a") else in_mode
        gkey = (str(m["pilot_mode"]), feat_im, str(m["norm_mode"]))
        groups.setdefault(gkey, []).append(m)

    per_sample_test: Dict[str, List[Dict[str, float]]] = {}
    per_sample_test_id: Dict[str, List[Dict[str, float]]] = {}
    complexity_rows: List[Dict[str, Any]] = []

    val_ht_576_ri_dev = torch.stack(
        [
            torch.from_numpy(np.real(raw_val["h_true_576"]).astype(np.float32)),
            torch.from_numpy(np.imag(raw_val["h_true_576"]).astype(np.float32)),
        ],
        dim=1,
    ).unsqueeze(-1).to(device)

    for (pm, feat_im, nm), group_models in groups.items():
        print(f"\n[Feature Group] pilot={pm}, input={feat_im}, norm={nm} ({len(group_models)} models)")
        f_tr = extract_features_for_split(raw_train, pilot_mode=pm, feat_input_mode=feat_im, norm_mode=nm)
        f_va = extract_features_for_split(raw_val, pilot_mode=pm, feat_input_mode=feat_im, norm_mode=nm)
        f_te = extract_features_for_split(raw_test, pilot_mode=pm, feat_input_mode=feat_im, norm_mode=nm)
        f_te_id = (
            extract_features_for_split(raw_test_id, pilot_mode=pm, feat_input_mode=feat_im, norm_mode=nm)
            if raw_test_id is not None
            else None
        )

        mu_sp: Optional[np.ndarray] = None
        std_sp: Optional[np.ndarray] = None
        if feat_im == "stage_a":
            mu_sp, std_sp = compute_sp_zscore_stats(f_tr["z_sp"])

        # Move shared group tensors to GPU once
        tr_y_dev = f_tr["y"].to(device)
        tr_pci_dev = f_tr["pcis"].to(device)
        tr_p_dev = f_tr["p_576_ri"].to(device)

        va_y_dev = f_va["y"].to(device)
        va_pci_dev = f_va["pcis"].to(device)
        va_p_dev = f_va["p_576_ri"].to(device)
        va_scales_dev = torch.from_numpy(f_va["scales"]).to(device)

        te_pci_dev = f_te["pcis"].to(device)
        te_p_dev = f_te["p_576_ri"].to(device)

        if f_te_id is not None:
            te_id_pci_dev = f_te_id["pcis"].to(device)
            te_id_p_dev = f_te_id["p_576_ri"].to(device)

        # Cache GPU x tensors for base vs zsp
        x_cache_dev: Dict[bool, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}

        def _get_x_devs(with_zsp: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
            if with_zsp in x_cache_dev:
                return x_cache_dev[with_zsp]
            if not with_zsp:
                res = (
                    f_tr["x"].to(device),
                    f_va["x"].to(device),
                    f_te["x"].to(device),
                    f_te_id["x"].to(device) if f_te_id is not None else None,
                )
            else:
                assert mu_sp is not None and std_sp is not None
                z_tr = torch.from_numpy(apply_sp_zscore(f_tr["z_sp"], mu_sp, std_sp))
                z_va = torch.from_numpy(apply_sp_zscore(f_va["z_sp"], mu_sp, std_sp))
                z_te = torch.from_numpy(apply_sp_zscore(f_te["z_sp"], mu_sp, std_sp))
                tx = torch.cat([f_tr["x"], z_tr], dim=1).to(device)
                vx = torch.cat([f_va["x"], z_va], dim=1).to(device)
                tex = torch.cat([f_te["x"], z_te], dim=1).to(device)
                if f_te_id is not None:
                    z_id = torch.from_numpy(apply_sp_zscore(f_te_id["z_sp"], mu_sp, std_sp))
                    teidx = torch.cat([f_te_id["x"], z_id], dim=1).to(device)
                else:
                    teidx = None
                res = (tx, vx, tex, teidx)
            x_cache_dev[with_zsp] = res
            return res

        for m_cfg in group_models:
            with_zsp = str(m_cfg["input_mode"]) == "stage_a_xsp_zsp"
            tr_x_dev, va_x_dev, te_x_dev, te_id_x_dev = _get_x_devs(with_zsp)

            ckpt_path = train_model_gpu(
                m_cfg,
                train_x_dev=tr_x_dev,
                train_y_dev=tr_y_dev,
                train_pci_dev=tr_pci_dev,
                train_p_dev=tr_p_dev,
                val_x_dev=va_x_dev,
                val_y_dev=va_y_dev,
                val_pci_dev=va_pci_dev,
                val_p_dev=va_p_dev,
                val_scales_dev=va_scales_dev,
                val_ht_576_ri_dev=val_ht_576_ri_dev,
                mu_sp=mu_sp if with_zsp else None,
                std_sp=std_sp if with_zsp else None,
                out_dir=output_dir,
                train_cfg=train_cfg,
                epochs=epochs,
                device=device,
                resume=resume,
            )

            comp_row = profile_model_entry(m_cfg, device=device, fast_smoke=fast_smoke)
            complexity_rows.append(comp_row)

            mk = str(m_cfg["method_key"])
            preds_te = predict_from_ckpt(
                ckpt_path, te_x_dev, te_pci_dev, te_p_dev, f_te["scales"], device=device
            )
            per_sample_test[mk] = [
                _compute_per_sample_metrics(
                    preds_te[i],
                    raw_test["h_true_grid"][i],
                    raw_test["rx_grid"][i],
                    pci=int(raw_test["pcis"][i]),
                    noise_var=float(raw_test["nv_true"][i]),
                )
                for i in range(int(raw_test["rx_grid"].shape[0]))
            ]

            if raw_test_id is not None and te_id_x_dev is not None and f_te_id is not None:
                preds_id = predict_from_ckpt(
                    ckpt_path, te_id_x_dev, te_id_pci_dev, te_id_p_dev, f_te_id["scales"], device=device
                )
                per_sample_test_id[mk] = [
                    _compute_per_sample_metrics(
                        preds_id[i],
                        raw_test_id["h_true_grid"][i],
                        raw_test_id["rx_grid"][i],
                        pci=int(raw_test_id["pcis"][i]),
                        noise_var=float(raw_test_id["nv_true"][i]),
                    )
                    for i in range(int(raw_test_id["rx_grid"].shape[0]))
                ]

        # Clean GPU memory between feature groups
        x_cache_dev.clear()
        tr_x_dev = va_x_dev = te_x_dev = te_id_x_dev = None  # type: ignore[assignment]
        del tr_x_dev, va_x_dev, te_x_dev, te_id_x_dev
        del tr_y_dev, tr_pci_dev, tr_p_dev, va_y_dev, va_pci_dev, va_p_dev, va_scales_dev
        del te_pci_dev, te_p_dev
        if f_te_id is not None:
            del te_id_pci_dev, te_id_p_dev
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    del val_ht_576_ri_dev
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Classical baselines (144-RE & 398-RE LS + Ideal LMMSE)
    print("\n[Classical Baselines] Evaluating 144-RE & 398-RE LS and Ideal LMMSE (True R_HH, N_0)...")
    cls_test, cls_comp = evaluate_classical_baselines_on_split(raw_test, cov_test)
    per_sample_test.update(cls_test)
    complexity_rows.extend(cls_comp)

    if raw_test_id is not None and cov_test_id is not None:
        cls_id, _ = evaluate_classical_baselines_on_split(raw_test_id, cov_test_id)
        per_sample_test_id.update(cls_id)

    comp_by_key = {r["method_key"]: r for r in complexity_rows}

    def _build_summary_rows(ps_dict: Mapping[str, List[Dict[str, float]]]) -> List[Dict[str, Any]]:
        agg = {mk: _aggregate_records(recs) for mk, recs in ps_dict.items()}
        ls144_db = agg.get("ls_interp_144", {}).get("mean_nmse_576_db", float("nan"))
        ora144_db = agg.get("ideal_lmmse_144", {}).get("mean_nmse_576_db", float("nan"))
        rows: List[Dict[str, Any]] = []
        for mk, m in agg.items():
            c = comp_by_key[mk]
            m_db = float(m["mean_nmse_576_db"])
            rows.append(
                {
                    "method_key": mk,
                    "method": c["method"],
                    "model_family": c["model_family"],
                    "pilot_mode": c["pilot_mode"],
                    "input_mode": c["input_mode"],
                    "norm_mode": c["norm_mode"],
                    "arch_mode": c["arch_mode"],
                    "out_mode": c["out_mode"],
                    "n_samples": int(m["n_samples"]),
                    "mean_nmse_576_db": m_db,
                    "delta_vs_oracle_144_db": m_db - ora144_db if math.isfinite(ora144_db) else float("nan"),
                    "gain_vs_ls_144_db": ls144_db - m_db if math.isfinite(ls144_db) else float("nan"),
                    "lin_mean_nmse_576_db": float(m["lin_mean_nmse_576_db"]),
                    "mean_mse_576_lin": float(m["mean_mse_576_lin"]),
                    "mean_nmse_pbch_432_db": float(m["mean_nmse_pbch_432_db"]),
                    "mean_evm_pct": float(m["mean_evm_pct"]),
                    "params": int(c["params"]),
                    "total_mflops": float(c["total_mflops"]),
                    "gpu_ms_per_ssb": c["gpu_ms_per_ssb"],
                }
            )
        return rows

    summary_rows = _build_summary_rows(per_sample_test)

    # Overlay run_11..run_14 references in Part A (CDL-C/D)
    if ref_runs is not None and not fast_smoke:
        ref_sum, ref_comp = _load_cdl_reference_overlays(ref_runs)
        ora144_db = next(
            (r["mean_nmse_576_db"] for r in summary_rows if r["method_key"] == "ideal_lmmse_144"),
            float("nan"),
        )
        ls144_db = next(
            (r["mean_nmse_576_db"] for r in summary_rows if r["method_key"] == "ls_interp_144"),
            float("nan"),
        )
        for rr in ref_sum:
            rr["delta_vs_oracle_144_db"] = rr["mean_nmse_576_db"] - ora144_db
            rr["gain_vs_ls_144_db"] = ls144_db - rr["mean_nmse_576_db"]
        summary_rows.extend(ref_sum)
        complexity_rows.extend(ref_comp)

    summary_rows.sort(key=lambda r: float(r["mean_nmse_576_db"]))
    complexity_rows.sort(key=lambda r: (int(r["total_flops"]), str(r["method_key"])))

    sum_fields = list(summary_rows[0].keys())
    comp_fields = list(complexity_rows[0].keys())
    _write_csv(output_dir / "test_split_summary.csv", summary_rows, sum_fields)
    _write_csv(output_dir / "complexity_comparison.csv", complexity_rows, comp_fields)

    ordered_keys = [(r["method_key"], r["method"]) for r in summary_rows if r["method_key"] in per_sample_test]
    breakdowns: Dict[str, Any] = {
        "test": compute_split_breakdowns(per_sample_test, raw_test, ordered_keys),
    }

    id_summary_rows: Optional[List[Dict[str, Any]]] = None
    if raw_test_id is not None:
        id_summary_rows = _build_summary_rows(per_sample_test_id)
        id_summary_rows.sort(key=lambda r: float(r["mean_nmse_576_db"]))
        id_by_key = {r["method_key"]: r for r in id_summary_rows}
        for r in summary_rows:
            mk = r["method_key"]
            if mk in id_by_key:
                r["id_mean_nmse_576_db"] = id_by_key[mk]["mean_nmse_576_db"]
                r["ood_minus_id_gap_db"] = r["mean_nmse_576_db"] - id_by_key[mk]["mean_nmse_576_db"]
        _write_csv(output_dir / "test_split_summary.csv", summary_rows, list(summary_rows[0].keys()))
        _write_csv(output_dir / "test_id_split_summary.csv", id_summary_rows, list(id_summary_rows[0].keys()))
        breakdowns["test_id"] = compute_split_breakdowns(per_sample_test_id, raw_test_id, ordered_keys)

    _write_json_strict(output_dir / "test_split_breakdowns.json", breakdowns)

    # Plots
    if ref_runs is not None or "cdl" in suite_name.lower():
        _plot_cdl_io_norm_matrix(summary_rows, output_dir / "plot_cdl_io_norm_matrix.png")
        _plot_cdl_snr_curves(breakdowns["test"], summary_rows, output_dir / "plot_cdl_snr_curves.png")
        _plot_144_vs_398_and_outputs(summary_rows, output_dir / "plot_144_vs_398_and_outputs.png")
    else:
        _plot_tdl_ood_vs_mlpmixer(summary_rows, output_dir / "plot_tdl_ood_vs_mlpmixer.png")
        if id_summary_rows is not None:
            _plot_tdl_id_vs_ood_gap(summary_rows, id_summary_rows, output_dir / "plot_tdl_id_vs_ood_gap.png")

    summary_payload = {
        "suite_name": suite_name,
        "dataset_path": str(dataset_path),
        "id_test_dataset_path": str(id_test_dataset_path) if id_test_dataset_path else None,
        "fast_smoke": bool(fast_smoke),
        "epochs": int(epochs),
        "n_models_trained": len(models_cfg),
        "test_split_summary": summary_rows,
        "complexity_comparison": complexity_rows,
    }
    _write_json_strict(output_dir / "summary.json", summary_payload)

    # Markdown report
    lines = [
        f"# {suite_name}",
        "",
        f"- Dataset: `{dataset_path}`",
        f"- Epochs: `{epochs}`, Seed: `{train_cfg['seed']}`, Batch Size: `{train_cfg['batch_size']}`",
        f"- Models trained: `{len(models_cfg)}`",
        "",
        "## Test Split Summary (Top 15 by Mean 576-RE NMSE)",
        "",
        "| Method | Pilot | Params | MFLOPs | Mean NMSE-576 (dB) | Gain vs LS-144 (dB) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in summary_rows[:15]:
        lines.append(
            f"| {r['method']} | {r['pilot_mode']} | {r['params']:,} | "
            f"{r['total_mflops']:.4f} | {r['mean_nmse_576_db']:.3f} | {r['gain_vs_ls_144_db']:.3f} |"
        )
    (output_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Done] {suite_name} artifacts written to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 1-Layer MLP Channel Estimation Benchmark (CDL-C/D & TDL-BCD->AE)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark_one_layer_mlp.json"),
        help="Path to benchmark JSON config.",
    )
    parser.add_argument("--cdl-only", action="store_true", help="Run Part A (CDL-C/D) only.")
    parser.add_argument("--tdl-only", action="store_true", help="Run Part B (TDL-BCD -> TDL-AE) only.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing checkpoints if present.")
    parser.add_argument(
        "--fast-smoke",
        action="store_true",
        help="Run fast smoke verification (epochs=3, max_samples=128, separate smoke output dirs).",
    )
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device ('auto', 'cuda', 'cpu').")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cdl_only and args.tdl_only:
        raise ValueError("Cannot set both --cdl-only and --tdl-only.")

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    device = resolve_device(args.device)
    train_cfg = cfg["training"]
    epochs = 3 if args.fast_smoke else int(train_cfg["epochs"])
    max_samples = 128 if args.fast_smoke else None

    if not args.tdl_only:
        part_a = cfg["part_a_cdl"]
        out_a = Path(part_a["smoke_output_dir"] if args.fast_smoke else part_a["output_dir"])
        _run_suite(
            suite_name="Part A: CDL-C/D 1-Layer MLP Benchmark (run_15)",
            models_cfg=part_a["models"],
            train_cfg=train_cfg,
            dataset_path=Path(part_a["dataset_path"]),
            test_split_name="test",
            oracle_cov_split_for_test="train",
            id_test_dataset_path=None,
            output_dir=out_a,
            device=device,
            epochs=epochs,
            max_samples=max_samples,
            resume=args.resume,
            fast_smoke=args.fast_smoke,
            ref_runs=part_a.get("reference_runs"),
        )

    if not args.cdl_only:
        part_b = cfg["part_b_tdl"]
        ds_b = Path(part_b["dataset_path"])
        ds_b_id = Path(part_b["id_test_dataset_path"])
        if args.fast_smoke and not ds_b.is_file():
            ds_b = Path(part_b["smoke_dataset_fallback"])
            ds_b_id = Path(part_b["smoke_id_test_fallback"])
        out_b = Path(part_b["smoke_output_dir"] if args.fast_smoke else part_b["output_dir"])
        _run_suite(
            suite_name="Part B: TDL-BCD -> TDL-AE 1-Layer MLP Benchmark (run_16)",
            models_cfg=part_b["models"],
            train_cfg=train_cfg,
            dataset_path=ds_b,
            test_split_name="test",
            oracle_cov_split_for_test="val",
            id_test_dataset_path=ds_b_id,
            output_dir=out_b,
            device=device,
            epochs=epochs,
            max_samples=max_samples,
            resume=args.resume,
            fast_smoke=args.fast_smoke,
            ref_runs=None,
        )


if __name__ == "__main__":
    main()
