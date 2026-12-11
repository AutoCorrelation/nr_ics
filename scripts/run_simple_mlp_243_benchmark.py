"""Explicit 243->240x4 PCI-Cropped MLP (144-RE Raw LS) Benchmark & Comparison Script.

Trains ``ExplicitCropMLP`` (``288 -> 500 -> 250 -> 120 -> 1944``, raw 144-RE DM-RS LS
without normalization or phase alignment, cropped by ``3 - (PCI mod 4)`` to ``[2, 240, 4]``)
under exact ``run_11`` / ``run_12`` / ``run_13`` conditions (``seed=42``, 300 epochs,
``bs=256``, ``AdamW``, PBCH 576-RE MSE/NMSE) and overlays results against ``run_11``
(``LS``, ``MLP-Mixer``, ``CE-ViT``, ``Empirical Oracle``), ``run_12`` (``A3``), and
``run_13`` (``SP-SepMixer v2-L1``, ``v2-L2``, ``v2-L1-Wide``).
"""

from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.generate_data import make_3gpp_tx_grid_fn
from scripts.run_3gpp_3p5g_dl_benchmark import (
    _aggregate_records,
    _attach_relative_deltas,
    _build_train_oracle_cov_by_profile,
    _compute_per_sample_metrics,
    _decode_str_array,
    _eval_oracle_on_sweep_chunk,
    _index_ref_sweep_csv,
    _read_csv_rows,
    _sync_cal_gen_rng_state,
    _write_csv,
    _write_json_strict,
)
from scripts.run_sp_sepmixer_benchmark import (
    _load_run11_complexity,
    _load_run11_test_references,
)
from scripts.train_kd import resolve_device, set_seed
from scripts.verify_classical_baselines_3gpp import (
    _build_td_generator,
    _format_snr_label,
    _get_or_build_oracle_cov,
    _sample_fixed_operating_params,
)
from src.baselines.lmmse import estimate_lmmse_empirical_oracle
from src.baselines.ls import estimate_ls_interp
from src.data.dataset import SSBChannelDataset, verify_no_data_leakage
from src.data.td_channel import (
    SPEED_OF_LIGHT_MPS,
    TDRealizationParams,
    kmh_to_mps,
    speed_mps_to_doppler_hz,
)
from src.eval.metrics import profile_model_complexity
from src.features.pilots import (
    PBCH_DMRS_NUM_RE,
    compute_ls_pilots,
    extract_pbch_576_from_grid,
)
from src.models.factory import build_model, count_parameters
from src.models.simple_mlp_243 import extract_pbch_576_torch

_EPS: float = 1e-12
PILOT_MODE: str = "dmrs_only"
RAW_LS_PREPROC_FLOPS: int = 6 * 144  # 864 FLOPs: 144 complex Y/X pilot divisions only

ORDERED_DISPLAY_LABELS: Dict[str, str] = {
    "ls_interp": "LS + 1D Freq Interp",
    "simple_mlp_243": "ExplicitCropMLP (288->1944, Raw LS, drop=0.0)",
    "simple_mlp_243_drop01": "ExplicitCropMLP (288->1944, Raw LS, drop=0.1)",
    "a3_sp_sepmixer_bridge": "A3: SP-SepMixer v1 (Bridge-Gap)",
    "sp_sepmixer_v2_l1": "SP-SepMixer v2-L1 (d=48)",
    "sp_sepmixer_v2_l2": "SP-SepMixer v2-L2 (d=40)",
    "sp_sepmixer_v2_l1_wide": "SP-SepMixer v2-L1-Wide (d=64)",
    "mlp_mixer_l1_s48": "MLP-Mixer (L=1, C=64)",
    "ce_vit_token_l1_s48": "CE-ViT (Token, L=1, d=128)",
    "empirical_oracle_lmmse": "Genie-Aligned Empirical Oracle",
}

METHOD_STYLE: Dict[str, Dict[str, Any]] = {
    "ls_interp": {"color": "#7f7f7f", "marker": "x", "linestyle": "--", "linewidth": 1.6},
    "simple_mlp_243": {"color": "#000000", "marker": "P", "linestyle": "-", "linewidth": 2.3},
    "simple_mlp_243_drop01": {"color": "#8c564b", "marker": "X", "linestyle": "-", "linewidth": 2.3},
    "a3_sp_sepmixer_bridge": {"color": "#9467bd", "marker": "v", "linestyle": ":", "linewidth": 1.9},
    "sp_sepmixer_v2_l1": {"color": "#17becf", "marker": "p", "linestyle": "-", "linewidth": 2.0},
    "sp_sepmixer_v2_l2": {"color": "#1f77b4", "marker": "*", "linestyle": "-", "linewidth": 2.2},
    "sp_sepmixer_v2_l1_wide": {"color": "#e377c2", "marker": "D", "linestyle": "-", "linewidth": 1.9},
    "mlp_mixer_l1_s48": {"color": "#d62728", "marker": "o", "linestyle": "--", "linewidth": 1.8},
    "ce_vit_token_l1_s48": {"color": "#ff7f0e", "marker": "s", "linestyle": "--", "linewidth": 1.8},
    "empirical_oracle_lmmse": {"color": "#2ca02c", "marker": "^", "linestyle": "-.", "linewidth": 1.9},
}


def _resolve_model_cfgs(cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    if "models" in cfg and isinstance(cfg["models"], list):
        return [dict(m) for m in cfg["models"]]
    return [dict(cfg["model"])]


def _extract_raw_ls_288(rx_grid: np.ndarray, pci: int, ssb_index: int) -> np.ndarray:
    """Extract raw unnormalized, unaligned 144-RE DM-RS LS vector [288] = [Re(144), Im(144)]."""
    h_ls_p, _, _ = compute_ls_pilots(rx_grid, pci=pci, ssb_index=ssb_index, pilot_mode=PILOT_MODE)
    out = np.empty((288,), dtype=np.float32)
    out[:144] = np.real(h_ls_p).astype(np.float32)
    out[144:] = np.imag(h_ls_p).astype(np.float32)
    return out


def _complex_576_to_ri_2ch(h_c: np.ndarray) -> np.ndarray:
    out = np.empty((2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
    out[0, :, 0] = np.real(h_c).astype(np.float32)
    out[1, :, 0] = np.imag(h_c).astype(np.float32)
    return out


def load_split_raw_ls_tensors(
    dataset_path: Path,
    split: str,
    *,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Load HDF5 split (zero leakage) and build raw 288-dim LS + unnormalized 576-RE targets."""
    with h5py.File(dataset_path, "r") as h5f:
        rf_baked = bool(h5f.attrs.get("rf_impairments_baked", False))
        if not rf_baked:
            raise ValueError(f"Expected rf_impairments_baked=True on {dataset_path}, got {rf_baked!r}.")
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
        x_288 = np.empty((n, 288), dtype=np.float32)
        y_576 = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
        h_true_576 = np.empty((n, PBCH_DMRS_NUM_RE), dtype=np.complex128)
        h_true_grid = np.empty((n, 240, 4), dtype=np.complex64)
        rx_grid = np.empty((n, 240, 4), dtype=np.complex64)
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
            pci = int(item["pci"])
            ssb_idx = int(item["ssb_index"])

            ht_576 = extract_pbch_576_from_grid(ht_np).astype(np.complex128)
            x_288[idx] = _extract_raw_ls_288(rx_np, pci=pci, ssb_index=ssb_idx)
            y_576[idx] = _complex_576_to_ri_2ch(ht_576)
            h_true_576[idx] = ht_576
            h_true_grid[idx] = ht_np
            rx_grid[idx] = rx_np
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
        "x_288": torch.from_numpy(x_288),
        "y_576": torch.from_numpy(y_576),
        "pcis_t": torch.from_numpy(pcis),
        "h_true_576": h_true_576,
        "h_true_grid": h_true_grid,
        "rx_grid": rx_grid,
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


def _eval_validation_epoch(
    model: torch.nn.Module,
    val_x: torch.Tensor,
    val_pcis: torch.Tensor,
    val_y: torch.Tensor,
    val_h_true_576: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> Dict[str, float]:
    model.eval()
    preds: List[np.ndarray] = []
    val_loss_sum = 0.0
    n_total = 0

    with torch.no_grad():
        for start in range(0, val_x.shape[0], batch_size):
            xb = val_x[start : start + batch_size].to(device, non_blocking=True)
            pb = val_pcis[start : start + batch_size].to(device, non_blocking=True)
            yb = val_y[start : start + batch_size].to(device, non_blocking=True)
            pred_grid = model(xb, pci=pb)
            pred_576 = extract_pbch_576_torch(pred_grid)
            loss = F.mse_loss(pred_576, yb)
            bs_cur = int(xb.shape[0])
            val_loss_sum += float(loss.detach().item()) * bs_cur
            n_total += bs_cur
            preds.append(pred_576.detach().cpu().numpy())

    pred_np = np.concatenate(preds, axis=0)
    pred_c = pred_np[:, 0, :, 0].astype(np.float64) + 1j * pred_np[:, 1, :, 0].astype(np.float64)
    err_pow = np.sum(np.abs(pred_c - val_h_true_576) ** 2, axis=1)
    ref_pow = np.sum(np.abs(val_h_true_576) ** 2, axis=1)
    nmse_576_lin = err_pow / np.maximum(ref_pow, _EPS)
    nmse_576_db = 10.0 * np.log10(np.maximum(nmse_576_lin, _EPS))

    return {
        "val_loss": val_loss_sum / max(n_total, 1),
        "val_mean_nmse_576_db": float(np.mean(nmse_576_db)),
        "val_lin_nmse_576_db": float(10.0 * math.log10(max(float(np.mean(nmse_576_lin)), _EPS))),
    }


def train_model(
    cfg: Mapping[str, Any],
    m_cfg: Mapping[str, Any],
    *,
    train_data: Mapping[str, Any],
    val_data: Mapping[str, Any],
    out_dir: Path,
    epochs: int,
    batch_size: int,
    device: torch.device,
    seed: int,
    resume: bool,
) -> Path:
    run_name = str(m_cfg["run_name"])
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"
    hist_path = run_dir / "history.csv"
    meta_path = run_dir / "train_meta.json"

    if resume and ckpt_path.is_file() and hist_path.is_file():
        print(f"[Stage 1][Resume] Reusing existing {ckpt_path}")
        return ckpt_path

    set_seed(seed)
    model = build_model(m_cfg["model_name"], **m_cfg["model_kwargs"]).to(device)
    n_params = count_parameters(model)
    print(
        f"\n[Stage 1] Training {m_cfg['display_label']} | params={n_params:,} | "
        f"epochs={epochs} | bs={batch_size} | seed={seed} | device={device}"
    )

    tr_cfg = cfg["training"]
    lr = float(tr_cfg["lr"])
    betas = (float(tr_cfg["betas"][0]), float(tr_cfg["betas"][1]))
    weight_decay = float(tr_cfg["weight_decay"])
    warmup_epochs = int(tr_cfg["warmup_epochs"])
    eta_min = float(tr_cfg["eta_min"])
    grad_clip_norm = float(tr_cfg["grad_clip_norm"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, weight_decay=weight_decay)
    eff_warmup = warmup_epochs if epochs >= warmup_epochs else max(1, epochs // 2)
    if eff_warmup > 0 and epochs > eff_warmup:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=eff_warmup
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - eff_warmup, eta_min=eta_min
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[eff_warmup]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=eta_min
        )

    loader = DataLoader(
        TensorDataset(
            train_data["x_288"].to(device),
            train_data["pcis_t"].to(device),
            train_data["y_576"].to(device),
        ),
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
        for xb, pb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            pred_grid = model(xb, pci=pb)
            pred_576 = extract_pbch_576_torch(pred_grid)
            loss = F.mse_loss(pred_576, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            bs_cur = int(xb.shape[0])
            loss_sum += float(loss.detach().item()) * bs_cur
            n_samples += bs_cur

        lr_cur = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = loss_sum / max(1, n_samples)

        val_m = _eval_validation_epoch(
            model,
            val_data["x_288"],
            val_data["pcis_t"],
            val_data["y_576"],
            val_data["h_true_576"],
            device=device,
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
                    "run_name": run_name,
                    "method_key": m_cfg["method_key"],
                    "display_label": m_cfg["display_label"],
                    "ablation_group": m_cfg["ablation_group"],
                    "model_name": m_cfg["model_name"],
                    "model_kwargs": m_cfg["model_kwargs"],
                    "pilot_mode": PILOT_MODE,
                    "norm_mode": "none",
                    "phase_align_mode": "none",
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
                f"  [{run_name}] ep {ep:3d}/{epochs} | train_mse={train_loss:.6f} | "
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
            "run_name": run_name,
            "display_label": m_cfg["display_label"],
            "ablation_group": m_cfg["ablation_group"],
            "params": int(n_params),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "best_val_mean_nmse_576_db": float(best_val_nmse_576_db),
            "train_elapsed_s": float(train_elapsed_s),
        },
    )
    return ckpt_path


def _predict_576(
    model: torch.nn.Module,
    x_288: torch.Tensor,
    pcis_t: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_288.shape[0], batch_size):
            xb = x_288[start : start + batch_size].to(device)
            pb = pcis_t[start : start + batch_size].to(device)
            pred_576 = extract_pbch_576_torch(model(xb, pci=pb))
            preds.append(pred_576.cpu().numpy())
    pred_np = np.concatenate(preds, axis=0)
    return pred_np[:, 0, :, 0].astype(np.complex128) + 1j * pred_np[:, 1, :, 0].astype(np.complex128)


def _load_complexity_refs(
    run11_dir: Optional[Path],
    run13_dir: Optional[Path],
) -> Dict[str, Dict[str, Any]]:
    refs = _load_run11_complexity(run11_dir)
    if run13_dir is not None and (run13_dir / "complexity_comparison.csv").is_file():
        for r in _read_csv_rows(run13_dir / "complexity_comparison.csv"):
            mk = r["method_key"]
            if mk not in refs:
                refs[mk] = {
                    "method_key": mk,
                    "method": r["method"],
                    "ablation_group": r["ablation_group"],
                    "params": int(r["params"]),
                    "nn_linear_flops": int(r["nn_linear_flops"]),
                    "nn_attn_flops": int(r["nn_attn_flops"]),
                    "nn_total_flops": int(r["nn_total_flops"]),
                    "preproc_flops": int(r["preproc_flops"]),
                    "total_flops": int(r["total_flops"]),
                    "total_mflops": float(r["total_mflops"]),
                    "gpu_ms_per_ssb": float(r["gpu_ms_per_ssb"]) if r.get("gpu_ms_per_ssb", "") != "" else "",
                }
    return refs


def _load_run13_test_refs(
    run13_dir: Optional[Path],
    n_test: int,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any], bool]:
    if run13_dir is None:
        return {}, {}, False
    sum_csv = run13_dir / "test_split_summary.csv"
    bd_json = run13_dir / "test_split_breakdowns.json"
    if not (sum_csv.is_file() and bd_json.is_file()):
        return {}, {}, False
    with bd_json.open("r", encoding="utf-8") as fh:
        bd = json.load(fh)
    if int(bd.get("n_test_samples", -1)) != int(n_test):
        return {}, {}, False

    overall: Dict[str, Dict[str, float]] = {}
    for row in _read_csv_rows(sum_csv):
        mk = row["method_key"]
        overall[mk] = {
            "n_samples": float(row["n_samples"]),
            "mean_mse_576_lin": float(row["mean_mse_576_lin"]),
            "mean_nmse_576_db": float(row["mean_nmse_576_db"]),
            "lin_mean_nmse_576_db": float(row["lin_mean_nmse_576_db"]),
            "mean_nmse_pbch_432_db": float(row["mean_nmse_pbch_432_db"]),
            "mean_evm_pct": float(row["mean_evm_pct"]),
        }
    return overall, bd, True


def profile_complexity(
    cfg: Mapping[str, Any],
    output_dir: Path,
    *,
    device: torch.device,
    run11_dir: Optional[Path],
    run13_dir: Optional[Path],
    warmup: int = 50,
    runs: int = 300,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    model_cfgs = _resolve_model_cfgs(cfg)
    use_gpu = device.type == "cuda"
    prof_device = str(device) if use_gpu else "cpu"
    cur_rows: Dict[str, Dict[str, Any]] = {}
    for m_cfg in model_cfgs:
        model = build_model(m_cfg["model_name"], **m_cfg["model_kwargs"])
        prof = profile_model_complexity(
            model,
            input_shape=(1, int(m_cfg["model_kwargs"]["in_features"])),
            device=prof_device,
            warmup=warmup if use_gpu else 2,
            runs=runs if use_gpu else 5,
            forward_kwargs={"pci": torch.zeros(1, dtype=torch.long)},
        )
        nn_total = int(prof["flops"])
        total_flops = nn_total + RAW_LS_PREPROC_FLOPS
        mk = str(m_cfg["method_key"])
        cur_rows[mk] = {
            "method_key": mk,
            "method": ORDERED_DISPLAY_LABELS.get(mk, str(m_cfg["display_label"])),
            "ablation_group": m_cfg["ablation_group"],
            "params": int(prof["params"]),
            "nn_linear_flops": nn_total,
            "nn_attn_flops": 0,
            "nn_total_flops": nn_total,
            "preproc_flops": RAW_LS_PREPROC_FLOPS,
            "total_flops": total_flops,
            "total_mflops": float(total_flops / 1e6),
            "gpu_ms_per_ssb": round(float(prof["latency_ms"]), 4) if use_gpu else "",
        }

    refs = _load_complexity_refs(run11_dir, run13_dir)
    rows: List[Dict[str, Any]] = []
    for mk in ORDERED_DISPLAY_LABELS:
        if mk in cur_rows:
            rows.append(cur_rows[mk])
        elif mk in refs:
            rows.append(refs[mk])

    fieldnames = [
        "method_key",
        "method",
        "ablation_group",
        "params",
        "nn_linear_flops",
        "nn_attn_flops",
        "nn_total_flops",
        "preproc_flops",
        "total_flops",
        "total_mflops",
        "gpu_ms_per_ssb",
    ]
    _write_csv(output_dir / "complexity_comparison.csv", rows, fieldnames)
    return rows, {r["method_key"]: r for r in rows}


def evaluate_test_split(
    cfg: Mapping[str, Any],
    dataset_path: Path,
    test_data: Mapping[str, Any],
    ckpt_paths: Mapping[str, Path],
    complexity_by_key: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    *,
    baselines_dir: Optional[Path],
    run11_dir: Optional[Path],
    run13_dir: Optional[Path],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    model_cfgs = _resolve_model_cfgs(cfg)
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

    per_sample: Dict[str, List[Dict[str, float]]] = {}

    # 1. Local LS for exact pairing verification
    per_sample["ls_interp"] = [
        _compute_per_sample_metrics(
            extract_pbch_576_from_grid(
                estimate_ls_interp(rx_all[i], pci=int(pcis[i]), ssb_index=int(ssb_indices[i]), pilot_mode=PILOT_MODE)
            ),
            ht_grid_all[i],
            rx_all[i],
            pci=int(pcis[i]),
            noise_var=float(nv_all[i]),
        )
        for i in range(n_test)
    ]

    # 2. Trained ExplicitCropMLP variants
    for m_cfg in model_cfgs:
        mk_cur = str(m_cfg["method_key"])
        ckpt = torch.load(ckpt_paths[str(m_cfg["run_name"])], map_location=device, weights_only=False)
        model = build_model(ckpt["model_name"], **ckpt["model_kwargs"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        preds_576 = _predict_576(model, test_data["x_288"], test_data["pcis_t"], device=device)
        per_sample[mk_cur] = [
            _compute_per_sample_metrics(
                preds_576[i],
                ht_grid_all[i],
                rx_all[i],
                pci=int(pcis[i]),
                noise_var=float(nv_all[i]),
            )
            for i in range(n_test)
        ]

    # 3. Verify LS alignment against baselines_dir
    ls_alignment_diff_db: Optional[float] = None
    local_ls_db = float(np.mean([r["nmse_576_db"] for r in per_sample["ls_interp"]]))
    if baselines_dir is not None and (baselines_dir / "summary.json").is_file():
        with (baselines_dir / "summary.json").open("r", encoding="utf-8") as fh:
            b_cand = json.load(fh)
        if int(b_cand.get("test_split_breakdowns", {}).get("n_test_samples", -1)) == n_test:
            ref_ls = [r for r in b_cand["test_split_summary"] if r["method_key"] == "ls_interp"]
            if ref_ls:
                ls_alignment_diff_db = abs(local_ls_db - float(ref_ls[0]["mean_nmse_576_db"]))
                if ls_alignment_diff_db > 1e-4:
                    raise RuntimeError(
                        f"LS alignment mismatch vs {baselines_dir}: local={local_ls_db:.6f} vs ref={ref_ls[0]['mean_nmse_576_db']:.6f}"
                    )

    # 4. Merge Run-11 and Run-13 references (if available)
    run11_overall, run11_bd, loaded_run11 = _load_run11_test_references(run11_dir, n_test)
    run13_overall, run13_bd, loaded_run13 = _load_run13_test_refs(run13_dir, n_test)

    ref_overall: Dict[str, Dict[str, float]] = {}
    ref_overall.update(run11_overall)
    ref_overall.update(run13_overall)
    if "empirical_oracle_lmmse" not in ref_overall:
        cov_by_profile = _build_train_oracle_cov_by_profile(dataset_path)
        per_sample["empirical_oracle_lmmse"] = [
            _compute_per_sample_metrics(
                extract_pbch_576_from_grid(
                    estimate_lmmse_empirical_oracle(
                        rx_all[i],
                        pci=int(pcis[i]),
                        ssb_index=int(ssb_indices[i]),
                        cov_full=cov_by_profile[str(models_all[i])],
                        noise_var=float(nv_all[i]),
                        pilot_mode=PILOT_MODE,
                        cfo_hz=float(cfo_all[i]),
                        sto_samples=float(sto_all[i]),
                        n_fft=int(test_data["n_fft"]),
                        n_cp=int(test_data["n_cp"]),
                        fs_hz=float(test_data["fs_hz"]),
                    )
                ),
                ht_grid_all[i],
                rx_all[i],
                pci=int(pcis[i]),
                noise_var=float(nv_all[i]),
            )
            for i in range(n_test)
        ]

    ordered_keys = [mk for mk in ORDERED_DISPLAY_LABELS if mk in per_sample or mk in ref_overall]
    overall_by_method: Dict[str, Dict[str, float]] = {}
    for mk in ordered_keys:
        if mk in per_sample and mk != "ls_interp":
            overall_by_method[mk] = _aggregate_records(per_sample[mk])
        elif mk in ref_overall:
            overall_by_method[mk] = dict(ref_overall[mk])
        else:
            overall_by_method[mk] = _aggregate_records(per_sample[mk])
    _attach_relative_deltas(overall_by_method)

    group_map = {
        "ls_interp": "Classical",
        "a3_sp_sepmixer_bridge": "Run12-A3",
        "sp_sepmixer_v2_l1": "v2-L1",
        "sp_sepmixer_v2_l2": "v2-L2",
        "sp_sepmixer_v2_l1_wide": "v2-L1-Wide",
        "mlp_mixer_l1_s48": "Run11-Ref",
        "ce_vit_token_l1_s48": "Run11-Ref",
        "empirical_oracle_lmmse": "Oracle",
    }
    for m_cfg in model_cfgs:
        group_map[str(m_cfg["method_key"])] = str(m_cfg["ablation_group"])

    summary_rows: List[Dict[str, Any]] = []
    for mk in ordered_keys:
        m = overall_by_method[mk]
        c = complexity_by_key.get(mk, {})
        summary_rows.append(
            {
                "method_key": mk,
                "method": ORDERED_DISPLAY_LABELS[mk],
                "ablation_group": group_map.get(mk, "Ref"),
                "n_samples": int(m["n_samples"]),
                "mean_nmse_576_db": m["mean_nmse_576_db"],
                "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                "gain_vs_ls_db": m["gain_vs_ls_db"],
                "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                "mean_mse_576_lin": m["mean_mse_576_lin"],
                "mean_nmse_pbch_432_db": m["mean_nmse_pbch_432_db"],
                "mean_evm_pct": m["mean_evm_pct"],
                "params": int(c.get("params", 0)),
                "total_mflops": float(c.get("total_mflops", 0.0)),
                "gpu_ms_per_ssb": c.get("gpu_ms_per_ssb", ""),
            }
        )
    _write_csv(output_dir / "test_split_summary.csv", summary_rows, list(summary_rows[0].keys()))

    def _compute_breakdown(group_name: str, masks: List[Tuple[str, np.ndarray]]) -> Dict[str, Any]:
        bd: Dict[str, Any] = {}
        r13_grp = run13_bd.get(group_name, {}) if loaded_run13 else {}
        r11_grp = run11_bd.get(group_name, {}) if loaded_run11 else {}
        for bin_label, bmask in masks:
            idx_list = np.flatnonzero(bmask)
            if len(idx_list) == 0:
                continue
            methods_agg: Dict[str, Dict[str, float]] = {}
            for mk in ordered_keys:
                if mk in per_sample and mk != "ls_interp":
                    methods_agg[mk] = _aggregate_records([per_sample[mk][j] for j in idx_list])
                    continue
                ref_m = None
                if bin_label in r13_grp and mk in r13_grp[bin_label]["methods"]:
                    ref_m = r13_grp[bin_label]["methods"][mk]
                elif bin_label in r11_grp and mk in r11_grp[bin_label]["methods"]:
                    ref_m = r11_grp[bin_label]["methods"][mk]
                if ref_m is not None:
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
            bd[bin_label] = {"n_samples": int(len(idx_list)), "methods": methods_agg}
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
    sto_masks = [("Early STO (<0)", sto_all < 0.0), ("Late STO (>=0)", sto_all >= 0.0)]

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
        print(f"  [Alignment check] LS vs baselines_3gpp_3p5g diff = {ls_alignment_diff_db:.2e} dB")
    hdr = f"{'Method':<44} | {'NMSE_576(dB)':>12} | {'vs LS(dB)':>9} | {'dOracle(dB)':>11} | {'Params':>8} | {'MFLOPs':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in summary_rows:
        print(
            f"{r['method']:<44} | {r['mean_nmse_576_db']:>+12.3f} | "
            f"{r['gain_vs_ls_db']:>+9.3f} | {r['delta_vs_oracle_db']:>+11.3f} | "
            f"{r['params']:>8,d} | {r['total_mflops']:>8.4f}"
        )

    return summary_rows, breakdowns, {
        "loaded_run11_references": loaded_run11,
        "loaded_run13_references": loaded_run13,
        "ls_alignment_diff_db": ls_alignment_diff_db,
    }


def _eval_mlp_and_ls_on_chunk(
    chunk: Sequence[Any],
    models: Mapping[str, torch.nn.Module],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    n = len(chunk)
    x_288 = np.empty((n, 288), dtype=np.float32)
    pcis = np.empty((n,), dtype=np.int64)
    ls_recs: List[Dict[str, float]] = []

    for i, s in enumerate(chunk):
        p = s.params
        rx_g = s.rx[0]
        ht_g = s.h_true[0]
        x_288[i] = _extract_raw_ls_288(rx_g, pci=p.pci, ssb_index=p.ssb_index)
        pcis[i] = int(p.pci)
        h_ls = estimate_ls_interp(rx_g, pci=p.pci, ssb_index=p.ssb_index, pilot_mode=PILOT_MODE)
        ls_recs.append(
            _compute_per_sample_metrics(
                extract_pbch_576_from_grid(h_ls),
                ht_g,
                rx_g,
                pci=p.pci,
                noise_var=float(s.nv_true),
            )
        )

    out: Dict[str, Dict[str, float]] = {"ls_interp": _aggregate_records(ls_recs)}
    x_t = torch.from_numpy(x_288)
    pci_t = torch.from_numpy(pcis)
    for mk, mdl in models.items():
        preds_576 = _predict_576(mdl, x_t, pci_t, device=device)
        mlp_recs = [
            _compute_per_sample_metrics(
                preds_576[i],
                s.h_true[0],
                s.rx[0],
                pci=s.params.pci,
                noise_var=float(s.nv_true),
            )
            for i, s in enumerate(chunk)
        ]
        out[mk] = _aggregate_records(mlp_recs)
    return out


def _index_sweep_csv_by_method_key(
    csv_path: Path,
    key_fields: Sequence[str],
) -> Dict[Tuple[Any, ...], Dict[str, Dict[str, float]]]:
    indexed: Dict[Tuple[Any, ...], Dict[str, Dict[str, float]]] = {}
    for row in _read_csv_rows(csv_path):
        mk = row.get("method_key")
        if not mk:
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
    cfg: Mapping[str, Any],
    ckpt_paths: Mapping[str, Path],
    output_dir: Path,
    *,
    baselines_dir: Optional[Path],
    run11_dir: Optional[Path],
    run13_dir: Optional[Path],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    model_cfgs = _resolve_model_cfgs(cfg)
    loaded_models: Dict[str, torch.nn.Module] = {}
    for m_cfg in model_cfgs:
        mk = str(m_cfg["method_key"])
        ckpt = torch.load(ckpt_paths[str(m_cfg["run_name"])], map_location=device, weights_only=False)
        mdl = build_model(ckpt["model_name"], **ckpt["model_kwargs"]).to(device)
        mdl.load_state_dict(ckpt["model_state_dict"])
        mdl.eval()
        loaded_models[mk] = mdl

    gen = _build_td_generator(seed=int(args.sweep_seed), device=args.device)
    tx_fn = make_3gpp_tx_grid_fn(seed=int(args.sweep_seed))
    n_fft, n_cp, fs_hz = gen.config.n_fft, gen.config.n_cp, gen.config.sampling_frequency_hz

    use_r13 = (
        run13_dir is not None
        and (run13_dir / "sweep_vs_snr.csv").is_file()
        and (run13_dir / "sweep_vs_delay_spread.csv").is_file()
        and (run13_dir / "sweep_vs_doppler.csv").is_file()
    )
    use_b = (
        baselines_dir is not None
        and (baselines_dir / "sweep_vs_snr.csv").is_file()
        and (baselines_dir / "sweep_vs_delay_spread.csv").is_file()
        and (baselines_dir / "sweep_vs_doppler.csv").is_file()
    )
    use_r11 = (
        run11_dir is not None
        and (run11_dir / "sweep_vs_snr.csv").is_file()
        and (run11_dir / "sweep_vs_delay_spread.csv").is_file()
        and (run11_dir / "sweep_vs_doppler.csv").is_file()
    )

    k1 = ("channel_model", "delay_spread_ns", "ue_speed_kmh", "snr_db")
    k2 = ("channel_model", "delay_spread_ns", "snr_db")
    k3 = ("delay_spread_ns", "ue_speed_kmh", "snr_db")

    r13_s1 = _index_sweep_csv_by_method_key(run13_dir / "sweep_vs_snr.csv", k1) if use_r13 else {}
    r13_s2 = _index_sweep_csv_by_method_key(run13_dir / "sweep_vs_delay_spread.csv", k2) if use_r13 else {}
    r13_s3 = _index_sweep_csv_by_method_key(run13_dir / "sweep_vs_doppler.csv", k3) if use_r13 else {}

    ref_b1 = _index_ref_sweep_csv(baselines_dir / "sweep_vs_snr.csv", k1) if use_b else {}
    ref_b2 = _index_ref_sweep_csv(baselines_dir / "sweep_vs_delay_spread.csv", k2) if use_b else {}
    ref_b3 = _index_ref_sweep_csv(baselines_dir / "sweep_vs_doppler.csv", k3) if use_b else {}

    r11_s1 = _index_sweep_csv_by_method_key(run11_dir / "sweep_vs_snr.csv", k1) if use_r11 else {}
    r11_s2 = _index_sweep_csv_by_method_key(run11_dir / "sweep_vs_delay_spread.csv", k2) if use_r11 else {}
    r11_s3 = _index_sweep_csv_by_method_key(run11_dir / "sweep_vs_doppler.csv", k3) if use_r11 else {}

    cov_cache: Dict[Tuple[str, float, float], np.ndarray] = {}
    synced_keys: set[Tuple[str, float, float]] = set()
    realization_counter = 0
    suite_trials = 10 if args.fast_smoke else int(args.suite_trials)
    sweep_trials = 10 if args.fast_smoke else int(args.sweep_trials)
    cal_trials = 20 if args.fast_smoke else int(args.cal_trials)

    overlay_keys = [
        "ls_interp",
        *(str(m["method_key"]) for m in model_cfgs),
        "a3_sp_sepmixer_bridge",
        "sp_sepmixer_v2_l1",
        "sp_sepmixer_v2_l2",
        "sp_sepmixer_v2_l1_wide",
        "mlp_mixer_l1_s48",
        "empirical_oracle_lmmse",
    ]

    ls_diffs_s1: List[float] = []
    ls_diffs_s2: List[float] = []
    ls_diffs_s3: List[float] = []

    def _merge_refs(
        agg: Dict[str, Dict[str, float]],
        chunk: Sequence[Any],
        pt_key: Tuple[Any, ...],
        b_map: Mapping[Tuple[Any, ...], Dict[str, Dict[str, float]]],
        r11_map: Mapping[Tuple[Any, ...], Dict[str, Dict[str, float]]],
        r13_map: Mapping[Tuple[Any, ...], Dict[str, Dict[str, float]]],
        ls_diffs: List[float],
        cov_full: Optional[np.ndarray],
        label: str,
    ) -> None:
        if use_r13 and pt_key in r13_map:
            for mk, r in r13_map[pt_key].items():
                if mk == "ls_interp":
                    diff = abs(agg["ls_interp"]["mean_nmse_576_db"] - float(r["mean_nmse_576_db"]))
                    ls_diffs.append(diff)
                    if diff > 1e-4:
                        raise RuntimeError(f"[{label}] LS mismatch vs run_13 at {pt_key}: diff={diff:.6f}")
                elif mk in overlay_keys:
                    agg[mk] = dict(r)
        if use_r11 and pt_key in r11_map:
            for mk, r in r11_map[pt_key].items():
                if mk not in agg and mk in overlay_keys:
                    agg[mk] = dict(r)
        if "empirical_oracle_lmmse" not in agg:
            if use_b and pt_key in b_map and "empirical_oracle_lmmse" in b_map[pt_key]:
                agg["empirical_oracle_lmmse"] = dict(b_map[pt_key]["empirical_oracle_lmmse"])
            elif cov_full is not None:
                agg["empirical_oracle_lmmse"] = _eval_oracle_on_sweep_chunk(chunk, cov_full, n_fft, n_cp, fs_hz)
        _attach_relative_deltas(agg)

    # Sweep 1: NMSE vs SNR (9 scenarios matching run_11 / run_13)
    snr_s1 = (
        [-12.0, -5.0, 2.0]
        if args.fast_smoke
        else [float(round(x, 2)) for x in np.arange(-12.0, 2.0 + 0.25, 0.5)]
    )
    scenarios_s1 = [
        (model_n, ds_n, spd_n)
        for (model_n, ds_n) in (("CDL-C", 300.0), ("CDL-C", 100.0), ("CDL-D", 100.0))
        for spd_n in (3.0, 30.0, 120.0)
    ]
    print(f"\n=== Stage 4 / Sweep 1: NMSE vs SNR ({len(scenarios_s1)} scenarios x {len(snr_s1)} SNRs) ===")
    s1_rows: List[Dict[str, Any]] = []
    for model_name, ds_ns, spd_kmh in scenarios_s1:
        sc_name = f"{model_name}_DS{int(ds_ns)}ns_{int(spd_kmh)}kmh"
        cov_full = None
        if use_b or use_r11 or use_r13:
            _sync_cal_gen_rng_state(synced_keys, model_name, ds_ns, spd_kmh, cal_trials, int(args.sweep_seed), int(args.sweep_batch_size), args.device)
        else:
            cov_full = _get_or_build_oracle_cov(cov_cache, model_name, ds_ns, spd_kmh, cal_trials, int(args.sweep_seed), int(args.sweep_batch_size), args.device)
        doppler_hz = speed_mps_to_doppler_hz(kmh_to_mps(spd_kmh), gen.config.carrier_frequency_hz)
        params_all = []
        for snr_db in snr_s1:
            for _ in range(suite_trials):
                params_all.append(_sample_fixed_operating_params(gen, model_name, ds_ns, spd_kmh, snr_db, realization_counter))
                realization_counter += 1
        samples_all = gen.generate_batch(params_list=params_all, tx_grid_fn=tx_fn, batch_size=int(args.sweep_batch_size), add_noise=True)
        for s_idx, snr_db in enumerate(snr_s1):
            chunk = samples_all[s_idx * suite_trials : (s_idx + 1) * suite_trials]
            agg = _eval_mlp_and_ls_on_chunk(chunk, loaded_models, device)
            pt_key = (model_name, round(ds_ns, 4), round(spd_kmh, 4), round(snr_db, 4))
            _merge_refs(agg, chunk, pt_key, ref_b1, r11_s1, r13_s1, ls_diffs_s1, cov_full, "Sweep 1")
            for mk in overlay_keys:
                if mk not in agg:
                    continue
                m = agg[mk]
                s1_rows.append(
                    {
                        "scenario": sc_name,
                        "channel_model": model_name,
                        "delay_spread_ns": ds_ns,
                        "ue_speed_kmh": spd_kmh,
                        "doppler_hz": doppler_hz,
                        "snr_db": snr_db,
                        "method_key": mk,
                        "method": ORDERED_DISPLAY_LABELS[mk],
                        "n_trials": suite_trials,
                        "mean_mse_576_lin": m["mean_mse_576_lin"],
                        "mean_nmse_576_db": m["mean_nmse_576_db"],
                        "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                        "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                        "gain_vs_ls_db": m["gain_vs_ls_db"],
                        "mean_evm_pct": m["mean_evm_pct"],
                    }
                )
    _write_csv(output_dir / "sweep_vs_snr.csv", s1_rows, list(s1_rows[0].keys()))

    # Sweep 2: NMSE vs Delay Spread
    ds_list = [50.0, 300.0] if args.fast_smoke else [30.0, 50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 500.0]
    snr_s2 = [-5.0, 0.0, 10.0]
    spd_s2 = 30.0
    doppler_s2 = speed_mps_to_doppler_hz(kmh_to_mps(spd_s2), gen.config.carrier_frequency_hz)
    print(f"=== Stage 4 / Sweep 2: NMSE vs Delay Spread (2 profiles x {len(ds_list)} DS x {len(snr_s2)} SNRs) ===")
    s2_rows: List[Dict[str, Any]] = []
    for model_name in ("CDL-C", "CDL-D"):
        for ds_ns in ds_list:
            cov_full = None
            if use_b or use_r11 or use_r13:
                _sync_cal_gen_rng_state(synced_keys, model_name, ds_ns, spd_s2, cal_trials, int(args.sweep_seed), int(args.sweep_batch_size), args.device)
            else:
                cov_full = _get_or_build_oracle_cov(cov_cache, model_name, ds_ns, spd_s2, cal_trials, int(args.sweep_seed), int(args.sweep_batch_size), args.device)
            params_all = []
            for snr_db in snr_s2:
                for _ in range(sweep_trials):
                    params_all.append(_sample_fixed_operating_params(gen, model_name, ds_ns, spd_s2, snr_db, realization_counter))
                    realization_counter += 1
            samples_all = gen.generate_batch(params_list=params_all, tx_grid_fn=tx_fn, batch_size=int(args.sweep_batch_size), add_noise=True)
            for s_idx, snr_db in enumerate(snr_s2):
                chunk = samples_all[s_idx * sweep_trials : (s_idx + 1) * sweep_trials]
                agg = _eval_mlp_and_ls_on_chunk(chunk, loaded_models, device)
                pt_key = (model_name, round(ds_ns, 4), round(snr_db, 4))
                _merge_refs(agg, chunk, pt_key, ref_b2, r11_s2, r13_s2, ls_diffs_s2, cov_full, "Sweep 2")
                for mk in overlay_keys:
                    if mk not in agg:
                        continue
                    m = agg[mk]
                    s2_rows.append(
                        {
                            "channel_model": model_name,
                            "delay_spread_ns": ds_ns,
                            "ue_speed_kmh": spd_s2,
                            "doppler_hz": doppler_s2,
                            "snr_db": snr_db,
                            "method_key": mk,
                            "method": ORDERED_DISPLAY_LABELS[mk],
                            "n_trials": sweep_trials,
                            "mean_mse_576_lin": m["mean_mse_576_lin"],
                            "mean_nmse_576_db": m["mean_nmse_576_db"],
                            "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                            "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                            "gain_vs_ls_db": m["gain_vs_ls_db"],
                            "mean_evm_pct": m["mean_evm_pct"],
                        }
                    )
    _write_csv(output_dir / "sweep_vs_delay_spread.csv", s2_rows, list(s2_rows[0].keys()))

    # Sweep 3: NMSE vs Doppler
    speed_list = [3.0, 120.0] if args.fast_smoke else [0.0, 3.0, 15.0, 30.0, 60.0, 120.0, 150.0, 200.0]
    ds_s3_list = [100.0, 300.0]
    snr_s3 = [-5.0, 0.0, 10.0]
    print(f"=== Stage 4 / Sweep 3: NMSE vs Max Doppler (CDL-C, {len(ds_s3_list)} DS x {len(speed_list)} speeds x {len(snr_s3)} SNRs) ===")
    s3_rows: List[Dict[str, Any]] = []
    for ds_ns in ds_s3_list:
        for spd_kmh in speed_list:
            cov_full = None
            if use_b or use_r11 or use_r13:
                _sync_cal_gen_rng_state(synced_keys, "CDL-C", ds_ns, spd_kmh, cal_trials, int(args.sweep_seed), int(args.sweep_batch_size), args.device)
            else:
                cov_full = _get_or_build_oracle_cov(cov_cache, "CDL-C", ds_ns, spd_kmh, cal_trials, int(args.sweep_seed), int(args.sweep_batch_size), args.device)
            doppler_hz = speed_mps_to_doppler_hz(kmh_to_mps(spd_kmh), gen.config.carrier_frequency_hz)
            params_all = []
            for snr_db in snr_s3:
                for _ in range(sweep_trials):
                    params_all.append(_sample_fixed_operating_params(gen, "CDL-C", ds_ns, spd_kmh, snr_db, realization_counter))
                    realization_counter += 1
            samples_all = gen.generate_batch(params_list=params_all, tx_grid_fn=tx_fn, batch_size=int(args.sweep_batch_size), add_noise=True)
            for s_idx, snr_db in enumerate(snr_s3):
                chunk = samples_all[s_idx * sweep_trials : (s_idx + 1) * sweep_trials]
                agg = _eval_mlp_and_ls_on_chunk(chunk, loaded_models, device)
                pt_key = (round(ds_ns, 4), round(spd_kmh, 4), round(snr_db, 4))
                _merge_refs(agg, chunk, pt_key, ref_b3, r11_s3, r13_s3, ls_diffs_s3, cov_full, "Sweep 3")
                for mk in overlay_keys:
                    if mk not in agg:
                        continue
                    m = agg[mk]
                    s3_rows.append(
                        {
                            "channel_model": "CDL-C",
                            "delay_spread_ns": ds_ns,
                            "ue_speed_kmh": spd_kmh,
                            "doppler_hz": doppler_hz,
                            "snr_db": snr_db,
                            "method_key": mk,
                            "method": ORDERED_DISPLAY_LABELS[mk],
                            "n_trials": sweep_trials,
                            "mean_mse_576_lin": m["mean_mse_576_lin"],
                            "mean_nmse_576_db": m["mean_nmse_576_db"],
                            "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                            "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                            "gain_vs_ls_db": m["gain_vs_ls_db"],
                            "mean_evm_pct": m["mean_evm_pct"],
                        }
                    )
    _write_csv(output_dir / "sweep_vs_doppler.csv", s3_rows, list(s3_rows[0].keys()))

    sweep_alignment = {
        "sample_paired": True,
        "sweep1_ls_max_abs_diff_db": max(ls_diffs_s1) if ls_diffs_s1 else None,
        "sweep2_ls_max_abs_diff_db": max(ls_diffs_s2) if ls_diffs_s2 else None,
        "sweep3_ls_max_abs_diff_db": max(ls_diffs_s3) if ls_diffs_s3 else None,
    }
    return s1_rows, s2_rows, s3_rows, sweep_alignment


def _plot_all(
    output_dir: Path,
    cfg: Mapping[str, Any],
    summary_rows: Sequence[Mapping[str, Any]],
    breakdowns: Mapping[str, Any],
    s1_rows: Optional[Sequence[Mapping[str, Any]]],
    s2_rows: Optional[Sequence[Mapping[str, Any]]],
    s3_rows: Optional[Sequence[Mapping[str, Any]]],
    plot_snr: float,
) -> Dict[str, str]:
    artifacts: Dict[str, str] = {}
    model_cfgs = _resolve_model_cfgs(cfg)
    fig_tc, axes_tc = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=200)
    plotted_tc = False
    for m_cfg in model_cfgs:
        hist_path = output_dir / str(m_cfg["run_name"]) / "history.csv"
        if not hist_path.is_file():
            continue
        rows = _read_csv_rows(hist_path)
        ep = [int(r["epoch"]) for r in rows]
        tr = [float(r["train_loss"]) for r in rows]
        va = [float(r["val_mean_nmse_576_db"]) for r in rows]
        mk = str(m_cfg["method_key"])
        st = METHOD_STYLE.get(mk, {"color": "#333333", "linestyle": "-", "linewidth": 2.0})
        lbl = str(m_cfg.get("short_label", m_cfg["display_label"]))
        axes_tc[0].plot(ep, tr, label=lbl, color=st["color"], linestyle=st["linestyle"], linewidth=2.0)
        axes_tc[1].plot(ep, va, label=lbl, color=st["color"], linestyle=st["linestyle"], linewidth=2.0)
        plotted_tc = True
    if plotted_tc:
        axes_tc[0].set_yscale("log")
        axes_tc[0].set_title("Training 576-RE MSE Loss")
        axes_tc[0].set_xlabel("Epoch")
        axes_tc[0].grid(True, alpha=0.3)
        axes_tc[0].legend(fontsize=9)
        axes_tc[1].set_title("Validation 576-RE Mean NMSE [dB]")
        axes_tc[1].set_xlabel("Epoch")
        axes_tc[1].grid(True, alpha=0.3)
        axes_tc[1].legend(fontsize=9)
        fig_tc.suptitle("ExplicitCropMLP (288->1944, Raw LS): Dropout 0.0 vs 0.1", fontsize=12, fontweight="bold")
        fig_tc.tight_layout()
        p = output_dir / "plot_training_curves.png"
        fig_tc.savefig(p, bbox_inches="tight")
        artifacts["plot_training_curves_png"] = str(p)
    plt.close(fig_tc)

    # Test Split SNR & Pareto overview
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=200)
    snr_bins = list(breakdowns["by_snr_db"].keys())
    x_pos = np.arange(len(snr_bins))
    plot_keys = [
        r["method_key"] for r in summary_rows
        if r["method_key"] in (
            "ls_interp",
            *(str(m["method_key"]) for m in model_cfgs),
            "a3_sp_sepmixer_bridge",
            "sp_sepmixer_v2_l1",
            "sp_sepmixer_v2_l2",
            "mlp_mixer_l1_s48",
            "ce_vit_token_l1_s48",
            "empirical_oracle_lmmse",
        )
    ]
    for mk in plot_keys:
        vals = [
            breakdowns["by_snr_db"][b]["methods"][mk]["mean_nmse_576_db"]
            if mk in breakdowns["by_snr_db"][b]["methods"]
            else np.nan
            for b in snr_bins
        ]
        st = METHOD_STYLE.get(mk, {"color": "#333333", "marker": "o", "linestyle": "-", "linewidth": 1.8})
        axes[0].plot(x_pos, vals, label=ORDERED_DISPLAY_LABELS[mk], **st, markersize=4.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(snr_bins)
    axes[0].set_xlabel("SNR Bin [dB]")
    axes[0].set_ylabel("Mean NMSE (576 RE) [dB]")
    axes[0].set_title("Test Split by SNR Bin (N=2,000)")
    axes[0].grid(True, alpha=0.3)

    for r in summary_rows:
        mk = r["method_key"]
        if float(r["total_mflops"]) <= 0.0:
            continue
        st = METHOD_STYLE.get(mk, {"color": "#333333", "marker": "o"})
        axes[1].scatter(float(r["total_mflops"]), float(r["mean_nmse_576_db"]), color=st["color"], marker=st["marker"], s=85, label=ORDERED_DISPLAY_LABELS[mk])
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Total MFLOPs / SSB (log scale)")
    axes[1].set_ylabel("Test Mean NMSE (576 RE) [dB]")
    axes[1].set_title("Accuracy vs Compute Pareto")
    axes[1].grid(True, which="both", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=[0, 0.08, 1, 0.98])
    p_ov = output_dir / "plot_test_split_overview.png"
    fig.savefig(p_ov, bbox_inches="tight")
    plt.close(fig)
    artifacts["plot_test_split_overview_png"] = str(p_ov)

    def _plot_sweep_grid(
        rows: Sequence[Mapping[str, Any]],
        group_col: str,
        x_col: str,
        x_label: str,
        title_fn: Any,
        suptitle: str,
        out_name: str,
        ncols: int = 3,
    ) -> str:
        groups = list(dict.fromkeys(r[group_col] for r in rows))
        nrows = max(1, math.ceil(len(groups) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), dpi=200, sharex=True, sharey=True)
        axes_flat = np.atleast_1d(axes).ravel()
        for idx, gval in enumerate(groups):
            ax = axes_flat[idx]
            sub = [r for r in rows if r[group_col] == gval]
            for mk in plot_keys:
                pts = sorted((r for r in sub if r["method_key"] == mk), key=lambda z: float(z[x_col]))
                if not pts:
                    continue
                ax.plot(
                    [float(p[x_col]) for p in pts],
                    [float(p["mean_nmse_576_db"]) for p in pts],
                    label=ORDERED_DISPLAY_LABELS[mk],
                    **METHOD_STYLE[mk],
                    markersize=3.8,
                )
            ax.set_title(title_fn(gval), fontsize=10, fontweight="bold")
            ax.set_xlabel(x_label)
            if idx % ncols == 0:
                ax.set_ylabel("Mean NMSE (576 RE) [dB]")
            ax.grid(True, alpha=0.3)
        for j in range(len(groups), len(axes_flat)):
            axes_flat[j].axis("off")
        h, l = axes_flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
        fig.suptitle(suptitle, fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0.06, 1, 0.96])
        p_out = output_dir / out_name
        fig.savefig(p_out, bbox_inches="tight")
        plt.close(fig)
        return str(p_out)

    if s1_rows:
        artifacts["plot_mse_vs_snr_png"] = _plot_sweep_grid(
            s1_rows, "scenario", "snr_db", "SNR [dB]", lambda s: str(s),
            "3GPP Sweep 1: Mean NMSE vs SNR", "plot_mse_vs_snr.png", ncols=3,
        )
    if s2_rows:
        s2_sub = [r for r in s2_rows if abs(float(r["snr_db"]) - float(plot_snr)) < 1e-6]
        if s2_sub:
            artifacts["plot_mse_vs_delay_spread_png"] = _plot_sweep_grid(
                s2_sub, "channel_model", "delay_spread_ns", "Delay Spread [ns]",
                lambda p: f"{p} (30 km/h, SNR={_format_snr_label(plot_snr)})",
                f"3GPP Sweep 2: Mean NMSE vs Delay Spread (SNR={_format_snr_label(plot_snr)})",
                "plot_mse_vs_delay_spread.png", ncols=2,
            )
    if s3_rows:
        s3_sub = [r for r in s3_rows if abs(float(r["snr_db"]) - float(plot_snr)) < 1e-6]
        if s3_sub:
            artifacts["plot_mse_vs_doppler_png"] = _plot_sweep_grid(
                s3_sub, "delay_spread_ns", "doppler_hz", "Max Doppler Shift [Hz]",
                lambda d: f"CDL-C DS={int(float(d))} ns (SNR={_format_snr_label(plot_snr)})",
                f"3GPP Sweep 3: Mean NMSE vs Max Doppler (SNR={_format_snr_label(plot_snr)})",
                "plot_mse_vs_doppler.png", ncols=2,
            )

    return artifacts


def write_markdown_report(
    output_dir: Path,
    *,
    cfg: Mapping[str, Any],
    dataset_path: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    complexity_rows: Sequence[Mapping[str, Any]],
    breakdowns: Mapping[str, Any],
) -> Path:
    tr = cfg["training"]
    drop_vals = ", ".join(str(m["model_kwargs"].get("dropout", 0.0)) for m in _resolve_model_cfgs(cfg))
    lines: List[str] = [
        f"# Explicit 243→240×4 PCI-Cropped MLP Benchmark (`{cfg['experiment_name']}`)",
        "",
        "## Experimental Conditions (Matched to `run_11`, `run_12`, `run_13`)",
        f"- Dataset: `{dataset_path}` (`dmrs_only`, 144 pilots, PBCH 576 REs)",
        f"- Models: `ExplicitCropMLP` (`288 -> 500 -> 250 -> 120 -> 1944`, `ReLU` hidden, Linear output, crop `[3 - (PCI % 4) : +240]`, `dropout in [{drop_vals}]`, **no RMS norm, no phase alignment**)",
        f"- Optimizer / Schedule: `AdamW(lr={tr['lr']}, wd={tr['weight_decay']})`, {tr['warmup_epochs']}-ep warmup + Cosine (`eta_min={tr['eta_min']}`), `grad_clip={tr['grad_clip_norm']}`, `batch_size={tr['batch_size']}`, `epochs={tr['epochs']}`, `seed={tr['seed']}`",
        "",
        "## Complexity Comparison",
        "| Method | Group | Params | NN FLOPs | Preproc FLOPs | Total MFLOPs | GPU ms/SSB |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in complexity_rows:
        gpu_s = f"{float(r['gpu_ms_per_ssb']):.4f}" if r["gpu_ms_per_ssb"] != "" else "N/A"
        lines.append(
            f"| {r['method']} | {r['ablation_group']} | {int(r['params']):,} | "
            f"{int(r['nn_total_flops']):,} | {int(r['preproc_flops']):,} | "
            f"{float(r['total_mflops']):.4f} | {gpu_s} |"
        )

    lines.extend([
        "",
        f"## Test Split Overall Results (`N = {int(breakdowns['n_test_samples']):,}`)",
        "| Method | Mean NMSE 576 [dB] | Gain vs LS [dB] | Delta vs Oracle [dB] | PBCH 432 NMSE [dB] | Mean EVM [%] | Params | Total MFLOPs |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in summary_rows:
        lines.append(
            f"| {r['method']} | {float(r['mean_nmse_576_db']):+.3f} | "
            f"{float(r['gain_vs_ls_db']):+.3f} | {float(r['delta_vs_oracle_db']):+.3f} | "
            f"{float(r['mean_nmse_pbch_432_db']):+.3f} | {float(r['mean_evm_pct']):.2f} | "
            f"{int(r['params']):,} | {float(r['total_mflops']):.4f} |"
        )

    snr_bd = breakdowns.get("by_snr_db", {})
    if snr_bd:
        lines.extend([
            "",
            "## Test Split by SNR Bin (`Mean NMSE 576 [dB]`)",
            "| Method | " + " | ".join(f"`{b}` ({snr_bd[b]['n_samples']})" for b in snr_bd) + " | Overall |",
            "| :--- | " + " | ".join("---:" for _ in snr_bd) + " | ---: |",
        ])
        for r in summary_rows:
            mk = r["method_key"]
            vals = [
                f"{snr_bd[b]['methods'][mk]['mean_nmse_576_db']:+.3f}"
                if mk in snr_bd[b]["methods"]
                else "N/A"
                for b in snr_bd
            ]
            lines.append(f"| {r['method']} | " + " | ".join(vals) + f" | {float(r['mean_nmse_576_db']):+.3f} |")

    speed_bd = breakdowns.get("by_ue_speed_kmh", {})
    if speed_bd:
        lines.extend([
            "",
            "## Test Split by UE Speed (`Mean NMSE 576 [dB]`)",
            "| Method | " + " | ".join(f"`{b} km/h` ({speed_bd[b]['n_samples']})" for b in speed_bd) + " | Overall |",
            "| :--- | " + " | ".join("---:" for _ in speed_bd) + " | ---: |",
        ])
        for r in summary_rows:
            mk = r["method_key"]
            vals = [
                f"{speed_bd[b]['methods'][mk]['mean_nmse_576_db']:+.3f}"
                if mk in speed_bd[b]["methods"]
                else "N/A"
                for b in speed_bd
            ]
            lines.append(f"| {r['method']} | " + " | ".join(vals) + f" | {float(r['mean_nmse_576_db']):+.3f} |")

    sto_bd = breakdowns.get("by_sto_sign", {})
    if sto_bd:
        lines.extend([
            "",
            "## Test Split by STO Sign (`Mean NMSE 576 [dB]`)",
            "| Method | " + " | ".join(f"`{b}` ({sto_bd[b]['n_samples']})" for b in sto_bd) + " | Overall |",
            "| :--- | " + " | ".join("---:" for _ in sto_bd) + " | ---: |",
        ])
        for r in summary_rows:
            mk = r["method_key"]
            vals = [
                f"{sto_bd[b]['methods'][mk]['mean_nmse_576_db']:+.3f}"
                if mk in sto_bd[b]["methods"]
                else "N/A"
                for b in sto_bd
            ]
            lines.append(f"| {r['method']} | " + " | ".join(vals) + f" | {float(r['mean_nmse_576_db']):+.3f} |")

    out_path = output_dir / "benchmark_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark ExplicitCropMLP (243->240x4 PCI Crop) under run_11~13 conditions.")
    parser.add_argument("--config", type=str, default="configs/benchmark_simple_mlp_243_144re.json")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sweep-seed", type=int, default=None)
    parser.add_argument("--suite-trials", type=int, default=None)
    parser.add_argument("--sweep-trials", type=int, default=None)
    parser.add_argument("--cal-trials", type=int, default=None)
    parser.add_argument("--sweep-batch-size", type=int, default=None)
    parser.add_argument("--plot-snr", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--skip-sweeps", action="store_true")
    parser.add_argument("--fast-smoke", action="store_true")
    args = parser.parse_args(argv)

    with Path(args.config).open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    tr = cfg["training"]
    ev = cfg.get("evaluation", {})
    args.cfg = cfg
    args.epochs = (2 if args.fast_smoke else int(tr["epochs"])) if args.epochs is None else int(args.epochs)
    args.batch_size = int(tr["batch_size"]) if args.batch_size is None else int(args.batch_size)
    args.seed = int(tr["seed"]) if args.seed is None else int(args.seed)
    args.sweep_seed = int(ev.get("sweep_seed", 42)) if args.sweep_seed is None else int(args.sweep_seed)
    args.suite_trials = int(ev.get("suite_trials", 40)) if args.suite_trials is None else int(args.suite_trials)
    args.sweep_trials = int(ev.get("sweep_trials", 80)) if args.sweep_trials is None else int(args.sweep_trials)
    args.cal_trials = int(ev.get("cal_trials", 300)) if args.cal_trials is None else int(args.cal_trials)
    args.sweep_batch_size = int(ev.get("sweep_batch_size", 64)) if args.sweep_batch_size is None else int(args.sweep_batch_size)
    args.plot_snr = float(ev.get("plot_snr_db", 0.0)) if args.plot_snr is None else float(args.plot_snr)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = args.cfg
    dataset_path = Path(cfg["dataset_path"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir = Path(cfg["baselines_dir"]) if cfg.get("baselines_dir") else None
    run11_dir = Path(cfg["run11_dir"]) if cfg.get("run11_dir") else None
    run13_dir = Path(cfg["run13_dir"]) if cfg.get("run13_dir") else None
    device = resolve_device(args.device)

    print(f"[ExplicitCropMLP Benchmark] dataset={dataset_path} | out_dir={out_dir} | device={device} | seed={args.seed}")
    max_n_train = 64 if args.fast_smoke else None
    max_n_val = 20 if args.fast_smoke else None
    max_n_test = 20 if args.fast_smoke else None

    model_cfgs = _resolve_model_cfgs(cfg)
    ckpt_paths: Dict[str, Path] = {}
    if not args.eval_only:
        t0 = time.perf_counter()
        train_data = load_split_raw_ls_tensors(dataset_path, "train", max_samples=max_n_train)
        val_data = load_split_raw_ls_tensors(dataset_path, "val", max_samples=max_n_val)
        assert set(train_data["realization_ids"].tolist()).isdisjoint(set(val_data["realization_ids"].tolist()))
        print(f"[Stage 0] Loaded Train={len(train_data['realization_ids'])}, Val={len(val_data['realization_ids'])} ({time.perf_counter() - t0:.1f}s)")
        for m_cfg in model_cfgs:
            ckpt_paths[str(m_cfg["run_name"])] = train_model(
                cfg,
                m_cfg,
                train_data=train_data,
                val_data=val_data,
                out_dir=out_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                device=device,
                seed=args.seed,
                resume=args.resume,
            )
        del train_data, val_data
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        for m_cfg in model_cfgs:
            rn = str(m_cfg["run_name"])
            p = out_dir / rn / "best.pt"
            if not p.is_file():
                raise FileNotFoundError(f"--eval-only specified but missing checkpoint: {p}")
            ckpt_paths[rn] = p

    complexity_rows, complexity_by_key = profile_complexity(
        cfg,
        out_dir,
        device=device,
        run11_dir=None if args.fast_smoke else run11_dir,
        run13_dir=None if args.fast_smoke else run13_dir,
        warmup=5 if args.fast_smoke else 50,
        runs=10 if args.fast_smoke else 300,
    )

    test_data = load_split_raw_ls_tensors(dataset_path, "test", max_samples=max_n_test)
    summary_rows, breakdowns, test_alignment = evaluate_test_split(
        cfg,
        dataset_path,
        test_data,
        ckpt_paths,
        complexity_by_key,
        out_dir,
        baselines_dir=None if args.fast_smoke else baselines_dir,
        run11_dir=None if args.fast_smoke else run11_dir,
        run13_dir=None if args.fast_smoke else run13_dir,
        device=device,
    )

    s1_rows = s2_rows = s3_rows = None
    sweep_alignment: Dict[str, Any] = {}
    if not args.skip_sweeps:
        s1_rows, s2_rows, s3_rows, sweep_alignment = run_parametric_sweeps(
            args,
            cfg,
            ckpt_paths,
            out_dir,
            baselines_dir=None if args.fast_smoke else baselines_dir,
            run11_dir=None if args.fast_smoke else run11_dir,
            run13_dir=None if args.fast_smoke else run13_dir,
            device=device,
        )

    artifacts = _plot_all(out_dir, cfg, summary_rows, breakdowns, s1_rows, s2_rows, s3_rows, args.plot_snr)
    report_path = write_markdown_report(
        out_dir,
        cfg=cfg,
        dataset_path=dataset_path,
        summary_rows=summary_rows,
        complexity_rows=complexity_rows,
        breakdowns=breakdowns,
    )
    artifacts["benchmark_report_md"] = str(report_path)

    _write_json_strict(
        out_dir / "summary.json",
        {
            "config": cfg,
            "complexity_table": complexity_rows,
            "test_split_alignment": test_alignment,
            "test_split_summary": summary_rows,
            "test_split_breakdowns": breakdowns,
            "sweep_alignment": sweep_alignment,
            "artifacts": artifacts,
        },
    )
    print(f"\n[Done] Report saved to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
