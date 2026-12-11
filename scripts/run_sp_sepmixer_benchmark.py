"""SP-SepMixer 144-RE Benchmark & Ablation (A0-A4) Script.

Matches ``run_11_3gpp_3p5g_144re`` training/evaluation conditions exactly and overlays
results against ``LS + 1D Freq Interp``, ``MLP-Mixer``, ``ViT (Blind)``, ``CE-ViT (Token)``,
and ``Genie-Aligned Empirical Oracle`` from ``results/run_11_3gpp_3p5g_144re/``.
"""

from __future__ import annotations

import argparse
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
from scripts.train_kd import resolve_device, set_seed
from scripts.verify_classical_baselines_3gpp import (
    _build_td_generator,
    _format_snr_label,
    _get_or_build_oracle_cov,
    _sample_fixed_operating_params,
)
from src.baselines.complexity import estimate_classical_flops, estimate_sp_frontend_flops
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
    build_pbch_576_ls_1d_interp_features,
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

_EPS: float = 1e-12
PILOT_MODE: str = "dmrs_only"

RUN11_METHOD_KEYS: Tuple[str, ...] = (
    "ls_interp",
    "mlp_mixer_l1_s48",
    "vit_blind_l1_s48",
    "ce_vit_token_l1_s48",
    "empirical_oracle_lmmse",
)

RUN11_DISPLAY_LABELS: Dict[str, str] = {
    "ls_interp": "LS + 1D Freq Interp",
    "mlp_mixer_l1_s48": "MLP-Mixer (L=1, C=64, drop=0.0)",
    "vit_blind_l1_s48": "ViT (Blind, L=1, d=128)",
    "ce_vit_token_l1_s48": "CE-ViT (Token, L=1, d=128)",
    "empirical_oracle_lmmse": "Genie-Aligned Empirical Oracle",
}

METHOD_STYLE: Dict[str, Dict[str, Any]] = {
    "ls_interp": {"color": "#7f7f7f", "marker": "x", "linestyle": "--", "linewidth": 1.6},
    "mlp_mixer_l1_s48": {"color": "#d62728", "marker": "o", "linestyle": "--", "linewidth": 1.8},
    "vit_blind_l1_s48": {"color": "#1f77b4", "marker": "s", "linestyle": "--", "linewidth": 1.8},
    "ce_vit_token_l1_s48": {"color": "#ff7f0e", "marker": "D", "linestyle": "--", "linewidth": 1.8},
    "a0_convsep_ls2ch": {"color": "#8c564b", "marker": "v", "linestyle": ":", "linewidth": 1.9},
    "sp_sepmixer_tiny": {"color": "#17becf", "marker": "P", "linestyle": "-", "linewidth": 2.0},
    "sp_sepmixer_base": {"color": "#9467bd", "marker": "*", "linestyle": "-", "linewidth": 2.4},
    "sp_sepmixer_plus": {"color": "#e377c2", "marker": "h", "linestyle": "-", "linewidth": 2.0},
    "a2_sp_sepmixer_nofilm": {"color": "#bcbd22", "marker": "<", "linestyle": "-.", "linewidth": 1.8},
    "a3_sp_sepmixer_bridge": {"color": "#393b79", "marker": ">", "linestyle": "-.", "linewidth": 1.8},
    "empirical_oracle_lmmse": {"color": "#2ca02c", "marker": "^", "linestyle": "-.", "linewidth": 1.9},
}


@dataclass(frozen=True)
class SPModelSpec:
    run_name: str
    method_key: str
    display_label: str
    short_label: str
    ablation_group: str
    model_name: str
    use_stage_a: bool
    use_sp_film: bool
    sweep_enabled: bool
    model_kwargs: Dict[str, Any]


@dataclass(frozen=True)
class A1VariantSpec:
    run_name: str
    method_key: str
    display_label: str
    short_label: str
    ablation_group: str
    sp_config: SPFrontendConfig


def _to_z_tensor(
    z_sp: np.ndarray,
    mu_sp: np.ndarray,
    std_sp: np.ndarray,
) -> torch.Tensor:
    z_tilde = apply_sp_zscore(np.asarray(z_sp, dtype=np.float32), mu_sp, std_sp)
    if isinstance(z_tilde, torch.Tensor):
        return z_tilde.to(dtype=torch.float32)
    return torch.from_numpy(np.asarray(z_tilde, dtype=np.float32))


def _complex_576_to_ri_2ch(h_c: np.ndarray) -> np.ndarray:
    out = np.empty((2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
    out[0, :, 0] = np.real(h_c).astype(np.float32)
    out[1, :, 0] = np.imag(h_c).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Stage 0: Dataset Loading & Feature Precomputation
# ---------------------------------------------------------------------------


def load_split_sp_tensors(
    dataset_path: Path,
    split: str,
    *,
    sp_cfg: SPFrontendConfig,
    max_samples: Optional[int] = None,
    include_stage_a: bool = True,
    include_a0: bool = True,
) -> Dict[str, Any]:
    """Load HDF5 split (zero leakage) and precompute Stage-A 5-ch + A0 LS-2ch tensors."""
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

        x_sp = np.empty((n, 5, PBCH_DMRS_NUM_RE, 1), dtype=np.float32) if include_stage_a else None
        z_sp = np.empty((n, 4), dtype=np.float32) if include_stage_a else None
        p_576_ri = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32) if include_stage_a else None
        y_sp = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32) if include_stage_a else None
        scales_sp = np.empty((n,), dtype=np.float32) if include_stage_a else None

        x_ls = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32) if include_a0 else None
        y_ls = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32) if include_a0 else None
        scales_ls = np.empty((n,), dtype=np.float32) if include_a0 else None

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

            if include_stage_a:
                assert x_sp is not None and z_sp is not None and p_576_ri is not None
                assert y_sp is not None and scales_sp is not None
                sp = extract_sp_frontend_sample(rx_np, pci=pci, ssb_index=ssb_idx, cfg=sp_cfg)
                sc_sp = max(float(sp["scale"]), float(sp_cfg.eps))
                x_sp[idx] = sp["x_sp"]
                z_sp[idx] = sp["z_sp"]
                p_576_ri[idx] = sp["p_576_ri"]
                scales_sp[idx] = sc_sp
                y_sp[idx] = _complex_576_to_ri_2ch(ht_576 / sc_sp)

            if include_a0:
                assert x_ls is not None and y_ls is not None and scales_ls is not None
                feat = build_pbch_576_ls_1d_interp_features(
                    rx_grid=rx_np,
                    pci=pci,
                    ssb_index=ssb_idx,
                    h_true=ht_np,
                    norm_mode="rms_only",
                )
                x_ls[idx] = feat["x"]
                y_ls[idx] = feat["y"]
                scales_ls[idx] = float(feat["scale"])

    if ue_speed_kmh is None:
        ue_speed_kmh = (raw_params[:, 1] * (SPEED_OF_LIGHT_MPS / fc_hz) * 3.6).astype(np.float32)

    return {
        "x_sp": torch.from_numpy(x_sp) if x_sp is not None else None,
        "z_sp": z_sp,
        "p_576_ri": torch.from_numpy(p_576_ri) if p_576_ri is not None else None,
        "y_sp": torch.from_numpy(y_sp) if y_sp is not None else None,
        "scales_sp": scales_sp,
        "x_ls": torch.from_numpy(x_ls) if x_ls is not None else None,
        "y_ls": torch.from_numpy(y_ls) if y_ls is not None else None,
        "scales_ls": scales_ls,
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


# ---------------------------------------------------------------------------
# Stage 1: Model Training & Validation
# ---------------------------------------------------------------------------


def _eval_sp_validation_epoch(
    model: torch.nn.Module,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    val_z_tilde: Optional[torch.Tensor],
    val_p_576_ri: Optional[torch.Tensor],
    val_h_true_576: np.ndarray,
    val_scales: np.ndarray,
    *,
    use_stage_a: bool,
    use_sp_film: bool,
    device: torch.device,
    batch_size: int = 512,
) -> Dict[str, float]:
    """Evaluate normalized 576-RE MSE loss and restored 576-RE NMSE."""
    model.eval()
    preds: List[np.ndarray] = []
    val_loss_sum = 0.0
    n_total = 0

    with torch.no_grad():
        for start in range(0, val_x.shape[0], batch_size):
            xb = val_x[start : start + batch_size].to(device, non_blocking=True)
            yb = val_y[start : start + batch_size].to(device, non_blocking=True)
            if use_stage_a:
                zb = (
                    val_z_tilde[start : start + batch_size].to(device, non_blocking=True)
                    if (use_sp_film and val_z_tilde is not None)
                    else None
                )
                assert val_p_576_ri is not None
                pb = val_p_576_ri[start : start + batch_size].to(device, non_blocking=True)
                h_aligned = model(xb, z_sp=zb)
                out = apply_sp_inverse_phase_torch(h_aligned, pb)
            else:
                out = model(xb, z_sp=None)

            bs = int(xb.shape[0])
            val_loss_sum += float(F.mse_loss(out, yb).item()) * bs
            n_total += bs
            preds.append(out.detach().cpu().numpy())

    pred_np = np.concatenate(preds, axis=0)
    pred_c = (
        pred_np[:, 0, :, 0].astype(np.float64) + 1j * pred_np[:, 1, :, 0].astype(np.float64)
    ) * val_scales[:, None].astype(np.float64)

    err_pow = np.sum(np.abs(pred_c - val_h_true_576) ** 2, axis=1)
    ref_pow = np.sum(np.abs(val_h_true_576) ** 2, axis=1)
    nmse_576_lin = err_pow / np.maximum(ref_pow, _EPS)
    nmse_576_db = 10.0 * np.log10(np.maximum(nmse_576_lin, _EPS))

    return {
        "val_loss": val_loss_sum / max(n_total, 1),
        "val_mean_nmse_576_db": float(np.mean(nmse_576_db)),
        "val_lin_nmse_576_db": float(10.0 * math.log10(max(float(np.mean(nmse_576_lin)), _EPS))),
    }


def train_single_sp_model(
    spec: SPModelSpec,
    *,
    train_data: Mapping[str, Any],
    val_data: Mapping[str, Any],
    train_z_tilde: Optional[torch.Tensor],
    val_z_tilde: Optional[torch.Tensor],
    mu_sp: np.ndarray,
    std_sp: np.ndarray,
    sp_cfg: SPFrontendConfig,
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
    """Train one SP-SepMixer / ablation model under exact run_11 hyperparameters."""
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
        f"stage_a={spec.use_stage_a} | film={spec.use_sp_film} | "
        f"epochs={epochs} | bs={batch_size} | seed={seed} | device={device}"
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

    if spec.use_stage_a:
        assert train_data["x_sp"] is not None and train_data["y_sp"] is not None
        assert train_data["p_576_ri"] is not None and train_z_tilde is not None
        train_x_dev = train_data["x_sp"].to(device)
        train_y_dev = train_data["y_sp"].to(device)
        train_z_dev = train_z_tilde.to(device)
        train_p_dev = train_data["p_576_ri"].to(device)
        loader = DataLoader(
            TensorDataset(train_x_dev, train_y_dev, train_z_dev, train_p_dev),
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )
        val_x = val_data["x_sp"]
        val_y = val_data["y_sp"]
        val_scales = val_data["scales_sp"]
        val_p_ri = val_data["p_576_ri"]
    else:
        assert train_data["x_ls"] is not None and train_data["y_ls"] is not None
        train_x_dev = train_data["x_ls"].to(device)
        train_y_dev = train_data["y_ls"].to(device)
        loader = DataLoader(
            TensorDataset(train_x_dev, train_y_dev),
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )
        val_x = val_data["x_ls"]
        val_y = val_data["y_ls"]
        val_scales = val_data["scales_ls"]
        val_p_ri = None

    best_val_nmse_576_db = float("inf")
    best_epoch = -1
    history_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_samples = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            if spec.use_stage_a:
                xb, yb, zb, pb = batch
                h_aligned = model(xb, z_sp=zb if spec.use_sp_film else None)
                pred = apply_sp_inverse_phase_torch(h_aligned, pb)
            else:
                xb, yb = batch
                pred = model(xb, z_sp=None)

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

        val_m = _eval_sp_validation_epoch(
            model,
            val_x,
            val_y,
            val_z_tilde,
            val_p_ri,
            val_data["h_true_576"],
            val_scales,
            use_stage_a=spec.use_stage_a,
            use_sp_film=spec.use_sp_film,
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
                    "run_name": spec.run_name,
                    "method_key": spec.method_key,
                    "display_label": spec.display_label,
                    "ablation_group": spec.ablation_group,
                    "model_name": spec.model_name,
                    "model_kwargs": spec.model_kwargs,
                    "use_stage_a": spec.use_stage_a,
                    "use_sp_film": spec.use_sp_film,
                    "pilot_mode": PILOT_MODE,
                    "norm_mode": "rms_only",
                    "token_layout": "pbch_48rb_only",
                    "sp_frontend_cfg": {
                        "l_pos": sp_cfg.l_pos,
                        "l_neg": sp_cfg.l_neg,
                        "tau_low": sp_cfg.tau_low,
                        "tau_gate": sp_cfg.tau_gate,
                        "omega_f_max": sp_cfg.omega_f_max,
                        "dphi_t_max": sp_cfg.dphi_t_max,
                        "eps": sp_cfg.eps,
                    },
                    "mu_sp": mu_sp.tolist(),
                    "std_sp": std_sp.tolist(),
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
            "ablation_group": spec.ablation_group,
            "params": int(n_params),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "best_val_mean_nmse_576_db": float(best_val_nmse_576_db),
            "train_elapsed_s": float(train_elapsed_s),
            "mu_sp": mu_sp.tolist(),
            "std_sp": std_sp.tolist(),
        },
    )
    return ckpt_path


def _load_sp_model_from_ckpt(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def predict_sp_576(
    model: torch.nn.Module,
    ckpt: Mapping[str, Any],
    *,
    x_sp: Optional[torch.Tensor],
    z_sp: Optional[np.ndarray],
    p_576_ri: Optional[torch.Tensor],
    scales_sp: Optional[np.ndarray],
    x_ls: Optional[torch.Tensor],
    scales_ls: Optional[np.ndarray],
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Run batched inference and restore complex 576-RE channel estimates ``[N, 576]``."""
    use_stage_a = bool(ckpt.get("use_stage_a", True))
    use_sp_film = bool(ckpt.get("use_sp_film", False))

    if use_stage_a:
        assert x_sp is not None and p_576_ri is not None and scales_sp is not None
        x_in = x_sp
        scales = scales_sp
        z_tilde: Optional[torch.Tensor] = None
        if use_sp_film:
            assert z_sp is not None
            mu_sp = np.asarray(ckpt["mu_sp"], dtype=np.float32)
            std_sp = np.asarray(ckpt["std_sp"], dtype=np.float32)
            z_tilde = _to_z_tensor(z_sp, mu_sp, std_sp)
    else:
        assert x_ls is not None and scales_ls is not None
        x_in = x_ls
        scales = scales_ls
        z_tilde = None

    preds: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, x_in.shape[0], batch_size):
            xb = x_in[start : start + batch_size].to(device)
            if use_stage_a:
                zb = (
                    z_tilde[start : start + batch_size].to(device)
                    if (use_sp_film and z_tilde is not None)
                    else None
                )
                assert p_576_ri is not None
                pb = p_576_ri[start : start + batch_size].to(device)
                h_aligned = model(xb, z_sp=zb)
                out = apply_sp_inverse_phase_torch(h_aligned, pb)
            else:
                out = model(xb, z_sp=None)
            preds.append(out.detach().cpu().numpy())

    pred_np = np.concatenate(preds, axis=0)
    scales_f64 = np.asarray(scales, dtype=np.float64)[:, None]
    return (
        pred_np[:, 0, :, 0].astype(np.float64) + 1j * pred_np[:, 1, :, 0].astype(np.float64)
    ) * scales_f64


# ---------------------------------------------------------------------------
# Stage 2: Exact Complexity Profiling (No CPU ms/SSB)
# ---------------------------------------------------------------------------


def _load_run11_complexity(run11_dir: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if run11_dir is None:
        return {}
    csv_path = run11_dir / "complexity_comparison.csv"
    if not csv_path.is_file():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for row in _read_csv_rows(csv_path):
        mk = row["method_key"]
        gpu_raw = row.get("gpu_ms_per_ssb", "")
        out[mk] = {
            "method_key": mk,
            "method": row["method"],
            "ablation_group": "Run11-Ref",
            "params": int(row["params"]),
            "nn_linear_flops": int(row["nn_linear_flops"]),
            "nn_attn_flops": int(row["nn_attn_flops"]),
            "nn_total_flops": int(row["nn_total_flops"]),
            "preproc_flops": int(row["ls_preproc_flops"]),
            "total_flops": int(row["total_flops"]),
            "total_mflops": float(row["total_mflops"]),
            "gpu_ms_per_ssb": float(gpu_raw) if gpu_raw not in ("", None) else "",
        }
    return out


def profile_all_methods_complexity(
    output_dir: Path,
    *,
    device: torch.device,
    model_specs: Sequence[SPModelSpec],
    a1_specs: Sequence[A1VariantSpec],
    run11_dir: Optional[Path],
    warmup: int = 50,
    runs: int = 300,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Compute exact Params, FLOPs/MFLOPs (incl. Stage-A / LS preproc), and GPU ms/SSB."""
    sp_flops_info = estimate_sp_frontend_flops()
    sp_preproc_flops = int(sp_flops_info.get("total_flops", STAGE_A_TOTAL_FLOPS))
    ls_576 = estimate_classical_flops("ls_interp", pilot_mode=PILOT_MODE, n_out=PBCH_DMRS_NUM_RE)
    ls_preproc_flops = int(ls_576["total_flops"])

    ref_comp = _load_run11_complexity(run11_dir)
    rows: List[Dict[str, Any]] = []

    if "ls_interp" in ref_comp:
        rows.append(ref_comp["ls_interp"])
    else:
        rows.append(
            {
                "method_key": "ls_interp",
                "method": "LS + 1D Freq Interp",
                "ablation_group": "Classical",
                "params": 0,
                "nn_linear_flops": 0,
                "nn_attn_flops": 0,
                "nn_total_flops": 0,
                "preproc_flops": ls_preproc_flops,
                "total_flops": ls_preproc_flops,
                "total_mflops": float(ls_preproc_flops / 1e6),
                "gpu_ms_per_ssb": "",
            }
        )

    for mk in ("mlp_mixer_l1_s48", "vit_blind_l1_s48", "ce_vit_token_l1_s48"):
        if mk in ref_comp:
            rows.append(ref_comp[mk])

    for a1 in a1_specs:
        rows.append(
            {
                "method_key": a1.method_key,
                "method": a1.display_label,
                "ablation_group": a1.ablation_group,
                "params": 0,
                "nn_linear_flops": 0,
                "nn_attn_flops": 0,
                "nn_total_flops": 0,
                "preproc_flops": sp_preproc_flops,
                "total_flops": sp_preproc_flops,
                "total_mflops": float(sp_preproc_flops / 1e6),
                "gpu_ms_per_ssb": "",
            }
        )

    use_gpu = device.type == "cuda"
    prof_device = str(device) if use_gpu else "cpu"

    for spec in model_specs:
        model = build_model(spec.model_name, **spec.model_kwargs)
        in_ch = int(spec.model_kwargs.get("in_channels", 5 if spec.use_stage_a else 2))
        input_shape = (1, in_ch, PBCH_DMRS_NUM_RE, 1)
        fwd_kw = (
            {"z_sp": torch.zeros(1, 4, dtype=torch.float32)}
            if (spec.use_stage_a and spec.use_sp_film)
            else {"z_sp": None}
        )
        prof = profile_model_complexity(
            model,
            input_shape=input_shape,
            device=prof_device,
            warmup=warmup if use_gpu else 2,
            runs=runs if use_gpu else 5,
            forward_kwargs=fwd_kw,
        )
        nn_total_flops = int(prof["flops"])
        nn_attn_flops = int(prof["attn_flops"])
        nn_linear_flops = nn_total_flops - nn_attn_flops
        preproc_flops = sp_preproc_flops if spec.use_stage_a else ls_preproc_flops
        total_flops = nn_total_flops + preproc_flops
        gpu_ms: Any = round(float(prof["latency_ms"]), 4) if use_gpu else ""
        rows.append(
            {
                "method_key": spec.method_key,
                "method": spec.display_label,
                "ablation_group": spec.ablation_group,
                "params": int(prof["params"]),
                "nn_linear_flops": nn_linear_flops,
                "nn_attn_flops": nn_attn_flops,
                "nn_total_flops": nn_total_flops,
                "preproc_flops": preproc_flops,
                "total_flops": total_flops,
                "total_mflops": float(total_flops / 1e6),
                "gpu_ms_per_ssb": gpu_ms,
            }
        )

    if "empirical_oracle_lmmse" in ref_comp:
        rows.append(ref_comp["empirical_oracle_lmmse"])
    else:
        oracle_576 = estimate_classical_flops(
            "empirical_oracle_lmmse",
            pilot_mode=PILOT_MODE,
            n_out=PBCH_DMRS_NUM_RE,
            include_cholesky=True,
        )
        rows.append(
            {
                "method_key": "empirical_oracle_lmmse",
                "method": "Genie-Aligned Empirical Oracle",
                "ablation_group": "Oracle",
                "params": 0,
                "nn_linear_flops": 0,
                "nn_attn_flops": 0,
                "nn_total_flops": 0,
                "preproc_flops": 0,
                "total_flops": int(oracle_576["total_flops"]),
                "total_mflops": float(oracle_576["mflops"]),
                "gpu_ms_per_ssb": "",
            }
        )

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
    by_key = {r["method_key"]: r for r in rows}

    print("\n=== Stage 2: Exact Complexity Comparison (576 PBCH+DM-RS REs, GPU only) ===")
    hdr = (
        f"{'Method':<40} | {'Group':<10} | {'Params':>8} | "
        f"{'NN FLOPs':>10} | {'Preproc':>7} | {'Total MFLOPs':>12} | {'GPU ms/SSB':>10}"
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
            f"{r['method']:<40} | {r['ablation_group']:<10} | {r['params']:>8,d} | "
            f"{r['nn_total_flops']:>10,d} | {r['preproc_flops']:>7,d} | "
            f"{r['total_mflops']:>12.4f} | {gpu_str}"
        )
    return rows, by_key


# ---------------------------------------------------------------------------
# Stage 3: Test Split Evaluation & Run-11 Reference Overlay
# ---------------------------------------------------------------------------


def _load_run11_test_references(
    run11_dir: Optional[Path],
    n_test: int,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any], bool]:
    if run11_dir is None:
        return {}, {}, False
    sum_csv = run11_dir / "test_split_summary.csv"
    bd_json = run11_dir / "test_split_breakdowns.json"
    if not (sum_csv.is_file() and bd_json.is_file()):
        return {}, {}, False

    with bd_json.open("r", encoding="utf-8") as fh:
        bd = json.load(fh)
    if int(bd.get("n_test_samples", -1)) != int(n_test):
        return {}, {}, False

    overall: Dict[str, Dict[str, float]] = {}
    for row in _read_csv_rows(sum_csv):
        mk = row["method_key"]
        if mk in RUN11_METHOD_KEYS:
            overall[mk] = {
                "n_samples": float(row["n_samples"]),
                "mean_mse_576_lin": float(row["mean_mse_576_lin"]),
                "mean_nmse_576_db": float(row["mean_nmse_576_db"]),
                "lin_mean_nmse_576_db": float(row["lin_mean_nmse_576_db"]),
                "mean_nmse_pbch_432_db": float(row["mean_nmse_pbch_432_db"]),
                "mean_evm_pct": float(row["mean_evm_pct"]),
            }
    return overall, bd, len(overall) == len(RUN11_METHOD_KEYS)


def evaluate_test_split(
    dataset_path: Path,
    test_data: Mapping[str, Any],
    ckpt_paths: Mapping[str, Path],
    complexity_by_key: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    *,
    baselines_dir: Optional[Path],
    run11_dir: Optional[Path],
    device: torch.device,
    model_specs: Sequence[SPModelSpec],
    a1_specs: Sequence[A1VariantSpec],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Evaluate trained models + deterministic A1 variants on Test Split and overlay run_11."""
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
    ordered_methods: List[Tuple[str, str, str]] = []

    # 1. Local LS for exact alignment verification
    per_sample["ls_interp"] = []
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

    # 2. Deterministic Stage-A-only A1 ablations
    for a1 in a1_specs:
        recs: List[Dict[str, float]] = []
        for i in range(n_test):
            sp = extract_sp_frontend_sample(
                rx_all[i], pci=int(pcis[i]), ssb_index=int(ssb_indices[i]), cfg=a1.sp_config
            )
            recs.append(
                _compute_per_sample_metrics(
                    sp["h_dft_576_unaligned"],
                    ht_grid_all[i],
                    rx_all[i],
                    pci=int(pcis[i]),
                    noise_var=float(nv_all[i]),
                )
            )
        per_sample[a1.method_key] = recs

    # 3. Trained DL models
    evaluated_specs: List[SPModelSpec] = []
    for spec in model_specs:
        if spec.run_name not in ckpt_paths:
            continue
        model, ckpt = _load_sp_model_from_ckpt(ckpt_paths[spec.run_name], device=device)
        preds_576 = predict_sp_576(
            model,
            ckpt,
            x_sp=test_data["x_sp"],
            z_sp=test_data["z_sp"],
            p_576_ri=test_data["p_576_ri"],
            scales_sp=test_data["scales_sp"],
            x_ls=test_data["x_ls"],
            scales_ls=test_data["scales_ls"],
            device=device,
        )
        per_sample[spec.method_key] = [
            _compute_per_sample_metrics(
                preds_576[i],
                ht_grid_all[i],
                rx_all[i],
                pci=int(pcis[i]),
                noise_var=float(nv_all[i]),
            )
            for i in range(n_test)
        ]
        evaluated_specs.append(spec)

    # 4. Load run_11 reference methods & verify LS alignment against baselines_dir
    run11_overall, run11_bd, loaded_run11 = _load_run11_test_references(run11_dir, n_test)
    ls_alignment_diff_db: Optional[float] = None
    local_ls_db = float(np.mean([r["nmse_576_db"] for r in per_sample["ls_interp"]]))

    if baselines_dir is not None and (baselines_dir / "summary.json").is_file():
        with (baselines_dir / "summary.json").open("r", encoding="utf-8") as fh:
            b_cand = json.load(fh)
        if int(b_cand.get("test_split_breakdowns", {}).get("n_test_samples", -1)) == n_test:
            ref_ls_rows = [
                r for r in b_cand["test_split_summary"] if r["method_key"] == "ls_interp"
            ]
            if ref_ls_rows:
                ls_alignment_diff_db = abs(local_ls_db - float(ref_ls_rows[0]["mean_nmse_576_db"]))
                if ls_alignment_diff_db > 1e-4:
                    raise RuntimeError(
                        f"LS alignment mismatch vs {baselines_dir / 'summary.json'}: "
                        f"local={local_ls_db:.6f} dB vs ref={ref_ls_rows[0]['mean_nmse_576_db']:.6f} dB"
                    )

    if not loaded_run11:
        cov_by_profile = _build_train_oracle_cov_by_profile(dataset_path)
        per_sample["empirical_oracle_lmmse"] = []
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

    # Assemble ordered method list
    ordered_methods.append(("ls_interp", RUN11_DISPLAY_LABELS["ls_interp"], "Classical"))
    if loaded_run11:
        for mk in ("mlp_mixer_l1_s48", "vit_blind_l1_s48", "ce_vit_token_l1_s48"):
            ordered_methods.append((mk, RUN11_DISPLAY_LABELS[mk], "Run11-Ref"))
    for a1 in a1_specs:
        ordered_methods.append((a1.method_key, a1.display_label, a1.ablation_group))
    for spec in evaluated_specs:
        ordered_methods.append((spec.method_key, spec.display_label, spec.ablation_group))
    ordered_methods.append(
        ("empirical_oracle_lmmse", RUN11_DISPLAY_LABELS["empirical_oracle_lmmse"], "Oracle")
    )

    overall_by_method: Dict[str, Dict[str, float]] = {}
    for mk, _, _ in ordered_methods:
        if loaded_run11 and mk in run11_overall:
            overall_by_method[mk] = dict(run11_overall[mk])
        else:
            overall_by_method[mk] = _aggregate_records(per_sample[mk])
    _attach_relative_deltas(overall_by_method)

    summary_rows: List[Dict[str, Any]] = []
    for mk, label, grp in ordered_methods:
        m = overall_by_method[mk]
        c = complexity_by_key.get(mk, {})
        summary_rows.append(
            {
                "method_key": mk,
                "method": label,
                "ablation_group": grp,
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

    # 5-subgroup breakdowns
    def _compute_breakdown(
        group_name: str,
        masks: List[Tuple[str, np.ndarray]],
    ) -> Dict[str, Any]:
        bd: Dict[str, Any] = {}
        ref_group = run11_bd.get(group_name, {}) if loaded_run11 else {}
        for bin_label, bmask in masks:
            idx_list = np.flatnonzero(bmask)
            if len(idx_list) == 0:
                continue
            methods_agg: Dict[str, Dict[str, float]] = {}
            for mk, _, _ in ordered_methods:
                if loaded_run11 and mk in RUN11_METHOD_KEYS and bin_label in ref_group:
                    ref_m = ref_group[bin_label]["methods"].get(mk)
                    if ref_m is not None:
                        methods_agg[mk] = {
                            "n_samples": float(ref_m["n_samples"]),
                            "mean_mse_576_lin": float(ref_m["mean_mse_576_lin"]),
                            "mean_nmse_576_db": float(ref_m["mean_nmse_576_db"]),
                            "lin_mean_nmse_576_db": float(ref_m["lin_mean_nmse_576_db"]),
                            "mean_nmse_pbch_432_db": float(ref_m["mean_nmse_pbch_432_db"]),
                            "mean_evm_pct": float(ref_m["mean_evm_pct"]),
                        }
                        continue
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

    # Focused A0-A4 ablation summary CSV
    def _bin_nmse(group: str, bin_key: str, mk: str) -> Any:
        b = breakdowns.get(group, {}).get(bin_key, {}).get("methods", {}).get(mk)
        return b["mean_nmse_576_db"] if b is not None else ""

    ablation_rows: List[Dict[str, Any]] = []
    for r in summary_rows:
        mk = r["method_key"]
        ablation_rows.append(
            {
                "ablation_group": r["ablation_group"],
                "method_key": mk,
                "method": r["method"],
                "overall_nmse_576_db": r["mean_nmse_576_db"],
                "gain_vs_ls_db": r["gain_vs_ls_db"],
                "delta_vs_oracle_db": r["delta_vs_oracle_db"],
                "cdl_c_nmse_db": _bin_nmse("by_profile", "CDL-C", mk),
                "cdl_d_nmse_db": _bin_nmse("by_profile", "CDL-D", mk),
                "ds_300_400_nmse_db": _bin_nmse("by_delay_spread_ns", "[300,400]", mk),
                "early_sto_nmse_db": _bin_nmse("by_sto_sign", "Early STO (<0)", mk),
                "late_sto_nmse_db": _bin_nmse("by_sto_sign", "Late STO (>=0)", mk),
                "params": r["params"],
                "total_mflops": r["total_mflops"],
                "gpu_ms_per_ssb": r["gpu_ms_per_ssb"],
            }
        )
    _write_csv(output_dir / "ablation_summary.csv", ablation_rows, list(ablation_rows[0].keys()))

    print(f"\n=== Stage 3: Test Split Evaluation (N={n_test}) ===")
    if ls_alignment_diff_db is not None:
        print(f"  [Alignment check] LS vs baselines_3gpp_3p5g diff = {ls_alignment_diff_db:.2e} dB")
    hdr = (
        f"{'Method':<40} | {'NMSE_576(dB)':>12} | {'vs LS(dB)':>9} | "
        f"{'dOracle(dB)':>11} | {'Params':>8} | {'MFLOPs':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in summary_rows:
        print(
            f"{r['method']:<40} | {r['mean_nmse_576_db']:>+12.3f} | "
            f"{r['gain_vs_ls_db']:>+9.3f} | {r['delta_vs_oracle_db']:>+11.3f} | "
            f"{r['params']:>8,d} | {r['total_mflops']:>8.4f}"
        )

    alignment_meta = {
        "loaded_run11_references": loaded_run11,
        "ls_alignment_diff_db": ls_alignment_diff_db,
    }
    return summary_rows, ablation_rows, breakdowns, alignment_meta


# ---------------------------------------------------------------------------
# Stage 4: Sample-Paired 3GPP Parametric Sweeps & Run-11 Overlay
# ---------------------------------------------------------------------------


def _eval_sp_and_ls_on_sweep_chunk(
    chunk: Sequence[Any],
    loaded_models: Mapping[str, Tuple[torch.nn.Module, Dict[str, Any]]],
    sweep_specs: Sequence[SPModelSpec],
    sp_cfg: SPFrontendConfig,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    n = len(chunk)
    need_stage_a = any(s.use_stage_a for s in sweep_specs)
    need_a0 = any(not s.use_stage_a for s in sweep_specs)

    x_sp = np.empty((n, 5, PBCH_DMRS_NUM_RE, 1), dtype=np.float32) if need_stage_a else None
    z_sp = np.empty((n, 4), dtype=np.float32) if need_stage_a else None
    p_576_ri = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32) if need_stage_a else None
    scales_sp = np.empty((n,), dtype=np.float32) if need_stage_a else None

    x_ls = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32) if need_a0 else None
    scales_ls = np.empty((n,), dtype=np.float32) if need_a0 else None
    ls_recs: List[Dict[str, float]] = []

    for i, s in enumerate(chunk):
        p = s.params
        rx_g = s.rx[0]
        ht_g = s.h_true[0]
        feat = build_pbch_576_ls_1d_interp_features(
            rx_grid=rx_g, pci=p.pci, ssb_index=p.ssb_index, h_true=None, norm_mode="rms_only"
        )
        ls_recs.append(
            _compute_per_sample_metrics(
                feat["h_interp_576"], ht_g, rx_g, pci=p.pci, noise_var=float(s.nv_true)
            )
        )
        if need_a0:
            assert x_ls is not None and scales_ls is not None
            x_ls[i] = feat["x"]
            scales_ls[i] = float(feat["scale"])
        if need_stage_a:
            assert x_sp is not None and z_sp is not None and p_576_ri is not None and scales_sp is not None
            sp = extract_sp_frontend_sample(rx_g, pci=p.pci, ssb_index=p.ssb_index, cfg=sp_cfg)
            x_sp[i] = sp["x_sp"]
            z_sp[i] = sp["z_sp"]
            p_576_ri[i] = sp["p_576_ri"]
            scales_sp[i] = max(float(sp["scale"]), float(sp_cfg.eps))

    x_sp_t = torch.from_numpy(x_sp) if x_sp is not None else None
    p_ri_t = torch.from_numpy(p_576_ri) if p_576_ri is not None else None
    x_ls_t = torch.from_numpy(x_ls) if x_ls is not None else None

    out: Dict[str, Dict[str, float]] = {"ls_interp": _aggregate_records(ls_recs)}
    for spec in sweep_specs:
        model, ckpt = loaded_models[spec.run_name]
        preds_576 = predict_sp_576(
            model,
            ckpt,
            x_sp=x_sp_t,
            z_sp=z_sp,
            p_576_ri=p_ri_t,
            scales_sp=scales_sp,
            x_ls=x_ls_t,
            scales_ls=scales_ls,
            device=device,
        )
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


def _index_run11_sweep_csv(
    csv_path: Path,
    key_fields: Sequence[str],
) -> Dict[Tuple[Any, ...], Dict[str, Dict[str, float]]]:
    indexed: Dict[Tuple[Any, ...], Dict[str, Dict[str, float]]] = {}
    for row in _read_csv_rows(csv_path):
        mk = row["method_key"]
        if mk not in RUN11_METHOD_KEYS:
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
    run11_dir: Optional[Path],
    sp_cfg: SPFrontendConfig,
    device: torch.device,
    sweep_specs: Sequence[SPModelSpec],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Run controlled 3GPP Sweeps 1-3 with exact sample-paired baseline & run_11 overlay."""
    suite_trials = 5 if args.fast_smoke else int(args.suite_trials)
    sweep_trials = 5 if args.fast_smoke else int(args.sweep_trials)
    cal_trials = 20 if args.fast_smoke else int(args.cal_trials)

    active_specs = [s for s in sweep_specs if s.run_name in ckpt_paths]
    loaded_models = {
        s.run_name: _load_sp_model_from_ckpt(ckpt_paths[s.run_name], device=device)
        for s in active_specs
    }

    full_pairing_cfg = (
        not args.fast_smoke
        and int(args.suite_trials) == 40
        and int(args.sweep_trials) == 80
        and int(args.cal_trials) == 300
        and int(args.sweep_batch_size) == 64
        and int(args.sweep_seed) == 42
    )
    use_ref_baselines = (
        full_pairing_cfg
        and baselines_dir is not None
        and (baselines_dir / "sweep_vs_snr.csv").is_file()
        and (baselines_dir / "sweep_vs_delay_spread.csv").is_file()
        and (baselines_dir / "sweep_vs_doppler.csv").is_file()
    )
    use_run11_sweeps = (
        full_pairing_cfg
        and run11_dir is not None
        and (run11_dir / "sweep_vs_snr.csv").is_file()
        and (run11_dir / "sweep_vs_delay_spread.csv").is_file()
        and (run11_dir / "sweep_vs_doppler.csv").is_file()
    )

    ref_b1 = (
        _index_ref_sweep_csv(
            baselines_dir / "sweep_vs_snr.csv",
            ("channel_model", "delay_spread_ns", "ue_speed_kmh", "snr_db"),
        )
        if use_ref_baselines and baselines_dir is not None
        else {}
    )
    ref_b2 = (
        _index_ref_sweep_csv(
            baselines_dir / "sweep_vs_delay_spread.csv",
            ("channel_model", "delay_spread_ns", "snr_db"),
        )
        if use_ref_baselines and baselines_dir is not None
        else {}
    )
    ref_b3 = (
        _index_ref_sweep_csv(
            baselines_dir / "sweep_vs_doppler.csv",
            ("delay_spread_ns", "ue_speed_kmh", "snr_db"),
        )
        if use_ref_baselines and baselines_dir is not None
        else {}
    )

    r11_s1 = (
        _index_run11_sweep_csv(
            run11_dir / "sweep_vs_snr.csv",
            ("channel_model", "delay_spread_ns", "ue_speed_kmh", "snr_db"),
        )
        if use_run11_sweeps and run11_dir is not None
        else {}
    )
    r11_s2 = (
        _index_run11_sweep_csv(
            run11_dir / "sweep_vs_delay_spread.csv",
            ("channel_model", "delay_spread_ns", "snr_db"),
        )
        if use_run11_sweeps and run11_dir is not None
        else {}
    )
    r11_s3 = (
        _index_run11_sweep_csv(
            run11_dir / "sweep_vs_doppler.csv",
            ("delay_spread_ns", "ue_speed_kmh", "snr_db"),
        )
        if use_run11_sweeps and run11_dir is not None
        else {}
    )

    sweep_methods: List[Tuple[str, str]] = [("ls_interp", RUN11_DISPLAY_LABELS["ls_interp"])]
    if use_run11_sweeps:
        for mk in ("mlp_mixer_l1_s48", "vit_blind_l1_s48", "ce_vit_token_l1_s48"):
            sweep_methods.append((mk, RUN11_DISPLAY_LABELS[mk]))
    for s in active_specs:
        sweep_methods.append((s.method_key, s.display_label))
    sweep_methods.append(("empirical_oracle_lmmse", RUN11_DISPLAY_LABELS["empirical_oracle_lmmse"]))

    gen = _build_td_generator(seed=int(args.sweep_seed), device=args.device)
    tx_fn = make_3gpp_tx_grid_fn(seed=int(args.sweep_seed))
    n_fft, n_cp, fs_hz = gen.config.n_fft, gen.config.n_cp, gen.config.sampling_frequency_hz
    cov_cache: Dict[Tuple[str, float, float], np.ndarray] = {}
    synced_cal_keys: set[Tuple[str, float, float]] = set()
    realization_counter = 0
    ls_diffs_s1: List[float] = []
    ls_diffs_s2: List[float] = []
    ls_diffs_s3: List[float] = []

    def _merge_ref_and_oracle(
        agg: Dict[str, Dict[str, float]],
        chunk: Sequence[Any],
        pt_key: Tuple[Any, ...],
        ref_b: Mapping[Tuple[Any, ...], Mapping[str, Dict[str, float]]],
        r11: Mapping[Tuple[Any, ...], Mapping[str, Dict[str, float]]],
        ls_diffs: List[float],
        cov_full: Optional[np.ndarray],
        sweep_label: str,
    ) -> None:
        if use_run11_sweeps and pt_key in r11:
            for mk in ("mlp_mixer_l1_s48", "vit_blind_l1_s48", "ce_vit_token_l1_s48"):
                if mk in r11[pt_key]:
                    agg[mk] = dict(r11[pt_key][mk])

        ref_source = ref_b if (use_ref_baselines and pt_key in ref_b) else (r11 if (use_run11_sweeps and pt_key in r11) else None)
        if ref_source is not None and "ls_interp" in ref_source[pt_key]:
            diff_db = abs(
                agg["ls_interp"]["mean_nmse_576_db"]
                - ref_source[pt_key]["ls_interp"]["mean_nmse_576_db"]
            )
            ls_diffs.append(diff_db)
            if diff_db > 1e-4:
                raise RuntimeError(
                    f"{sweep_label} sample-pairing mismatch at {pt_key}: "
                    f"LS_local={agg['ls_interp']['mean_nmse_576_db']:.6f} dB vs "
                    f"LS_ref={ref_source[pt_key]['ls_interp']['mean_nmse_576_db']:.6f} dB "
                    f"(diff={diff_db:.6e} dB)."
                )
            agg["ls_interp"] = dict(ref_source[pt_key]["ls_interp"])
            agg["empirical_oracle_lmmse"] = dict(ref_source[pt_key]["empirical_oracle_lmmse"])
        else:
            assert cov_full is not None
            agg["empirical_oracle_lmmse"] = _eval_oracle_on_sweep_chunk(
                chunk, cov_full, n_fft, n_cp, fs_hz
            )
        _attach_relative_deltas(agg)

    # --- Sweep 1: NMSE vs SNR ---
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
        f"{len(snr_grid)} SNRs x {suite_trials} trials, run11_overlay={use_run11_sweeps}) ==="
    )
    sweep1_rows: List[Dict[str, Any]] = []
    for model_name, ds_ns, spd_kmh in scenarios_s1:
        scenario_name = f"{model_name}_DS{int(ds_ns)}ns_{int(spd_kmh)}kmh"
        cov_full: Optional[np.ndarray] = None
        if use_ref_baselines or use_run11_sweeps:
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
            agg = _eval_sp_and_ls_on_sweep_chunk(
                chunk, loaded_models, active_specs, sp_cfg, device=device
            )
            pt_key = (model_name, round(ds_ns, 4), round(spd_kmh, 4), round(snr_db, 4))
            _merge_ref_and_oracle(agg, chunk, pt_key, ref_b1, r11_s1, ls_diffs_s1, cov_full, "Sweep 1")
            for mk, label in sweep_methods:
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
            if use_ref_baselines or use_run11_sweeps:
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
                agg = _eval_sp_and_ls_on_sweep_chunk(
                    chunk, loaded_models, active_specs, sp_cfg, device=device
                )
                pt_key = (model_name, round(ds_ns, 4), round(snr_db, 4))
                _merge_ref_and_oracle(agg, chunk, pt_key, ref_b2, r11_s2, ls_diffs_s2, cov_full, "Sweep 2")
                for mk, label in sweep_methods:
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
            if use_ref_baselines or use_run11_sweeps:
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
                agg = _eval_sp_and_ls_on_sweep_chunk(
                    chunk, loaded_models, active_specs, sp_cfg, device=device
                )
                pt_key = (round(ds_ns, 4), round(spd_kmh, 4), round(snr_db, 4))
                _merge_ref_and_oracle(agg, chunk, pt_key, ref_b3, r11_s3, ls_diffs_s3, cov_full, "Sweep 3")
                for mk, label in sweep_methods:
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
        "used_ref_classical_sweeps": use_ref_baselines,
        "used_run11_sweep_overlay": use_run11_sweeps,
        "sample_paired": True,
        "sweep1_ls_max_abs_diff_db": max(ls_diffs_s1) if ls_diffs_s1 else None,
        "sweep2_ls_max_abs_diff_db": max(ls_diffs_s2) if ls_diffs_s2 else None,
        "sweep3_ls_max_abs_diff_db": max(ls_diffs_s3) if ls_diffs_s3 else None,
    }
    if ls_diffs_s1 or ls_diffs_s2 or ls_diffs_s3:
        print(
            "  [Sweep Pairing Check] PASSED (exact sample-for-sample pairing) | "
            "Max |LS_local - LS_ref| dB: "
            f"S1={sweep_alignment['sweep1_ls_max_abs_diff_db']}, "
            f"S2={sweep_alignment['sweep2_ls_max_abs_diff_db']}, "
            f"S3={sweep_alignment['sweep3_ls_max_abs_diff_db']}"
        )
    return sweep1_rows, sweep2_rows, sweep3_rows, sweep_alignment


# ---------------------------------------------------------------------------
# Stage 5: Publication-Quality Overlay Plots & Report
# ---------------------------------------------------------------------------


def plot_training_curves(output_dir: Path, model_specs: Sequence[SPModelSpec]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=200)
    for spec in model_specs:
        hist_path = output_dir / spec.run_name / "history.csv"
        if not hist_path.is_file():
            continue
        rows = _read_csv_rows(hist_path)
        ep = [int(r["epoch"]) for r in rows]
        tr = [float(r["train_loss"]) for r in rows]
        va_db = [float(r["val_mean_nmse_576_db"]) for r in rows]
        st = METHOD_STYLE.get(spec.method_key, {"color": "#333333", "linestyle": "-", "linewidth": 1.8})
        axes[0].plot(ep, tr, label=spec.short_label, color=st["color"], linestyle=st["linestyle"], linewidth=1.8)
        axes[1].plot(ep, va_db, label=spec.short_label, color=st["color"], linestyle=st["linestyle"], linewidth=1.8)

    axes[0].set_title("Training 576-RE MSE Loss", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Normalized 576-RE MSE")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Validation 576-RE Mean NMSE [dB]", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Mean NMSE [dB]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("SP-SepMixer & Ablations (A0-A4): Training Dynamics", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path = output_dir / "plot_training_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_test_split_overview(
    output_dir: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    breakdowns: Mapping[str, Any],
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200)
    plot_keys = [
        mk
        for mk in (
            "ls_interp",
            "mlp_mixer_l1_s48",
            "vit_blind_l1_s48",
            "ce_vit_token_l1_s48",
            "a0_convsep_ls2ch",
            "sp_sepmixer_tiny",
            "sp_sepmixer_base",
            "sp_sepmixer_plus",
            "empirical_oracle_lmmse",
        )
        if any(r["method_key"] == mk for r in summary_rows)
    ]
    label_map = {r["method_key"]: r["method"] for r in summary_rows}

    # Panel 1: SNR bins
    ax = axes[0]
    snr_bins = list(breakdowns.get("by_snr_db", {}).keys())
    x_pos = np.arange(len(snr_bins))
    for mk in plot_keys:
        vals = [
            breakdowns["by_snr_db"][b]["methods"][mk]["mean_nmse_576_db"]
            if mk in breakdowns["by_snr_db"][b]["methods"]
            else np.nan
            for b in snr_bins
        ]
        st = METHOD_STYLE.get(mk, {"color": "#333333", "marker": "o", "linestyle": "-", "linewidth": 1.8})
        ax.plot(x_pos, vals, label=label_map[mk], **st, markersize=4.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(snr_bins, fontsize=8.5)
    ax.set_xlabel("SNR Bin [dB]")
    ax.set_ylabel("Mean NMSE (576 RE) [dB]")
    ax.set_title("Test Split by SNR Bin", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel 2: Early vs Late STO
    ax = axes[1]
    sto_bins = list(breakdowns.get("by_sto_sign", {}).keys())
    x_sto = np.arange(len(sto_bins))
    width = 0.8 / max(1, len(plot_keys))
    for idx, mk in enumerate(plot_keys):
        vals = [
            breakdowns["by_sto_sign"][b]["methods"][mk]["mean_nmse_576_db"]
            if mk in breakdowns["by_sto_sign"][b]["methods"]
            else 0.0
            for b in sto_bins
        ]
        st = METHOD_STYLE.get(mk, {"color": "#333333"})
        ax.bar(x_sto + (idx - (len(plot_keys) - 1) / 2.0) * width, vals, width=width, color=st["color"], label=label_map[mk])
    ax.set_xticks(x_sto)
    ax.set_xticklabels(sto_bins, fontsize=9)
    ax.set_ylabel("Mean NMSE (576 RE) [dB]")
    ax.set_title("Early vs Late STO", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Accuracy vs MFLOPs Pareto
    ax = axes[2]
    for r in summary_rows:
        mk = r["method_key"]
        if mk not in plot_keys or mk == "ls_interp":
            continue
        mflops = float(r["total_mflops"])
        nmse = float(r["mean_nmse_576_db"])
        st = METHOD_STYLE.get(mk, {"color": "#333333", "marker": "o"})
        ax.scatter(mflops, nmse, color=st["color"], marker=st.get("marker", "o"), s=70, zorder=4)
        ax.annotate(
            r["method"].split(" (")[0],
            (mflops, nmse),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.5,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Total MFLOPs / SSB (log scale)")
    ax.set_ylabel("Test Mean NMSE (576 RE) [dB]")
    ax.set_title("Accuracy vs Compute Pareto", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    n_test = int(breakdowns.get("n_test_samples", 0))
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.0, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Test Split Overview (N={n_test:,}): SP-SepMixer vs Run-11 & Oracle", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    out_path = output_dir / "plot_test_split_overview.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_a0_a4(output_dir: Path, ablation_rows: Sequence[Mapping[str, Any]]) -> Path:
    rows = [r for r in ablation_rows if r["ablation_group"] not in ("Classical", "Oracle", "Run11-Ref")]
    if not rows:
        rows = list(ablation_rows)

    labels = [r["method"] for r in rows]
    metrics = [
        ("overall_nmse_576_db", "Overall", "#1f77b4"),
        ("cdl_c_nmse_db", "CDL-C", "#ff7f0e"),
        ("ds_300_400_nmse_db", "DS [300,400]", "#d62728"),
        ("late_sto_nmse_db", "Late STO (>=0)", "#2ca02c"),
    ]
    x = np.arange(len(rows))
    w = 0.2
    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=200)
    for idx, (col, title, colr) in enumerate(metrics):
        vals = [float(r[col]) if r[col] != "" else 0.0 for r in rows]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=title, color=colr)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean NMSE (576 RE) [dB]")
    ax.set_title("Ablation Study (A0-A4): Overall, CDL-C, High DS, and Late STO", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_path = output_dir / "plot_ablation_a0_a4.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sweep_vs_snr(output_dir: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    methods = list(dict.fromkeys((r["method_key"], r["method"]) for r in rows))
    n_sc = len(scenarios)
    ncols = 3
    nrows = max(1, math.ceil(n_sc / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.2 * nrows), dpi=200, sharex=True, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, sc in enumerate(scenarios):
        ax = axes_flat[idx]
        sub = [r for r in rows if r["scenario"] == sc]
        for mk, label in methods:
            pts = sorted((r for r in sub if r["method_key"] == mk), key=lambda z: float(z["snr_db"]))
            if not pts:
                continue
            xs = [float(p["snr_db"]) for p in pts]
            ys = [float(p["mean_nmse_576_db"]) for p in pts]
            st = METHOD_STYLE.get(mk, {"color": "#333333", "marker": "o", "linestyle": "-", "linewidth": 1.8})
            ax.plot(xs, ys, label=label, **st, markersize=3.8)
        ax.set_title(sc, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3)
        if idx // ncols == nrows - 1:
            ax.set_xlabel("SNR [dB]")
        if idx % ncols == 0:
            ax.set_ylabel("Mean NMSE (576 RE) [dB]")

    for j in range(n_sc, len(axes_flat)):
        axes_flat[j].axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("3GPP Sweep 1: Mean NMSE vs SNR (Sample-Paired Overlay)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    out_path = output_dir / "plot_mse_vs_snr.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sweep_vs_delay_spread(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    snr_db: float = 0.0,
) -> Path:
    sub_all = [r for r in rows if abs(float(r["snr_db"]) - float(snr_db)) < 1e-6]
    profiles = list(dict.fromkeys(r["channel_model"] for r in sub_all))
    methods = list(dict.fromkeys((r["method_key"], r["method"]) for r in sub_all))
    fig, axes = plt.subplots(1, max(1, len(profiles)), figsize=(12.5, 4.6), dpi=200, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, prof in enumerate(profiles):
        ax = axes_flat[idx]
        sub = [r for r in sub_all if r["channel_model"] == prof]
        for mk, label in methods:
            pts = sorted((r for r in sub if r["method_key"] == mk), key=lambda z: float(z["delay_spread_ns"]))
            if not pts:
                continue
            xs = [float(p["delay_spread_ns"]) for p in pts]
            ys = [float(p["mean_nmse_576_db"]) for p in pts]
            st = METHOD_STYLE.get(mk, {"color": "#333333", "marker": "o", "linestyle": "-", "linewidth": 1.8})
            ax.plot(xs, ys, label=label, **st, markersize=4.2)
        ax.set_title(f"{prof} (30 km/h, SNR={_format_snr_label(snr_db)})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Delay Spread [ns]")
        if idx == 0:
            ax.set_ylabel("Mean NMSE (576 RE) [dB]")
        ax.grid(True, alpha=0.3)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"3GPP Sweep 2: Mean NMSE vs Delay Spread at SNR={_format_snr_label(snr_db)}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    out_path = output_dir / "plot_mse_vs_delay_spread.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sweep_vs_doppler(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    snr_db: float = 0.0,
) -> Path:
    sub_all = [r for r in rows if abs(float(r["snr_db"]) - float(snr_db)) < 1e-6]
    ds_vals = sorted({float(r["delay_spread_ns"]) for r in sub_all})
    methods = list(dict.fromkeys((r["method_key"], r["method"]) for r in sub_all))
    fig, axes = plt.subplots(1, max(1, len(ds_vals)), figsize=(12.5, 4.6), dpi=200, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ds_ns in enumerate(ds_vals):
        ax = axes_flat[idx]
        sub = [r for r in sub_all if abs(float(r["delay_spread_ns"]) - ds_ns) < 1e-6]
        for mk, label in methods:
            pts = sorted((r for r in sub if r["method_key"] == mk), key=lambda z: float(z["doppler_hz"]))
            if not pts:
                continue
            xs = [float(p["doppler_hz"]) for p in pts]
            ys = [float(p["mean_nmse_576_db"]) for p in pts]
            st = METHOD_STYLE.get(mk, {"color": "#333333", "marker": "o", "linestyle": "-", "linewidth": 1.8})
            ax.plot(xs, ys, label=label, **st, markersize=4.2)
        ax.set_title(f"CDL-C DS={int(ds_ns)} ns (SNR={_format_snr_label(snr_db)})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Max Doppler Shift [Hz]")
        if idx == 0:
            ax.set_ylabel("Mean NMSE (576 RE) [dB]")
        ax.grid(True, alpha=0.3)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"3GPP Sweep 3: Mean NMSE vs Max Doppler at SNR={_format_snr_label(snr_db)}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    out_path = output_dir / "plot_mse_vs_doppler.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_markdown_report(
    output_dir: Path,
    *,
    dataset_path: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    complexity_rows: Sequence[Mapping[str, Any]],
    epochs: int,
    seed: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    warmup_epochs: int,
    eta_min: float,
    grad_clip_norm: float,
    sweep_alignment: Mapping[str, Any],
) -> Path:
    lines: List[str] = [
        "# SP-SepMixer 144-RE Benchmark & Ablation Report (`run_12_sp_sepmixer_144re`)",
        "",
        "## Experimental Conditions (Exact `run_11_3gpp_3p5g_144re` Match)",
        f"- Dataset: `{dataset_path}` (`dmrs_only`, 144 pilots, 576 PBCH+DM-RS REs)",
        f"- Optimizer / Schedule: `AdamW(lr={lr}, wd={weight_decay})`, {warmup_epochs}-ep warmup + Cosine (`eta_min={eta_min}`), `grad_clip={grad_clip_norm}`, `batch_size={batch_size}`, `epochs={epochs}`, `seed={seed}`",
        "",
        "## Complexity Comparison (GPU only)",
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

    n_test = int(summary_rows[0]["n_samples"]) if summary_rows else 0
    lines.extend(
        [
            "",
            f"## Test Split Summary (N = {n_test:,})",
            "| Method | Group | Mean NMSE [dB] | Gain vs LS [dB] | Delta vs Oracle [dB] | EVM [%] | Params | Total MFLOPs |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in summary_rows:
        lines.append(
            f"| {r['method']} | {r['ablation_group']} | {float(r['mean_nmse_576_db']):+.3f} | "
            f"{float(r['gain_vs_ls_db']):+.3f} | {float(r['delta_vs_oracle_db']):+.3f} | "
            f"{float(r['mean_evm_pct']):.2f} | {int(r['params']):,} | {float(r['total_mflops']):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Ablation Summary (A0-A4)",
            "| Group | Method | Overall [dB] | CDL-C [dB] | CDL-D [dB] | DS [300,400] [dB] | Early STO [dB] | Late STO [dB] |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in ablation_rows:
        def _fmt(v: Any) -> str:
            return f"{float(v):+.3f}" if v != "" else "N/A"

        lines.append(
            f"| {r['ablation_group']} | {r['method']} | {_fmt(r['overall_nmse_576_db'])} | "
            f"{_fmt(r['cdl_c_nmse_db'])} | {_fmt(r['cdl_d_nmse_db'])} | "
            f"{_fmt(r['ds_300_400_nmse_db'])} | {_fmt(r['early_sto_nmse_db'])} | {_fmt(r['late_sto_nmse_db'])} |"
        )

    if sweep_alignment:
        lines.extend(
            [
                "",
                "## Sweep Alignment Metadata",
                f"- Sample-paired: `{sweep_alignment.get('sample_paired')}`",
                f"- Run-11 overlay: `{sweep_alignment.get('used_run11_sweep_overlay')}`",
                f"- Max |LS_local - LS_ref| dB: S1=`{sweep_alignment.get('sweep1_ls_max_abs_diff_db')}`, "
                f"S2=`{sweep_alignment.get('sweep2_ls_max_abs_diff_db')}`, S3=`{sweep_alignment.get('sweep3_ls_max_abs_diff_db')}`",
            ]
        )

    report_path = output_dir / "benchmark_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# Config Loading, CLI & Main
# ---------------------------------------------------------------------------


def load_sp_benchmark_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {config_path}")

    sp_raw = raw.get("sp_frontend", {})
    sp_cfg = SPFrontendConfig(
        l_pos=int(sp_raw.get("l_pos", 13)),
        l_neg=int(sp_raw.get("l_neg", 12)),
        tau_low=float(sp_raw.get("tau_low", 0.90)),
        tau_gate=float(sp_raw.get("tau_gate", 0.25)),
        omega_f_max=float(sp_raw.get("omega_f_max", 0.15)),
        dphi_t_max=float(sp_raw.get("dphi_t_max", 0.25)),
        eps=float(sp_raw.get("eps", 1e-8)),
    )

    model_specs: List[SPModelSpec] = []
    for entry in raw.get("models", []):
        run_name = str(entry["run_name"])
        model_specs.append(
            SPModelSpec(
                run_name=run_name,
                method_key=str(entry.get("method_key", run_name)),
                display_label=str(entry["display_label"]),
                short_label=str(entry.get("short_label", entry["display_label"])),
                ablation_group=str(entry.get("ablation_group", "SP")),
                model_name=str(entry["model_name"]),
                use_stage_a=bool(entry.get("use_stage_a", True)),
                use_sp_film=bool(entry.get("use_sp_film", True)),
                sweep_enabled=bool(entry.get("sweep_enabled", False)),
                model_kwargs=dict(entry["model_kwargs"]),
            )
        )

    a1_specs: List[A1VariantSpec] = []
    for entry in raw.get("a1_stage_a_ablations", []):
        sc = entry.get("sp_config", {})
        a1_specs.append(
            A1VariantSpec(
                run_name=str(entry["run_name"]),
                method_key=str(entry.get("method_key", entry["run_name"])),
                display_label=str(entry["display_label"]),
                short_label=str(entry.get("short_label", entry["display_label"])),
                ablation_group=str(entry.get("ablation_group", "A1")),
                sp_config=SPFrontendConfig(
                    l_pos=int(sc.get("l_pos", 13)),
                    l_neg=int(sc.get("l_neg", 12)),
                    tau_low=float(sc.get("tau_low", 0.90)),
                    tau_gate=float(sc.get("tau_gate", 0.25)),
                    omega_f_max=float(sc.get("omega_f_max", 0.15)),
                    dphi_t_max=float(sc.get("dphi_t_max", 0.25)),
                    eps=float(sc.get("eps", 1e-8)),
                ),
            )
        )

    tr = raw.get("training", {})
    ev = raw.get("evaluation", {})
    betas_raw = tr.get("betas", [0.9, 0.999])
    return {
        "dataset": raw.get("dataset_path", "results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5"),
        "baselines_dir": raw.get("baselines_dir", "results/baselines_3gpp_3p5g"),
        "run11_dir": raw.get("run11_dir", "results/run_11_3gpp_3p5g_144re"),
        "output_dir": raw.get("output_dir", "results/run_12_sp_sepmixer_144re"),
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
        "sp_cfg": sp_cfg,
        "model_specs": tuple(model_specs),
        "a1_specs": tuple(a1_specs),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SP-SepMixer 144-RE Benchmark & Ablation (A0-A4) matching run_11_3gpp_3p5g_144re."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/benchmark_sp_dl_144re.json",
        help="Path to JSON benchmark config (default: configs/benchmark_sp_dl_144re.json).",
    )
    parser.add_argument("--dataset", type=str, default=None, help="Path to dataset_3gpp_3p5g.h5.")
    parser.add_argument("--baselines-dir", type=str, default=None, help="Verified classical baselines dir.")
    parser.add_argument("--run11-dir", type=str, default=None, help="Reference run_11_3gpp_3p5g_144re dir.")
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", type=str, default=None, help="Output directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size.")
    parser.add_argument("--seed", type=int, default=None, help="Training seed.")
    parser.add_argument("--sweep-seed", type=int, default=None, help="3GPP sweep seed.")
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
    parser.add_argument(
        "--only-models",
        type=str,
        default=None,
        help="Comma-separated run_names to train/evaluate (default: all in config).",
    )
    args = parser.parse_args(argv)

    cfg = load_sp_benchmark_config(Path(args.config))
    if args.epochs is None:
        args.epochs = 2 if args.fast_smoke else cfg["epochs"]

    for key in (
        "dataset",
        "baselines_dir",
        "run11_dir",
        "output_dir",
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
            setattr(args, key, cfg[key])

    args.lr = float(cfg["lr"])
    args.betas = tuple(cfg["betas"])
    args.weight_decay = float(cfg["weight_decay"])
    args.warmup_epochs = int(cfg["warmup_epochs"])
    args.eta_min = float(cfg["eta_min"])
    args.grad_clip_norm = float(cfg["grad_clip_norm"])
    args.sp_cfg = cfg["sp_cfg"]
    args.model_specs = cfg["model_specs"]
    args.a1_specs = cfg["a1_specs"]
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    all_model_specs: Tuple[SPModelSpec, ...] = args.model_specs
    a1_specs: Tuple[A1VariantSpec, ...] = args.a1_specs
    sp_cfg: SPFrontendConfig = args.sp_cfg

    if args.only_models:
        wanted = {s.strip() for s in args.only_models.split(",") if s.strip()}
        known = {s.run_name for s in all_model_specs}
        unknown = wanted - known
        if unknown:
            raise ValueError(f"Unknown --only-models entries {sorted(unknown)}; valid: {sorted(known)}")
        model_specs = tuple(s for s in all_model_specs if s.run_name in wanted)
    else:
        model_specs = all_model_specs

    dataset_path = Path(args.dataset)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir = Path(args.baselines_dir) if args.baselines_dir else None
    run11_dir = Path(args.run11_dir) if args.run11_dir else None

    if args.replot_only:
        summary_path = out_dir / "summary.json"
        if summary_path.is_file():
            with summary_path.open("r", encoding="utf-8") as fh:
                sdata = json.load(fh)
            plot_training_curves(out_dir, model_specs)
            plot_test_split_overview(out_dir, sdata["test_split_summary"], sdata["test_split_breakdowns"])
            if "ablation_summary" in sdata:
                plot_ablation_a0_a4(out_dir, sdata["ablation_summary"])
        if (out_dir / "sweep_vs_snr.csv").is_file():
            plot_sweep_vs_snr(out_dir, _read_csv_rows(out_dir / "sweep_vs_snr.csv"))
        if (out_dir / "sweep_vs_delay_spread.csv").is_file():
            plot_sweep_vs_delay_spread(out_dir, _read_csv_rows(out_dir / "sweep_vs_delay_spread.csv"), snr_db=args.plot_snr)
        if (out_dir / "sweep_vs_doppler.csv").is_file():
            plot_sweep_vs_doppler(out_dir, _read_csv_rows(out_dir / "sweep_vs_doppler.csv"), snr_db=args.plot_snr)
        print(f"Replotted figures in {out_dir}.")
        return 0

    device = resolve_device(args.device)
    print(f"[SP-SepMixer Benchmark] dataset={dataset_path} | out_dir={out_dir} | device={device} | seed={args.seed}")

    max_n_train = 64 if args.fast_smoke else None
    max_n_val = 20 if args.fast_smoke else None
    max_n_test = 20 if args.fast_smoke else None

    need_stage_a = any(s.use_stage_a for s in model_specs)
    need_a0 = any(not s.use_stage_a for s in model_specs)

    t0 = time.perf_counter()
    ckpt_paths: Dict[str, Path] = {}
    if not args.eval_only:
        print("[Stage 0] Precomputing Stage-A (5ch + z_sp) & A0 (LS-2ch) tensors in memory...")
        train_data = load_split_sp_tensors(
            dataset_path,
            "train",
            sp_cfg=sp_cfg,
            max_samples=max_n_train,
            include_stage_a=need_stage_a,
            include_a0=need_a0,
        )
        val_data = load_split_sp_tensors(
            dataset_path,
            "val",
            sp_cfg=sp_cfg,
            max_samples=max_n_val,
            include_stage_a=need_stage_a,
            include_a0=need_a0,
        )
        assert set(train_data["realization_ids"].tolist()).isdisjoint(
            set(val_data["realization_ids"].tolist())
        )

        if need_stage_a:
            assert train_data["z_sp"] is not None and val_data["z_sp"] is not None
            mu_sp, std_sp = compute_sp_zscore_stats(train_data["z_sp"])
            mu_sp = np.asarray(mu_sp, dtype=np.float32)
            std_sp = np.asarray(std_sp, dtype=np.float32)
            train_z_tilde = _to_z_tensor(train_data["z_sp"], mu_sp, std_sp)
            val_z_tilde = _to_z_tensor(val_data["z_sp"], mu_sp, std_sp)
        else:
            mu_sp = np.zeros((4,), dtype=np.float32)
            std_sp = np.ones((4,), dtype=np.float32)
            train_z_tilde = None
            val_z_tilde = None

        print(
            f"[Stage 0] Loaded Train={len(train_data['realization_ids'])}, "
            f"Val={len(val_data['realization_ids'])} ({time.perf_counter() - t0:.1f}s)"
        )

        for spec in model_specs:
            ckpt_paths[spec.run_name] = train_single_sp_model(
                spec,
                train_data=train_data,
                val_data=val_data,
                train_z_tilde=train_z_tilde,
                val_z_tilde=val_z_tilde,
                mu_sp=mu_sp,
                std_sp=std_sp,
                sp_cfg=sp_cfg,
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

        del train_data, val_data, train_z_tilde, val_z_tilde
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        for spec in model_specs:
            p = out_dir / spec.run_name / "best.pt"
            if not p.is_file():
                raise FileNotFoundError(f"--eval-only specified but missing checkpoint: {p}")
            ckpt_paths[spec.run_name] = p

    # Stage 2: Exact Complexity Profiling
    complexity_rows, complexity_by_key = profile_all_methods_complexity(
        out_dir,
        device=device,
        model_specs=model_specs,
        a1_specs=a1_specs,
        run11_dir=run11_dir,
        warmup=5 if args.fast_smoke else 50,
        runs=10 if args.fast_smoke else 300,
    )

    # Stage 3: Test Split Evaluation
    print("\n[Stage 3] Loading Test split...")
    test_data = load_split_sp_tensors(
        dataset_path,
        "test",
        sp_cfg=sp_cfg,
        max_samples=max_n_test,
        include_stage_a=need_stage_a,
        include_a0=need_a0,
    )
    test_summary, ablation_rows, test_breakdowns, test_alignment = evaluate_test_split(
        dataset_path=dataset_path,
        test_data=test_data,
        ckpt_paths=ckpt_paths,
        complexity_by_key=complexity_by_key,
        output_dir=out_dir,
        baselines_dir=None if args.fast_smoke else baselines_dir,
        run11_dir=None if args.fast_smoke else run11_dir,
        device=device,
        model_specs=model_specs,
        a1_specs=a1_specs,
    )

    artifacts: Dict[str, str] = {
        "complexity_comparison_csv": str(out_dir / "complexity_comparison.csv"),
        "test_split_summary_csv": str(out_dir / "test_split_summary.csv"),
        "ablation_summary_csv": str(out_dir / "ablation_summary.csv"),
        "test_split_breakdowns_json": str(out_dir / "test_split_breakdowns.json"),
        "plot_training_curves_png": str(plot_training_curves(out_dir, model_specs)),
        "plot_test_split_overview_png": str(
            plot_test_split_overview(out_dir, test_summary, test_breakdowns)
        ),
        "plot_ablation_a0_a4_png": str(plot_ablation_a0_a4(out_dir, ablation_rows)),
    }

    s1_rows: Optional[List[Dict[str, Any]]] = None
    s2_rows: Optional[List[Dict[str, Any]]] = None
    s3_rows: Optional[List[Dict[str, Any]]] = None
    sweep_alignment: Dict[str, Any] = {}
    sweep_specs = tuple(s for s in model_specs if s.sweep_enabled)
    if not args.skip_sweeps and sweep_specs:
        s1_rows, s2_rows, s3_rows, sweep_alignment = run_parametric_sweeps(
            args,
            ckpt_paths=ckpt_paths,
            output_dir=out_dir,
            baselines_dir=None if args.fast_smoke else baselines_dir,
            run11_dir=None if args.fast_smoke else run11_dir,
            sp_cfg=sp_cfg,
            device=device,
            sweep_specs=sweep_specs,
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
        ablation_rows=ablation_rows,
        complexity_rows=complexity_rows,
        epochs=int(args.epochs),
        seed=int(args.seed),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        warmup_epochs=int(args.warmup_epochs),
        eta_min=float(args.eta_min),
        grad_clip_norm=float(args.grad_clip_norm),
        sweep_alignment=sweep_alignment,
    )
    artifacts["benchmark_report_md"] = str(report_path)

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
            "run11_dir": str(run11_dir) if run11_dir is not None else None,
            "output_dir": str(out_dir),
            "pilot_mode": PILOT_MODE,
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
        "ablation_summary": ablation_rows,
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
