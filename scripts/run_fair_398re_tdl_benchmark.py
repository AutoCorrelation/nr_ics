"""Unified fair TDL training, NMSE evaluation, and plotting benchmark.

Implements the canonical AGENTS.md Default Benchmark Harness across TDL pilot tiers:
  - ``configs/benchmark_fair_398re_tdl.json`` (398-RE ``dmrs_pss_sss``, ``ls_interp_pci``)
  - ``configs/benchmark_fair_271re_tdl.json`` (271-RE ``dmrs_sss``, ``ls_interp_pci``)
  - ``configs/benchmark_fair_144re_raw_ls_tdl.json`` (144-RE ``dmrs_only``, ``flat_pilots_pci``)

Common protocol:
  - Input: ``ls_interp_pci`` (``[B, 1924]`` flat for 1-layer MLP/Linear/YeDNN-flat;
    reshaped via ``ls_interp_pci_flat_to_grid_6ch`` to ``[B, 6, 240, 4]`` for
    ReEsNet, MLP-Mixer, and CE-ViT) or ``flat_pilots_pci`` for 144-RE raw LS
  - Normalization: ``rms_only``
  - Output & Loss: ``out_576`` and 576-RE PBCH+DM-RS MSE
  - Validation: Source-Val (TDL-BCD) early stopping (``val_mean_nmse_576_db``)
  - Zero-leakage evaluation on ``Test_ID (TDL-BCD)`` and ``Test_OOD (TDL-AE)``
    with pilot-tier-matched classical baselines (``LS + 1D Interp`` and ``Ideal LMMSE``).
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
    _read_csv_rows,
    _write_csv,
    _write_json_strict,
)
from scripts.run_one_layer_mlp_benchmark import (
    build_oracle_cov_by_profile_from_split,
    compute_split_breakdowns,
    extract_features_for_split,
    load_raw_split,
)
from scripts.train_kd import resolve_device, set_seed
from src.baselines.complexity import estimate_classical_flops
from src.baselines.lmmse import estimate_lmmse_empirical_oracle
from src.baselines.ls import estimate_ls_interp
from src.eval.metrics import profile_model_complexity
from src.features.pilots import (
    compute_one_layer_preproc_flops,
    extract_pbch_576_from_grid,
    flat_pilots_144_pci_to_compact_6ch,
    flat_pilots_144_pci_to_token_grid_6ch,
    ls_interp_pci_flat_to_grid_6ch,
)
from src.models.factory import build_model, count_parameters
from src.models.simple_mlp_243 import extract_pbch_576_torch

_EPS: float = 1e-12
_GRID_MODEL_FAMILIES: Tuple[str, ...] = ("reesnet", "mlp_mixer", "ce_vit")

_SHORT_LABELS: Dict[str, str] = {
    "reesnet_398_pci": "ReEsNet",
    "mlpmixer_398_pci": "MLP-Mixer",
    "vit_blind_398_pci": "ViT (Blind)",
    "olp_398_ls_interp_pci_linear": "Linear",
    "olp_398_ls_interp_pci_mlp1": "MLP1 (H=512)",
    "yednn_398_pci_drop00": "YeDNN (drop=0.0)",
    "yednn_398_pci_drop01": "YeDNN (drop=0.1)",
    "ls_interp_398": "LS + 1D Interp (398-RE)",
    "ideal_lmmse_398": "Ideal LMMSE (True R_HH, N_0)",
    "reesnet_144_raw_pci": "ReEsNet",
    "mlpmixer_144_raw_pci": "MLP-Mixer",
    "vit_blind_144_raw_pci": "ViT (Blind)",
    "olp_144_flat_pilots_pci_linear": "Linear",
    "olp_144_flat_pilots_pci_mlp1": "MLP1 (H=512)",
    "yednn_144_raw_pci_drop00": "YeDNN (drop=0.0)",
    "yednn_144_raw_pci_drop01": "YeDNN (drop=0.1)",
    "ls_interp_144": "LS + 1D Interp (144-RE)",
    "ideal_lmmse_144": "Ideal LMMSE (True R_HH, N_0)",
    "olp_271_ls_interp_pci_linear": "Linear",
    "olp_271_ls_interp_pci_mlp1_lrelu": "MLP1 (H=512, LReLU)",
    "yednn_271_pci_drop01_lrelu": "YeDNN (drop=0.1, LReLU)",
    "mlpmixer_271_pci": "MLP-Mixer",
    "vit_blind_271_pci": "ViT (Blind)",
    "ls_interp_271": "LS + 1D Interp (271-RE)",
    "ideal_lmmse_271": "Ideal LMMSE (True R_HH, N_0)",
}

_MODEL_STYLE: Dict[str, Tuple[str, str, str]] = {
    "reesnet_398_pci": ("#1f77b4", "o", "-"),
    "mlpmixer_398_pci": ("#d62728", "D", "-"),
    "vit_blind_398_pci": ("#9467bd", "s", "-"),
    "olp_398_ls_interp_pci_linear": ("#ff7f0e", "^", "-"),
    "olp_398_ls_interp_pci_mlp1": ("#17becf", "P", "-"),
    "yednn_398_pci_drop00": ("#8c564b", "p", "-"),
    "yednn_398_pci_drop01": ("#e377c2", "d", ":"),
    "ls_interp_398": ("#7f7f7f", "x", "--"),
    "ideal_lmmse_398": ("#2ca02c", "v", "-."),
    "reesnet_144_raw_pci": ("#1f77b4", "o", "-"),
    "mlpmixer_144_raw_pci": ("#d62728", "D", "-"),
    "vit_blind_144_raw_pci": ("#9467bd", "s", "-"),
    "olp_144_flat_pilots_pci_linear": ("#ff7f0e", "^", "-"),
    "olp_144_flat_pilots_pci_mlp1": ("#17becf", "P", "-"),
    "yednn_144_raw_pci_drop00": ("#8c564b", "p", "-"),
    "yednn_144_raw_pci_drop01": ("#e377c2", "d", ":"),
    "ls_interp_144": ("#7f7f7f", "x", "--"),
    "ideal_lmmse_144": ("#2ca02c", "v", "-."),
    "olp_271_ls_interp_pci_linear": ("#ff7f0e", "^", "-"),
    "olp_271_ls_interp_pci_mlp1_lrelu": ("#17becf", "P", "-"),
    "yednn_271_pci_drop01_lrelu": ("#e377c2", "d", "-"),
    "mlpmixer_271_pci": ("#d62728", "D", "-"),
    "vit_blind_271_pci": ("#9467bd", "s", "-"),
    "ls_interp_271": ("#7f7f7f", "x", "--"),
    "ideal_lmmse_271": ("#2ca02c", "v", "-."),
}

_PILOT_MODE_SPECS: Dict[str, Dict[str, str]] = {
    "dmrs_only": {
        "re_tag": "144-RE",
        "ls_key": "ls_interp_144",
        "lmmse_key": "ideal_lmmse_144",
        "gain_col": "gain_vs_ls_144_db",
        "train_curve_filename": "plot_training_curves_fair_144re_raw_ls_tdl.png",
    },
    "dmrs_sss": {
        "re_tag": "271-RE",
        "ls_key": "ls_interp_271",
        "lmmse_key": "ideal_lmmse_271",
        "gain_col": "gain_vs_ls_271_db",
        "train_curve_filename": "plot_training_curves_fair_271re_tdl.png",
    },
    "dmrs_pss_sss": {
        "re_tag": "398-RE",
        "ls_key": "ls_interp_398",
        "lmmse_key": "ideal_lmmse_398",
        "gain_col": "gain_vs_ls_398_db",
        "train_curve_filename": "plot_training_curves_fair_398re_tdl.png",
    },
}


def _pilot_mode_spec(pilot_mode: str, input_mode: str = "ls_interp_pci") -> Dict[str, str]:
    """Return tier-matched keys, column names, and plot metadata for a pilot_mode."""
    if pilot_mode not in _PILOT_MODE_SPECS:
        raise ValueError(f"Unsupported pilot_mode: {pilot_mode!r}")
    spec = dict(_PILOT_MODE_SPECS[pilot_mode])
    if pilot_mode == "dmrs_only" and input_mode == "flat_pilots_pci":
        spec["title_prefix"] = "144-RE Raw LS Fair TDL Benchmark"
    else:
        spec["title_prefix"] = f"{spec['re_tag']} Fair TDL Benchmark"
    return spec


# ---------------------------------------------------------------------------
# Model Family Dispatch (Strict Parity)
# ---------------------------------------------------------------------------


def _build_model_from_cfg(model_cfg: Mapping[str, Any]) -> torch.nn.Module:
    family = str(model_cfg["model_family"])
    if family == "simple_one_layer_mlp":
        return build_model(
            "simple_one_layer_mlp",
            in_features=int(model_cfg["in_features"]),
            arch_mode=str(model_cfg["arch_mode"]),
            out_mode=str(model_cfg["out_mode"]),
            hidden_dim=int(model_cfg.get("hidden_dim", 512)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            activation=str(model_cfg.get("activation", "relu")),
            negative_slope=float(model_cfg.get("negative_slope", 0.01)),
        )
    if family in _GRID_MODEL_FAMILIES or family == "yednn":
        return build_model(family, **model_cfg["model_kwargs"])
    raise ValueError(f"Unsupported model_family: {family!r}")


def _reshape_input_for_model(
    x: torch.Tensor,
    model_cfg: Mapping[str, Any],
) -> torch.Tensor:
    family = str(model_cfg["model_family"])
    input_mode = str(model_cfg.get("input_mode", "ls_interp_pci"))
    if family == "simple_one_layer_mlp":
        return x
    if family == "yednn":
        kw = model_cfg["model_kwargs"]
        if str(kw.get("input_mode", "grid")) == "flat":
            return x
        if input_mode == "ls_interp_pci":
            return ls_interp_pci_flat_to_grid_6ch(
                x,
                grid_freq=int(kw.get("grid_freq", 240)),
                grid_time=int(kw.get("grid_time", 4)),
            )
        raise ValueError(f"Unsupported input_mode {input_mode!r} for yednn grid mode")
    if family in _GRID_MODEL_FAMILIES:
        kw = model_cfg["model_kwargs"]
        if input_mode == "flat_pilots_pci":
            if family == "reesnet":
                if not bool(kw.get("compact_input", False)):
                    raise ValueError(
                        "input_mode='flat_pilots_pci' for reesnet requires compact_input=True"
                    )
                return flat_pilots_144_pci_to_compact_6ch(x)
            return flat_pilots_144_pci_to_token_grid_6ch(x)
        if input_mode == "ls_interp_pci":
            return ls_interp_pci_flat_to_grid_6ch(
                x,
                grid_freq=int(kw.get("grid_freq", 240)),
                grid_time=int(kw.get("grid_time", 4)),
            )
        raise ValueError(f"Unsupported input_mode {input_mode!r} for model_family {family!r}")
    raise ValueError(f"Unsupported model_family: {family!r}")


def _model_forward_576(
    model: torch.nn.Module,
    xb: torch.Tensor,
    pci_b: torch.Tensor,
    model_cfg: Mapping[str, Any],
) -> torch.Tensor:
    family = str(model_cfg["model_family"])
    if family == "simple_one_layer_mlp":
        return model(xb, pci=pci_b)
    if family in ("mlp_mixer", "ce_vit") and str(model_cfg.get("out_mode", "out_240x4")) == "out_576":
        return model(xb)
    if family in _GRID_MODEL_FAMILIES or family == "yednn":
        return extract_pbch_576_torch(model(xb))
    raise ValueError(f"Unsupported model_family: {family!r}")


def profile_model_entry(
    model_cfg: Mapping[str, Any],
    *,
    device: torch.device,
    fast_smoke: bool,
) -> Dict[str, Any]:
    """Profile params, NN FLOPs, preproc FLOPs, and latency."""
    model = _build_model_from_cfg(model_cfg)
    use_gpu = device.type == "cuda"
    prof_device = device if use_gpu else torch.device("cpu")
    model = model.to(prof_device)

    family = str(model_cfg["model_family"])
    if family in _GRID_MODEL_FAMILIES:
        kw = model_cfg["model_kwargs"]
        if family == "reesnet" and bool(kw.get("compact_input", False)):
            in_shape: Tuple[int, ...] = (1, int(kw.get("in_channels", 6)), 60, 3)
        else:
            in_shape = (
                1,
                int(kw.get("in_channels", 6)),
                int(kw.get("grid_freq", 240)),
                int(kw.get("grid_time", 4)),
            )
        fwd_kw = None
    elif family == "yednn":
        kw = model_cfg["model_kwargs"]
        if str(kw.get("input_mode", "grid")) == "flat":
            in_shape = (1, int(kw["in_features"]))
        else:
            in_shape = (
                1,
                int(kw.get("in_channels", 6)),
                int(kw.get("grid_freq", 240)),
                int(kw.get("grid_time", 4)),
            )
        fwd_kw = None
    elif family == "simple_one_layer_mlp":
        in_shape = (1, int(model_cfg.get("in_features", 1924)))
        fwd_kw = {"pci": 0} if model_cfg.get("out_mode") == "out_243_crop" else None
    else:
        raise ValueError(f"Unsupported model_family: {family!r}")

    prof = profile_model_complexity(
        model,
        input_shape=in_shape,
        device=str(prof_device),
        warmup=3 if fast_smoke else 10,
        runs=10 if fast_smoke else 30,
        forward_kwargs=fwd_kw,
    )
    nn_total_flops = int(prof["flops"])
    nn_attn_flops = int(prof["attn_flops"])
    nn_linear_flops = nn_total_flops - nn_attn_flops
    preproc_flops = int(
        compute_one_layer_preproc_flops(
            pilot_mode=str(model_cfg.get("pilot_mode", "dmrs_pss_sss")),
            input_mode=str(model_cfg.get("input_mode", "ls_interp_pci")),
            norm_mode=str(model_cfg.get("norm_mode", "rms_only")),
        )["total_flops"]
    )
    total_flops = nn_total_flops + preproc_flops
    return {
        "method_key": str(model_cfg["method_key"]),
        "method": str(model_cfg["display_label"]),
        "model_family": family,
        "pilot_mode": str(model_cfg["pilot_mode"]),
        "input_mode": str(model_cfg["input_mode"]),
        "norm_mode": str(model_cfg["norm_mode"]),
        "arch_mode": str(model_cfg.get("arch_mode", family)),
        "out_mode": str(model_cfg["out_mode"]),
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
# Training, Source-Val Early Stopping, and Inference
# ---------------------------------------------------------------------------


def _eval_val_gpu(
    model: torch.nn.Module,
    val_x_dev: torch.Tensor,
    val_y_dev: torch.Tensor,
    val_pci_dev: torch.Tensor,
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
            sc_b = val_scales_dev[start:end]
            ht_b = val_ht_576_ri_dev[start:end]

            pred_576 = _model_forward_576(model, xb, pb_pci, model_cfg)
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
    val_x_dev: torch.Tensor,
    val_y_dev: torch.Tensor,
    val_pci_dev: torch.Tensor,
    val_scales_dev: torch.Tensor,
    val_ht_576_ri_dev: torch.Tensor,
    out_dir: Path,
    train_cfg: Mapping[str, Any],
    epochs: int,
    device: torch.device,
    resume: bool,
) -> Path:
    """Train one model with AdamW + Warmup Cosine and Source-Val early stopping."""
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
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))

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

            optimizer.zero_grad(set_to_none=True)
            pred_576 = _model_forward_576(model, xb, pb_pci, model_cfg)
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
        f"  [Trained] {run_name:<36} | params={n_params:>9,d} | "
        f"best_ep={best_epoch:>3d} | val_nmse={best_val_db:>7.3f} dB | {elapsed_s:.1f}s"
    )
    return ckpt_path


def predict_from_ckpt(
    ckpt_path: Path,
    x_dev: torch.Tensor,
    pci_dev: torch.Tensor,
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
                model, x_in[start:end], pci_dev[start:end], model_cfg
            )
            preds.append(pred_576.detach().cpu().numpy())

    pred_np = np.concatenate(preds, axis=0)  # [N, 2, 576, 1]
    pred_c = (
        pred_np[:, 0, :, 0].astype(np.float64)
        + 1j * pred_np[:, 1, :, 0].astype(np.float64)
    ) * scales_np[:, None].astype(np.float64)
    return pred_c


# ---------------------------------------------------------------------------
# Classical Baselines (398-RE or 144-RE)
# ---------------------------------------------------------------------------


def evaluate_classical_tdl_on_split(
    raw_split: Mapping[str, Any],
    cov_by_profile: Mapping[str, np.ndarray],
    *,
    pilot_mode: str = "dmrs_pss_sss",
) -> Tuple[Dict[str, List[Dict[str, float]]], List[Dict[str, Any]]]:
    """Compute strictly pilot-tier-matched LS + 1D Interp and Ideal LMMSE (True R_HH, N_0)."""
    spec = _pilot_mode_spec(pilot_mode)
    ls_key = spec["ls_key"]
    lmmse_key = spec["lmmse_key"]
    re_tag = spec["re_tag"]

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

    per_sample: Dict[str, List[Dict[str, float]]] = {ls_key: [], lmmse_key: []}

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
    classical_complexity = [
        {
            "method_key": ls_key,
            "method": f"LS + 1D Interp ({re_tag})",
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
        },
        {
            "method_key": lmmse_key,
            "method": f"Ideal LMMSE (True R_HH, N_0) ({re_tag})",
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
        },
    ]
    return per_sample, classical_complexity


def evaluate_classical_398_on_split(
    raw_split: Mapping[str, Any],
    cov_by_profile: Mapping[str, np.ndarray],
) -> Tuple[Dict[str, List[Dict[str, float]]], List[Dict[str, Any]]]:
    """Compute strictly 398-RE LS + 1D Interp and Ideal LMMSE (True R_HH, N_0)."""
    return evaluate_classical_tdl_on_split(
        raw_split, cov_by_profile, pilot_mode="dmrs_pss_sss"
    )


# ---------------------------------------------------------------------------
# Publication-Quality Plots (Matplotlib Agg)
# ---------------------------------------------------------------------------


def _plot_training_curves(
    models_cfg: Sequence[Mapping[str, Any]],
    output_dir: Path,
    out_path: Path,
    *,
    title_prefix: str = "398-RE Fair TDL Benchmark",
) -> None:
    """2-panel side-by-side training curves: Loss (log-y) and Source-Val NMSE (dB)."""
    fig, (ax_loss, ax_nmse) = plt.subplots(1, 2, figsize=(15.0, 6.0))

    for m_cfg in models_cfg:
        run_name = str(m_cfg["run_name"])
        mk = str(m_cfg["method_key"])
        lbl = _SHORT_LABELS.get(mk, run_name)
        col, _, _ = _MODEL_STYLE.get(mk, ("#333333", "o", "-"))

        hist_rows = _read_csv_rows(output_dir / run_name / "history.csv")
        epochs = [int(r["epoch"]) for r in hist_rows]
        tr_loss = [max(float(r["train_loss"]), _EPS) for r in hist_rows]
        va_loss = [max(float(r["val_loss"]), _EPS) for r in hist_rows]
        va_nmse = [float(r["val_mean_nmse_576_db"]) for r in hist_rows]

        ax_loss.plot(epochs, tr_loss, linestyle="-", color=col, linewidth=1.7, label=f"{lbl} (Train)")
        ax_loss.plot(epochs, va_loss, linestyle="--", color=col, linewidth=1.7, alpha=0.85, label=f"{lbl} (Val)")

        ax_nmse.plot(epochs, va_nmse, linestyle="-", color=col, linewidth=1.8, label=lbl)
        best_idx = int(np.argmin(va_nmse))
        ax_nmse.scatter(
            [epochs[best_idx]],
            [va_nmse[best_idx]],
            color=col,
            marker="*",
            s=160,
            edgecolors="black",
            linewidths=0.6,
            zorder=6,
        )

    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Normalized 576-RE MSE Loss (log scale)")
    ax_loss.set_title("Panel A: Train (solid) vs Source-Val (dashed) Loss")
    ax_loss.grid(True, which="both", alpha=0.3)
    ax_loss.legend(fontsize=7.0, ncol=2, loc="upper right")

    ax_nmse.set_xlabel("Epoch")
    ax_nmse.set_ylabel("Source-Val Mean 576-RE NMSE (dB) [lower is better]")
    ax_nmse.set_title("Panel B: Source-Val 576-RE NMSE (★ = best_epoch)")
    ax_nmse.grid(True, alpha=0.3)
    ax_nmse.legend(fontsize=8.0, ncol=2, loc="upper right")

    fig.suptitle(f"{title_prefix}: Training & Source-Val Convergence (TDL-BCD)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_tdl_id_vs_ood_nmse(
    ood_summary_rows: Sequence[Mapping[str, Any]],
    id_summary_rows: Sequence[Mapping[str, Any]],
    models_cfg: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    ls_key: str = "ls_interp_398",
    lmmse_key: str = "ideal_lmmse_398",
    title_prefix: str = "398-RE Fair TDL Benchmark",
) -> None:
    """Grouped bar chart comparing Test_ID (TDL-BCD) vs Test_OOD (TDL-AE) NMSE."""
    ood_by_key = {str(r["method_key"]): r for r in ood_summary_rows}
    id_by_key = {str(r["method_key"]): r for r in id_summary_rows}
    ordered_keys = (
        [ls_key]
        + [str(m["method_key"]) for m in models_cfg]
        + [lmmse_key]
    )

    labels, id_vals, ood_vals = [], [], []
    for mk in ordered_keys:
        if mk in id_by_key and mk in ood_by_key:
            labels.append(_SHORT_LABELS.get(mk, mk))
            id_vals.append(float(id_by_key[mk]["mean_nmse_576_db"]))
            ood_vals.append(float(ood_by_key[mk]["mean_nmse_576_db"]))

    x_pos = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(13.5, 6.0))
    bars_id = ax.bar(x_pos - width / 2, id_vals, width=width, color="#1f77b4", alpha=0.88, label="Test_ID (TDL-BCD)")
    bars_ood = ax.bar(x_pos + width / 2, ood_vals, width=width, color="#ff7f0e", alpha=0.88, label="Test_OOD (TDL-AE)")

    for bar in list(bars_id) + list(bars_ood):
        h = bar.get_height()
        va = "top" if h < 0 else "bottom"
        offset = -0.35 if h < 0 else 0.25
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + offset,
            f"{h:.2f}",
            ha="center",
            va=va,
            fontsize=7.5,
        )

    ax.axhline(0.0, color="#444444", linewidth=0.8, alpha=0.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean 576-RE NMSE (dB) [lower is better]")
    ax.set_title(f"{title_prefix}: Test_ID (TDL-BCD) vs Test_OOD (TDL-AE)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_tdl_snr_nmse_curves(
    id_breakdowns: Mapping[str, Any],
    ood_breakdowns: Mapping[str, Any],
    models_cfg: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    ls_key: str = "ls_interp_398",
    lmmse_key: str = "ideal_lmmse_398",
    title_prefix: str = "398-RE Fair TDL Benchmark",
) -> None:
    """2-panel SNR-binned 576-RE NMSE curves for Test_ID and Test_OOD."""
    ordered_keys = (
        [ls_key]
        + [str(m["method_key"]) for m in models_cfg]
        + [lmmse_key]
    )
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.0), sharey=True)
    panels = [
        (axes[0], id_breakdowns, "Test_ID (TDL-BCD)"),
        (axes[1], ood_breakdowns, "Test_OOD (TDL-AE)"),
    ]

    for ax, bd, title in panels:
        snr_bins = list(bd["by_snr_bin"].keys())
        x_pos = np.arange(len(snr_bins))
        for mk in ordered_keys:
            col, marker, ls = _MODEL_STYLE.get(mk, ("#333333", "o", "-"))
            lbl = _SHORT_LABELS.get(mk, mk)
            ys = [
                float(bd["by_snr_bin"][b][mk]["mean_nmse_576_db"])
                if mk in bd["by_snr_bin"][b]
                else float("nan")
                for b in snr_bins
            ]
            ax.plot(x_pos, ys, linestyle=ls, marker=marker, color=col, linewidth=1.9, markersize=6, label=lbl)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(snr_bins, fontsize=9)
        ax.set_xlabel("SNR Bin (dB)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, ncol=2, loc="best")

    axes[0].set_ylabel("Mean 576-RE NMSE (dB) [lower is better]")
    fig.suptitle(f"{title_prefix}: SNR-Binned 576-RE NMSE", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_per_model_training_curves(
    models_cfg: Sequence[Mapping[str, Any]],
    output_dir: Path,
    ood_summary_rows: Sequence[Mapping[str, Any]],
    id_summary_rows: Sequence[Mapping[str, Any]],
    *,
    title_prefix: str = "398-RE Fair TDL Benchmark",
) -> None:
    """Save an individual 2-panel training & convergence PNG inside each model's directory."""
    ood_by_key = {str(r["method_key"]): float(r["mean_nmse_576_db"]) for r in ood_summary_rows}
    id_by_key = {str(r["method_key"]): float(r["mean_nmse_576_db"]) for r in id_summary_rows}

    for m_cfg in models_cfg:
        run_name = str(m_cfg["run_name"])
        mk = str(m_cfg["method_key"])
        lbl = _SHORT_LABELS.get(mk, run_name)
        col, _, _ = _MODEL_STYLE.get(mk, ("#1f77b4", "o", "-"))

        run_dir = output_dir / run_name
        hist_rows = _read_csv_rows(run_dir / "history.csv")
        epochs = [int(r["epoch"]) for r in hist_rows]
        tr_loss = [max(float(r["train_loss"]), _EPS) for r in hist_rows]
        va_loss = [max(float(r["val_loss"]), _EPS) for r in hist_rows]
        va_nmse = [float(r["val_mean_nmse_576_db"]) for r in hist_rows]

        best_idx = int(np.argmin(va_nmse))
        best_ep = epochs[best_idx]
        best_val = va_nmse[best_idx]

        fig, (ax_loss, ax_nmse) = plt.subplots(1, 2, figsize=(12.8, 4.8))
        ax_loss.plot(epochs, tr_loss, linestyle="-", color=col, linewidth=1.8, label="Train Loss")
        ax_loss.plot(epochs, va_loss, linestyle="--", color="#333333", linewidth=1.6, label="Source-Val Loss")
        ax_loss.axvline(best_ep, color=col, linestyle=":", linewidth=1.2, alpha=0.8, label=f"best_ep={best_ep}")
        ax_loss.set_yscale("log")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Normalized 576-RE MSE Loss (log)")
        ax_loss.set_title("Train vs Source-Val MSE Loss")
        ax_loss.grid(True, which="both", alpha=0.3)
        ax_loss.legend(fontsize=8.5, loc="upper right")

        ax_nmse.plot(epochs, va_nmse, linestyle="-", color=col, linewidth=1.9, label="Source-Val NMSE")
        ax_nmse.scatter(
            [best_ep],
            [best_val],
            color=col,
            marker="*",
            s=180,
            edgecolors="black",
            linewidths=0.7,
            zorder=6,
            label=f"Best Val: {best_val:.3f} dB (ep {best_ep})",
        )
        if mk in id_by_key:
            ax_nmse.axhline(
                id_by_key[mk],
                color="#1f77b4",
                linestyle="-.",
                linewidth=1.3,
                label=f"Test_ID: {id_by_key[mk]:.3f} dB",
            )
        if mk in ood_by_key:
            ax_nmse.axhline(
                ood_by_key[mk],
                color="#ff7f0e",
                linestyle="--",
                linewidth=1.3,
                label=f"Test_OOD: {ood_by_key[mk]:.3f} dB",
            )
        ax_nmse.set_xlabel("Epoch")
        ax_nmse.set_ylabel("576-RE NMSE (dB) [lower is better]")
        ax_nmse.set_title("Source-Val Convergence & Test NMSE")
        ax_nmse.grid(True, alpha=0.3)
        ax_nmse.legend(fontsize=8.5, loc="upper right")

        fig.suptitle(f"{title_prefix} — {lbl} ({run_name})", fontsize=12.0)
        fig.tight_layout()
        fig.savefig(run_dir / "training_curve.png", dpi=200)
        plt.close(fig)


def _plot_complexity_vs_nmse_pareto(
    ood_summary_rows: Sequence[Mapping[str, Any]],
    models_cfg: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    lmmse_key: str = "ideal_lmmse_398",
    title_prefix: str = "398-RE Fair TDL Benchmark",
) -> None:
    """2-panel Pareto plot: Params vs OOD NMSE and Total MFLOPs vs OOD NMSE."""
    ood_by_key = {str(r["method_key"]): r for r in ood_summary_rows}
    fig, (ax_p, ax_f) = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True)

    if lmmse_key in ood_by_key:
        lmmse_row = ood_by_key[lmmse_key]
        lmmse_nmse = float(lmmse_row["mean_nmse_576_db"])
        lmmse_mflops = float(lmmse_row["total_mflops"])
        for ax in (ax_p, ax_f):
            ax.axhline(
                lmmse_nmse,
                color="#2ca02c",
                linestyle="-.",
                linewidth=1.7,
                label=f"Ideal LMMSE ({lmmse_nmse:.2f} dB)",
            )
        ax_f.scatter(
            [lmmse_mflops],
            [lmmse_nmse],
            color="#2ca02c",
            marker="v",
            s=110,
            edgecolors="black",
            linewidths=0.6,
            zorder=6,
        )
        ax_f.annotate(
            f"Ideal LMMSE ({lmmse_mflops:.2f} MF, {lmmse_nmse:.2f} dB)",
            xy=(lmmse_mflops, lmmse_nmse),
            xytext=(10, 8),
            textcoords="offset points",
            fontsize=8.0,
            color="#1b6b1b",
        )

    param_vals: List[int] = []
    mflop_vals: List[float] = []
    nmse_vals: List[float] = []
    # Explicit per-label offsets (dx, dy) in points to prevent text overlap on log axes.
    p_offsets = {
        "ReEsNet": (8, 8),
        "MLP-Mixer": (8, 8),
        "ViT (Blind)": (8, -20),
        "Linear": (-45, 8),
        "YeDNN (drop=0.0)": (8, 8),
        "YeDNN (drop=0.1)": (-12, -26),
        "YeDNN (drop=0.1, LReLU)": (-12, -26),
        "MLP1 (H=512)": (8, -10),
        "MLP1 (H=512, LReLU)": (8, -10),
    }
    f_offsets = {
        "Linear": (8, 6),
        "YeDNN (drop=0.0)": (8, 6),
        "YeDNN (drop=0.1)": (-8, -26),
        "YeDNN (drop=0.1, LReLU)": (-8, -26),
        "MLP1 (H=512)": (10, -8),
        "MLP1 (H=512, LReLU)": (10, -8),
        "MLP-Mixer": (-42, 10),
        "ReEsNet": (-22, -26),
        "ViT (Blind)": (-38, 10),
    }

    for m_cfg in models_cfg:
        mk = str(m_cfg["method_key"])
        if mk not in ood_by_key:
            continue
        row = ood_by_key[mk]
        params = int(float(row["params"]))
        mflops = float(row["total_mflops"])
        nmse = float(row["mean_nmse_576_db"])
        lbl = _SHORT_LABELS.get(mk, mk)
        col, marker, _ = _MODEL_STYLE.get(mk, ("#333333", "o", "-"))
        param_vals.append(params)
        mflop_vals.append(mflops)
        nmse_vals.append(nmse)

        ax_p.scatter([params], [nmse], color=col, marker=marker, s=110, edgecolors="black", linewidths=0.6, zorder=5, label=lbl)
        ax_f.scatter([mflops], [nmse], color=col, marker=marker, s=110, edgecolors="black", linewidths=0.6, zorder=5, label=lbl)

        dx_p, dy_p = p_offsets.get(lbl, (6, 6))
        dx_f, dy_f = f_offsets.get(lbl, (6, 6))
        ax_p.annotate(f"{lbl}\n({nmse:.2f} dB)", xy=(params, nmse), xytext=(dx_p, dy_p), textcoords="offset points", fontsize=7.8)
        ax_f.annotate(f"{lbl}\n({nmse:.2f} dB)", xy=(mflops, nmse), xytext=(dx_f, dy_f), textcoords="offset points", fontsize=7.8)

    if param_vals:
        ax_p.set_xlim(min(param_vals) * 0.65, max(param_vals) * 1.9)
    if mflop_vals:
        ax_f.set_xlim(min(mflop_vals) * 0.72, max(mflop_vals) * 1.7)
    if nmse_vals:
        y_top = max(nmse_vals) + 0.55
        y_bot = (float(ood_by_key[lmmse_key]["mean_nmse_576_db"]) - 0.35) if lmmse_key in ood_by_key else (min(nmse_vals) - 0.5)
        ax_p.set_ylim(y_bot, y_top)

    ax_p.set_xscale("log")
    ax_p.set_xlabel("Trainable Parameters (log scale)")
    ax_p.set_ylabel("Test_OOD Mean 576-RE NMSE (dB) [lower is better]")
    ax_p.set_title("Panel A: Parameter Count vs OOD NMSE")
    ax_p.grid(True, which="both", alpha=0.3)

    ax_f.set_xscale("log")
    ax_f.set_xlabel("Total MFLOPs incl. Preproc (log scale)")
    ax_f.set_title("Panel B: Compute (MFLOPs) vs OOD NMSE")
    ax_f.grid(True, which="both", alpha=0.3)
    ax_f.legend(fontsize=7.6, ncol=2, loc="lower left")

    fig.suptitle(f"{title_prefix}: Complexity–Accuracy Tradeoff (Test_OOD TDL-AE)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_tdl_channel_breakdowns(
    id_breakdowns: Mapping[str, Any],
    ood_breakdowns: Mapping[str, Any],
    models_cfg: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    lmmse_key: str = "ideal_lmmse_398",
    title_prefix: str = "398-RE Fair TDL Benchmark",
) -> None:
    """3-panel breakdown across Channel Profiles (TDL-B..E/A), Delay Spread, and UE Speed."""
    ordered_keys = [str(m["method_key"]) for m in models_cfg] + [lmmse_key]
    fig, (ax_prof, ax_ds, ax_spd) = plt.subplots(1, 3, figsize=(17.2, 5.6), sharey=True)

    # Panel A: Per-Profile (ID: TDL-B/C/D, OOD: TDL-A/E)
    profiles = ["TDL-B", "TDL-C", "TDL-D", "TDL-A", "TDL-E"]
    x_prof = np.arange(len(profiles))
    for mk in ordered_keys:
        col, marker, ls = _MODEL_STYLE.get(mk, ("#333333", "o", "-"))
        lbl = _SHORT_LABELS.get(mk, mk)
        ys = []
        for prof in profiles:
            src = id_breakdowns if prof in id_breakdowns.get("by_channel_model", {}) else ood_breakdowns
            entry = src.get("by_channel_model", {}).get(prof, {}).get(mk)
            ys.append(float(entry["mean_nmse_576_db"]) if entry is not None else float("nan"))
        ax_prof.plot(x_prof, ys, linestyle=ls, marker=marker, color=col, linewidth=1.8, markersize=5.5, label=lbl)
    ax_prof.axvline(2.5, color="#555555", linestyle=":", linewidth=1.2, alpha=0.7)
    ax_prof.set_xticks(x_prof)
    ax_prof.set_xticklabels(["TDL-B\n(ID)", "TDL-C\n(ID)", "TDL-D\n(ID)", "TDL-A\n(OOD)", "TDL-E\n(OOD)"], fontsize=8.5)
    ax_prof.set_ylabel("Mean 576-RE NMSE (dB) [lower is better]")
    ax_prof.set_title("Panel A: By Channel Profile (ID & OOD)")
    ax_prof.grid(True, alpha=0.3)

    # Panel B & C: Test_OOD Delay Spread and UE Speed
    for ax, bin_key, xlabel, ptitle in (
        (ax_ds, "by_delay_spread_bin", "RMS Delay Spread Bin", "Panel B: Test_OOD by Delay Spread"),
        (ax_spd, "by_speed_bin", "UE Speed Bin", "Panel C: Test_OOD by UE Speed"),
    ):
        bins = list(ood_breakdowns[bin_key].keys())
        x_b = np.arange(len(bins))
        for mk in ordered_keys:
            col, marker, ls = _MODEL_STYLE.get(mk, ("#333333", "o", "-"))
            lbl = _SHORT_LABELS.get(mk, mk)
            ys = [
                float(ood_breakdowns[bin_key][b][mk]["mean_nmse_576_db"])
                if mk in ood_breakdowns[bin_key][b]
                else float("nan")
                for b in bins
            ]
            ax.plot(x_b, ys, linestyle=ls, marker=marker, color=col, linewidth=1.8, markersize=5.5, label=lbl)
        ax.set_xticks(x_b)
        ax.set_xticklabels(bins, fontsize=8.8)
        ax.set_xlabel(xlabel)
        ax.set_title(ptitle)
        ax.grid(True, alpha=0.3)

    ax_spd.legend(fontsize=7.6, ncol=2, loc="best")
    fig.suptitle(f"{title_prefix}: Profile, Delay Spread & UE Speed Breakdowns (DL vs Ideal LMMSE)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_plots_from_dir(
    cfg: Mapping[str, Any],
    output_dir: Path,
    *,
    ood_summary_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    id_summary_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    ood_breakdowns: Optional[Mapping[str, Any]] = None,
    id_breakdowns: Optional[Mapping[str, Any]] = None,
) -> None:
    """Generate all aggregate and per-model PNG visualizations from saved CSV/JSON results."""
    pilot_mode = str(cfg.get("pilot_mode", "dmrs_pss_sss"))
    input_mode = str(cfg.get("input_mode", "ls_interp_pci"))
    spec = _pilot_mode_spec(pilot_mode, input_mode)
    ls_key = spec["ls_key"]
    lmmse_key = spec["lmmse_key"]
    title_prefix = spec["title_prefix"]
    train_curve_filename = spec["train_curve_filename"]

    models_cfg: Sequence[Mapping[str, Any]] = cfg["models"]
    ood_rows = (
        list(ood_summary_rows)
        if ood_summary_rows is not None
        else _read_csv_rows(output_dir / "test_ood_split_summary.csv")
    )
    id_rows = (
        list(id_summary_rows)
        if id_summary_rows is not None
        else _read_csv_rows(output_dir / "test_id_split_summary.csv")
    )
    ood_bd = (
        ood_breakdowns
        if ood_breakdowns is not None
        else json.loads((output_dir / "test_ood_breakdowns.json").read_text(encoding="utf-8"))
    )
    id_bd = (
        id_breakdowns
        if id_breakdowns is not None
        else json.loads((output_dir / "test_id_breakdowns.json").read_text(encoding="utf-8"))
    )

    _plot_training_curves(
        models_cfg,
        output_dir,
        output_dir / train_curve_filename,
        title_prefix=title_prefix,
    )
    _plot_per_model_training_curves(
        models_cfg,
        output_dir,
        ood_rows,
        id_rows,
        title_prefix=title_prefix,
    )
    _plot_tdl_id_vs_ood_nmse(
        ood_rows,
        id_rows,
        models_cfg,
        output_dir / "plot_tdl_id_vs_ood_nmse.png",
        ls_key=ls_key,
        lmmse_key=lmmse_key,
        title_prefix=title_prefix,
    )
    _plot_tdl_snr_nmse_curves(
        id_bd,
        ood_bd,
        models_cfg,
        output_dir / "plot_tdl_snr_nmse_curves.png",
        ls_key=ls_key,
        lmmse_key=lmmse_key,
        title_prefix=title_prefix,
    )
    _plot_complexity_vs_nmse_pareto(
        ood_rows,
        models_cfg,
        output_dir / "plot_complexity_vs_nmse_pareto.png",
        lmmse_key=lmmse_key,
        title_prefix=title_prefix,
    )
    _plot_tdl_channel_breakdowns(
        id_bd,
        ood_bd,
        models_cfg,
        output_dir / "plot_tdl_channel_breakdowns.png",
        lmmse_key=lmmse_key,
        title_prefix=title_prefix,
    )


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------


def run_benchmark(
    cfg: Mapping[str, Any],
    *,
    device: torch.device,
    epochs: int,
    max_samples: Optional[int],
    resume: bool,
    fast_smoke: bool,
) -> None:
    output_dir = Path(cfg["smoke_output_dir"] if fast_smoke else cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = Path(cfg["dataset_path"])
    ood_cov_cal_path = Path(cfg["ood_cov_cal_dataset_path"])
    id_test_path = Path(cfg["id_test_dataset_path"])
    train_cfg = cfg["training"]
    models_cfg: Sequence[Mapping[str, Any]] = cfg["models"]

    pilot_mode = str(cfg.get("pilot_mode", "dmrs_pss_sss"))
    input_mode = str(cfg.get("input_mode", "ls_interp_pci"))
    norm_mode = str(cfg.get("norm_mode", "rms_only"))
    spec = _pilot_mode_spec(pilot_mode, input_mode)
    re_tag = spec["re_tag"]
    ls_key = spec["ls_key"]
    lmmse_key = spec["lmmse_key"]
    gain_col = spec["gain_col"]

    print("\n======================================================================")
    print(f"Running Fair {re_tag} TDL Benchmark -> {output_dir}")
    print(f"Train/Val/OOD: {dataset_path} | ID Test: {id_test_path}")
    print(f"OOD Cov Cal:   {ood_cov_cal_path}")
    print(f"epochs={epochs} | max_samples={max_samples} | device={device}")
    print("======================================================================")

    raw_train = load_raw_split(dataset_path, "train", max_samples=max_samples)
    raw_val = load_raw_split(dataset_path, "val", max_samples=max_samples)
    raw_test_ood = load_raw_split(dataset_path, "test", max_samples=max_samples)
    raw_test_id = load_raw_split(id_test_path, "test", max_samples=max_samples)

    # Zero-leakage empirical covariances
    cov_test_id = build_oracle_cov_by_profile_from_split(
        dataset_path,
        "train",
        disjoint_check_ids=raw_test_id["realization_ids"],
    )
    cov_test_ood = build_oracle_cov_by_profile_from_split(
        ood_cov_cal_path,
        "train",
        disjoint_check_ids=raw_test_ood["realization_ids"],
    )

    # Shared feature extraction
    print(f"\n[Feature Extraction] pilot={pilot_mode}, input={input_mode}, norm={norm_mode}")

    f_tr = extract_features_for_split(raw_train, pilot_mode=pilot_mode, feat_input_mode=input_mode, norm_mode=norm_mode)
    f_va = extract_features_for_split(raw_val, pilot_mode=pilot_mode, feat_input_mode=input_mode, norm_mode=norm_mode)
    f_ood = extract_features_for_split(raw_test_ood, pilot_mode=pilot_mode, feat_input_mode=input_mode, norm_mode=norm_mode)
    f_id = extract_features_for_split(raw_test_id, pilot_mode=pilot_mode, feat_input_mode=input_mode, norm_mode=norm_mode)

    val_ht_576_ri_dev = torch.stack(
        [
            torch.from_numpy(np.real(raw_val["h_true_576"]).astype(np.float32)),
            torch.from_numpy(np.imag(raw_val["h_true_576"]).astype(np.float32)),
        ],
        dim=1,
    ).unsqueeze(-1).to(device)

    tr_x_dev, tr_y_dev, tr_pci_dev = f_tr["x"].to(device), f_tr["y"].to(device), f_tr["pcis"].to(device)
    va_x_dev, va_y_dev, va_pci_dev = f_va["x"].to(device), f_va["y"].to(device), f_va["pcis"].to(device)
    va_scales_dev = torch.from_numpy(f_va["scales"]).to(device)
    ood_x_dev, ood_pci_dev = f_ood["x"].to(device), f_ood["pcis"].to(device)
    id_x_dev, id_pci_dev = f_id["x"].to(device), f_id["pcis"].to(device)

    per_sample_ood: Dict[str, List[Dict[str, float]]] = {}
    per_sample_id: Dict[str, List[Dict[str, float]]] = {}
    complexity_rows: List[Dict[str, Any]] = []

    print(f"\n[Training & Evaluation] {len(models_cfg)} DL models")
    for m_cfg in models_cfg:
        ckpt_path = train_model_gpu(
            m_cfg,
            train_x_dev=tr_x_dev,
            train_y_dev=tr_y_dev,
            train_pci_dev=tr_pci_dev,
            val_x_dev=va_x_dev,
            val_y_dev=va_y_dev,
            val_pci_dev=va_pci_dev,
            val_scales_dev=va_scales_dev,
            val_ht_576_ri_dev=val_ht_576_ri_dev,
            out_dir=output_dir,
            train_cfg=train_cfg,
            epochs=epochs,
            device=device,
            resume=resume,
        )
        complexity_rows.append(profile_model_entry(m_cfg, device=device, fast_smoke=fast_smoke))

        mk = str(m_cfg["method_key"])
        preds_ood = predict_from_ckpt(ckpt_path, ood_x_dev, ood_pci_dev, f_ood["scales"], device=device)
        per_sample_ood[mk] = [
            _compute_per_sample_metrics(
                preds_ood[i],
                raw_test_ood["h_true_grid"][i],
                raw_test_ood["rx_grid"][i],
                pci=int(raw_test_ood["pcis"][i]),
                noise_var=float(raw_test_ood["nv_true"][i]),
            )
            for i in range(int(raw_test_ood["rx_grid"].shape[0]))
        ]

        preds_id = predict_from_ckpt(ckpt_path, id_x_dev, id_pci_dev, f_id["scales"], device=device)
        per_sample_id[mk] = [
            _compute_per_sample_metrics(
                preds_id[i],
                raw_test_id["h_true_grid"][i],
                raw_test_id["rx_grid"][i],
                pci=int(raw_test_id["pcis"][i]),
                noise_var=float(raw_test_id["nv_true"][i]),
            )
            for i in range(int(raw_test_id["rx_grid"].shape[0]))
        ]

    del tr_x_dev, tr_y_dev, tr_pci_dev, va_x_dev, va_y_dev, va_pci_dev, va_scales_dev
    del ood_x_dev, ood_pci_dev, id_x_dev, id_pci_dev, val_ht_576_ri_dev
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # Classical baselines (strictly pilot-tier-matched)
    print(f"\n[Classical Baselines] Evaluating strictly {re_tag} LS + 1D Interp and Ideal LMMSE...")
    cls_ood, cls_comp = evaluate_classical_tdl_on_split(raw_test_ood, cov_test_ood, pilot_mode=pilot_mode)
    cls_id, _ = evaluate_classical_tdl_on_split(raw_test_id, cov_test_id, pilot_mode=pilot_mode)
    per_sample_ood.update(cls_ood)
    per_sample_id.update(cls_id)
    complexity_rows.extend(cls_comp)

    comp_by_key = {r["method_key"]: r for r in complexity_rows}

    def _build_summary_rows(ps_dict: Mapping[str, List[Dict[str, float]]]) -> List[Dict[str, Any]]:
        agg = {mk: _aggregate_records(recs) for mk, recs in ps_dict.items()}
        ls_db = agg.get(ls_key, {}).get("mean_nmse_576_db", float("nan"))
        lmmse_db = agg.get(lmmse_key, {}).get("mean_nmse_576_db", float("nan"))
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
                    "delta_vs_ideal_lmmse_db": m_db - lmmse_db if math.isfinite(lmmse_db) else float("nan"),
                    gain_col: ls_db - m_db if math.isfinite(ls_db) else float("nan"),
                    "lin_mean_nmse_576_db": float(m["lin_mean_nmse_576_db"]),
                    "mean_mse_576_lin": float(m["mean_mse_576_lin"]),
                    "mean_nmse_pbch_432_db": float(m["mean_nmse_pbch_432_db"]),
                    "mean_evm_pct": float(m["mean_evm_pct"]),
                    "params": int(c["params"]),
                    "total_mflops": float(c["total_mflops"]),
                    "gpu_ms_per_ssb": c["gpu_ms_per_ssb"],
                }
            )
        rows.sort(key=lambda r: float(r["mean_nmse_576_db"]))
        return rows

    ood_summary_rows = _build_summary_rows(per_sample_ood)
    id_summary_rows = _build_summary_rows(per_sample_id)

    id_by_key = {r["method_key"]: r for r in id_summary_rows}
    ood_by_key = {r["method_key"]: r for r in ood_summary_rows}
    for r in ood_summary_rows:
        mk = r["method_key"]
        id_db = float(id_by_key[mk]["mean_nmse_576_db"])
        r["id_mean_nmse_576_db"] = id_db
        r["id_minus_ood_db"] = id_db - float(r["mean_nmse_576_db"])
    for r in id_summary_rows:
        mk = r["method_key"]
        ood_db = float(ood_by_key[mk]["mean_nmse_576_db"])
        r["ood_mean_nmse_576_db"] = ood_db
        r["id_minus_ood_db"] = float(r["mean_nmse_576_db"]) - ood_db

    complexity_rows.sort(key=lambda r: (int(r["total_flops"]), str(r["method_key"])))
    _write_csv(output_dir / "complexity.csv", complexity_rows, list(complexity_rows[0].keys()))
    _write_csv(output_dir / "test_ood_split_summary.csv", ood_summary_rows, list(ood_summary_rows[0].keys()))
    _write_csv(output_dir / "test_id_split_summary.csv", id_summary_rows, list(id_summary_rows[0].keys()))

    ordered_keys = [(r["method_key"], r["method"]) for r in ood_summary_rows]
    ood_breakdowns = compute_split_breakdowns(per_sample_ood, raw_test_ood, ordered_keys)
    id_breakdowns = compute_split_breakdowns(per_sample_id, raw_test_id, ordered_keys)
    _write_json_strict(output_dir / "test_ood_breakdowns.json", ood_breakdowns)
    _write_json_strict(output_dir / "test_id_breakdowns.json", id_breakdowns)

    # Plots
    generate_all_plots_from_dir(
        cfg,
        output_dir,
        ood_summary_rows=ood_summary_rows,
        id_summary_rows=id_summary_rows,
        ood_breakdowns=ood_breakdowns,
        id_breakdowns=id_breakdowns,
    )

    summary_payload = {
        "experiment_name": str(cfg.get("experiment_name", "fair_398re_tdl_benchmark")),
        "dataset_path": str(dataset_path),
        "ood_cov_cal_dataset_path": str(ood_cov_cal_path),
        "id_test_dataset_path": str(id_test_path),
        "pilot_mode": pilot_mode,
        "input_mode": input_mode,
        "norm_mode": norm_mode,
        "fast_smoke": bool(fast_smoke),
        "epochs": int(epochs),
        "n_models_trained": len(models_cfg),
        "test_id_split_summary": id_summary_rows,
        "test_ood_split_summary": ood_summary_rows,
        "complexity": complexity_rows,
    }
    _write_json_strict(output_dir / "summary.json", summary_payload)

    lines = [
        f"# Fair {re_tag} TDL Benchmark ({cfg.get('experiment_name', 'fair_398re_tdl_benchmark')})",
        "",
        f"- Train / Source-Val / Test_OOD: `{dataset_path}`",
        f"- Test_ID: `{id_test_path}`",
        f"- OOD Covariance Calibration: `{ood_cov_cal_path}`",
        f"- Epochs: `{epochs}`, Seed: `{train_cfg['seed']}`, Batch Size: `{train_cfg['batch_size']}`",
        "",
        "## Test_ID (TDL-BCD) vs Test_OOD (TDL-AE) 576-RE NMSE",
        "",
        "| Method | Params | MFLOPs | ID NMSE (dB) | OOD NMSE (dB) | ID - OOD (dB) | Delta vs Ideal LMMSE OOD (dB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ood_summary_rows:
        lines.append(
            f"| {r['method']} | {r['params']:,} | {r['total_mflops']:.4f} | "
            f"{r['id_mean_nmse_576_db']:.3f} | {r['mean_nmse_576_db']:.3f} | "
            f"{r['id_minus_ood_db']:.3f} | {r['delta_vs_ideal_lmmse_db']:.3f} |"
        )
    (output_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Done] Benchmark artifacts written to {output_dir}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified fair TDL training, NMSE evaluation, and plotting benchmark (144/271/398-RE)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark_fair_398re_tdl.json"),
        help="Path to benchmark JSON config.",
    )
    parser.add_argument("--resume", action="store_true", help="Reuse existing checkpoints if present.")
    parser.add_argument(
        "--fast-smoke",
        action="store_true",
        help="Run fast smoke verification (epochs=3, max_samples=128, output to smoke_output_dir).",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Regenerate all PNG visualizations from existing output_dir results without retraining.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PyTorch device ('auto', 'cuda', 'cpu').",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    with args.config.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    if args.plots_only:
        out_dir = Path(cfg["smoke_output_dir"] if args.fast_smoke else cfg["output_dir"])
        generate_all_plots_from_dir(cfg, out_dir)
        print(f"[Done] Regenerated all plots in {out_dir}")
        return

    device = resolve_device(args.device)
    epochs = 3 if args.fast_smoke else int(cfg["training"]["epochs"])
    max_samples = 128 if args.fast_smoke else None

    run_benchmark(
        cfg,
        device=device,
        epochs=epochs,
        max_samples=max_samples,
        resume=args.resume,
        fast_smoke=args.fast_smoke,
    )


if __name__ == "__main__":
    main()
