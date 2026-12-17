"""Unified 5-model 271-RE CDL-C/D training, NMSE evaluation, and plotting benchmark.

Implements the canonical AGENTS.md Default Benchmark Harness for
``configs/benchmark_fair_271re_cdl.json`` (271-RE ``dmrs_sss``, ``ls_interp_pci``):
  - Pilot Tier: strictly 271-RE (``dmrs_sss``)
  - Input: ``ls_interp_pci`` (``[B, 1924]`` flat for Linear / MLP1 / YeDNN-flat;
    reshaped via ``ls_interp_pci_flat_to_grid_6ch`` to ``[B, 6, 240, 4]`` for
    MLP-Mixer and CE-ViT)
  - Normalization: ``rms_only``
  - Output & Loss: ``out_576`` and 576-RE PBCH+DM-RS MSE
  - Validation: Source-Val (CDL-C/D) early stopping (``val_mean_nmse_576_db``)
  - Zero-leakage evaluation on ``Test_ID (CDL-C/D)`` with 271-RE classical
    baselines (``LS + 1D Interp (271-RE)`` and ``Ideal LMMSE (True R_HH, N_0) (271-RE)``).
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
from scripts.run_fair_398re_tdl_benchmark import (
    _eval_val_gpu,
    _model_forward_576,
    _reshape_input_for_model,
    profile_model_entry,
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
from src.features.pilots import extract_pbch_576_from_grid
from src.models.factory import build_model, count_parameters

_EPS: float = 1e-12
_GRID_MODEL_FAMILIES: Tuple[str, ...] = ("reesnet", "mlp_mixer", "ce_vit")

_SHORT_LABELS: Dict[str, str] = {
    "olp_271_ls_interp_pci_linear": "Linear",
    "olp_271_ls_interp_pci_mlp1_lrelu": "MLP1 (H=512, LReLU)",
    "yednn_271_pci_drop01_lrelu": "YeDNN (drop=0.1, LReLU)",
    "mlpmixer_271_pci": "MLP-Mixer",
    "vit_blind_271_pci": "ViT (Blind)",
    "ls_interp_271": "LS + 1D Interp (271-RE)",
    "ideal_lmmse_271": "Ideal LMMSE (True R_HH, N_0)",
}

_MODEL_STYLE: Dict[str, Tuple[str, str, str]] = {
    "olp_271_ls_interp_pci_linear": ("#ff7f0e", "^", "-"),
    "olp_271_ls_interp_pci_mlp1_lrelu": ("#17becf", "P", "-"),
    "yednn_271_pci_drop01_lrelu": ("#e377c2", "d", "-"),
    "mlpmixer_271_pci": ("#d62728", "D", "-"),
    "vit_blind_271_pci": ("#9467bd", "s", "-"),
    "ls_interp_271": ("#7f7f7f", "x", "--"),
    "ideal_lmmse_271": ("#2ca02c", "v", "-."),
}


# ---------------------------------------------------------------------------
# Model Family Dispatch (271-RE with Configurable Activation)
# ---------------------------------------------------------------------------


def _build_model_from_cfg_271(model_cfg: Mapping[str, Any]) -> torch.nn.Module:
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


_build_model_from_cfg = _build_model_from_cfg_271


# ---------------------------------------------------------------------------
# Training, Source-Val Early Stopping, and Inference
# ---------------------------------------------------------------------------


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
    model = _build_model_from_cfg_271(model_cfg).to(device)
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
    model = _build_model_from_cfg_271(model_cfg).to(device)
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
# Classical Baselines (Strictly 271-RE: pilot_mode="dmrs_sss")
# ---------------------------------------------------------------------------


def evaluate_classical_271_on_split(
    raw_split: Mapping[str, Any],
    cov_by_profile: Mapping[str, np.ndarray],
) -> Tuple[Dict[str, List[Dict[str, float]]], List[Dict[str, Any]]]:
    """Compute strictly 271-RE LS + 1D Interp and Ideal LMMSE (True R_HH, N_0)."""
    pilot_mode = "dmrs_sss"
    ls_key = "ls_interp_271"
    lmmse_key = "ideal_lmmse_271"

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
            "method": "LS + 1D Interp (271-RE)",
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
            "method": "Ideal LMMSE (True R_HH, N_0) (271-RE)",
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


# ---------------------------------------------------------------------------
# Publication-Quality Plots (Matplotlib Agg)
# ---------------------------------------------------------------------------


def _plot_training_curves_271(
    models_cfg: Sequence[Mapping[str, Any]],
    output_dir: Path,
    out_path: Path,
    *,
    title_prefix: str = "271-RE Fair CDL-C/D Benchmark",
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
    ax_loss.legend(fontsize=7.5, ncol=2, loc="upper right")

    ax_nmse.set_xlabel("Epoch")
    ax_nmse.set_ylabel("Source-Val Mean 576-RE NMSE (dB) [lower is better]")
    ax_nmse.set_title("Panel B: Source-Val 576-RE NMSE (star = best_epoch)")
    ax_nmse.grid(True, alpha=0.3)
    ax_nmse.legend(fontsize=8.0, ncol=2, loc="upper right")

    fig.suptitle(f"{title_prefix}: Training & Source-Val Convergence (CDL-C/D)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_per_model_training_curves_271(
    models_cfg: Sequence[Mapping[str, Any]],
    output_dir: Path,
    test_summary_rows: Sequence[Mapping[str, Any]],
    *,
    title_prefix: str = "271-RE Fair CDL-C/D Benchmark",
) -> None:
    """Save an individual 2-panel training & convergence PNG inside each model's directory."""
    test_by_key = {str(r["method_key"]): float(r["mean_nmse_576_db"]) for r in test_summary_rows}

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
        if mk in test_by_key:
            ax_nmse.axhline(
                test_by_key[mk],
                color="#1f77b4",
                linestyle="-.",
                linewidth=1.3,
                label=f"Test (CDL-C/D): {test_by_key[mk]:.3f} dB",
            )
        ax_nmse.set_xlabel("Epoch")
        ax_nmse.set_ylabel("576-RE NMSE (dB) [lower is better]")
        ax_nmse.set_title("Source-Val Convergence & Test NMSE")
        ax_nmse.grid(True, alpha=0.3)
        ax_nmse.legend(fontsize=8.5, loc="upper right")

        fig.suptitle(f"{title_prefix} - {lbl} ({run_name})", fontsize=12.0)
        fig.tight_layout()
        fig.savefig(run_dir / "training_curve.png", dpi=200)
        plt.close(fig)


def _plot_271re_cdl_nmse_bars(
    test_summary_rows: Sequence[Mapping[str, Any]],
    models_cfg: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    title_prefix: str = "271-RE Fair CDL-C/D Benchmark",
) -> None:
    """Bar chart comparing Test (CDL-C/D) 576-RE NMSE across classical & DL methods."""
    by_key = {str(r["method_key"]): r for r in test_summary_rows}
    ordered_keys = (
        ["ls_interp_271"]
        + [str(m["method_key"]) for m in models_cfg]
        + ["ideal_lmmse_271"]
    )

    labels, vals, colors = [], [], []
    for mk in ordered_keys:
        if mk in by_key:
            labels.append(_SHORT_LABELS.get(mk, mk))
            vals.append(float(by_key[mk]["mean_nmse_576_db"]))
            colors.append(_MODEL_STYLE.get(mk, ("#1f77b4", "o", "-"))[0])

    x_pos = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    bars = ax.bar(x_pos, vals, width=0.58, color=colors, alpha=0.88, edgecolor="black", linewidth=0.5)

    for bar in bars:
        h = bar.get_height()
        va = "top" if h < 0 else "bottom"
        offset = -0.35 if h < 0 else 0.25
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + offset,
            f"{h:.2f}",
            ha="center",
            va=va,
            fontsize=8.5,
        )

    ax.axhline(0.0, color="#444444", linewidth=0.8, alpha=0.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9.0)
    ax.set_ylabel("Mean 576-RE NMSE (dB) [lower is better]")
    ax.set_title(f"{title_prefix}: Test 576-RE NMSE (CDL-C/D)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_271re_cdl_snr_nmse_curves(
    test_breakdowns: Mapping[str, Any],
    models_cfg: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    title_prefix: str = "271-RE Fair CDL-C/D Benchmark",
) -> None:
    """SNR-binned 576-RE NMSE curves for Test (CDL-C/D)."""
    ordered_keys = (
        ["ls_interp_271"]
        + [str(m["method_key"]) for m in models_cfg]
        + ["ideal_lmmse_271"]
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    snr_bins = list(test_breakdowns["by_snr_bin"].keys())
    x_pos = np.arange(len(snr_bins))

    for mk in ordered_keys:
        col, marker, ls = _MODEL_STYLE.get(mk, ("#333333", "o", "-"))
        lbl = _SHORT_LABELS.get(mk, mk)
        ys = [
            float(test_breakdowns["by_snr_bin"][b][mk]["mean_nmse_576_db"])
            if mk in test_breakdowns["by_snr_bin"][b]
            else float("nan")
            for b in snr_bins
        ]
        ax.plot(x_pos, ys, linestyle=ls, marker=marker, color=col, linewidth=1.9, markersize=6, label=lbl)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(snr_bins, fontsize=9.5)
    ax.set_xlabel("SNR Bin (dB)")
    ax.set_ylabel("Mean 576-RE NMSE (dB) [lower is better]")
    ax.set_title(f"{title_prefix}: SNR-Binned 576-RE NMSE (CDL-C/D)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_complexity_vs_nmse_pareto_271(
    test_summary_rows: Sequence[Mapping[str, Any]],
    models_cfg: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    title_prefix: str = "271-RE Fair CDL-C/D Benchmark",
) -> None:
    """2-panel Pareto plot: Params vs Test NMSE and Total MFLOPs vs Test NMSE."""
    by_key = {str(r["method_key"]): r for r in test_summary_rows}
    fig, (ax_p, ax_f) = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True)

    lmmse_key = "ideal_lmmse_271"
    if lmmse_key in by_key:
        lmmse_row = by_key[lmmse_key]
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

    for m_cfg in models_cfg:
        mk = str(m_cfg["method_key"])
        if mk not in by_key:
            continue
        row = by_key[mk]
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

        ax_p.annotate(f"{lbl}\n({nmse:.2f} dB)", xy=(params, nmse), xytext=(6, 6), textcoords="offset points", fontsize=7.8)
        ax_f.annotate(f"{lbl}\n({nmse:.2f} dB)", xy=(mflops, nmse), xytext=(6, 6), textcoords="offset points", fontsize=7.8)

    if param_vals:
        ax_p.set_xlim(min(param_vals) * 0.65, max(param_vals) * 1.9)
    if mflop_vals:
        ax_f.set_xlim(min(mflop_vals) * 0.72, max(mflop_vals) * 1.7)
    if nmse_vals:
        y_top = max(nmse_vals) + 0.55
        y_bot = (float(by_key[lmmse_key]["mean_nmse_576_db"]) - 0.35) if lmmse_key in by_key else (min(nmse_vals) - 0.5)
        ax_p.set_ylim(y_bot, y_top)

    ax_p.set_xscale("log")
    ax_p.set_xlabel("Trainable Parameters (log scale)")
    ax_p.set_ylabel("Test Mean 576-RE NMSE (dB) [lower is better]")
    ax_p.set_title("Panel A: Parameter Count vs Test NMSE")
    ax_p.grid(True, which="both", alpha=0.3)

    ax_f.set_xscale("log")
    ax_f.set_xlabel("Total MFLOPs incl. Preproc (log scale)")
    ax_f.set_title("Panel B: Compute (MFLOPs) vs Test NMSE")
    ax_f.grid(True, which="both", alpha=0.3)
    ax_f.legend(fontsize=7.8, ncol=2, loc="lower left")

    fig.suptitle(f"{title_prefix}: Complexity-Accuracy Tradeoff (CDL-C/D)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_cdl_channel_breakdowns(
    test_breakdowns: Mapping[str, Any],
    models_cfg: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    title_prefix: str = "271-RE Fair CDL-C/D Benchmark",
) -> None:
    """3-panel breakdown across CDL Profiles, Delay Spread, and UE Speed."""
    ordered_keys = [str(m["method_key"]) for m in models_cfg] + ["ideal_lmmse_271"]
    fig, (ax_prof, ax_ds, ax_spd) = plt.subplots(1, 3, figsize=(17.2, 5.6), sharey=True)

    profiles = sorted(test_breakdowns.get("by_channel_model", {}).keys())
    x_prof = np.arange(len(profiles))
    for mk in ordered_keys:
        col, marker, ls = _MODEL_STYLE.get(mk, ("#333333", "o", "-"))
        lbl = _SHORT_LABELS.get(mk, mk)
        ys = []
        for prof in profiles:
            entry = test_breakdowns.get("by_channel_model", {}).get(prof, {}).get(mk)
            ys.append(float(entry["mean_nmse_576_db"]) if entry is not None else float("nan"))
        ax_prof.plot(x_prof, ys, linestyle=ls, marker=marker, color=col, linewidth=1.8, markersize=5.5, label=lbl)
    ax_prof.set_xticks(x_prof)
    ax_prof.set_xticklabels(profiles, fontsize=9.0)
    ax_prof.set_ylabel("Mean 576-RE NMSE (dB) [lower is better]")
    ax_prof.set_title("Panel A: By Channel Profile")
    ax_prof.grid(True, alpha=0.3)

    for ax, bin_key, xlabel, ptitle in (
        (ax_ds, "by_delay_spread_bin", "RMS Delay Spread Bin", "Panel B: By Delay Spread"),
        (ax_spd, "by_speed_bin", "UE Speed Bin", "Panel C: By UE Speed"),
    ):
        bins = list(test_breakdowns.get(bin_key, {}).keys())
        x_b = np.arange(len(bins))
        for mk in ordered_keys:
            col, marker, ls = _MODEL_STYLE.get(mk, ("#333333", "o", "-"))
            lbl = _SHORT_LABELS.get(mk, mk)
            ys = [
                float(test_breakdowns[bin_key][b][mk]["mean_nmse_576_db"])
                if mk in test_breakdowns[bin_key][b]
                else float("nan")
                for b in bins
            ]
            ax.plot(x_b, ys, linestyle=ls, marker=marker, color=col, linewidth=1.8, markersize=5.5, label=lbl)
        ax.set_xticks(x_b)
        ax.set_xticklabels(bins, fontsize=8.8)
        ax.set_xlabel(xlabel)
        ax.set_title(ptitle)
        ax.grid(True, alpha=0.3)

    ax_spd.legend(fontsize=7.8, ncol=2, loc="best")
    fig.suptitle(f"{title_prefix}: Profile, Delay Spread & UE Speed Breakdowns (DL vs Ideal LMMSE)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_plots_from_dir(
    cfg: Mapping[str, Any],
    output_dir: Path,
    *,
    test_summary_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    test_breakdowns: Optional[Mapping[str, Any]] = None,
) -> None:
    """Generate all aggregate and per-model PNG visualizations from saved CSV/JSON results."""
    title_prefix = "271-RE Fair CDL-C/D Benchmark"
    models_cfg: Sequence[Mapping[str, Any]] = cfg["models"]

    rows = (
        list(test_summary_rows)
        if test_summary_rows is not None
        else _read_csv_rows(output_dir / "test_split_summary.csv")
    )
    bd = (
        test_breakdowns
        if test_breakdowns is not None
        else json.loads((output_dir / "test_breakdowns.json").read_text(encoding="utf-8"))
    )

    _plot_training_curves_271(
        models_cfg,
        output_dir,
        output_dir / "plot_training_curves_fair_271re_cdl.png",
        title_prefix=title_prefix,
    )
    _plot_per_model_training_curves_271(
        models_cfg,
        output_dir,
        rows,
        title_prefix=title_prefix,
    )
    _plot_271re_cdl_nmse_bars(
        rows,
        models_cfg,
        output_dir / "plot_271re_cdl_nmse_bars.png",
        title_prefix=title_prefix,
    )
    _plot_271re_cdl_snr_nmse_curves(
        bd,
        models_cfg,
        output_dir / "plot_271re_cdl_snr_nmse_curves.png",
        title_prefix=title_prefix,
    )
    _plot_complexity_vs_nmse_pareto_271(
        rows,
        models_cfg,
        output_dir / "plot_complexity_vs_nmse_pareto.png",
        title_prefix=title_prefix,
    )
    _plot_cdl_channel_breakdowns(
        bd,
        models_cfg,
        output_dir / "plot_cdl_channel_breakdowns.png",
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
    train_cfg = cfg["training"]
    models_cfg: Sequence[Mapping[str, Any]] = cfg["models"]

    pilot_mode = str(cfg.get("pilot_mode", "dmrs_sss"))
    if pilot_mode != "dmrs_sss":
        raise ValueError(f"Expected pilot_mode='dmrs_sss', got {pilot_mode!r}")
    input_mode = str(cfg.get("input_mode", "ls_interp_pci"))
    norm_mode = str(cfg.get("norm_mode", "rms_only"))

    ls_key = "ls_interp_271"
    lmmse_key = "ideal_lmmse_271"
    gain_col = "gain_vs_ls_271_db"

    print("\n======================================================================")
    print(f"Running Fair 271-RE CDL-C/D Benchmark -> {output_dir}")
    print(f"Dataset (Train/Val/Test): {dataset_path}")
    print(f"epochs={epochs} | max_samples={max_samples} | device={device}")
    print("======================================================================")

    raw_train = load_raw_split(dataset_path, "train", max_samples=max_samples)
    raw_val = load_raw_split(dataset_path, "val", max_samples=max_samples)
    raw_test = load_raw_split(dataset_path, "test", max_samples=max_samples)

    # Zero-leakage empirical covariance strictly from train split
    cov_test = build_oracle_cov_by_profile_from_split(
        dataset_path,
        "train",
        disjoint_check_ids=raw_test["realization_ids"],
    )

    print(f"\n[Feature Extraction] pilot={pilot_mode}, input={input_mode}, norm={norm_mode}")
    f_tr = extract_features_for_split(raw_train, pilot_mode=pilot_mode, feat_input_mode=input_mode, norm_mode=norm_mode)
    f_va = extract_features_for_split(raw_val, pilot_mode=pilot_mode, feat_input_mode=input_mode, norm_mode=norm_mode)
    f_te = extract_features_for_split(raw_test, pilot_mode=pilot_mode, feat_input_mode=input_mode, norm_mode=norm_mode)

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
    te_x_dev, te_pci_dev = f_te["x"].to(device), f_te["pcis"].to(device)

    per_sample_test: Dict[str, List[Dict[str, float]]] = {}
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
        preds_te = predict_from_ckpt(ckpt_path, te_x_dev, te_pci_dev, f_te["scales"], device=device)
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

    del tr_x_dev, tr_y_dev, tr_pci_dev, va_x_dev, va_y_dev, va_pci_dev, va_scales_dev
    del te_x_dev, te_pci_dev, val_ht_576_ri_dev
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    print("\n[Classical Baselines] Evaluating strictly 271-RE LS + 1D Interp and Ideal LMMSE...")
    cls_test, cls_comp = evaluate_classical_271_on_split(raw_test, cov_test)
    per_sample_test.update(cls_test)
    complexity_rows.extend(cls_comp)

    comp_by_key = {r["method_key"]: r for r in complexity_rows}

    agg = {mk: _aggregate_records(recs) for mk, recs in per_sample_test.items()}
    ls_db = agg.get(ls_key, {}).get("mean_nmse_576_db", float("nan"))
    lmmse_db = agg.get(lmmse_key, {}).get("mean_nmse_576_db", float("nan"))
    test_summary_rows: List[Dict[str, Any]] = []
    for mk, m in agg.items():
        c = comp_by_key[mk]
        m_db = float(m["mean_nmse_576_db"])
        test_summary_rows.append(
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
    test_summary_rows.sort(key=lambda r: float(r["mean_nmse_576_db"]))

    complexity_rows.sort(key=lambda r: (int(r["total_flops"]), str(r["method_key"])))
    _write_csv(output_dir / "complexity.csv", complexity_rows, list(complexity_rows[0].keys()))
    _write_csv(output_dir / "test_split_summary.csv", test_summary_rows, list(test_summary_rows[0].keys()))

    ordered_keys = [(r["method_key"], r["method"]) for r in test_summary_rows]
    test_breakdowns = compute_split_breakdowns(per_sample_test, raw_test, ordered_keys)
    _write_json_strict(output_dir / "test_breakdowns.json", test_breakdowns)

    generate_all_plots_from_dir(
        cfg,
        output_dir,
        test_summary_rows=test_summary_rows,
        test_breakdowns=test_breakdowns,
    )

    summary_payload = {
        "experiment_name": str(cfg.get("experiment_name", "fair_271re_cdl_benchmark")),
        "dataset_path": str(dataset_path),
        "pilot_mode": pilot_mode,
        "input_mode": input_mode,
        "norm_mode": norm_mode,
        "fast_smoke": bool(fast_smoke),
        "epochs": int(epochs),
        "n_models_trained": len(models_cfg),
        "test_split_summary": test_summary_rows,
        "complexity": complexity_rows,
    }
    _write_json_strict(output_dir / "summary.json", summary_payload)

    lines = [
        f"# Fair 271-RE CDL-C/D Benchmark ({cfg.get('experiment_name', 'fair_271re_cdl_benchmark')})",
        "",
        f"- Dataset (Train / Source-Val / Test): `{dataset_path}`",
        f"- Pilot Mode: `{pilot_mode}` (`271-RE`), Input: `{input_mode}`, Norm: `{norm_mode}`",
        f"- Epochs: `{epochs}`, Seed: `{train_cfg['seed']}`, Batch Size: `{train_cfg['batch_size']}`",
        "",
        "## Test (CDL-C/D) 576-RE NMSE",
        "",
        "| Method | Params | MFLOPs | Test NMSE (dB) | Gain vs LS (dB) | Delta vs Ideal LMMSE (dB) | EVM (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in test_summary_rows:
        lines.append(
            f"| {r['method']} | {r['params']:,} | {r['total_mflops']:.4f} | "
            f"{r['mean_nmse_576_db']:.3f} | {r[gain_col]:.3f} | "
            f"{r['delta_vs_ideal_lmmse_db']:.3f} | {r['mean_evm_pct']:.2f} |"
        )
    (output_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Done] Benchmark artifacts written to {output_dir}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 5-model 271-RE CDL-C/D training, NMSE evaluation, and plotting benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark_fair_271re_cdl.json"),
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
