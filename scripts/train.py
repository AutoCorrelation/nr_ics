"""CLI training script for 5G NR SSB deep-learning channel estimation models.

Supports the 4 ablation configs (144 RE vs 398 RE, single_ssb vs multi_burst)
and all 3 paper-grounded models (ReEsNet, YeDNN, CE-ViT) with Early Fusion I/O
``[B, C_in, 240, 4] -> [B, 2, 240, 4]``, Adam optimizer, ReduceLROnPlateau,
MSE channel loss, and early stopping on validation NMSE (dB).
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
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import SSBChannelDataset
from src.features.multiburst import build_multiburst_features
from src.features.pilots import channels_per_burst_for_input_repr, validate_input_repr
from src.features.preprocessing import resolve_target_burst_idx
from src.models.factory import (
    SUPPORTED_MODELS,
    build_model,
    count_parameters,
    mse_channel_loss,
)

_EPS: float = 1e-12


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg.strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _load_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        alt = REPO_ROOT / config_path
        if alt.is_file():
            path = alt
        else:
            raise FileNotFoundError(f"Config file not found: {config_path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(cfg).__name__}")
    return cfg


def _compute_in_channels(
    temporal_mode: str,
    num_bursts: int,
    include_conjugate_diff: bool,
    input_repr: str = "zero_filled",
) -> int:
    c_per_burst = channels_per_burst_for_input_repr(input_repr)
    if temporal_mode == "single_ssb":
        return c_per_burst
    if include_conjugate_diff and num_bursts > 1:
        return c_per_burst * num_bursts + 2 * (num_bursts - 1)
    return c_per_burst * num_bursts


class SSBFeatureDataset(Dataset):
    """Wraps ``SSBChannelDataset`` and pre-computes normalized Early Fusion tensors once."""

    def __init__(
        self,
        base_dataset: SSBChannelDataset,
        pilot_mode: str,
        norm_mode: str,
        temporal_mode: str,
        target_burst_idx: int,
        include_conjugate_diff: bool,
        input_repr: str = "zero_filled",
    ) -> None:
        super().__init__()
        n_samples = len(base_dataset)
        if n_samples == 0:
            self.x_all = torch.empty((0,), dtype=torch.float32)
            self.y_all = torch.empty((0,), dtype=torch.float32)
            return

        x_arr: np.ndarray | None = None
        y_arr: np.ndarray | None = None
        for idx in range(n_samples):
            sample = base_dataset[idx]
            feats = build_multiburst_features(
                rx_grid=sample["rx"],
                pci=int(sample["pci"]),
                ssb_index=int(sample["ssb_index"]),
                h_true=sample["h_true"],
                pilot_mode=pilot_mode,
                norm_mode=norm_mode,
                temporal_mode=temporal_mode,
                target_burst_idx=int(target_burst_idx),
                include_conjugate_diff=bool(include_conjugate_diff),
                input_repr=input_repr,
            )
            xc = np.ascontiguousarray(feats["concat"], dtype=np.float32)
            yc = np.ascontiguousarray(feats["target_norm"], dtype=np.float32)
            if x_arr is None:
                x_arr = np.empty((n_samples, *xc.shape), dtype=np.float32)
                y_arr = np.empty((n_samples, *yc.shape), dtype=np.float32)
            x_arr[idx] = xc
            y_arr[idx] = yc

        self.x_all = torch.from_numpy(x_arr)
        self.y_all = torch.from_numpy(y_arr)

    def __len__(self) -> int:
        return int(self.x_all.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x_all[idx], self.y_all[idx]


def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate validation MSE loss and mean per-sample full-grid NMSE (dB)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    nmse_db_sum = 0.0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model(x)

            batch_size = x.shape[0]
            loss = mse_channel_loss(pred, y)
            total_loss += float(loss.item()) * batch_size

            # Per-sample NMSE is invariant to invertible RMS scaling and phase rotation
            err_pow = torch.sum((pred - y) ** 2, dim=(1, 2, 3))
            ref_pow = torch.sum(y ** 2, dim=(1, 2, 3)).clamp_min(_EPS)
            nmse_lin = (err_pow / ref_pow).clamp_min(_EPS)
            nmse_db = 10.0 * torch.log10(nmse_lin)
            nmse_db_sum += float(nmse_db.sum().item())
            total_samples += batch_size

    if total_samples == 0:
        return float("nan"), float("nan")
    return total_loss / total_samples, nmse_db_sum / total_samples


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a 5G NR SSB DL channel estimation model."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment JSON config (e.g., configs/dmrs144_single.json).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to master HDF5 dataset.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=SUPPORTED_MODELS,
        help="Model architecture name: reesnet, yednn, or ce_vit.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for best.pt and train_history.csv.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Optional override for initial learning rate.",
    )
    parser.add_argument(
        "--no-conjugate-diff",
        action="store_true",
        default=False,
        help="Disable inter-burst conjugate product channels (ablates multi_burst to in_channels=6).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: 'auto' (cuda if available else cpu), 'cuda', or 'cpu'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for training random seed.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = _load_config(args.config)

    pilot_mode = str(cfg["pilot_mode"])
    temporal_mode = str(cfg["temporal_mode"])
    norm_mode = str(cfg.get("norm_mode", "rms_only"))
    input_repr = validate_input_repr(str(cfg.get("input_repr", "zero_filled")))
    target_burst_idx = int(cfg.get("target_burst_idx", -1))
    include_conjugate_diff = bool(cfg.get("include_conjugate_diff", False))

    if temporal_mode == "single_ssb" or args.no_conjugate_diff:
        include_conjugate_diff = False

    train_cfg = cfg.get("training", {})
    lr = float(args.lr if args.lr is not None else train_cfg.get("lr", 1e-3))
    batch_size = int(
        args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 128)
    )
    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 60))
    scheduler_factor = float(train_cfg.get("scheduler_factor", 0.5))
    scheduler_patience = int(train_cfg.get("scheduler_patience", 4))
    early_stopping_patience = int(train_cfg.get("early_stopping_patience", 12))
    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 20261130))

    _set_seed(seed)
    device = _resolve_device(args.device)

    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset HDF5 file not found: {dataset_path}")

    with h5py.File(dataset_path, "r") as h5f:
        num_bursts = int(h5f["rx"].shape[1])

    resolved_burst_idx = resolve_target_burst_idx(num_bursts, target_burst_idx)
    in_channels = _compute_in_channels(
        temporal_mode=temporal_mode,
        num_bursts=num_bursts,
        include_conjugate_diff=include_conjugate_diff,
        input_repr=input_repr,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / "best.pt"
    history_csv_path = out_dir / "train_history.csv"

    train_base = SSBChannelDataset(
        hdf5_path=dataset_path,
        split="train",
        mode=temporal_mode,
        burst_index=resolved_burst_idx,
        load_in_memory=True,
    )
    val_base = SSBChannelDataset(
        hdf5_path=dataset_path,
        split="val",
        mode=temporal_mode,
        burst_index=resolved_burst_idx,
        load_in_memory=True,
    )

    try:
        if len(train_base) == 0:
            raise ValueError(f"Train split is empty in {dataset_path}")
        if len(val_base) == 0:
            raise ValueError(f"Validation split is empty in {dataset_path}")

        train_ds = SSBFeatureDataset(
            base_dataset=train_base,
            pilot_mode=pilot_mode,
            norm_mode=norm_mode,
            temporal_mode=temporal_mode,
            target_burst_idx=target_burst_idx,
            include_conjugate_diff=include_conjugate_diff,
            input_repr=input_repr,
        )
        val_ds = SSBFeatureDataset(
            base_dataset=val_base,
            pilot_mode=pilot_mode,
            norm_mode=norm_mode,
            temporal_mode=temporal_mode,
            target_burst_idx=target_burst_idx,
            include_conjugate_diff=include_conjugate_diff,
            input_repr=input_repr,
        )

        pin_memory = device.type == "cuda"
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_memory,
        )

        model = build_model(args.model, in_channels=in_channels).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_factor,
            patience=scheduler_patience,
        )

        print(
            f"Training model={args.model} (params={count_parameters(model):,}) "
            f"in_channels={in_channels} pilot_mode={pilot_mode} "
            f"input_repr={input_repr} "
            f"temporal_mode={temporal_mode} include_conjugate_diff={include_conjugate_diff} "
            f"device={device}"
        )
        print(
            f"Dataset={dataset_path} | train={len(train_ds)}, val={len(val_ds)} | "
            f"epochs={epochs}, batch_size={batch_size}, lr={lr}"
        )

        best_val_nmse_db = float("inf")
        best_epoch = 0
        no_improve_epochs = 0
        history_rows: List[Dict[str, Any]] = []

        for epoch in range(1, epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            running_loss = 0.0
            seen = 0

            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                pred = model(x)
                loss = mse_channel_loss(pred, y)
                loss.backward()
                optimizer.step()

                bs = x.shape[0]
                running_loss += float(loss.item()) * bs
                seen += bs

            train_loss = running_loss / max(seen, 1)
            val_loss, val_nmse_db = _evaluate(model, val_loader, device)
            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step(val_nmse_db)
            elapsed_s = time.perf_counter() - t_ep

            history_rows.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_nmse_db": val_nmse_db,
                    "lr": current_lr,
                    "elapsed_s": elapsed_s,
                }
            )

            improved = math.isfinite(val_nmse_db) and val_nmse_db < best_val_nmse_db
            if improved:
                best_val_nmse_db = val_nmse_db
                best_epoch = epoch
                no_improve_epochs = 0
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "model_name": args.model,
                    "in_channels": in_channels,
                    "config": cfg,
                    "best_val_nmse_db": best_val_nmse_db,
                    "best_epoch": best_epoch,
                    "pilot_mode": pilot_mode,
                    "input_repr": input_repr,
                    "temporal_mode": temporal_mode,
                    "norm_mode": norm_mode,
                    "include_conjugate_diff": include_conjugate_diff,
                    "target_burst_idx": target_burst_idx,
                }
                torch.save(checkpoint, best_ckpt_path)
            else:
                no_improve_epochs += 1

            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | "
                f"val_nmse_db={val_nmse_db:.3f} dB | lr={current_lr:.2e} | "
                f"elapsed={elapsed_s:.2f}s"
                + (" *" if improved else "")
            )

            if no_improve_epochs >= early_stopping_patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(no improvement for {early_stopping_patience} epochs)."
                )
                break

        with history_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "val_nmse_db",
                    "lr",
                    "elapsed_s",
                ],
            )
            writer.writeheader()
            writer.writerows(history_rows)

        print(
            f"Finished training. Best val_nmse_db={best_val_nmse_db:.3f} dB at epoch {best_epoch}. "
            f"Saved {best_ckpt_path} and {history_csv_path}."
        )
    finally:
        train_base.close()
        val_base.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
