"""CLI to train AMMSEModel at a given SNR and export fixed linear filter W_ammse."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from src.data.dataset import load_channel_cache, split_chronological, verify_zero_leakage
from src.eval.runner import train_ammse
from src.standard.ssb import SSBGridSpec
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.logging import get_logger
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AMMSEModel on cached TDL dataset.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment JSON config.")
    parser.add_argument("--data", type=str, required=True, help="Path to cached .pt dataset.")
    parser.add_argument("--snr-db", type=float, default=15.0, help="Training SNR in dB.")
    parser.add_argument("--loss-type", type=str, default=None, help="Loss type (mse or huber).")
    parser.add_argument("--filter-mode", type=str, default=None, help="Filter mode override.")
    parser.add_argument("--out-dir", type=str, default="models", help="Output model directory.")
    parser.add_argument("--device", type=str, default=None, help="Target device.")
    args = parser.parse_args()

    logger = get_logger("train_ammse")
    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    dev = resolve_device(args.device)

    data = load_channel_cache(args.data)
    split = split_chronological(
        data,
        num_train=int(cfg["num_train"]),
        num_val=int(cfg["num_val"]),
        num_test=int(cfg["num_test"]),
    )
    verify_zero_leakage(split)

    spec = SSBGridSpec(
        pci=int(cfg.get("pci", 0)),
        grid_mode=str(cfg.get("grid_mode", "pbch_symbols")),
        device=dev,
    )
    res = train_ammse(
        cfg=cfg,
        H_train=split.train["H"],
        H_val=split.val["H"],
        spec=spec,
        snr_db=float(args.snr_db),
        device=dev,
        loss_type=args.loss_type,
        filter_mode=args.filter_mode,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tdl = str(cfg["tdl_model"]).lower()
    l_type = args.loss_type or cfg["model"].get("loss_type", "mse")
    stem = f"ammse_tdl_{tdl}_snr{int(round(args.snr_db))}_{l_type}"
    torch.save(
        {
            "state_dict": res["model"].state_dict(),
            "W_ammse": res["W_ammse"].cpu() if res["W_ammse"] is not None else None,
            "best_val_loss": res["best_val_loss"],
            "best_epoch": res["best_epoch"],
            "snr_db": float(args.snr_db),
            "config": cfg,
        },
        out_dir / f"{stem}.pt",
    )
    logger.info(
        "Saved %s.pt (best_epoch=%d, best_val_loss=%.6e)",
        stem,
        res["best_epoch"],
        res["best_val_loss"],
    )


if __name__ == "__main__":
    main()
