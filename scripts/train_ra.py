"""CLI to train RAModule low-rank cascade on an exported W_ammse filter."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from src.data.dataset import load_channel_cache, split_chronological, verify_zero_leakage
from src.eval.runner import train_ra_ammse
from src.standard.ssb import SSBGridSpec
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.logging import get_logger
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RA-A-MMSE low-rank module.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment JSON config.")
    parser.add_argument("--data", type=str, required=True, help="Path to cached .pt dataset.")
    parser.add_argument("--ammse-ckpt", type=str, required=True, help="Path to AMMSE checkpoint.")
    parser.add_argument("--ranks", type=int, nargs="+", default=[72, 36, 14], help="Cascade ranks.")
    parser.add_argument("--snr-db", type=float, default=15.0, help="Training SNR in dB.")
    parser.add_argument("--out-path", type=str, default=None, help="Output checkpoint path.")
    parser.add_argument("--device", type=str, default=None, help="Target device.")
    args = parser.parse_args()

    logger = get_logger("train_ra")
    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    dev = resolve_device(args.device)

    ckpt = torch.load(args.ammse_ckpt, map_location="cpu", weights_only=False)
    W_ammse = ckpt["W_ammse"]
    if W_ammse is None:
        raise ValueError("AMMSE checkpoint does not contain exported W_ammse.")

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
    res = train_ra_ammse(
        cfg=cfg,
        W_ammse=W_ammse,
        ranks=args.ranks,
        H_train=split.train["H"],
        H_val=split.val["H"],
        spec=spec,
        snr_db=float(args.snr_db),
        device=dev,
    )
    out_path = Path(
        args.out_path
        or f"models/ra_tdl_{cfg['tdl_model'].lower()}_snr{int(round(args.snr_db))}_r{args.ranks[-1]}.pt"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "A": res["A"].cpu(),
            "B": res["B"].cpu(),
            "svd_err": res["svd_err"],
            "ranks": list(args.ranks),
            "best_val_loss": res["best_val_loss"],
            "best_epoch": res["best_epoch"],
            "snr_db": float(args.snr_db),
        },
        out_path,
    )
    logger.info("Saved %s (svd_err=%.3e)", out_path, res["svd_err"])


if __name__ == "__main__":
    main()
