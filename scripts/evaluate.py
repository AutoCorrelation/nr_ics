"""CLI to evaluate baselines and saved A-MMSE / RA-A-MMSE checkpoints across SNRs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import torch

from src.data.dataset import load_channel_cache, split_chronological, verify_zero_leakage
from src.eval.runner import evaluate_snr_sweep
from src.standard.ssb import SSBGridSpec
from src.utils.config import load_config
from src.utils.device import resolve_device
from src.utils.logging import get_logger
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SSB channel estimators across SNRs.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment JSON config.")
    parser.add_argument("--data", type=str, required=True, help="Path to cached .pt dataset.")
    parser.add_argument("--models-dir", type=str, default="models", help="Directory with checkpoints.")
    parser.add_argument("--out-csv", type=str, default="reports/eval_snr_sweep.csv")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    logger = get_logger("evaluate")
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

    snr_list = [float(s) for s in cfg["eval"]["snr_sweep_db"]]
    tdl = str(cfg["tdl_model"]).lower()
    l_type = str(cfg["model"].get("loss_type", "mse"))
    models_dir = Path(args.models_dir)

    ammse_filters: dict[float, torch.Tensor] = {}
    ra_factors: dict[float, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    for snr in snr_list:
        ckpt_path = models_dir / f"ammse_tdl_{tdl}_snr{int(round(snr))}_{l_type}.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if ckpt.get("W_ammse") is not None:
                ammse_filters[snr] = ckpt["W_ammse"]
        for rank_seq in cfg["model"].get("ra_ranks_list", [[72], [72, 36], [72, 36, 14]]):
            r = int(rank_seq[-1])
            ra_path = models_dir / f"ra_tdl_{tdl}_snr{int(round(snr))}_r{r}.pt"
            if ra_path.exists():
                ra_ckpt = torch.load(ra_path, map_location="cpu", weights_only=False)
                ra_factors.setdefault(snr, {})[r] = (ra_ckpt["A"], ra_ckpt["B"])

    rows = evaluate_snr_sweep(
        H_train=split.train["H"],
        H_test=split.test["H"],
        spec=spec,
        snr_list=snr_list,
        ammse_filters=ammse_filters,
        ra_factors=ra_factors,
        device=dev,
        seed=int(cfg.get("seed", 42)),
    )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    out_json = out_csv.with_suffix(".json")
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    logger.info("Wrote %d evaluation rows to %s and %s", len(rows), out_csv, out_json)


if __name__ == "__main__":
    main()
