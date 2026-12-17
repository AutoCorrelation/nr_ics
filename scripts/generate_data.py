"""CLI entrypoint for GPU-native 5G NR SSB dataset generation, cache export, and zero-leakage check."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.channel import ChannelConfig, SSBChannelBatch  # noqa: E402
from src.data.dataset import (  # noqa: E402
    SSBCachedDataset,
    SionnaStreamingDataset,
    export_dataset_cache,
    verify_no_data_leakage,
)
from src.eval.evaluator import _make_3gpp_ssb_tx_grid_fn  # noqa: E402
from src.utils import DEFAULT_SEED, get_logger, load_json_config, resolve_device, set_global_seed  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate GPU-native 5G NR SSB channel data with zero-leakage verification."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phy_3p5g_1t1r.json",
        help="Path to channel JSON configuration.",
    )
    parser.add_argument(
        "--num-realizations",
        type=int,
        default=64,
        help="Total number of channel realizations to stream/generate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="GPU generation batch size.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional .pt or .h5 cache export path (e.g., data/processed/ssb_3p5g.pt).",
    )
    parser.add_argument(
        "--domain",
        type=str,
        choices=("ofdm", "time"),
        default=None,
        help="Optional override for channel domain ('ofdm' or 'time').",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cuda:0', 'cpu').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Global RNG seed (default: 42).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logger = get_logger("nr_ics.scripts.generate_data")
    set_global_seed(args.seed)

    raw_cfg = load_json_config(args.config)
    cfg_dict = ChannelConfig.from_dict(raw_cfg).to_dict()
    if args.domain is not None:
        cfg_dict["domain"] = args.domain
    cfg_dict["device"] = resolve_device(args.device)
    cfg_dict["seed"] = int(args.seed)
    cfg = ChannelConfig.from_dict(cfg_dict)

    num_batches = max(1, math.ceil(args.num_realizations / args.batch_size))
    tx_fn = _make_3gpp_ssb_tx_grid_fn(l_max=8, n_hf=0, seed=args.seed)

    ds_train = SionnaStreamingDataset(
        cfg,
        split="train",
        batch_size=args.batch_size,
        num_batches=num_batches,
        seed=args.seed,
        tx_grid_fn=tx_fn,
    )
    batches: List[SSBChannelBatch] = []
    collected = 0
    for batch in ds_train:
        batches.append(batch)
        collected += batch.batch_size
        if collected >= args.num_realizations:
            break

    # Zero-leakage sanity check across train/val/test streaming splits
    val_ds = SionnaStreamingDataset(cfg, split="val", batch_size=min(4, args.batch_size), num_batches=1, seed=args.seed)
    test_ds = SionnaStreamingDataset(cfg, split="test", batch_size=min(4, args.batch_size), num_batches=1, seed=args.seed)
    train_ids = [int(x) for b in batches for x in b.realization_id.detach().cpu().tolist()]
    val_ids = val_ds.next_batch().realization_id
    test_ids = test_ds.next_batch().realization_id
    verify_no_data_leakage(train_ids, val_ids, test_ids)

    logger.info(
        "Streamed %d realizations (%s, 1T%dR, %s) on %s; zero-leakage check passed.",
        collected,
        cfg.domain,
        cfg.num_rx_ant,
        ",".join(cfg.channel_models),
        cfg.device,
    )

    if args.output is not None:
        out_path = export_dataset_cache(args.output, batches, seed=args.seed)
        tr_c = SSBCachedDataset(out_path, split="train", device="cpu")
        va_c = SSBCachedDataset(out_path, split="val", device="cpu")
        te_c = SSBCachedDataset(out_path, split="test", device="cpu")
        verify_no_data_leakage(
            tr_c.realization_id,
            va_c.realization_id,
            te_c.realization_id,
            train_groups=tr_c.frame_group_id,
            val_groups=va_c.frame_group_id,
            test_groups=te_c.frame_group_id,
        )
        logger.info(
            "Exported cache to %s (train=%d, val=%d, test=%d; zero-leakage verified).",
            out_path,
            len(tr_c),
            len(va_c),
            len(te_c),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
