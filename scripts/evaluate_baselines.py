"""CLI entrypoint for GPU-native synthetic 3GPP SSB baseline evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.evaluator import evaluate_synthetic_baselines  # noqa: E402
from src.features.pilots import VALID_PILOT_MODES  # noqa: E402
from src.utils import DEFAULT_SEED, get_logger, set_global_seed  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Sionna LS, Practical LMMSE, and Oracle LMMSE on synthetic 3GPP SSB channels."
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
        default=128,
        help="Number of test realizations to evaluate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="GPU evaluation batch size.",
    )
    parser.add_argument(
        "--pilot-mode",
        type=str,
        choices=VALID_PILOT_MODES,
        default="dmrs_only",
        help="Pilot mode ('dmrs_only', 'dmrs_sss', 'dmrs_pss_sss').",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=("train", "val", "test"),
        default="test",
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports",
        help="Directory for CSV, JSON, and PNG outputs.",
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
    logger = get_logger("nr_ics.scripts.evaluate_baselines")
    set_global_seed(args.seed)

    summary = evaluate_synthetic_baselines(
        args.config,
        num_realizations=args.num_realizations,
        batch_size=args.batch_size,
        pilot_mode=args.pilot_mode,
        split=args.split,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
    )
    for method, metrics in summary["overall"].items():
        logger.info(
            "[%s] PBCH NMSE=%.2f dB | Overall BLER=%.2f%% | EVM=%.2f%%",
            method,
            metrics["mean_nmse_pbch_db"],
            metrics["overall_bler_pct"],
            metrics["mean_evm_pct"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
