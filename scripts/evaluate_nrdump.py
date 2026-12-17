"""CLI entrypoint for GPU-native NRdump real-capture & AWGN noise-loading evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.evaluator import evaluate_nrdump_baselines  # noqa: E402
from src.features.pilots import VALID_PILOT_MODES  # noqa: E402
from src.utils import DEFAULT_SEED, get_logger, set_global_seed  # noqa: E402


def _parse_snr_offsets(raw: Optional[List[str]]) -> Optional[List[Optional[float]]]:
    if not raw:
        return None
    out: List[Optional[float]] = []
    for item in raw:
        tok = item.strip().lower()
        if tok in ("raw", "none", "inf"):
            out.append(None)
        else:
            out.append(float(tok))
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate raw and AWGN-loaded NRdump captures using GPU OAI sync + Sionna baselines."
    )
    parser.add_argument(
        "--nrdump-root",
        type=str,
        default=None,
        help="Read-only NRdump root directory (defaults to ./NRdump).",
    )
    parser.add_argument(
        "--pilot-mode",
        type=str,
        choices=VALID_PILOT_MODES,
        default="dmrs_only",
        help="Pilot mode ('dmrs_only', 'dmrs_sss', 'dmrs_pss_sss').",
    )
    parser.add_argument(
        "--snr-offsets",
        nargs="+",
        default=None,
        help="AWGN SNR sweep values in dB (use 'raw' for no added noise), e.g., raw 20 10 0 -5.",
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
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional cap on number of 40ms captures to evaluate (for quick smoke runs).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logger = get_logger("nr_ics.scripts.evaluate_nrdump")
    set_global_seed(args.seed)

    snr_offsets = _parse_snr_offsets(args.snr_offsets)
    summary = evaluate_nrdump_baselines(
        nrdump_root=args.nrdump_root,
        pilot_mode=args.pilot_mode,
        snr_offsets_db=snr_offsets,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        max_files=args.max_files,
    )
    for method, metrics in summary["overall"].items():
        logger.info(
            "[%s] Strict MDR=%.2f%% | Cond BLER=%.2f%% | Overall BLER=%.2f%% | EVM=%.2f%%",
            method,
            metrics["pss_sss_mdr_strict_pct"],
            metrics["conditional_bler_pct"],
            metrics["overall_bler_pct"],
            metrics["mean_evm_pct"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
