"""CLI entrypoint for the 144-RE non-interpolated (raw LS) TDL benchmark.

Delegates training, Source-Val early stopping, zero-leakage ID/OOD evaluation,
and plotting to :func:`scripts.run_fair_398re_tdl_benchmark.run_benchmark` using
``configs/benchmark_fair_144re_raw_ls_tdl.json`` by default.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.run_fair_398re_tdl_benchmark import generate_all_plots_from_dir, run_benchmark
from scripts.train_kd import resolve_device


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 7-model 144-RE raw LS (no-interp) TDL training, NMSE evaluation, and plotting benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark_fair_144re_raw_ls_tdl.json"),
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
