"""One-click end-to-end orchestrator for the 5G NR SSB channel estimation pipeline.

Orchestrates:
1. ``scripts/generate_data.py`` -> Master HDF5 dataset (zero Data Leakage).
2. ``scripts/train.py``         -> Train each (config x model) pair -> ``best.pt``.
3. ``scripts/evaluate.py``      -> Synthetic test + classical baselines + Read-Only NRdump.
4. ``scripts/compare_ablation.py`` -> Unified 2x2 ablation CSV, plots, and Markdown report.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
CONFIGS_DIR = REPO_ROOT / "configs"

DEFAULT_MODELS: tuple[str, ...] = ("reesnet", "yednn", "ce_vit")
DEFAULT_CONFIGS: tuple[str, ...] = (
    "dmrs144_single",
    "dmrs398_single",
    "dmrs144_multi",
    "dmrs398_multi",
)


def _resolve_config_path(cfg_name: str) -> Path:
    candidate = Path(cfg_name)
    if candidate.is_file():
        return candidate
    with_ext = CONFIGS_DIR / (cfg_name if cfg_name.endswith(".json") else f"{cfg_name}.json")
    if with_ext.is_file():
        return with_ext
    raise FileNotFoundError(f"Experiment config not found: {cfg_name} (checked {with_ext})")


def _run_cmd(cmd: Sequence[str], label: str) -> None:
    print(f"\n[run_all] >>> {label}")
    print(f"[run_all] CMD: {' '.join(str(c) for c in cmd)}")
    t0 = time.perf_counter()
    subprocess.run(list(cmd), check=True)
    print(f"[run_all] <<< {label} finished in {time.perf_counter() - t0:.2f}s")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-click orchestrator for 5G NR SSB DL channel estimation experiments."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="run_01",
        help="Run identifier under --results-root (default: run_01).",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Root results directory (default: results).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Models to train & evaluate (default: reesnet yednn ce_vit).",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Experiment configs to run (default: dmrs144_single dmrs398_single dmrs144_multi dmrs398_multi).",
    )
    parser.add_argument(
        "--rf-impairments",
        action="store_true",
        help="Enable RF impairments (STO, CFO, RX gain, ADC clipping) during data generation.",
    )
    parser.add_argument(
        "--skip-data",
        action="store_true",
        help="Skip dataset generation and reuse existing master HDF5.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Fast end-to-end smoke mode: N=30, epochs=1, batch_size=8, "
            "models=[reesnet], configs=[dmrs144_single, dmrs398_multi], "
            "max_nrdump_captures=1, nrdump_snr_grid='0,10', nrdump_repeats=1."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device ('auto', 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional explicit master HDF5 dataset path (default: <run_dir>/dataset_master.h5).",
    )
    parser.add_argument(
        "--nrdump-root",
        type=Path,
        default=REPO_ROOT / "NRdump",
        help="Read-only path to NRdump directory (default: <repo>/NRdump).",
    )
    parser.add_argument(
        "--skip-nrdump",
        action="store_true",
        help="Skip Read-Only NRdump evaluation.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run: skip existing dataset, completed training (best.pt + train_history.csv), and completed evaluation (eval_meta.json).",
    )
    parser.add_argument(
        "--nrdump-snr-grid",
        type=str,
        default=None,
        help="Optional comma-separated AWGN noise-loading SNR grid in dB.",
    )
    parser.add_argument(
        "--nrdump-repeats",
        type=int,
        default=None,
        help="AWGN repeats per NRdump window & SNR point.",
    )
    parser.add_argument(
        "--max-nrdump-captures",
        type=int,
        default=None,
        help="Optional cap on NRdump captures evaluated.",
    )
    return parser


def run_pipeline(args: argparse.Namespace) -> Path:
    t_start = time.perf_counter()

    if args.smoke:
        models = list(args.models) if args.models is not None else ["reesnet"]
        configs = (
            list(args.configs)
            if args.configs is not None
            else ["dmrs144_single", "dmrs398_multi"]
        )
        num_realizations: int | None = 30
        epochs: int | None = 1
        batch_size: int | None = 8
        max_nrdump_captures = (
            args.max_nrdump_captures if args.max_nrdump_captures is not None else 1
        )
        nrdump_snr_grid = (
            args.nrdump_snr_grid if args.nrdump_snr_grid is not None else "0,10"
        )
        nrdump_repeats = args.nrdump_repeats if args.nrdump_repeats is not None else 1
    else:
        models = list(args.models) if args.models is not None else list(DEFAULT_MODELS)
        configs = list(args.configs) if args.configs is not None else list(DEFAULT_CONFIGS)
        num_realizations = None
        epochs = None
        batch_size = None
        max_nrdump_captures = args.max_nrdump_captures
        nrdump_snr_grid = args.nrdump_snr_grid
        nrdump_repeats = args.nrdump_repeats if args.nrdump_repeats is not None else 2

    run_dir = Path(args.results_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = (
        Path(args.dataset) if args.dataset is not None else (run_dir / "dataset_master.h5")
    )

    # Stage 1: Generate master HDF5 dataset
    if not args.skip_data and not (args.resume and dataset_path.is_file()):
        gen_cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "generate_data.py"),
            "--out",
            str(dataset_path),
            "--config",
            str(CONFIGS_DIR / "data_default.json"),
        ]
        if num_realizations is not None:
            gen_cmd.extend(["--num-realizations", str(num_realizations)])
        if args.rf_impairments:
            gen_cmd.append("--rf-impairments")
        _run_cmd(gen_cmd, f"Stage 1: Generate dataset -> {dataset_path}")
    else:
        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"--skip-data was specified, but dataset not found: {dataset_path}"
            )
        print(f"[run_all] Skipping data generation; reusing {dataset_path}")

    # Stage 2 & 3: Train and Evaluate each (config x model)
    for cfg_name in configs:
        cfg_path = _resolve_config_path(cfg_name)
        cfg_key = cfg_path.stem
        for model_name in models:
            exp_dir = run_dir / cfg_key / model_name
            exp_dir.mkdir(parents=True, exist_ok=True)

            train_done = (exp_dir / "best.pt").is_file() and (exp_dir / "train_history.csv").is_file()
            eval_done = (exp_dir / "eval_meta.json").is_file()

            if args.resume and train_done:
                print(f"[run_all] Resume: skipping completed training {cfg_key}/{model_name}")
            else:
                train_cmd = [
                    sys.executable,
                    str(SCRIPTS_DIR / "train.py"),
                    "--config",
                    str(cfg_path),
                    "--dataset",
                    str(dataset_path),
                    "--model",
                    model_name,
                    "--out-dir",
                    str(exp_dir),
                    "--device",
                    args.device,
                ]
                if epochs is not None:
                    train_cmd.extend(["--epochs", str(epochs)])
                if batch_size is not None:
                    train_cmd.extend(["--batch-size", str(batch_size)])

                _run_cmd(train_cmd, f"Stage 2: Train {cfg_key}/{model_name}")

            if args.resume and eval_done:
                print(f"[run_all] Resume: skipping completed evaluation {cfg_key}/{model_name}")
            else:
                eval_cmd = [
                    sys.executable,
                    str(SCRIPTS_DIR / "evaluate.py"),
                    "--checkpoint",
                    str(exp_dir / "best.pt"),
                    "--config",
                    str(cfg_path),
                    "--dataset",
                    str(dataset_path),
                    "--out-dir",
                    str(exp_dir),
                    "--nrdump-root",
                    str(args.nrdump_root),
                    "--nrdump-repeats",
                    str(nrdump_repeats),
                    "--device",
                    args.device,
                ]
                if args.skip_nrdump:
                    eval_cmd.append("--skip-nrdump")
                if nrdump_snr_grid is not None:
                    eval_cmd.extend(["--nrdump-snr-grid", str(nrdump_snr_grid)])
                if max_nrdump_captures is not None:
                    eval_cmd.extend(["--max-nrdump-captures", str(max_nrdump_captures)])

                _run_cmd(eval_cmd, f"Stage 3: Evaluate {cfg_key}/{model_name}")

    # Stage 4: Ablation Comparison & Visualization
    ablation_dir = run_dir / "ablation_summary"
    ablation_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "compare_ablation.py"),
        "--run-dir",
        str(run_dir),
        "--out-dir",
        str(ablation_dir),
    ]
    _run_cmd(ablation_cmd, f"Stage 4: Compare ablation -> {ablation_dir}")

    print(
        f"\n[run_all] Completed run '{args.run_name}' in {time.perf_counter() - t_start:.2f}s. "
        f"Summary: {ablation_dir}"
    )
    return run_dir


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_argparser()
    args = parser.parse_args(argv)
    run_pipeline(args)


if __name__ == "__main__":
    main()
