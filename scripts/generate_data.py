"""CLI script to generate the generalized 3GPP TR 38.901 multi-burst SSB master HDF5 dataset.

Generates continuous multi-burst SSB channel realizations using Sionna 2.2 with
3GPP TS 38.211/38.212 compliant PSS, SSS, PBCH DM-RS, and Polar-encoded PBCH
symbols, partitions records strictly by ``realization_id`` (80/10/10), and
verifies zero Data Leakage before exiting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Tuple

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.channel import ChannelConfig, RealizationParams
from src.data.dataset import build_dataset_hdf5, verify_no_data_leakage
from src.standard.bch import bch_encode, pbch_encode
from src.standard.sequences import build_ssb_grid


def _decode_str(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def _load_config_dict(config_path: str | None) -> Dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.is_file():
        alt = REPO_ROOT / config_path
        if alt.is_file():
            path = alt
        else:
            raise FileNotFoundError(f"Config file not found: {config_path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _extract_split_ratios(cfg_dict: Dict[str, Any]) -> Tuple[float, float, float]:
    split_cfg = cfg_dict.get("split")
    if isinstance(split_cfg, dict):
        return (
            float(split_cfg.get("train_ratio", 0.8)),
            float(split_cfg.get("val_ratio", 0.1)),
            float(split_cfg.get("test_ratio", 0.1)),
        )
    data_cfg = cfg_dict.get("data")
    if isinstance(data_cfg, dict):
        return (
            float(data_cfg.get("train_ratio", 0.8)),
            float(data_cfg.get("val_ratio", 0.1)),
            float(data_cfg.get("test_ratio", 0.1)),
        )
    return 0.8, 0.1, 0.1


def make_3gpp_tx_grid_fn(seed: int):
    """Build a deterministic 3GPP TS 38.211/38.212 SSB TX grid generator."""
    tx_rng = np.random.default_rng(int(seed) + 1)

    def _tx_grid_fn(params: RealizationParams) -> np.ndarray:
        mib = tx_rng.integers(0, 2, size=24, dtype=np.uint8)
        sfn = int(tx_rng.integers(0, 1024))
        hrf = int(tx_rng.integers(0, 2))
        bch_cw = bch_encode(
            mib=mib,
            sfn=sfn,
            hrf=hrf,
            l_max=8,
            idx_offset=0,
            pci=params.pci,
        )
        pbch_syms = pbch_encode(
            bch_cw,
            pci=params.pci,
            v=params.ssb_index % 8,
        )
        return build_ssb_grid(
            pci=params.pci,
            i_bar_ssb=params.ssb_index,
            pbch_symbols=pbch_syms,
        )

    return _tx_grid_fn


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate generalized 3GPP TR 38.901 multi-burst SSB HDF5 dataset."
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output path for the master HDF5 dataset.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data_default.json",
        help="Optional JSON config path (default: configs/data_default.json).",
    )
    parser.add_argument(
        "--num-realizations",
        type=int,
        default=20000,
        help="Number of independent channel realizations to generate (default: 20000).",
    )
    parser.add_argument(
        "--num-bursts",
        type=int,
        default=2,
        help="Number of consecutive SSB bursts per realization (default: 2).",
    )
    parser.add_argument(
        "--t-ssb-ms",
        type=float,
        default=20.0,
        help="Inter-burst SSB periodicity in milliseconds (default: 20.0).",
    )
    parser.add_argument(
        "--rf-impairments",
        action="store_true",
        default=False,
        help="Enable physical RF impairments (STO, CFO, RX gain, ADC clipping).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261130,
        help="Random seed for channel generation and Train/Val/Test split (default: 20261130).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for Sionna channel generation: auto, cuda:0, or cpu (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for Sionna CUDA/CPU channel generation (default: 256).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    cfg_dict = _load_config_dict(args.config)
    base_cfg = ChannelConfig.from_dict(cfg_dict) if cfg_dict else ChannelConfig()
    rf_enabled = bool(base_cfg.rf_impairments or args.rf_impairments)

    channel_cfg = replace(
        base_cfg,
        num_bursts=int(args.num_bursts),
        t_ssb_ms=float(args.t_ssb_ms),
        rf_impairments=rf_enabled,
        device=str(args.device),
        seed=int(args.seed),
    )

    train_ratio, val_ratio, test_ratio = _extract_split_ratios(cfg_dict)
    tx_grid_fn = make_3gpp_tx_grid_fn(seed=int(args.seed))

    out_path = build_dataset_hdf5(
        config=channel_cfg,
        output_path=Path(args.out),
        num_realizations=int(args.num_realizations),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_seed=int(args.seed),
        tx_grid_fn=tx_grid_fn,
        batch_size=int(args.batch_size),
    )

    # Explicitly verify zero Data Leakage on the written HDF5 file before exiting
    with h5py.File(out_path, "r") as h5f:
        realization_ids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
        splits = np.asarray([_decode_str(s) for s in h5f["split"][:]], dtype=object)

    verify_no_data_leakage(realization_ids, splits)

    n_train = int(np.sum(splits == "train"))
    n_val = int(np.sum(splits == "val"))
    n_test = int(np.sum(splits == "test"))
    elapsed_s = time.perf_counter() - t0

    print(f"Dataset saved: {out_path.resolve()}")
    print(
        f"Split counts (zero leakage verified): "
        f"train={n_train}, val={n_val}, test={n_test}, total={len(realization_ids)}"
    )
    print(f"Elapsed time: {elapsed_s:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
