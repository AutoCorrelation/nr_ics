"""Generate 3GPP 3.5 GHz (n78) 1T1R time-domain TDL-BCD (train) -> TDL-AE (val/test OOD) datasets.

Uses Sionna 2.2 TR 38.901 TDL channels over full time-domain OFDM
(N_FFT=1024, N_CP=72, fs=30.72 MHz) with CP-overflow ISI, residual CFO-ICI,
per-active-RE AWGN, and integer+fractional STO.

Outputs:
  - <output-dir>/dataset_tdl_bcd_ae.h5:
      train (TDL-B/C/D), val (TDL-A/E), test (TDL-A/E OOD)
  - <output-dir>/dataset_tdl_bcd_id_test.h5:
      test (TDL-B/C/D ID companion test)
  - Sanity check .txt and .json reports for both HDF5 files.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_data import _load_config_dict, make_3gpp_tx_grid_fn
from scripts.generate_dataset_3gpp_3p5g import run_sanity_checks
from src.data.dataset import SSBChannelDataset, verify_no_data_leakage
from src.data.td_channel import (
    SionnaTDSSBChannelGenerator,
    TDChannelConfig,
    TDRealizationSample,
)

DEFAULT_CONFIG_REL = "configs/data_tdl_bcd_ae.json"
DEFAULT_OUTPUT_DIR_REL = "results/dataset_tdl_bcd_ae"
DEFAULT_SMOKE_OUTPUT_DIR_REL = "results/dataset_tdl_bcd_ae_smoke"


def write_explicit_td_hdf5(
    output_path: Path,
    samples: Sequence[TDRealizationSample],
    splits: Sequence[str],
    td_cfg: TDChannelConfig,
    seed: int,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write TDRealizationSample records to HDF5 using explicit split labels."""
    if not samples:
        raise ValueError("Cannot write an empty sample list to HDF5.")
    if len(samples) != len(splits):
        raise ValueError(
            f"Length mismatch: samples ({len(samples)}) != splits ({len(splits)})"
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rx_arr = np.stack([s.rx for s in samples], axis=0).astype(np.complex64, copy=False)
    h_true_arr = np.stack([s.h_true for s in samples], axis=0).astype(
        np.complex64, copy=False
    )
    if rx_arr.ndim != 4 or h_true_arr.shape != rx_arr.shape:
        raise ValueError(
            f"Expected rx and h_true of shape [N, K, 240, 4], "
            f"got rx={rx_arr.shape}, h_true={h_true_arr.shape}"
        )

    pci_arr = np.asarray([s.params.pci for s in samples], dtype=np.int32)
    ssb_index_arr = np.asarray([s.params.ssb_index for s in samples], dtype=np.int32)
    snr_db_arr = np.asarray([s.params.snr_db for s in samples], dtype=np.float32)
    nv_true_arr = np.asarray([s.nv_true for s in samples], dtype=np.float32)
    delay_spread_ns_arr = np.asarray(
        [s.params.delay_spread_ns for s in samples], dtype=np.float32
    )
    doppler_hz_arr = np.asarray(
        [s.params.doppler_hz for s in samples], dtype=np.float32
    )
    channel_model_list = [str(s.params.channel_model) for s in samples]
    realization_id_arr = np.asarray(
        [s.params.realization_id for s in samples], dtype=np.int64
    )
    splits_list = [str(sp) for sp in splits]
    splits_arr = np.asarray(splits_list, dtype=object)

    verify_no_data_leakage(realization_id_arr, splits_arr)

    cfo_hz_arr = np.asarray([s.params.cfo_hz for s in samples], dtype=np.float32)
    sto_samples_arr = np.asarray(
        [s.params.sto_samples for s in samples], dtype=np.float32
    )
    cfo_bs_arr = np.asarray([s.params.cfo_bs_hz for s in samples], dtype=np.float32)
    cfo_ue_arr = np.asarray([s.params.cfo_ue_hz for s in samples], dtype=np.float32)
    ue_speed_arr = np.asarray([s.params.ue_speed_kmh for s in samples], dtype=np.float32)

    n_total = float(len(samples))
    train_ratio = float(np.sum(splits_arr == "train") / n_total)
    val_ratio = float(np.sum(splits_arr == "val") / n_total)
    test_ratio = float(np.sum(splits_arr == "test") / n_total)

    str_dtype = h5py.string_dtype(encoding="utf-8")

    with h5py.File(out_path, "w") as h5f:
        h5f.create_dataset("rx", data=rx_arr, dtype=np.complex64)
        h5f.create_dataset("h_true", data=h_true_arr, dtype=np.complex64)
        h5f.create_dataset("pci", data=pci_arr, dtype=np.int32)
        h5f.create_dataset("ssb_index", data=ssb_index_arr, dtype=np.int32)
        h5f.create_dataset("snr_db", data=snr_db_arr, dtype=np.float32)
        h5f.create_dataset("nv_true", data=nv_true_arr, dtype=np.float32)
        h5f.create_dataset(
            "delay_spread_ns", data=delay_spread_ns_arr, dtype=np.float32
        )
        h5f.create_dataset("doppler_hz", data=doppler_hz_arr, dtype=np.float32)
        h5f.create_dataset("channel_model", data=channel_model_list, dtype=str_dtype)
        h5f.create_dataset(
            "realization_id", data=realization_id_arr, dtype=np.int64
        )
        h5f.create_dataset("split", data=splits_list, dtype=str_dtype)
        h5f.create_dataset("cfo_hz", data=cfo_hz_arr, dtype=np.float32)
        h5f.create_dataset("sto_samples", data=sto_samples_arr, dtype=np.float32)
        h5f.create_dataset("cfo_bs_hz", data=cfo_bs_arr, dtype=np.float32)
        h5f.create_dataset("cfo_ue_hz", data=cfo_ue_arr, dtype=np.float32)
        h5f.create_dataset("ue_speed_kmh", data=ue_speed_arr, dtype=np.float32)

        h5f.attrs["num_samples"] = int(rx_arr.shape[0])
        h5f.attrs["num_bursts"] = int(rx_arr.shape[1])
        h5f.attrs["num_ssb_subcarriers"] = int(rx_arr.shape[2])
        h5f.attrs["num_ssb_symbols"] = int(rx_arr.shape[3])
        h5f.attrs["train_ratio"] = train_ratio
        h5f.attrs["val_ratio"] = val_ratio
        h5f.attrs["test_ratio"] = test_ratio
        h5f.attrs["split_seed"] = int(seed)
        h5f.attrs["stratified_by_model"] = True
        h5f.attrs["rf_impairments_baked"] = bool(td_cfg.td_impairments_enabled)
        h5f.attrs["n_fft"] = int(td_cfg.n_fft)
        h5f.attrs["n_cp"] = int(td_cfg.n_cp)
        h5f.attrs["fs_hz"] = float(td_cfg.sampling_frequency_hz)
        h5f.attrs["cp_isi_enabled"] = bool(td_cfg.include_cp_isi)
        h5f.attrs["cfo_ici_enabled"] = bool(td_cfg.include_cfo_ici)
        h5f.attrs["sto_sign_convention"] = str(td_cfg.sto_sign_convention)
        h5f.attrs["snr_definition"] = str(td_cfg.snr_definition)

        if metadata is not None:
            for key, val in metadata.items():
                if isinstance(val, (str, int, float, bool, np.number)):
                    h5f.attrs[str(key)] = val

    return out_path


def _generate_split_samples(
    base_cfg: TDChannelConfig,
    models: Sequence[str],
    num_samples: int,
    start_id: int,
    seed: int,
    device: str,
    batch_size: int,
    label: str,
) -> List[TDRealizationSample]:
    """Generate stratified TD samples for a single split."""
    split_cfg = replace(
        base_cfg,
        models=tuple(models),
        stratified_models=True,
        device=device,
        seed=seed,
    )
    print(
        f"[{label}] N={num_samples} | models={split_cfg.models} | "
        f"realization_id={start_id}..{start_id + num_samples - 1} | "
        f"seed={seed} | device={device} | batch_size={batch_size}"
    )
    tx_grid_fn = make_3gpp_tx_grid_fn(seed=seed)
    generator = SionnaTDSSBChannelGenerator(config=split_cfg, seed=seed)
    return generator.generate_batch(
        num_realizations=int(num_samples),
        start_id=int(start_id),
        tx_grid_fn=tx_grid_fn,
        batch_size=int(batch_size),
        stratified_models=True,
    )


def _verify_dataset_loading(main_h5_path: Path, id_test_h5_path: Path) -> None:
    """Verify SSBChannelDataset loads all splits cleanly and cross-file IDs are disjoint."""
    main_ids: set[int] = set()
    for sp in ("train", "val", "test"):
        with SSBChannelDataset(
            main_h5_path,
            split=sp,
            mode="single_ssb",
            burst_index=0,
            apply_rf_impairment=False,
        ) as ds:
            assert len(ds) > 0, f"Empty split '{sp}' in {main_h5_path}"
            sample = ds[0]
            assert sample["rx"].shape == (240, 4)
            assert sample["h_true"].shape == (240, 4)
            sp_ids = set(ds.realization_ids.tolist())
            assert not (main_ids & sp_ids), f"Overlap detected within {main_h5_path} for split {sp}"
            main_ids |= sp_ids

    with SSBChannelDataset(
        id_test_h5_path,
        split="test",
        mode="single_ssb",
        burst_index=0,
        apply_rf_impairment=False,
    ) as ds_id:
        assert len(ds_id) > 0, f"Empty split 'test' in {id_test_h5_path}"
        sample = ds_id[0]
        assert sample["rx"].shape == (240, 4)
        assert sample["h_true"].shape == (240, 4)
        id_test_ids = set(ds_id.realization_ids.tolist())

    overlap = main_ids & id_test_ids
    assert not overlap, (
        f"realization_id overlap between {main_h5_path} and {id_test_h5_path}: "
        f"{sorted(overlap)[:10]}"
    )
    print(
        f"[Verify] SSBChannelDataset loaded train/val/test ({len(main_ids)} rows) "
        f"and id_test ({len(id_test_ids)} rows) with 0 realization_id overlap (PASS)"
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 3GPP 3.5 GHz (n78) TD TDL-BCD (train) -> TDL-AE (val/test OOD) datasets."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG_REL,
        help=f"Config JSON path (default: {DEFAULT_CONFIG_REL}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            f"Output directory (default: {DEFAULT_OUTPUT_DIR_REL}, or "
            f"{DEFAULT_SMOKE_OUTPUT_DIR_REL} when --fast-smoke is set)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed override (default: use seed from config).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Sionna device override: auto, cuda:0, or cpu (default: use device from config).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Sionna GPU/CPU generation batch size (default: 32).",
    )
    parser.add_argument(
        "--fast-smoke",
        action="store_true",
        default=False,
        help="Run tiny smoke generation (60 train / 20 val / 20 test / 15 id_test) and verify.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        default=False,
        help="Skip generation and run Sanity Checks + SSBChannelDataset loading checks on --output-dir.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
    elif args.fast_smoke:
        out_dir = Path(DEFAULT_SMOKE_OUTPUT_DIR_REL)
    else:
        out_dir = Path(DEFAULT_OUTPUT_DIR_REL)

    main_h5_path = out_dir / "dataset_tdl_bcd_ae.h5"
    id_test_h5_path = out_dir / "dataset_tdl_bcd_id_test.h5"

    if args.verify_only:
        run_sanity_checks(main_h5_path)
        run_sanity_checks(id_test_h5_path)
        _verify_dataset_loading(main_h5_path, id_test_h5_path)
        return 0

    t0 = time.perf_counter()
    cfg_dict = _load_config_dict(args.config)
    base_cfg = TDChannelConfig.from_dict(cfg_dict)
    seed = int(args.seed) if args.seed is not None else int(base_cfg.seed)
    device = str(args.device) if args.device is not None else str(base_cfg.device)

    split_cfg = cfg_dict.get("split", {})
    if not isinstance(split_cfg, Mapping):
        split_cfg = {}

    train_models = tuple(split_cfg.get("train_models", ("TDL-B", "TDL-C", "TDL-D")))
    val_models = tuple(split_cfg.get("val_models", ("TDL-A", "TDL-E")))
    test_ood_models = tuple(split_cfg.get("test_ood_models", ("TDL-A", "TDL-E")))
    test_id_models = tuple(split_cfg.get("test_id_models", ("TDL-B", "TDL-C", "TDL-D")))

    if args.fast_smoke:
        train_samples = 60
        val_samples = 20
        test_ood_samples = 20
        test_id_samples = 15
    else:
        train_samples = int(split_cfg.get("train_samples", 15000))
        val_samples = int(split_cfg.get("val_samples", 2000))
        test_ood_samples = int(split_cfg.get("test_ood_samples", 2000))
        test_id_samples = int(split_cfg.get("test_id_samples", 1500))

    train_start_id = int(split_cfg.get("train_realization_id_start", 0))
    val_start_id = int(split_cfg.get("val_realization_id_start", 15000))
    test_ood_start_id = int(split_cfg.get("test_ood_realization_id_start", 17000))
    test_id_start_id = int(split_cfg.get("test_id_realization_id_start", 20000))

    train_list = _generate_split_samples(
        base_cfg=base_cfg,
        models=train_models,
        num_samples=train_samples,
        start_id=train_start_id,
        seed=seed,
        device=device,
        batch_size=args.batch_size,
        label="train (TDL-BCD)",
    )
    val_list = _generate_split_samples(
        base_cfg=base_cfg,
        models=val_models,
        num_samples=val_samples,
        start_id=val_start_id,
        seed=seed + 1000,
        device=device,
        batch_size=args.batch_size,
        label="val (TDL-AE)",
    )
    test_ood_list = _generate_split_samples(
        base_cfg=base_cfg,
        models=test_ood_models,
        num_samples=test_ood_samples,
        start_id=test_ood_start_id,
        seed=seed + 2000,
        device=device,
        batch_size=args.batch_size,
        label="test_ood (TDL-AE)",
    )
    test_id_list = _generate_split_samples(
        base_cfg=base_cfg,
        models=test_id_models,
        num_samples=test_id_samples,
        start_id=test_id_start_id,
        seed=seed + 3000,
        device=device,
        batch_size=args.batch_size,
        label="test_id (TDL-BCD)",
    )

    main_samples = train_list + val_list + test_ood_list
    main_splits = (
        ["train"] * len(train_list)
        + ["val"] * len(val_list)
        + ["test"] * len(test_ood_list)
    )

    common_meta = {
        "carrier_frequency_hz": float(base_cfg.carrier_frequency_hz),
        "subcarrier_spacing_hz": float(base_cfg.subcarrier_spacing_hz),
        "antenna_config_label": str(base_cfg.antenna_config_label),
        "pad_adjacent_symbols": bool(base_cfg.pad_adjacent_symbols),
        "normalize_channel": bool(base_cfg.normalize_channel),
        "seed": int(seed),
    }

    write_explicit_td_hdf5(
        output_path=main_h5_path,
        samples=main_samples,
        splits=main_splits,
        td_cfg=base_cfg,
        seed=seed,
        metadata={**common_meta, "experiment": "dataset_tdl_bcd_ae"},
    )

    write_explicit_td_hdf5(
        output_path=id_test_h5_path,
        samples=test_id_list,
        splits=["test"] * len(test_id_list),
        td_cfg=base_cfg,
        seed=seed + 3000,
        metadata={**common_meta, "experiment": "dataset_tdl_bcd_id_test"},
    )

    elapsed = time.perf_counter() - t0
    print(f"Generation & HDF5 write completed in {elapsed:.2f}s")
    print(f"  Main HDF5:    {main_h5_path} ({main_h5_path.stat().st_size:,} bytes)")
    print(f"  ID-Test HDF5: {id_test_h5_path} ({id_test_h5_path.stat().st_size:,} bytes)")

    run_sanity_checks(main_h5_path)
    run_sanity_checks(id_test_h5_path)
    _verify_dataset_loading(main_h5_path, id_test_h5_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
