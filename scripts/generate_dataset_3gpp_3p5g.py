"""Generate 3GPP 3.5 GHz (n78) 1T1R time-domain SSB dataset and run Sanity Checks.

Simulates full time-domain OFDM (N_FFT=1024, N_CP=72, fs=30.72 MHz) with
3GPP TS 38.211/38.212 compliant PSS/SSS/PBCH/DM-RS grids over Sionna 2.2
TR 38.901 CDL-C/CDL-D channels, including real CP-overflow ISI, time-domain
residual CFO-ICI, per-active-RE AWGN, and integer+fractional STO.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_data import _extract_split_ratios, _load_config_dict, make_3gpp_tx_grid_fn
from src.data.dataset import SSBChannelDataset, verify_no_data_leakage, write_dataset_hdf5
from src.data.td_channel import SionnaTDSSBChannelGenerator, TDChannelConfig
from src.standard.sequences import pbch_dmrs_indices, pbch_dmrs_sequence

DEFAULT_CONFIG_REL = "configs/data_3gpp_3p5g.json"


def _decode_str(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def _quantiles_summary(arr: np.ndarray) -> Dict[str, float]:
    pcts = np.percentile(arr, [5.0, 25.0, 50.0, 75.0, 95.0])
    return {
        "min": float(np.min(arr)),
        "p5": float(pcts[0]),
        "p25": float(pcts[1]),
        "p50": float(pcts[2]),
        "p75": float(pcts[3]),
        "p95": float(pcts[4]),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def run_sanity_checks(h5_path: Path) -> Dict[str, Any]:
    """Run all 4 mandatory Sanity Checks on a 3GPP 3.5 GHz TD HDF5 dataset."""
    path = Path(h5_path)
    if not path.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {path}")

    lines: List[str] = []
    lines.append("=" * 80)
    lines.append(f"3GPP 3.5 GHz Time-Domain Dataset Sanity Check Report: {path}")
    lines.append("=" * 80)

    with h5py.File(path, "r") as h5f:
        rx = np.asarray(h5f["rx"][:], dtype=np.complex64)
        h_true = np.asarray(h5f["h_true"][:], dtype=np.complex64)
        pci = np.asarray(h5f["pci"][:], dtype=np.int32)
        ssb_index = np.asarray(h5f["ssb_index"][:], dtype=np.int32)
        snr_db = np.asarray(h5f["snr_db"][:], dtype=np.float32)
        nv_true = np.asarray(h5f["nv_true"][:], dtype=np.float32)
        ds_ns = np.asarray(h5f["delay_spread_ns"][:], dtype=np.float32)
        ue_speed_kmh = np.asarray(h5f["ue_speed_kmh"][:], dtype=np.float32)
        doppler_hz = np.asarray(h5f["doppler_hz"][:], dtype=np.float32)
        cfo_bs_hz = np.asarray(h5f["cfo_bs_hz"][:], dtype=np.float32)
        cfo_ue_hz = np.asarray(h5f["cfo_ue_hz"][:], dtype=np.float32)
        cfo_hz = np.asarray(h5f["cfo_hz"][:], dtype=np.float32)
        sto_samples = np.asarray(h5f["sto_samples"][:], dtype=np.float32)
        models = np.asarray(
            [_decode_str(s) for s in h5f["channel_model"][:]], dtype=object
        )
        rids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
        splits = np.asarray([_decode_str(s) for s in h5f["split"][:]], dtype=object)
        rf_baked = bool(h5f.attrs.get("rf_impairments_baked", False))
        n_fft = int(h5f.attrs.get("n_fft", 1024))
        n_cp = int(h5f.attrs.get("n_cp", 72))
        fs_hz = float(h5f.attrs.get("fs_hz", 30.72e6))

    n_total = int(rids.shape[0])
    profiles = sorted({str(m) for m in models.tolist()})

    # ------------------------------------------------------------------
    # Check 1: Zero-Leakage & Stratified Split Verification
    # ------------------------------------------------------------------
    verify_no_data_leakage(rids, splits)
    split_counts = {sp: int(np.sum(splits == sp)) for sp in ("train", "val", "test")}
    profile_split_counts: Dict[str, Dict[str, int]] = {}
    for prof in profiles:
        mask_p = models == prof
        profile_split_counts[prof] = {
            "total": int(np.sum(mask_p)),
            "train": int(np.sum(mask_p & (splits == "train"))),
            "val": int(np.sum(mask_p & (splits == "val"))),
            "test": int(np.sum(mask_p & (splits == "test"))),
        }

    lines.append("\n[Check 1] Zero-Leakage & Stratified Split Counts")
    lines.append(
        f"  Total={n_total} | train={split_counts['train']} | "
        f"val={split_counts['val']} | test={split_counts['test']} | "
        f"rf_impairments_baked={rf_baked} | N_FFT={n_fft} | N_CP={n_cp} | fs={fs_hz/1e6:.2f} MHz"
    )
    lines.append("  train&val=0, train&test=0, val&test=0 (PASS)")
    lines.append("  Profile  | Total | Train |  Val | Test")
    for prof in profiles:
        c = profile_split_counts[prof]
        lines.append(
            f"  {prof:8s} | {c['total']:5d} | {c['train']:5d} | {c['val']:4d} | {c['test']:4d}"
        )

    # ------------------------------------------------------------------
    # Check 2: Per-Profile Parameter Statistics (mean, std)
    # ------------------------------------------------------------------
    param_arrays: Mapping[str, np.ndarray] = {
        "delay_spread_ns": ds_ns,
        "ue_speed_kmh": ue_speed_kmh,
        "doppler_hz": doppler_hz,
        "snr_db": snr_db,
        "cfo_bs_hz": cfo_bs_hz,
        "cfo_ue_hz": cfo_ue_hz,
        "cfo_hz": cfo_hz,
        "sto_samples": sto_samples,
    }
    profile_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
    lines.append("\n[Check 2] Per-Profile Parameter Statistics (mean +/- std)")
    for prof in profiles:
        mask_p = models == prof
        if not np.any(mask_p):
            raise AssertionError(f"Profile {prof} has 0 samples!")
        p_dict: Dict[str, Dict[str, float]] = {}
        for pname, arr in param_arrays.items():
            sub = arr[mask_p]
            p_dict[pname] = {"mean": float(np.mean(sub)), "std": float(np.std(sub))}
            if int(np.sum(mask_p)) > 1 and p_dict[pname]["std"] <= 0.0:
                raise AssertionError(f"Degenerate std=0 for {prof}.{pname}")
        profile_stats[prof] = p_dict
        lines.append(
            f"  {prof:8s} | DS={p_dict['delay_spread_ns']['mean']:6.1f}+/-{p_dict['delay_spread_ns']['std']:5.1f} ns | "
            f"v={p_dict['ue_speed_kmh']['mean']:5.1f}+/-{p_dict['ue_speed_kmh']['std']:4.1f} km/h | "
            f"fd={p_dict['doppler_hz']['mean']:5.1f}+/-{p_dict['doppler_hz']['std']:5.1f} Hz | "
            f"SNR={p_dict['snr_db']['mean']:+5.2f}+/-{p_dict['snr_db']['std']:4.2f} dB"
        )
        lines.append(
            f"           | CFO_BS={p_dict['cfo_bs_hz']['mean']:+6.1f}+/-{p_dict['cfo_bs_hz']['std']:5.1f} Hz | "
            f"CFO_UE={p_dict['cfo_ue_hz']['mean']:+6.1f}+/-{p_dict['cfo_ue_hz']['std']:5.1f} Hz | "
            f"CFO={p_dict['cfo_hz']['mean']:+6.1f}+/-{p_dict['cfo_hz']['std']:5.1f} Hz | "
            f"STO={p_dict['sto_samples']['mean']:+5.2f}+/-{p_dict['sto_samples']['std']:4.2f} samp"
        )

    # ------------------------------------------------------------------
    # Check 3: Quantiles, Speed Tiers, PCI mod 4, SSB Index Coverage
    # ------------------------------------------------------------------
    quantiles: Dict[str, Dict[str, float]] = {}
    lines.append("\n[Check 3] Parameter Quantiles [min, P5, P25, P50, P75, P95, max]")
    lines.append(
        "  Parameter        |     min |      P5 |     P25 |     P50 |     P75 |     P95 |     max"
    )
    for pname, arr in param_arrays.items():
        q = _quantiles_summary(arr)
        quantiles[pname] = q
        lines.append(
            f"  {pname:16s} | {q['min']:7.2f} | {q['p5']:7.2f} | {q['p25']:7.2f} | "
            f"{q['p50']:7.2f} | {q['p75']:7.2f} | {q['p95']:7.2f} | {q['max']:7.2f}"
        )

    speed_tiers = {
        "low_0_10_kmh": float(np.mean((ue_speed_kmh >= 0.0) & (ue_speed_kmh <= 10.0))),
        "mid_10_50_kmh": float(np.mean((ue_speed_kmh > 10.0) & (ue_speed_kmh <= 50.0))),
        "high_50_150_kmh": float(np.mean((ue_speed_kmh > 50.0) & (ue_speed_kmh <= 150.0))),
    }
    v_counts = {int(v): int(np.sum((pci % 4) == v)) for v in range(4)}
    ssb_counts = {int(i): int(np.sum(ssb_index == i)) for i in range(8)}
    lines.append(
        f"  Speed tiers (target 30/40/30%): "
        f"{100 * speed_tiers['low_0_10_kmh']:.2f}% / "
        f"{100 * speed_tiers['mid_10_50_kmh']:.2f}% / "
        f"{100 * speed_tiers['high_50_150_kmh']:.2f}%"
    )
    lines.append(f"  PCI mod 4 counts: {v_counts} | unique PCIs={len(np.unique(pci))}/1008")
    lines.append(f"  SSB index counts (0..7): {ssb_counts}")

    # ------------------------------------------------------------------
    # Check 4: NaN/Inf, DM-RS Correlation, & Baked Double-Apply Guard
    # ------------------------------------------------------------------
    for name, arr in (
        ("rx", rx),
        ("h_true", h_true),
        ("snr_db", snr_db),
        ("nv_true", nv_true),
        ("delay_spread_ns", ds_ns),
        ("ue_speed_kmh", ue_speed_kmh),
        ("doppler_hz", doppler_hz),
        ("cfo_bs_hz", cfo_bs_hz),
        ("cfo_ue_hz", cfo_ue_hz),
        ("cfo_hz", cfo_hz),
        ("sto_samples", sto_samples),
    ):
        if not np.all(np.isfinite(arr)):
            raise AssertionError(f"Non-finite (NaN/Inf) values detected in '{name}'")

    best_idx = int(np.argmax(snr_db))
    best_pci = int(pci[best_idx])
    best_ssb = int(ssb_index[best_idx])
    best_snr = float(snr_db[best_idx])
    k_dmrs, l_dmrs = pbch_dmrs_indices(best_pci)
    dmrs_ref = pbch_dmrs_sequence(best_pci, best_ssb)
    if len(k_dmrs) != 144 or not np.all((k_dmrs % 4) == (best_pci % 4)):
        raise AssertionError("DM-RS index check failed for v = PCI mod 4")

    h_dmrs = h_true[best_idx, 0, k_dmrs, l_dmrs]
    rx_dmrs = rx[best_idx, 0, k_dmrs, l_dmrs]
    expected_dmrs = h_dmrs * dmrs_ref
    denom = float(np.linalg.norm(expected_dmrs) * np.linalg.norm(rx_dmrs))
    if denom <= 0.0:
        raise AssertionError(f"Zero norm in DM-RS correlation check at sample {best_idx}")
    corr = float(np.real(np.vdot(expected_dmrs, rx_dmrs)) / denom)
    if corr <= 0.90:
        raise AssertionError(
            f"DM-RS correlation too low at sample {best_idx} (SNR={best_snr:.2f} dB): {corr:.4f}"
        )

    if not rf_baked:
        raise AssertionError("Expected rf_impairments_baked=True on TD dataset HDF5")

    double_apply_blocked = False
    try:
        with SSBChannelDataset(
            path,
            split=None,
            mode="single_ssb",
            burst_index=0,
            apply_rf_impairment=True,
        ):
            pass
    except ValueError:
        double_apply_blocked = True

    if not double_apply_blocked:
        raise AssertionError(
            "SSBChannelDataset(..., apply_rf_impairment=True) did not raise ValueError "
            "on rf_impairments_baked=True dataset!"
        )

    lines.append("\n[Check 4] NaN/Inf Integrity, 3GPP DM-RS Correlation, & Baked Guard")
    lines.append("  NaN/Inf check across all datasets: 0 non-finite entries (PASS)")
    lines.append(
        f"  Sample #{best_idx} (SNR={best_snr:.2f} dB, PCI={best_pci}, v={best_pci % 4}, "
        f"i_bar_SSB={best_ssb}): 144 DM-RS REs at k%4=={best_pci % 4}, "
        f"normalized correlation={corr:.6f} > 0.90 (PASS)"
    )
    lines.append(
        "  SSBChannelDataset(..., apply_rf_impairment=True) double-application guard: ValueError raised (PASS)"
    )

    report_text = "\n".join(lines) + "\n"
    print(report_text)

    report_path = path.parent / f"{path.stem}_sanity_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    summary: Dict[str, Any] = {
        "hdf5_path": str(path),
        "num_samples": n_total,
        "rf_impairments_baked": rf_baked,
        "n_fft": n_fft,
        "n_cp": n_cp,
        "fs_hz": fs_hz,
        "split_counts": split_counts,
        "profile_split_counts": profile_split_counts,
        "profile_stats": profile_stats,
        "quantiles": quantiles,
        "speed_tiers": speed_tiers,
        "pci_mod4_counts": v_counts,
        "ssb_index_counts": ssb_counts,
        "dmrs_check": {
            "sample_idx": best_idx,
            "pci": best_pci,
            "v": best_pci % 4,
            "ssb_index": best_ssb,
            "snr_db": best_snr,
            "correlation": corr,
        },
        "double_apply_guard_verified": double_apply_blocked,
    }
    summary_path = path.parent / f"{path.stem}_sanity_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 3GPP 3.5 GHz (n78) 1T1R time-domain SSB dataset and run Sanity Checks."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5",
        help="Output HDF5 path (default: results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG_REL,
        help=f"Config JSON path (default: {DEFAULT_CONFIG_REL}).",
    )
    parser.add_argument(
        "--num-realizations",
        type=int,
        default=20000,
        help="Total number of realizations (default: 20000).",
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
        "--verify-only",
        action="store_true",
        default=False,
        help="Skip generation and run Sanity Checks on --out.",
    )
    return parser.parse_args(argv)


def _load_td_config(config_arg: str) -> Tuple[TDChannelConfig, Dict[str, Any]]:
    """Load config JSON, falling back to defaults only if the default path does not exist yet."""
    cfg_path = Path(config_arg)
    repo_cfg_path = REPO_ROOT / config_arg
    if cfg_path.is_file() or repo_cfg_path.is_file():
        cfg_dict = _load_config_dict(config_arg)
        return TDChannelConfig.from_dict(cfg_dict), cfg_dict
    if config_arg == DEFAULT_CONFIG_REL:
        return TDChannelConfig(), {}
    raise FileNotFoundError(f"Config file not found: {config_arg}")


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    out_path = Path(args.out)

    if args.verify_only:
        run_sanity_checks(out_path)
        return 0

    t0 = time.perf_counter()
    base_cfg, cfg_dict = _load_td_config(args.config)
    seed = int(args.seed) if args.seed is not None else int(base_cfg.seed)
    device = str(args.device) if args.device is not None else str(base_cfg.device)
    td_cfg = replace(
        base_cfg,
        device=device,
        seed=seed,
    )

    train_ratio, val_ratio, test_ratio = _extract_split_ratios(cfg_dict)
    split_cfg = cfg_dict.get("split", {})
    if not isinstance(split_cfg, Mapping):
        split_cfg = {}

    group_by = str(split_cfg.get("group_by", "realization_id"))
    if group_by != "realization_id":
        raise ValueError(
            f"Unsupported split.group_by={group_by!r}; only 'realization_id' is supported."
        )

    if "stratify_by" in split_cfg:
        raw_strat = split_cfg["stratify_by"]
        if raw_strat in (None, ""):
            stratify_by_model = False
        elif str(raw_strat) == "channel_model":
            stratify_by_model = True
        else:
            raise ValueError(
                f"Unsupported split.stratify_by={raw_strat!r}; expected 'channel_model' or null."
            )
    else:
        stratify_by_model = bool(td_cfg.stratified_models)

    if args.seed is not None:
        split_seed = seed
    else:
        split_seed = int(split_cfg.get("seed", seed))

    print(
        f"Generating {out_path} | N={args.num_realizations} | models={td_cfg.models} | "
        f"stratified={td_cfg.stratified_models} | device={td_cfg.device} | "
        f"batch_size={args.batch_size} | seed={seed}"
    )

    tx_grid_fn = make_3gpp_tx_grid_fn(seed=seed)
    generator = SionnaTDSSBChannelGenerator(config=td_cfg, seed=seed)
    samples = generator.generate_batch(
        num_realizations=int(args.num_realizations),
        start_id=0,
        tx_grid_fn=tx_grid_fn,
        batch_size=int(args.batch_size),
        stratified_models=td_cfg.stratified_models,
    )

    metadata = {
        "experiment": "dataset_3gpp_3p5g",
        "carrier_frequency_hz": float(td_cfg.carrier_frequency_hz),
        "subcarrier_spacing_hz": float(td_cfg.subcarrier_spacing_hz),
        "antenna_config_label": str(td_cfg.antenna_config_label),
        "pad_adjacent_symbols": bool(td_cfg.pad_adjacent_symbols),
        "normalize_channel": bool(td_cfg.normalize_channel),
        "seed": int(seed),
    }

    write_dataset_hdf5(
        output_path=out_path,
        samples=samples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_seed=split_seed,
        metadata=metadata,
        stratify_by_model=stratify_by_model,
        include_residual_rf_meta=True,
        rf_impairments_baked=bool(td_cfg.td_impairments_enabled),
    )

    cfo_bs_arr = np.asarray([s.params.cfo_bs_hz for s in samples], dtype=np.float32)
    cfo_ue_arr = np.asarray([s.params.cfo_ue_hz for s in samples], dtype=np.float32)
    ue_speed_arr = np.asarray(
        [s.params.ue_speed_kmh for s in samples], dtype=np.float32
    )

    with h5py.File(out_path, "a") as h5f:
        h5f.create_dataset("cfo_bs_hz", data=cfo_bs_arr, dtype=np.float32)
        h5f.create_dataset("cfo_ue_hz", data=cfo_ue_arr, dtype=np.float32)
        h5f.create_dataset("ue_speed_kmh", data=ue_speed_arr, dtype=np.float32)

        h5f.attrs["n_fft"] = int(td_cfg.n_fft)
        h5f.attrs["n_cp"] = int(td_cfg.n_cp)
        h5f.attrs["fs_hz"] = float(td_cfg.sampling_frequency_hz)
        h5f.attrs["cp_isi_enabled"] = bool(td_cfg.include_cp_isi)
        h5f.attrs["cfo_ici_enabled"] = bool(td_cfg.include_cfo_ici)
        h5f.attrs["sto_sign_convention"] = str(td_cfg.sto_sign_convention)
        h5f.attrs["snr_definition"] = str(td_cfg.snr_definition)

    print(f"Generation & HDF5 write completed in {time.perf_counter() - t0:.2f}s")
    run_sanity_checks(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
