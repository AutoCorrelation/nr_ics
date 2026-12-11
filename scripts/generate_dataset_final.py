"""Generate the final generalized 3GPP TR 38.901 SSB dataset (dataset_final.h5).

Implements docs/sim9Newplan.md:
- 10 profiles (TDL-A..E, CDL-A..E) with exact stratified counts and zero-leakage splits
- Mixture distributions for delay spread (log-uniform), Doppler (uniform), SNR (uniform)
- Residual CFO [-150, +150] Hz and STO [-6, +6] samples stored as clean H_clean + metadata
  (or baked into rx/h_true when --bake-rf-impairment is passed)
- 4 mandatory Sanity Checks written to stdout, TXT report, and JSON summary
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_data import _extract_split_ratios, _load_config_dict, make_3gpp_tx_grid_fn
from src.data.channel import SUPPORTED_CHANNEL_MODELS, ChannelConfig, SionnaSSBChannelGenerator
from src.data.dataset import SSBChannelDataset, verify_no_data_leakage, write_dataset_hdf5
from src.features.dump_aware import apply_residual_cfo_sto
from src.standard.sequences import pbch_dmrs_indices, pbch_dmrs_sequence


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
    """Run all 4 mandatory Sanity Checks on ``dataset_final.h5`` and write reports."""
    path = Path(h5_path)
    if not path.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {path}")

    lines: List[str] = []
    lines.append("=" * 76)
    lines.append(f"Dataset Sanity Check Report: {path}")
    lines.append("=" * 76)

    with h5py.File(path, "r") as h5f:
        rx = np.asarray(h5f["rx"][:], dtype=np.complex64)
        h_true = np.asarray(h5f["h_true"][:], dtype=np.complex64)
        pci = np.asarray(h5f["pci"][:], dtype=np.int32)
        ssb_index = np.asarray(h5f["ssb_index"][:], dtype=np.int32)
        snr_db = np.asarray(h5f["snr_db"][:], dtype=np.float32)
        nv_true = np.asarray(h5f["nv_true"][:], dtype=np.float32)
        ds_ns = np.asarray(h5f["delay_spread_ns"][:], dtype=np.float32)
        doppler_hz = np.asarray(h5f["doppler_hz"][:], dtype=np.float32)
        cfo_hz = np.asarray(h5f["cfo_hz"][:], dtype=np.float32)
        sto_samples = np.asarray(h5f["sto_samples"][:], dtype=np.float32)
        models = np.asarray([_decode_str(s) for s in h5f["channel_model"][:]], dtype=object)
        rids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
        splits = np.asarray([_decode_str(s) for s in h5f["split"][:]], dtype=object)
        rf_baked = bool(h5f.attrs.get("rf_impairments_baked", False))
        scs_hz = float(h5f.attrs.get("subcarrier_spacing_hz", 30e3))
        n_fft = int(h5f.attrs.get("n_fft", 1024))

    n_total = int(rids.shape[0])

    # ------------------------------------------------------------------
    # Check 1: Zero-Leakage & Stratified Split Verification
    # ------------------------------------------------------------------
    verify_no_data_leakage(rids, splits)
    split_counts = {sp: int(np.sum(splits == sp)) for sp in ("train", "val", "test")}
    profile_split_counts: Dict[str, Dict[str, int]] = {}
    for prof in SUPPORTED_CHANNEL_MODELS:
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
        f"rf_impairments_baked={rf_baked}"
    )
    lines.append("  train&val=0, train&test=0, val&test=0 (PASS)")
    lines.append("  Profile  | Total | Train |  Val | Test")
    for prof in SUPPORTED_CHANNEL_MODELS:
        c = profile_split_counts[prof]
        lines.append(
            f"  {prof:8s} | {c['total']:5d} | {c['train']:5d} | {c['val']:4d} | {c['test']:4d}"
        )

    # ------------------------------------------------------------------
    # Check 2: Per-Profile Parameter Independence
    # ------------------------------------------------------------------
    param_arrays: Mapping[str, np.ndarray] = {
        "delay_spread_ns": ds_ns,
        "doppler_hz": doppler_hz,
        "snr_db": snr_db,
        "cfo_hz": cfo_hz,
        "sto_samples": sto_samples,
    }
    profile_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
    lines.append("\n[Check 2] Per-Profile Parameter Independence (mean +/- std)")
    lines.append(
        "  Profile  | DS_ns (mean+/-std)   | Doppler_Hz           | SNR_dB             | CFO_Hz              | STO_samp"
    )
    for prof in SUPPORTED_CHANNEL_MODELS:
        mask_p = models == prof
        if not np.any(mask_p):
            raise AssertionError(f"Profile {prof} has 0 samples!")
        p_dict: Dict[str, Dict[str, float]] = {}
        for pname, arr in param_arrays.items():
            sub = arr[mask_p]
            p_dict[pname] = {"mean": float(np.mean(sub)), "std": float(np.std(sub))}
            if p_dict[pname]["std"] <= 0.0:
                raise AssertionError(f"Degenerate std=0 for {prof}.{pname}")
        profile_stats[prof] = p_dict
        lines.append(
            f"  {prof:8s} | "
            f"{p_dict['delay_spread_ns']['mean']:7.1f}+/-{p_dict['delay_spread_ns']['std']:6.1f}   | "
            f"{p_dict['doppler_hz']['mean']:6.1f}+/-{p_dict['doppler_hz']['std']:5.1f}      | "
            f"{p_dict['snr_db']['mean']:6.2f}+/-{p_dict['snr_db']['std']:5.2f}     | "
            f"{p_dict['cfo_hz']['mean']:+6.1f}+/-{p_dict['cfo_hz']['std']:5.1f}      | "
            f"{p_dict['sto_samples']['mean']:+5.2f}+/-{p_dict['sto_samples']['std']:4.2f}"
        )

    cross_profile_spread = {}
    for pname in param_arrays:
        means = [profile_stats[p][pname]["mean"] for p in SUPPORTED_CHANNEL_MODELS]
        cross_profile_spread[pname] = float(max(means) - min(means))
    lines.append(
        "  Cross-profile mean spread (max-min): "
        + ", ".join(f"{k}={v:.3f}" for k, v in cross_profile_spread.items())
    )

    # ------------------------------------------------------------------
    # Check 3: Summary Quantiles & Mixture Tier Coverage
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

    ds_tiers = {
        "core_50_150": float(np.mean((ds_ns >= 50.0) & (ds_ns <= 150.0))),
        "mid_150_450": float(np.mean((ds_ns > 150.0) & (ds_ns <= 450.0))),
        "tail_30_50": float(np.mean((ds_ns >= 30.0) & (ds_ns < 50.0))),
        "tail_450_1000": float(np.mean((ds_ns > 450.0) & (ds_ns <= 1000.0))),
    }
    dop_tiers = {
        "low_0_30": float(np.mean((doppler_hz >= 0.0) & (doppler_hz <= 30.0))),
        "mid_30_100": float(np.mean((doppler_hz > 30.0) & (doppler_hz <= 100.0))),
        "high_100_200": float(np.mean((doppler_hz > 100.0) & (doppler_hz <= 200.0))),
        "tail_200_400": float(np.mean((doppler_hz > 200.0) & (doppler_hz <= 400.0))),
    }
    snr_tiers = {
        "core_0_20": float(np.mean((snr_db >= 0.0) & (snr_db <= 20.0))),
        "wide_neg10_0": float(np.mean((snr_db >= -10.0) & (snr_db < 0.0))),
        "wide_20_25": float(np.mean((snr_db > 20.0) & (snr_db <= 25.0))),
        "tail_neg15_neg10": float(np.mean((snr_db >= -15.0) & (snr_db < -10.0))),
    }
    v_counts = {int(v): int(np.sum((pci % 4) == v)) for v in range(4)}
    ssb_counts = {int(i): int(np.sum(ssb_index == i)) for i in range(8)}
    lines.append(
        f"  DS tiers  (target 55/35/5/5%): "
        f"{100*ds_tiers['core_50_150']:.2f}% / {100*ds_tiers['mid_150_450']:.2f}% / "
        f"{100*ds_tiers['tail_30_50']:.2f}% / {100*ds_tiers['tail_450_1000']:.2f}%"
    )
    lines.append(
        f"  Dop tiers (target 45/35/15/5%): "
        f"{100*dop_tiers['low_0_30']:.2f}% / {100*dop_tiers['mid_30_100']:.2f}% / "
        f"{100*dop_tiers['high_100_200']:.2f}% / {100*dop_tiers['tail_200_400']:.2f}%"
    )
    lines.append(
        f"  SNR tiers (target 60/20/15/5%): "
        f"{100*snr_tiers['core_0_20']:.2f}% / {100*snr_tiers['wide_neg10_0']:.2f}% / "
        f"{100*snr_tiers['wide_20_25']:.2f}% / {100*snr_tiers['tail_neg15_neg10']:.2f}%"
    )
    lines.append(f"  PCI mod 4 counts: {v_counts} | unique PCIs={len(np.unique(pci))}/1008")
    lines.append(f"  SSB index counts: {ssb_counts}")

    # ------------------------------------------------------------------
    # Check 4: NaN/Inf Integrity & 3GPP DM-RS (v = PCI mod 4) Consistency
    # ------------------------------------------------------------------
    for name, arr in (
        ("rx", rx),
        ("h_true", h_true),
        ("snr_db", snr_db),
        ("nv_true", nv_true),
        ("delay_spread_ns", ds_ns),
        ("doppler_hz", doppler_hz),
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

    dmrs_eq = rx[best_idx, 0, k_dmrs, l_dmrs] / h_true[best_idx, 0, k_dmrs, l_dmrs]
    corr = float(
        np.abs(np.vdot(dmrs_ref, dmrs_eq))
        / (np.linalg.norm(dmrs_ref) * np.linalg.norm(dmrs_eq))
    )
    if corr <= 0.95:
        raise AssertionError(
            f"DM-RS correlation too low at sample {best_idx} (SNR={best_snr:.2f} dB): {corr:.4f}"
        )

    onthefly_match: Optional[bool] = None
    if not rf_baked:
        with SSBChannelDataset(
            path,
            split=None,
            mode="single_ssb",
            burst_index=0,
            apply_rf_impairment=True,
            scs_hz=scs_hz,
            n_fft=n_fft,
        ) as ds_imp:
            item_imp = ds_imp[best_idx]
            rx_imp = item_imp["rx"].numpy()
            h_imp = item_imp["h_true"].numpy()
            dmrs_eq_imp = rx_imp[k_dmrs, l_dmrs] / h_imp[k_dmrs, l_dmrs]
            onthefly_match = bool(np.allclose(dmrs_eq_imp, dmrs_eq, atol=1e-4, rtol=1e-4))
            if not onthefly_match:
                raise AssertionError(
                    "On-the-fly CFO/STO rx_imp/h_imp mismatch against clean rx/h_true at DM-RS REs"
                )

    lines.append("\n[Check 4] NaN/Inf Integrity & 3GPP DM-RS (v = PCI mod 4) Consistency")
    lines.append("  NaN/Inf check across all datasets: 0 non-finite entries (PASS)")
    lines.append(
        f"  Sample #{best_idx} (SNR={best_snr:.2f} dB, PCI={best_pci}, v={best_pci % 4}, "
        f"i_bar_SSB={best_ssb}): 144 DM-RS REs at k%4=={best_pci % 4}, "
        f"normalized correlation={corr:.6f} > 0.95 (PASS)"
    )
    if onthefly_match is not None:
        lines.append(
            f"  On-the-fly CFO/STO phase cancellation check (rx_imp/h_imp == rx/h_true): {onthefly_match} (PASS)"
        )

    report_text = "\n".join(lines) + "\n"
    print(report_text)

    report_path = path.parent / f"{path.stem}_sanity_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    summary: Dict[str, Any] = {
        "hdf5_path": str(path),
        "num_samples": n_total,
        "rf_impairments_baked": rf_baked,
        "split_counts": split_counts,
        "profile_split_counts": profile_split_counts,
        "profile_stats": profile_stats,
        "cross_profile_spread": cross_profile_spread,
        "quantiles": quantiles,
        "mixture_tiers": {
            "delay_spread_ns": ds_tiers,
            "doppler_hz": dop_tiers,
            "snr_db": snr_tiers,
        },
        "dmrs_check": {
            "sample_idx": best_idx,
            "pci": best_pci,
            "v": best_pci % 4,
            "ssb_index": best_ssb,
            "snr_db": best_snr,
            "correlation": corr,
            "onthefly_match": onthefly_match,
        },
    }
    summary_path = path.parent / f"{path.stem}_sanity_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate final generalized 3GPP SSB dataset (dataset_final.h5) and run Sanity Checks."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/dataset_final/dataset_final.h5",
        help="Output HDF5 path (default: results/dataset_final/dataset_final.h5).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data_final.json",
        help="Config JSON path (default: configs/data_final.json).",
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
        default="auto",
        help="Sionna device: auto, cuda:0, or cpu (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Sionna generation batch size (default: 256).",
    )
    parser.add_argument(
        "--bake-rf-impairment",
        action="store_true",
        default=False,
        help="Bake residual CFO/STO directly into rx and h_true instead of storing clean H_clean.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        default=False,
        help="Skip generation and run the 4 Sanity Checks on --out.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    out_path = Path(args.out)

    if args.verify_only:
        run_sanity_checks(out_path)
        return 0

    t0 = time.perf_counter()
    cfg_dict = _load_config_dict(args.config)
    base_cfg = ChannelConfig.from_dict(cfg_dict)

    seed = int(args.seed) if args.seed is not None else int(base_cfg.seed)
    channel_cfg = replace(
        base_cfg,
        device=str(args.device),
        seed=seed,
    )

    ch_section = cfg_dict.get("channel", {})
    stratified_models = bool(
        ch_section.get("stratified_models", True)
        if isinstance(ch_section, Mapping)
        else True
    )
    res_section = cfg_dict.get("residual_rf", {})
    bake_rf = bool(
        args.bake_rf_impairment
        or (
            res_section.get("bake_rf_impairment", False)
            if isinstance(res_section, Mapping)
            else False
        )
    )

    train_ratio, val_ratio, test_ratio = _extract_split_ratios(cfg_dict)
    split_cfg = cfg_dict.get("split", {})
    split_seed = (
        int(split_cfg.get("seed", seed)) if isinstance(split_cfg, Mapping) else seed
    )

    print(
        f"Generating {out_path} | N={args.num_realizations} | stratified_models={stratified_models} | "
        f"bake_rf={bake_rf} | device={args.device} | seed={seed}"
    )
    tx_grid_fn = make_3gpp_tx_grid_fn(seed=seed)
    generator = SionnaSSBChannelGenerator(config=channel_cfg, seed=seed)
    samples = generator.generate_batch(
        num_realizations=int(args.num_realizations),
        start_id=0,
        tx_grid_fn=tx_grid_fn,
        batch_size=int(args.batch_size),
        stratified_models=stratified_models,
    )

    if bake_rf:
        for sample in samples:
            rx_imp, h_imp = apply_residual_cfo_sto(
                sample.rx,
                sample.h_true,
                cfo_hz=sample.params.cfo_hz,
                sto_samples=sample.params.sto_samples,
                scs_hz=channel_cfg.subcarrier_spacing_hz,
                n_fft=channel_cfg.n_fft,
            )
            sample.rx = np.asarray(rx_imp, dtype=np.complex64)
            sample.h_true = np.asarray(h_imp, dtype=np.complex64)

    metadata = {
        "experiment": "dataset_final",
        "carrier_frequency_hz": float(channel_cfg.carrier_frequency_hz),
        "subcarrier_spacing_hz": float(channel_cfg.subcarrier_spacing_hz),
        "n_fft": int(channel_cfg.n_fft),
        "t_ssb_ms": float(channel_cfg.t_ssb_ms),
        "rf_impairments": bool(channel_cfg.rf_impairments),
        "residual_cfo_hz_range": str(channel_cfg.residual_cfo_hz_range),
        "residual_sto_samples_range": str(channel_cfg.residual_sto_samples_range),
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
        stratify_by_model=stratified_models,
        include_residual_rf_meta=True,
        rf_impairments_baked=bake_rf,
    )

    print(f"Generation & HDF5 write completed in {time.perf_counter() - t0:.1f}s")
    run_sanity_checks(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
