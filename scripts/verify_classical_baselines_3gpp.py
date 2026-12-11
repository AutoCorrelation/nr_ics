"""3GPP 3.5 GHz classical channel estimation verification, parametric sweeps, FLOPs, and plots.

Evaluates three classical baselines on:
1. Analytical real-valued FLOPs complexity (576 PBCH+DM-RS REs & 960 full SSB REs).
2. ``dataset_3gpp_3p5g.h5`` Test Split (with strict train/test realization-ID disjointness
   and per-profile Genie-Aligned Empirical Oracle covariance built from Train split only).
3. Controlled 3GPP 3.5 GHz parametric sweeps via ``SionnaTDSSBChannelGenerator``:
   - Sweep 1: MSE / NMSE vs SNR across 9 (profile, DS, UE speed) scenarios.
   - Sweep 2: MSE / NMSE vs Delay Spread (30..500 ns) for CDL-C & CDL-D at 30 km/h.
   - Sweep 3: MSE / NMSE vs Maximum Doppler Shift (0..200 km/h) for CDL-C (100/300 ns).
4. Publication-quality matplotlib figures and consolidated ``summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure repository root is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.generate_data import make_3gpp_tx_grid_fn
from src.baselines.complexity import estimate_classical_flops
from src.baselines.lmmse import (
    compute_empirical_covariance,
    derotate_channel_grids,
    estimate_lmmse_empirical_oracle,
)
from src.baselines.ls import estimate_ls_interp
from src.data.td_channel import (
    SPEED_OF_LIGHT_MPS,
    SionnaTDSSBChannelGenerator,
    TDChannelConfig,
    TDRealizationParams,
    kmh_to_mps,
    speed_mps_to_doppler_hz,
)
from src.eval.metrics import (
    decode_pbch_with_ce,
    nmse_full,
    nmse_pbch,
    nmse_pbch_dmrs_576,
    pbch_evm_percent,
)
from src.standard.sequences import pbch_indices

METHODS: Tuple[Tuple[str, str], ...] = (
    ("ls_interp", "LS + 1D Freq Interp"),
    ("empirical_oracle_lmmse", "Genie-Aligned Empirical Oracle"),
)

METHOD_COLORS: Dict[str, str] = {
    "ls_interp": "#1f77b4",
    "empirical_oracle_lmmse": "#2ca02c",
}

METHOD_MARKERS: Dict[str, str] = {
    "ls_interp": "o",
    "empirical_oracle_lmmse": "^",
}

_EPS: float = 1e-12


def _build_576_mask() -> np.ndarray:
    """Boolean mask of shape ``(240, 4)`` selecting the 576 PBCH+DM-RS REs."""
    mask = np.zeros((240, 4), dtype=bool)
    mask[:, 1] = True
    mask[:48, 2] = True
    mask[192:, 2] = True
    mask[:, 3] = True
    return mask


_MASK_576: np.ndarray = _build_576_mask()


def _decode_str_array(arr: np.ndarray) -> np.ndarray:
    """Decode HDF5 string/bytes dataset into a 1-D array of Python ``str``."""
    return np.array(
        [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in arr],
        dtype=object,
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    """Write a sequence of row dicts to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _compute_pbch_evm(
    rx_grid: np.ndarray,
    h_est: np.ndarray,
    pci: int,
    noise_var: float,
) -> float:
    """Compute MMSE-equalized PBCH QPSK EVM (%) without Polar SCL decoding."""
    k_pbch, l_pbch = pbch_indices(int(pci))
    y_pbch = rx_grid[k_pbch, l_pbch]
    h_pbch = h_est[k_pbch, l_pbch]
    nv = max(float(noise_var), _EPS)
    eq = (np.conj(h_pbch) * y_pbch) / (np.abs(h_pbch) ** 2 + nv)
    return float(pbch_evm_percent(eq))


def _evaluate_single_sample(
    method_key: str,
    rx_grid: np.ndarray,
    h_true: np.ndarray,
    pci: int,
    ssb_index: int,
    noise_var: float,
    pilot_mode: str,
    l_cp: int,
    k_extra: int,
    cov_full: Optional[np.ndarray],
    cfo_hz: float,
    sto_samples: float,
    n_fft: int,
    n_cp: int,
    fs_hz: float,
    run_bler: bool = False,
) -> Dict[str, float]:
    """Run one classical estimator on one SSB grid and return per-sample metrics."""
    if method_key == "ls_interp":
        h_est = estimate_ls_interp(rx_grid, pci=pci, ssb_index=ssb_index, pilot_mode=pilot_mode)
    elif method_key == "empirical_oracle_lmmse":
        if cov_full is None:
            raise ValueError("cov_full must be provided for empirical_oracle_lmmse")
        h_est = estimate_lmmse_empirical_oracle(
            rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            cov_full=cov_full,
            noise_var=noise_var,
            pilot_mode=pilot_mode,
            cfo_hz=cfo_hz,
            sto_samples=sto_samples,
            n_fft=n_fft,
            n_cp=n_cp,
            fs_hz=fs_hz,
        )
    else:
        raise ValueError(f"Unknown method_key: {method_key!r}")

    mse_576_lin = float(np.mean(np.abs(h_est[_MASK_576] - h_true[_MASK_576]) ** 2))
    nmse_576_lin, nmse_576_db = nmse_pbch_dmrs_576(h_est, h_true)
    _, nmse_pbch_432_db = nmse_pbch(h_est, h_true, pci=pci)
    _, nmse_full_960_db = nmse_full(h_est, h_true)
    evm_pct = _compute_pbch_evm(rx_grid, h_est, pci=pci, noise_var=noise_var)

    out: Dict[str, float] = {
        "mse_576_lin": mse_576_lin,
        "nmse_576_lin": float(nmse_576_lin),
        "nmse_576_db": float(nmse_576_db),
        "nmse_pbch_432_db": float(nmse_pbch_432_db),
        "nmse_full_960_db": float(nmse_full_960_db),
        "evm_pct": evm_pct,
    }
    if run_bler:
        dec = decode_pbch_with_ce(
            rx_grid=rx_grid,
            h_est=h_est,
            pci=pci,
            ssb_index=ssb_index,
            noise_var=noise_var,
        )
        out["bler_pct"] = float(dec["block_error"]) * 100.0
    return out


def _aggregate_method_metrics(
    per_sample: Mapping[str, List[Dict[str, float]]],
    run_bler: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Aggregate per-sample metric dicts for each method and add ``delta_vs_oracle_db``."""
    agg: Dict[str, Dict[str, float]] = {}
    for method_key, _ in METHODS:
        recs = per_sample[method_key]
        if not recs:
            agg[method_key] = {}
            continue
        mean_mse_576_lin = float(np.mean([r["mse_576_lin"] for r in recs]))
        mean_nmse_576_lin = float(np.mean([r["nmse_576_lin"] for r in recs]))
        mean_nmse_576_db = float(np.mean([r["nmse_576_db"] for r in recs]))
        lin_mean_nmse_576_db = 10.0 * math.log10(max(mean_nmse_576_lin, _EPS))
        mean_nmse_pbch_432_db = float(np.mean([r["nmse_pbch_432_db"] for r in recs]))
        mean_nmse_full_960_db = float(np.mean([r["nmse_full_960_db"] for r in recs]))
        mean_evm_pct = float(np.mean([r["evm_pct"] for r in recs]))
        entry: Dict[str, float] = {
            "n_samples": float(len(recs)),
            "mean_mse_576_lin": mean_mse_576_lin,
            "mean_nmse_576_db": mean_nmse_576_db,
            "lin_mean_nmse_576_db": lin_mean_nmse_576_db,
            "mean_nmse_pbch_432_db": mean_nmse_pbch_432_db,
            "mean_nmse_full_960_db": mean_nmse_full_960_db,
            "mean_evm_pct": mean_evm_pct,
        }
        if run_bler:
            entry["bler_pct"] = float(np.mean([r["bler_pct"] for r in recs]))
        agg[method_key] = entry

    oracle_db = agg.get("empirical_oracle_lmmse", {}).get("mean_nmse_576_db", float("nan"))
    for method_key, _ in METHODS:
        if agg[method_key]:
            agg[method_key]["delta_vs_oracle_db"] = (
                agg[method_key]["mean_nmse_576_db"] - oracle_db
                if math.isfinite(oracle_db)
                else float("nan")
            )
    return agg


# ---------------------------------------------------------------------------
# Part 1: Analytical FLOPs Complexity Table
# ---------------------------------------------------------------------------


def compute_flops_table(
    pilot_mode: str,
    l_cp: int,
    k_extra: int,
    output_dir: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, float]]]:
    """Compute analytical FLOPs for 576 and 960 output REs, save CSV, and print table."""
    l_pos = int(l_cp) + int(k_extra)
    l_neg = int(k_extra)

    specs = [
        ("ls_interp", "LS + 1D Freq Interp", True),
        ("empirical_oracle_lmmse", "Genie-Aligned Empirical Oracle (Online Chol)", True),
        (
            "empirical_oracle_lmmse",
            "Genie-Aligned Empirical Oracle (Precomputed Filter)",
            False,
        ),
    ]

    rows: List[Dict[str, Any]] = []
    method_mflops: Dict[str, Dict[str, float]] = {}

    for method_key, label, include_chol in specs:
        r576 = estimate_classical_flops(
            method_key,
            pilot_mode=pilot_mode,
            n_out=576,
            l_pos=l_pos,
            l_neg=l_neg,
            include_cholesky=include_chol,
        )
        r960 = estimate_classical_flops(
            method_key,
            pilot_mode=pilot_mode,
            n_out=960,
            l_pos=l_pos,
            l_neg=l_neg,
            include_cholesky=include_chol,
        )
        rows.append(
            {
                "method_key": method_key,
                "label": label,
                "pilot_mode": pilot_mode,
                "include_cholesky": include_chol,
                "n_pilots": r576["n_pilots"],
                "flops_576": r576["total_flops"],
                "mflops_576": r576["mflops"],
                "flops_960": r960["total_flops"],
                "mflops_960": r960["mflops"],
                "breakdown_576": json.dumps(r576["breakdown"], sort_keys=True),
                "breakdown_960": json.dumps(r960["breakdown"], sort_keys=True),
                "notes": r576["notes"],
            }
        )
        if include_chol:
            method_mflops[method_key] = {
                "mflops_576": float(r576["mflops"]),
                "mflops_960": float(r960["mflops"]),
            }

    fieldnames = [
        "method_key",
        "label",
        "pilot_mode",
        "include_cholesky",
        "n_pilots",
        "flops_576",
        "mflops_576",
        "flops_960",
        "mflops_960",
        "breakdown_576",
        "breakdown_960",
        "notes",
    ]
    _write_csv(output_dir / "flops_comparison.csv", rows, fieldnames)

    print("\n=== Part 1: Analytical Real-Valued FLOPs Complexity ===")
    header = (
        f"{'Method':<52} | {'Np':>4} | {'FLOPs (576)':>12} | {'MFLOPs (576)':>12} | "
        f"{'FLOPs (960)':>12} | {'MFLOPs (960)':>12}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['label']:<52} | {r['n_pilots']:>4} | {r['flops_576']:>12,d} | "
            f"{r['mflops_576']:>12.4f} | {r['flops_960']:>12,d} | {r['mflops_960']:>12.4f}"
        )
    return rows, method_mflops


# ---------------------------------------------------------------------------
# Part 2 (Part A): HDF5 Test Split Evaluation
# ---------------------------------------------------------------------------


def evaluate_test_split(
    dataset_path: Path,
    output_dir: Path,
    pilot_mode: str,
    l_cp: int,
    k_extra: int,
    method_mflops: Mapping[str, Mapping[str, float]],
    run_bler: bool = False,
    fast_smoke: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Evaluate all 3 classical baselines on ``dataset_3gpp_3p5g.h5`` Test Split."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with h5py.File(dataset_path, "r") as f:
        n_fft = int(f.attrs.get("n_fft", 1024))
        n_cp = int(f.attrs.get("n_cp", 72))
        fs_hz = float(f.attrs.get("fs_hz", 30.72e6))

        split_arr = _decode_str_array(f["split"][:])
        realization_id_arr = f["realization_id"][:]
        channel_model_arr = _decode_str_array(f["channel_model"][:])

        train_mask = split_arr == "train"
        test_mask = split_arr == "test"

        train_ids = set(int(x) for x in realization_id_arr[train_mask])
        test_ids = set(int(x) for x in realization_id_arr[test_mask])
        assert train_ids.isdisjoint(test_ids), (
            f"Data leakage detected! Overlapping realization_ids: {len(train_ids & test_ids)}"
        )

        # Build per-profile Genie-Aligned empirical covariance strictly from Train split.
        train_indices = np.flatnonzero(train_mask)
        h_train_all = f["h_true"][train_indices, 0, :, :]
        cfo_train_all = f["cfo_hz"][train_indices]
        sto_train_all = f["sto_samples"][train_indices]
        model_train_all = channel_model_arr[train_indices]

        cov_by_profile: Dict[str, np.ndarray] = {}
        for profile in sorted(set(model_train_all.tolist())):
            p_mask = model_train_all == profile
            h_derot = derotate_channel_grids(
                h_train_all[p_mask],
                cfo_hz=cfo_train_all[p_mask],
                sto_samples=sto_train_all[p_mask],
                n_fft=n_fft,
                n_cp=n_cp,
                fs_hz=fs_hz,
            )
            cov_by_profile[profile] = compute_empirical_covariance(h_derot)

        test_indices = np.flatnonzero(test_mask)
        if fast_smoke:
            test_indices = test_indices[: min(20, len(test_indices))]

        rx_test = f["rx"][test_indices, 0, :, :]
        h_test = f["h_true"][test_indices, 0, :, :]
        nv_test = f["nv_true"][test_indices]
        snr_test = f["snr_db"][test_indices]
        ds_test = f["delay_spread_ns"][test_indices]
        speed_test = f["ue_speed_kmh"][test_indices]
        cfo_test = f["cfo_hz"][test_indices]
        sto_test = f["sto_samples"][test_indices]
        pci_test = f["pci"][test_indices]
        ssb_test = f["ssb_index"][test_indices]
        model_test = channel_model_arr[test_indices]

    n_test = len(test_indices)
    print(
        f"\n=== Part A: Test Split Evaluation (N={n_test}, leakage check PASSED: "
        f"{len(train_ids)} train IDs disjoint from {len(test_ids)} test IDs) ==="
    )

    per_sample: Dict[str, List[Dict[str, float]]] = {k: [] for k, _ in METHODS}
    for i in range(n_test):
        profile = str(model_test[i])
        cov_full = cov_by_profile[profile]
        for method_key, _ in METHODS:
            res = _evaluate_single_sample(
                method_key=method_key,
                rx_grid=rx_test[i],
                h_true=h_test[i],
                pci=int(pci_test[i]),
                ssb_index=int(ssb_test[i]),
                noise_var=float(nv_test[i]),
                pilot_mode=pilot_mode,
                l_cp=l_cp,
                k_extra=k_extra,
                cov_full=cov_full,
                cfo_hz=float(cfo_test[i]),
                sto_samples=float(sto_test[i]),
                n_fft=n_fft,
                n_cp=n_cp,
                fs_hz=fs_hz,
                run_bler=run_bler,
            )
            per_sample[method_key].append(res)

    overall_agg = _aggregate_method_metrics(per_sample, run_bler=run_bler)

    summary_rows: List[Dict[str, Any]] = []
    for method_key, label in METHODS:
        m = overall_agg[method_key]
        row: Dict[str, Any] = {
            "method_key": method_key,
            "method": label,
            "n_samples": int(m["n_samples"]),
            "mean_nmse_576_db": m["mean_nmse_576_db"],
            "delta_vs_oracle_db": m["delta_vs_oracle_db"],
            "mean_mse_576_lin": m["mean_mse_576_lin"],
            "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
            "mean_nmse_pbch_432_db": m["mean_nmse_pbch_432_db"],
            "mean_nmse_full_960_db": m["mean_nmse_full_960_db"],
            "mean_evm_pct": m["mean_evm_pct"],
            "mflops_576": method_mflops[method_key]["mflops_576"],
            "mflops_960": method_mflops[method_key]["mflops_960"],
        }
        if run_bler:
            row["bler_pct"] = m["bler_pct"]
        summary_rows.append(row)

    summary_fields = list(summary_rows[0].keys())
    _write_csv(output_dir / "test_split_summary.csv", summary_rows, summary_fields)

    # Breakdowns
    def _compute_breakdown(masks: List[Tuple[str, np.ndarray]]) -> Dict[str, Any]:
        bd: Dict[str, Any] = {}
        for bin_label, bmask in masks:
            idx_list = np.flatnonzero(bmask)
            if len(idx_list) == 0:
                continue
            sub_samples = {
                mk: [per_sample[mk][j] for j in idx_list] for mk, _ in METHODS
            }
            bd[bin_label] = {
                "n_samples": int(len(idx_list)),
                "methods": _aggregate_method_metrics(sub_samples, run_bler=run_bler),
            }
        return bd

    snr_masks = [
        ("[-15,-10)", (snr_test >= -15.0) & (snr_test < -10.0)),
        ("[-10,-5)", (snr_test >= -10.0) & (snr_test < -5.0)),
        ("[-5,0)", (snr_test >= -5.0) & (snr_test < 0.0)),
        ("[0,5)", (snr_test >= 0.0) & (snr_test < 5.0)),
        ("[5,10]", (snr_test >= 5.0) & (snr_test <= 10.0)),
    ]
    ds_masks = [
        ("[50,100)", (ds_test >= 50.0) & (ds_test < 100.0)),
        ("[100,200)", (ds_test >= 100.0) & (ds_test < 200.0)),
        ("[200,300)", (ds_test >= 200.0) & (ds_test < 300.0)),
        ("[300,400]", (ds_test >= 300.0) & (ds_test <= 400.0)),
    ]
    speed_masks = [
        ("[0,10)", (speed_test >= 0.0) & (speed_test < 10.0)),
        ("[10,50)", (speed_test >= 10.0) & (speed_test < 50.0)),
        ("[50,150]", (speed_test >= 50.0) & (speed_test <= 150.0)),
    ]
    profile_masks = [(p, model_test == p) for p in ("CDL-C", "CDL-D")]
    sto_masks = [
        ("Early STO (<0)", sto_test < 0.0),
        ("Late STO (>=0)", sto_test >= 0.0),
    ]

    breakdowns: Dict[str, Any] = {
        "n_test_samples": int(n_test),
        "by_profile": _compute_breakdown(profile_masks),
        "by_snr_db": _compute_breakdown(snr_masks),
        "by_delay_spread_ns": _compute_breakdown(ds_masks),
        "by_ue_speed_kmh": _compute_breakdown(speed_masks),
        "by_sto_sign": _compute_breakdown(sto_masks),
    }
    with (output_dir / "test_split_breakdowns.json").open("w", encoding="utf-8") as f:
        json.dump(breakdowns, f, indent=2)

    hdr = (
        f"{'Method':<30} | {'NMSE_576(dB)':>12} | {'dOracle(dB)':>11} | "
        f"{'EVM(%)':>8} | {'MFLOPs(576)':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in summary_rows:
        print(
            f"{r['method']:<30} | {r['mean_nmse_576_db']:>12.3f} | "
            f"{r['delta_vs_oracle_db']:>+11.3f} | {r['mean_evm_pct']:>8.2f} | "
            f"{r['mflops_576']:>11.4f}"
        )

    return summary_rows, breakdowns


# ---------------------------------------------------------------------------
# Part 3 (Part B): Controlled 3GPP 3.5 GHz Parametric Sweeps
# ---------------------------------------------------------------------------


def _build_td_generator(seed: int, device: str) -> SionnaTDSSBChannelGenerator:
    """Create a 3GPP 3.5 GHz ``SionnaTDSSBChannelGenerator`` for controlled sweeps."""
    cfg = TDChannelConfig(
        carrier_frequency_hz=3.5e9,
        n_fft=1024,
        n_cp=72,
        sampling_frequency_hz=30.72e6,
        td_impairments_enabled=True,
        cfo_bs_ppm_range=(-0.05, 0.05),
        cfo_ue_ppm_range=(-0.1, 0.1),
        sto_samples_range=(-8.0, 8.0),
        pad_adjacent_symbols=True,
        ue_speed_mixture_kmh=None,
        maximum_delay_spread_s=6.5e-6,
        device=device,
        seed=seed,
    )
    return SionnaTDSSBChannelGenerator(config=cfg, seed=seed)


def _sample_fixed_operating_params(
    gen: SionnaTDSSBChannelGenerator,
    channel_model: str,
    delay_spread_ns: float,
    ue_speed_kmh: float,
    snr_db: float,
    realization_id: int,
) -> TDRealizationParams:
    """Sample residual RF impairments (PCI, SSB idx, CFO, STO) for a fixed operating point."""
    p = gen.sample_params(realization_id=realization_id, channel_model_override=channel_model)
    speed_mps = kmh_to_mps(ue_speed_kmh)
    doppler_hz = speed_mps_to_doppler_hz(speed_mps, gen.config.carrier_frequency_hz)
    return TDRealizationParams(
        realization_id=int(realization_id),
        channel_model=channel_model,
        snr_db=float(snr_db),
        delay_spread_ns=float(delay_spread_ns),
        ue_speed_kmh=float(ue_speed_kmh),
        ue_speed_mps=float(speed_mps),
        doppler_hz=float(doppler_hz),
        pci=p.pci,
        ssb_index=p.ssb_index,
        cfo_bs_hz=p.cfo_bs_hz,
        cfo_ue_hz=p.cfo_ue_hz,
        cfo_hz=p.cfo_hz,
        sto_samples=p.sto_samples,
    )


def _get_or_build_oracle_cov(
    cov_cache: Dict[Tuple[str, float, float], np.ndarray],
    channel_model: str,
    delay_spread_ns: float,
    ue_speed_kmh: float,
    cal_trials: int,
    base_seed: int,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Build or fetch scenario-matched ``R_aligned`` with a strictly disjoint seed."""
    key = (str(channel_model), float(delay_spread_ns), float(ue_speed_kmh))
    if key in cov_cache:
        return cov_cache[key]

    offset = len(cov_cache) * 1000
    cal_seed = int(base_seed) + 100000 + offset
    cal_gen = _build_td_generator(seed=cal_seed, device=device)
    tx_fn = make_3gpp_tx_grid_fn(seed=cal_seed)

    cal_params = [
        _sample_fixed_operating_params(
            cal_gen,
            channel_model=channel_model,
            delay_spread_ns=delay_spread_ns,
            ue_speed_kmh=ue_speed_kmh,
            snr_db=0.0,
            realization_id=cal_seed + i,
        )
        for i in range(cal_trials)
    ]
    samples = cal_gen.generate_batch(
        params_list=cal_params,
        tx_grid_fn=tx_fn,
        batch_size=batch_size,
        add_noise=False,
    )
    h_grids = np.stack([s.h_true[0] for s in samples], axis=0)
    cfo_arr = np.array([s.params.cfo_hz for s in samples], dtype=np.float64)
    sto_arr = np.array([s.params.sto_samples for s in samples], dtype=np.float64)

    h_derot = derotate_channel_grids(
        h_grids,
        cfo_hz=cfo_arr,
        sto_samples=sto_arr,
        n_fft=cal_gen.config.n_fft,
        n_cp=cal_gen.config.n_cp,
        fs_hz=cal_gen.config.sampling_frequency_hz,
    )
    cov_full = compute_empirical_covariance(h_derot)
    cov_cache[key] = cov_full
    return cov_full


def _evaluate_sweep_point(
    samples: Sequence[Any],
    cov_full: np.ndarray,
    pilot_mode: str,
    l_cp: int,
    k_extra: int,
    n_fft: int,
    n_cp: int,
    fs_hz: float,
    run_bler: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Evaluate all 3 methods on a list of ``TDRealizationSample`` sharing an operating point."""
    per_sample: Dict[str, List[Dict[str, float]]] = {k: [] for k, _ in METHODS}
    for s in samples:
        p = s.params
        for method_key, _ in METHODS:
            res = _evaluate_single_sample(
                method_key=method_key,
                rx_grid=s.rx[0],
                h_true=s.h_true[0],
                pci=p.pci,
                ssb_index=p.ssb_index,
                noise_var=s.nv_true,
                pilot_mode=pilot_mode,
                l_cp=l_cp,
                k_extra=k_extra,
                cov_full=cov_full,
                cfo_hz=p.cfo_hz,
                sto_samples=p.sto_samples,
                n_fft=n_fft,
                n_cp=n_cp,
                fs_hz=fs_hz,
                run_bler=run_bler,
            )
            per_sample[method_key].append(res)
    return _aggregate_method_metrics(per_sample, run_bler=run_bler)


def run_parametric_sweeps(
    args: argparse.Namespace,
    output_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run Sweep 1 (SNR), Sweep 2 (Delay Spread), and Sweep 3 (Doppler) and save CSVs."""
    suite_trials = 5 if args.fast_smoke else args.suite_trials
    sweep_trials = 5 if args.fast_smoke else args.sweep_trials
    cal_trials = 20 if args.fast_smoke else args.cal_trials

    gen = _build_td_generator(seed=args.seed, device=args.device)
    tx_fn = make_3gpp_tx_grid_fn(seed=args.seed)
    n_fft = gen.config.n_fft
    n_cp = gen.config.n_cp
    fs_hz = gen.config.sampling_frequency_hz
    cov_cache: Dict[Tuple[str, float, float], np.ndarray] = {}

    realization_counter = 0

    # --- Sweep 1: MSE / NMSE vs SNR (9 scenarios) ---
    snr_grid = (
        [-12.0, -5.0, 2.0]
        if args.fast_smoke
        else [float(round(x, 2)) for x in np.arange(-12.0, 2.0 + 0.25, 0.5)]
    )
    scenarios_s1 = [
        (model, ds, spd)
        for (model, ds) in (("CDL-C", 300.0), ("CDL-C", 100.0), ("CDL-D", 100.0))
        for spd in (3.0, 30.0, 120.0)
    ]

    print(
        f"\n=== Sweep 1: NMSE vs SNR ({len(scenarios_s1)} scenarios x {len(snr_grid)} SNRs "
        f"x {suite_trials} trials) ==="
    )
    sweep1_rows: List[Dict[str, Any]] = []
    for model, ds_ns, spd_kmh in scenarios_s1:
        scenario_name = f"{model}_DS{int(ds_ns)}ns_{int(spd_kmh)}kmh"
        cov_full = _get_or_build_oracle_cov(
            cov_cache, model, ds_ns, spd_kmh, cal_trials, args.seed, args.batch_size, args.device
        )
        # Generate all SNRs for this (model, DS, speed) in ONE generate_batch call.
        params_all: List[TDRealizationParams] = []
        for snr_db in snr_grid:
            for _ in range(suite_trials):
                params_all.append(
                    _sample_fixed_operating_params(
                        gen, model, ds_ns, spd_kmh, snr_db, realization_counter
                    )
                )
                realization_counter += 1

        samples_all = gen.generate_batch(
            params_list=params_all,
            tx_grid_fn=tx_fn,
            batch_size=args.batch_size,
            add_noise=True,
        )
        doppler_hz = speed_mps_to_doppler_hz(kmh_to_mps(spd_kmh), gen.config.carrier_frequency_hz)
        for s_idx, snr_db in enumerate(snr_grid):
            chunk = samples_all[s_idx * suite_trials : (s_idx + 1) * suite_trials]
            agg = _evaluate_sweep_point(
                chunk, cov_full, args.pilot_mode, args.l_cp, args.k_extra,
                n_fft, n_cp, fs_hz, run_bler=args.run_bler,
            )
            for method_key, label in METHODS:
                m = agg[method_key]
                row: Dict[str, Any] = {
                    "scenario": scenario_name,
                    "channel_model": model,
                    "delay_spread_ns": ds_ns,
                    "ue_speed_kmh": spd_kmh,
                    "doppler_hz": doppler_hz,
                    "snr_db": snr_db,
                    "method": label,
                    "n_trials": suite_trials,
                    "mean_mse_576_lin": m["mean_mse_576_lin"],
                    "mean_nmse_576_db": m["mean_nmse_576_db"],
                    "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                    "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                    "mean_evm_pct": m["mean_evm_pct"],
                }
                if args.run_bler:
                    row["bler_pct"] = m["bler_pct"]
                sweep1_rows.append(row)

    _write_csv(output_dir / "sweep_vs_snr.csv", sweep1_rows, list(sweep1_rows[0].keys()))

    # --- Sweep 2: MSE / NMSE vs Delay Spread ---
    ds_list = [50.0, 300.0] if args.fast_smoke else [30.0, 50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 500.0]
    snr_s2 = [-5.0, 0.0, 10.0]
    spd_s2 = 30.0
    doppler_s2 = speed_mps_to_doppler_hz(kmh_to_mps(spd_s2), gen.config.carrier_frequency_hz)

    print(
        f"=== Sweep 2: NMSE vs Delay Spread (2 profiles x {len(ds_list)} DS x {len(snr_s2)} SNRs "
        f"x {sweep_trials} trials) ==="
    )
    sweep2_rows: List[Dict[str, Any]] = []
    for model in ("CDL-C", "CDL-D"):
        for ds_ns in ds_list:
            cov_full = _get_or_build_oracle_cov(
                cov_cache, model, ds_ns, spd_s2, cal_trials, args.seed, args.batch_size, args.device
            )
            params_all = []
            for snr_db in snr_s2:
                for _ in range(sweep_trials):
                    params_all.append(
                        _sample_fixed_operating_params(
                            gen, model, ds_ns, spd_s2, snr_db, realization_counter
                        )
                    )
                    realization_counter += 1
            samples_all = gen.generate_batch(
                params_list=params_all,
                tx_grid_fn=tx_fn,
                batch_size=args.batch_size,
                add_noise=True,
            )
            for s_idx, snr_db in enumerate(snr_s2):
                chunk = samples_all[s_idx * sweep_trials : (s_idx + 1) * sweep_trials]
                agg = _evaluate_sweep_point(
                    chunk, cov_full, args.pilot_mode, args.l_cp, args.k_extra,
                    n_fft, n_cp, fs_hz, run_bler=False,
                )
                for method_key, label in METHODS:
                    m = agg[method_key]
                    sweep2_rows.append(
                        {
                            "channel_model": model,
                            "delay_spread_ns": ds_ns,
                            "ue_speed_kmh": spd_s2,
                            "doppler_hz": doppler_s2,
                            "snr_db": snr_db,
                            "method": label,
                            "n_trials": sweep_trials,
                            "mean_mse_576_lin": m["mean_mse_576_lin"],
                            "mean_nmse_576_db": m["mean_nmse_576_db"],
                            "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                            "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                            "mean_evm_pct": m["mean_evm_pct"],
                        }
                    )

    _write_csv(output_dir / "sweep_vs_delay_spread.csv", sweep2_rows, list(sweep2_rows[0].keys()))

    # --- Sweep 3: MSE / NMSE vs Maximum Doppler Shift ---
    speed_list = [3.0, 120.0] if args.fast_smoke else [0.0, 3.0, 15.0, 30.0, 60.0, 120.0, 150.0, 200.0]
    ds_s3_list = [100.0, 300.0]
    snr_s3 = [-5.0, 0.0, 10.0]

    print(
        f"=== Sweep 3: NMSE vs Max Doppler (CDL-C, {len(ds_s3_list)} DS x {len(speed_list)} speeds "
        f"x {len(snr_s3)} SNRs x {sweep_trials} trials) ==="
    )
    sweep3_rows: List[Dict[str, Any]] = []
    for ds_ns in ds_s3_list:
        for spd_kmh in speed_list:
            cov_full = _get_or_build_oracle_cov(
                cov_cache, "CDL-C", ds_ns, spd_kmh, cal_trials, args.seed, args.batch_size, args.device
            )
            doppler_hz = speed_mps_to_doppler_hz(kmh_to_mps(spd_kmh), gen.config.carrier_frequency_hz)
            params_all = []
            for snr_db in snr_s3:
                for _ in range(sweep_trials):
                    params_all.append(
                        _sample_fixed_operating_params(
                            gen, "CDL-C", ds_ns, spd_kmh, snr_db, realization_counter
                        )
                    )
                    realization_counter += 1
            samples_all = gen.generate_batch(
                params_list=params_all,
                tx_grid_fn=tx_fn,
                batch_size=args.batch_size,
                add_noise=True,
            )
            for s_idx, snr_db in enumerate(snr_s3):
                chunk = samples_all[s_idx * sweep_trials : (s_idx + 1) * sweep_trials]
                agg = _evaluate_sweep_point(
                    chunk, cov_full, args.pilot_mode, args.l_cp, args.k_extra,
                    n_fft, n_cp, fs_hz, run_bler=False,
                )
                for method_key, label in METHODS:
                    m = agg[method_key]
                    sweep3_rows.append(
                        {
                            "channel_model": "CDL-C",
                            "delay_spread_ns": ds_ns,
                            "ue_speed_kmh": spd_kmh,
                            "doppler_hz": doppler_hz,
                            "snr_db": snr_db,
                            "method": label,
                            "n_trials": sweep_trials,
                            "mean_mse_576_lin": m["mean_mse_576_lin"],
                            "mean_nmse_576_db": m["mean_nmse_576_db"],
                            "lin_mean_nmse_576_db": m["lin_mean_nmse_576_db"],
                            "delta_vs_oracle_db": m["delta_vs_oracle_db"],
                            "mean_evm_pct": m["mean_evm_pct"],
                        }
                    )

    _write_csv(output_dir / "sweep_vs_doppler.csv", sweep3_rows, list(sweep3_rows[0].keys()))
    return sweep1_rows, sweep2_rows, sweep3_rows


# ---------------------------------------------------------------------------
# Part 4: Publication-Quality Plots
# ---------------------------------------------------------------------------


def plot_test_split_overview(
    output_dir: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    breakdowns: Mapping[str, Any],
) -> Path:
    """Create 3-panel Test Split overview figure."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=200)

    # Panel 1: SNR-bin NMSE curves
    ax = axes[0]
    snr_bins = list(breakdowns["by_snr_db"].keys())
    x_pos = np.arange(len(snr_bins))
    for method_key, label in METHODS:
        vals = [
            breakdowns["by_snr_db"][b]["methods"][method_key]["mean_nmse_576_db"]
            for b in snr_bins
        ]
        ax.plot(
            x_pos,
            vals,
            color=METHOD_COLORS[method_key],
            marker=METHOD_MARKERS[method_key],
            linewidth=2.0,
            label=label,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(snr_bins, rotation=20, fontsize=8)
    ax.set_xlabel("SNR Bin [dB]")
    ax.set_ylabel("Mean NMSE (576 RE) [dB]")
    ax.set_title("Test Split: NMSE vs SNR Bin")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    # Panel 2: Early vs Late STO comparison bar chart
    ax = axes[1]
    sto_bins = list(breakdowns["by_sto_sign"].keys())
    x_sto = np.arange(len(sto_bins))
    n_methods = len(METHODS)
    width = 0.76 / max(n_methods, 1)
    for idx, (method_key, label) in enumerate(METHODS):
        vals = [
            breakdowns["by_sto_sign"][b]["methods"][method_key]["mean_nmse_576_db"]
            for b in sto_bins
        ]
        ax.bar(
            x_sto + (idx - 0.5 * (n_methods - 1)) * width,
            vals,
            width=width,
            color=METHOD_COLORS[method_key],
            label=label,
        )
    ax.set_xticks(x_sto)
    ax.set_xticklabels(sto_bins, fontsize=9)
    ax.set_ylabel("Mean NMSE (576 RE) [dB]")
    ax.set_title("Test Split: Early vs Late STO")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    # Panel 3: MFLOPs (log x-axis) vs Mean NMSE Pareto chart
    ax = axes[2]
    for row in summary_rows:
        mk = row["method_key"]
        ax.scatter(
            row["mflops_576"],
            row["mean_nmse_576_db"],
            color=METHOD_COLORS[mk],
            marker=METHOD_MARKERS[mk],
            s=110,
            zorder=4,
            label=row["method"],
        )
        ax.annotate(
            f"{row['mean_nmse_576_db']:.2f} dB",
            (row["mflops_576"], row["mean_nmse_576_db"]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Analytical Complexity [MFLOPs / SSB, 576 RE]")
    ax.set_ylabel("Mean NMSE (576 RE) [dB]")
    ax.set_title("Accuracy vs Complexity Pareto")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = output_dir / "plot_test_split_overview.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_sweep_vs_snr(output_dir: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Create 3-panel NMSE vs SNR figure for CDL-C 300 ns, CDL-C 100 ns, CDL-D 100 ns."""
    panels = [("CDL-C", 300.0), ("CDL-C", 100.0), ("CDL-D", 100.0)]
    speed_styles = {
        3.0: ("-", "3 km/h"),
        30.0: ("--", "30 km/h"),
        120.0: (":", "120 km/h"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=200, sharey=True)
    for ax, (model, ds_ns) in zip(axes, panels):
        for method_key, label in METHODS:
            for spd_kmh, (ls, spd_lbl) in speed_styles.items():
                sub = [
                    r
                    for r in rows
                    if r["channel_model"] == model
                    and float(r["delay_spread_ns"]) == ds_ns
                    and float(r["ue_speed_kmh"]) == spd_kmh
                    and r["method"] == label
                ]
                if not sub:
                    continue
                sub.sort(key=lambda r: float(r["snr_db"]))
                xs = [float(r["snr_db"]) for r in sub]
                ys = [float(r["mean_nmse_576_db"]) for r in sub]
                ax.plot(
                    xs,
                    ys,
                    color=METHOD_COLORS[method_key],
                    linestyle=ls,
                    linewidth=1.8,
                    marker=METHOD_MARKERS[method_key] if spd_kmh == 3.0 else None,
                    markersize=4,
                    markevery=3,
                    label=f"{label} ({spd_lbl})",
                )
        ax.set_title(f"{model}, DS = {int(ds_ns)} ns")
        ax.set_xlabel("SNR [dB]")
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Mean NMSE (576 RE) [dB]")
    axes[0].legend(fontsize=7, ncol=1, loc="lower left")

    fig.tight_layout()
    out_path = output_dir / "plot_mse_vs_snr.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _format_snr_label(snr_db: float) -> str:
    """Format SNR value concisely for plot titles (e.g., '-5 dB', '0 dB', '+10 dB')."""
    if abs(snr_db) < 1e-9:
        return "0 dB"
    if float(snr_db).is_integer():
        return f"{int(snr_db):+d} dB"
    return f"{snr_db:+.1f} dB"


def plot_sweep_vs_delay_spread(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    snr_db: float = 0.0,
) -> Path:
    """Create 2-panel NMSE vs Delay Spread figure at one fixed SNR (CDL-C left, CDL-D right)."""
    snr_lbl = _format_snr_label(float(snr_db))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200, sharey=True)
    for ax, model in zip(axes, ("CDL-C", "CDL-D")):
        for method_key, label in METHODS:
            sub = [
                r
                for r in rows
                if r["channel_model"] == model
                and math.isclose(float(r["snr_db"]), float(snr_db), abs_tol=1e-6)
                and r["method"] == label
            ]
            if not sub:
                continue
            sub.sort(key=lambda r: float(r["delay_spread_ns"]))
            xs = [float(r["delay_spread_ns"]) for r in sub]
            ys = [float(r["mean_nmse_576_db"]) for r in sub]
            ax.plot(
                xs,
                ys,
                color=METHOD_COLORS[method_key],
                linestyle="-",
                marker=METHOD_MARKERS[method_key],
                markersize=5.5,
                linewidth=2.0,
                label=label,
            )
        ax.set_title(f"{model} (UE Speed = 30 km/h, SNR = {snr_lbl})")
        ax.set_xlabel("RMS Delay Spread [ns]")
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Mean NMSE (576 RE) [dB]")
    axes[0].legend(fontsize=8.5, loc="center right")

    fig.tight_layout()
    out_path = output_dir / "plot_mse_vs_delay_spread.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_sweep_vs_doppler(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    snr_db: float = 0.0,
) -> Path:
    """Create 2-panel NMSE vs Max Doppler Shift figure at one fixed SNR."""
    snr_lbl = _format_snr_label(float(snr_db))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200, sharey=True)
    for ax, ds_ns in zip(axes, (100.0, 300.0)):
        for method_key, label in METHODS:
            sub = [
                r
                for r in rows
                if math.isclose(float(r["delay_spread_ns"]), ds_ns, abs_tol=1e-6)
                and math.isclose(float(r["snr_db"]), float(snr_db), abs_tol=1e-6)
                and r["method"] == label
            ]
            if not sub:
                continue
            sub.sort(key=lambda r: float(r["doppler_hz"]))
            xs = [float(r["doppler_hz"]) for r in sub]
            ys = [float(r["mean_nmse_576_db"]) for r in sub]
            ax.plot(
                xs,
                ys,
                color=METHOD_COLORS[method_key],
                linestyle="-",
                marker=METHOD_MARKERS[method_key],
                markersize=5.5,
                linewidth=2.0,
                label=label,
            )
        ax.set_title(f"CDL-C, DS = {int(ds_ns)} ns (SNR = {snr_lbl})")
        ax.set_xlabel("Maximum Doppler Shift $f_d$ [Hz]")
        ax.grid(True, linestyle="--", alpha=0.4)

        # Secondary top x-axis showing UE Speed [km/h] at 3.5 GHz.
        secax = ax.secondary_xaxis(
            "top",
            functions=(
                lambda fd: fd * (SPEED_OF_LIGHT_MPS / 3.5e9) * 3.6,
                lambda kmh: (kmh / 3.6) * (3.5e9 / SPEED_OF_LIGHT_MPS),
            ),
        )
        secax.set_xlabel("UE Speed [km/h]")

    axes[0].set_ylabel("Mean NMSE (576 RE) [dB]")
    axes[0].legend(fontsize=8.5, loc="center right")

    fig.tight_layout()
    out_path = output_dir / "plot_mse_vs_doppler.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# CLI & Main
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="3GPP 3.5 GHz classical channel estimation verification and sweeps."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5",
        help="Path to 3GPP 3.5 GHz HDF5 dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/baselines_3gpp_3p5g",
        help="Directory to write CSV, JSON, and PNG outputs.",
    )
    parser.add_argument(
        "--pilot-mode",
        type=str,
        default="dmrs_only",
        choices=("dmrs_only", "dmrs_sss", "dmrs_pss_sss"),
        help="Pilot RE configuration.",
    )
    parser.add_argument("--l-cp", type=int, default=17, help="DFT-CE causal CP taps L.")
    parser.add_argument("--k-extra", type=int, default=4, help="DFT-CE two-sided margin K.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--suite-trials",
        type=int,
        default=40,
        help="Independent TD realizations per (scenario, SNR) point in Sweep 1.",
    )
    parser.add_argument(
        "--sweep-trials",
        type=int,
        default=80,
        help="Independent TD realizations per point in Sweeps 2 & 3.",
    )
    parser.add_argument(
        "--cal-trials",
        type=int,
        default=300,
        help="Disjoint-seed calibration trials per point for Genie-Aligned Empirical Oracle.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Sionna GPU/CPU batch size.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda:0').")
    parser.add_argument(
        "--run-bler",
        action="store_true",
        help="Also run Polar SCL PBCH BLER decoding (slower; default OFF).",
    )
    parser.add_argument(
        "--skip-sweeps",
        action="store_true",
        help="Skip Part B parametric sweeps (run FLOPs + Test Split only).",
    )
    parser.add_argument(
        "--plot-snr",
        type=float,
        default=0.0,
        help="Single fixed SNR [dB] plotted in Delay Spread & Doppler comparison figures (default: 0.0).",
    )
    parser.add_argument(
        "--replot-only",
        action="store_true",
        help="Regenerate figures from existing CSV/JSON files in --output-dir without re-running simulations.",
    )
    parser.add_argument(
        "--fast-smoke",
        action="store_true",
        help="Run tiny counts (20 test samples, 5 trials/point, 20 cal trials) for fast verification.",
    )
    return parser.parse_args(argv)


def _read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Entry point for 3GPP 3.5 GHz classical baseline verification."""
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.replot_only:
        summary_path = output_dir / "summary.json"
        if summary_path.exists():
            with summary_path.open("r", encoding="utf-8") as f:
                summary_data = json.load(f)
            plot_test_split_overview(
                output_dir,
                summary_data["test_split_summary"],
                summary_data["test_split_breakdowns"],
            )
        ds_csv = output_dir / "sweep_vs_delay_spread.csv"
        dop_csv = output_dir / "sweep_vs_doppler.csv"
        snr_csv = output_dir / "sweep_vs_snr.csv"
        if snr_csv.exists():
            plot_sweep_vs_snr(output_dir, _read_csv_rows(snr_csv))
        if ds_csv.exists():
            plot_sweep_vs_delay_spread(
                output_dir, _read_csv_rows(ds_csv), snr_db=args.plot_snr
            )
        if dop_csv.exists():
            plot_sweep_vs_doppler(
                output_dir, _read_csv_rows(dop_csv), snr_db=args.plot_snr
            )
        print(
            f"Replotted figures in {output_dir} using fixed plot SNR = {_format_snr_label(args.plot_snr)}."
        )
        return

    flops_rows, method_mflops = compute_flops_table(
        pilot_mode=args.pilot_mode,
        l_cp=args.l_cp,
        k_extra=args.k_extra,
        output_dir=output_dir,
    )

    test_summary, test_breakdowns = evaluate_test_split(
        dataset_path=Path(args.dataset),
        output_dir=output_dir,
        pilot_mode=args.pilot_mode,
        l_cp=args.l_cp,
        k_extra=args.k_extra,
        method_mflops=method_mflops,
        run_bler=args.run_bler,
        fast_smoke=args.fast_smoke,
    )

    artifacts: Dict[str, str] = {
        "flops_comparison_csv": str(output_dir / "flops_comparison.csv"),
        "test_split_summary_csv": str(output_dir / "test_split_summary.csv"),
        "test_split_breakdowns_json": str(output_dir / "test_split_breakdowns.json"),
        "plot_test_split_overview_png": str(
            plot_test_split_overview(output_dir, test_summary, test_breakdowns)
        ),
    }

    if not args.skip_sweeps:
        s1_rows, s2_rows, s3_rows = run_parametric_sweeps(args, output_dir)
        artifacts.update(
            {
                "sweep_vs_snr_csv": str(output_dir / "sweep_vs_snr.csv"),
                "sweep_vs_delay_spread_csv": str(output_dir / "sweep_vs_delay_spread.csv"),
                "sweep_vs_doppler_csv": str(output_dir / "sweep_vs_doppler.csv"),
                "plot_mse_vs_snr_png": str(plot_sweep_vs_snr(output_dir, s1_rows)),
                "plot_mse_vs_delay_spread_png": str(
                    plot_sweep_vs_delay_spread(output_dir, s2_rows, snr_db=args.plot_snr)
                ),
                "plot_mse_vs_doppler_png": str(
                    plot_sweep_vs_doppler(output_dir, s3_rows, snr_db=args.plot_snr)
                ),
            }
        )

    summary = {
        "config": {
            "dataset": str(args.dataset),
            "output_dir": str(output_dir),
            "pilot_mode": args.pilot_mode,
            "l_cp": args.l_cp,
            "k_extra": args.k_extra,
            "seed": args.seed,
            "suite_trials": 5 if args.fast_smoke else args.suite_trials,
            "sweep_trials": 5 if args.fast_smoke else args.sweep_trials,
            "cal_trials": 20 if args.fast_smoke else args.cal_trials,
            "batch_size": args.batch_size,
            "device": args.device,
            "run_bler": bool(args.run_bler),
            "skip_sweeps": bool(args.skip_sweeps),
            "fast_smoke": bool(args.fast_smoke),
        },
        "flops_table": flops_rows,
        "test_split_summary": test_summary,
        "test_split_breakdowns": test_breakdowns,
        "artifacts": artifacts,
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved consolidated summary to: {summary_path}")


if __name__ == "__main__":
    main()
