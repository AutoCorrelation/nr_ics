"""Extended unit tests for scripts/eval_bler_waterfall_271re_cdl.py."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_bler_waterfall_271re_cdl import (
    _parallel_decode_grids,
    _try_load_cached_test_split,
    get_waterfall_scenarios,
    parse_args,
    plot_bler_waterfalls,
    resolve_channel_family,
    write_bler_report,
)
from src.eval.metrics import decode_pbch_batch_with_ce


def test_cli_new_flags_and_resolve_channel_family() -> None:
    """Verify --channel-family and --test-split-from defaults and auto-detection."""
    args_default = parse_args([])
    assert args_default.channel_family == "auto"
    assert args_default.test_split_from is None

    args_custom = parse_args(["--channel-family", "tdl", "--test-split-from", "results/cached"])
    assert args_custom.channel_family == "tdl"
    assert args_custom.test_split_from == "results/cached"

    assert resolve_channel_family("auto", {"experiment_name": "fair_271re_cdl_benchmark"}) == "cdl"
    assert resolve_channel_family("auto", {"id_test_dataset_path": "x.h5", "experiment_name": "foo"}) == "tdl"
    assert resolve_channel_family("auto", {"experiment_name": "fair_271re_TDL_benchmark"}) == "tdl"
    assert resolve_channel_family("cdl", {"id_test_dataset_path": "x.h5"}) == "cdl"
    assert resolve_channel_family("tdl", {"experiment_name": "cdl"}) == "tdl"


def test_get_waterfall_scenarios_cdl_and_tdl() -> None:
    """Verify 6 CDL and 6 TDL scenarios including 3 km/h pedestrian profiles."""
    cdl_full = get_waterfall_scenarios("cdl", fast_smoke=False)
    assert cdl_full == [
        ("CDL-C_DS100ns_3kmh", "CDL-C", 100.0, 3.0),
        ("CDL-D_DS100ns_3kmh", "CDL-D", 100.0, 3.0),
        ("CDL-C_DS100ns_30kmh", "CDL-C", 100.0, 30.0),
        ("CDL-D_DS100ns_30kmh", "CDL-D", 100.0, 30.0),
        ("CDL-C_DS300ns_120kmh", "CDL-C", 300.0, 120.0),
        ("CDL-D_DS300ns_120kmh", "CDL-D", 300.0, 120.0),
    ]

    tdl_full = get_waterfall_scenarios("tdl", fast_smoke=False)
    assert tdl_full == [
        ("TDL-C_DS100ns_3kmh", "TDL-C", 100.0, 3.0),
        ("TDL-A_DS100ns_3kmh", "TDL-A", 100.0, 3.0),
        ("TDL-C_DS100ns_30kmh", "TDL-C", 100.0, 30.0),
        ("TDL-A_DS100ns_30kmh", "TDL-A", 100.0, 30.0),
        ("TDL-E_DS300ns_120kmh", "TDL-E", 300.0, 120.0),
        ("TDL-A_DS300ns_120kmh", "TDL-A", 300.0, 120.0),
    ]

    assert len(get_waterfall_scenarios("cdl", fast_smoke=True)) == 1
    assert len(get_waterfall_scenarios("tdl", fast_smoke=True)) == 1


def test_parallel_decode_grids_bit_exact_parity() -> None:
    """Multi-process _parallel_decode_grids (>=512 grids) matches decode_pbch_batch_with_ce exactly."""
    rng = np.random.default_rng(42)
    n = 520
    rx_grids = (rng.standard_normal((n, 240, 4)) + 1j * rng.standard_normal((n, 240, 4))).astype(np.complex64)
    h_est_grids = (rng.standard_normal((n, 240, 4)) + 1j * rng.standard_normal((n, 240, 4))).astype(np.complex64)
    pcis = rng.integers(0, 1008, size=n, dtype=np.int64).tolist()
    ssb_indices = rng.integers(0, 8, size=n, dtype=np.int64).tolist()
    noise_vars = rng.uniform(0.05, 0.5, size=n).tolist()

    ref_bler, ref_evm = decode_pbch_batch_with_ce(
        rx_grids,
        h_est_grids,
        pcis,
        ssb_indices,
        noise_vars,
        list_size=8,
        batch_size=512,
    )
    par_bler, par_evm = _parallel_decode_grids(
        rx_grids,
        h_est_grids,
        pcis,
        ssb_indices,
        noise_vars,
        list_size=8,
        num_workers=2,
    )

    np.testing.assert_array_equal(par_bler, ref_bler.astype(np.float64))
    np.testing.assert_array_equal(par_evm, ref_evm.astype(np.float64))


def test_try_load_cached_test_split(tmp_path: Path) -> None:
    """Cached test split CSVs are loaded and copied when all methods are present."""
    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "out"
    cache_dir.mkdir()
    out_dir.mkdir()

    fieldnames = [
        "snr_bin",
        "snr_mid_db",
        "method_key",
        "method",
        "n_samples",
        "bler_pct",
        "bler_rate",
        "mean_nmse_576_db",
        "mean_evm_pct",
    ]
    rows = [
        {
            "snr_bin": "[-11,-9)",
            "snr_mid_db": -10.0,
            "method_key": "ls_interp_271",
            "method": "LS",
            "n_samples": 100,
            "bler_pct": 50.0,
            "bler_rate": 0.5,
            "mean_nmse_576_db": -8.0,
            "mean_evm_pct": 30.0,
        },
        {
            "snr_bin": "[-11,-9)",
            "snr_mid_db": -10.0,
            "method_key": "ideal_lmmse_271",
            "method": "LMMSE",
            "n_samples": 100,
            "bler_pct": 10.0,
            "bler_rate": 0.1,
            "mean_nmse_576_db": -15.0,
            "mean_evm_pct": 18.0,
        },
    ]
    for name in ("test_split_bler_1db.csv", "test_split_bler_2db.csv"):
        with (cache_dir / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    hit = _try_load_cached_test_split(cache_dir, out_dir, ["ls_interp_271", "ideal_lmmse_271"])
    assert hit is not None
    r1, r2, n_samp = hit
    assert len(r1) == 2 and len(r2) == 2
    assert n_samp == 100
    assert (out_dir / "test_split_bler_1db.csv").is_file()
    assert (out_dir / "test_split_bler_2db.csv").is_file()

    miss = _try_load_cached_test_split(cache_dir, out_dir, ["ls_interp_271", "missing_method"])
    assert miss is None


def test_plot_and_report_6_scenarios_cdl_and_tdl(tmp_path: Path) -> None:
    """Verify 2x4 controlled plot, Test_ID vs Test_OOD plot, and extended report tables."""
    method_labels = {
        "ls_interp_271": "LS + 1D Interp (271-RE)",
        "ideal_lmmse_271": "Ideal LMMSE (True R_HH, N_0)",
    }
    snrs = [-10.0, -9.0, -8.0, -7.0, -6.0, -5.0]
    bin_rows: List[Dict[str, Any]] = [
        {
            "snr_bin": "[-11,-9)",
            "snr_mid_db": -10.0,
            "method_key": mk,
            "method": lbl,
            "n_samples": 50,
            "bler_pct": 40.0 if mk == "ls_interp_271" else 10.0,
            "bler_rate": 0.4 if mk == "ls_interp_271" else 0.1,
            "mean_nmse_576_db": -10.0,
            "mean_evm_pct": 25.0,
        }
        for mk, lbl in method_labels.items()
    ]

    # CDL 6-scenario plot & report
    cdl_dir = tmp_path / "cdl"
    cdl_dir.mkdir()
    cdl_sweep = [
        {
            "scenario": sc_name,
            "snr_db": s,
            "method_key": mk,
            "method": lbl,
            "bler_rate": 0.2,
            "bler_pct": 20.0,
        }
        for sc_name, _, _, _ in get_waterfall_scenarios("cdl", fast_smoke=False)
        for s in snrs
        for mk, lbl in method_labels.items()
    ]
    cdl_arts = plot_bler_waterfalls(
        cdl_dir,
        bin_rows,
        cdl_sweep,
        method_labels=method_labels,
        n_test_samples=50,
        trials_per_pt=500,
        channel_family="cdl",
    )
    assert Path(cdl_arts["bler_waterfall_test_split_png"]).is_file()
    assert Path(cdl_arts["bler_waterfall_controlled_png"]).is_file()
    cdl_rep = write_bler_report(
        cdl_dir,
        bin_rows,
        cdl_sweep,
        method_labels=method_labels,
        channel_family="cdl",
    ).read_text(encoding="utf-8")
    assert "CDL-C_DS100ns_3kmh" in cdl_rep
    assert "CDL-D_DS300ns_120kmh" in cdl_rep
    assert "-10 dB" in cdl_rep and "-5 dB" in cdl_rep

    # TDL 6-scenario + Test_ID/Test_OOD plot & report
    tdl_dir = tmp_path / "tdl"
    tdl_dir.mkdir()
    tdl_sweep = [
        {
            "scenario": sc_name,
            "snr_db": s,
            "method_key": mk,
            "method": lbl,
            "bler_rate": 0.2,
            "bler_pct": 20.0,
        }
        for sc_name, _, _, _ in get_waterfall_scenarios("tdl", fast_smoke=False)
        for s in snrs
        for mk, lbl in method_labels.items()
    ]
    tdl_arts = plot_bler_waterfalls(
        tdl_dir,
        None,
        tdl_sweep,
        method_labels=method_labels,
        trials_per_pt=500,
        channel_family="tdl",
        rows_id_2db=bin_rows,
        rows_ood_2db=bin_rows,
        n_id_samples=50,
        n_ood_samples=50,
    )
    assert Path(tdl_arts["plot_bler_test_id_vs_ood_png"]).is_file()
    assert Path(tdl_arts["bler_waterfall_controlled_png"]).is_file()
    tdl_rep = write_bler_report(
        tdl_dir,
        None,
        tdl_sweep,
        method_labels=method_labels,
        channel_family="tdl",
        rows_id_2db=bin_rows,
        rows_ood_2db=bin_rows,
    ).read_text(encoding="utf-8")
    assert "Test_ID (TDL-BCD)" in tdl_rep
    assert "Test_OOD (TDL-AE)" in tdl_rep
    assert "TDL-C_DS100ns_3kmh" in tdl_rep
    assert "TDL-E_DS300ns_120kmh" in tdl_rep
