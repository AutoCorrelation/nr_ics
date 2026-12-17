"""Unit and end-to-end smoke tests for the 271-RE TDL benchmark pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import h5py
import numpy as np
import pytest
import torch

from scripts.eval_nrdump_271re_cdl import build_nrdump_271_dl_estimator
from scripts.run_fair_398re_tdl_benchmark import (
    _build_model_from_cfg,
    _model_forward_576,
    _reshape_input_for_model,
    main as benchmark_main,
    run_benchmark,
)
from scripts.run_one_layer_mlp_benchmark import load_raw_split
from src.models.factory import count_parameters
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS, build_ssb_grid

_TDL_CONFIG_PATH = Path("configs/benchmark_fair_271re_tdl.json")
_CDL_CONFIG_PATH = Path("configs/benchmark_fair_271re_cdl.json")


def _load_tdl_cfg() -> Dict[str, Any]:
    return json.loads(_TDL_CONFIG_PATH.read_text(encoding="utf-8"))


def _load_cdl_cfg() -> Dict[str, Any]:
    return json.loads(_CDL_CONFIG_PATH.read_text(encoding="utf-8"))


def test_config_symmetry_with_cdl_and_tdl_paths() -> None:
    """Verify configs/benchmark_fair_271re_tdl.json matches CDL 271-RE models and TDL paths."""
    tdl_cfg = _load_tdl_cfg()
    cdl_cfg = _load_cdl_cfg()

    assert tdl_cfg["experiment_name"] == "fair_271re_tdl_benchmark"
    assert tdl_cfg["dataset_path"] == "results/dataset_tdl_bcd_source_val/dataset_tdl_bcd_source_val.h5"
    assert tdl_cfg["ood_cov_cal_dataset_path"] == "results/dataset_tdl_bcd_source_val/dataset_tdl_ae_cov_cal.h5"
    assert tdl_cfg["id_test_dataset_path"] == "results/dataset_tdl_bcd_ae/dataset_tdl_bcd_id_test.h5"
    assert tdl_cfg["output_dir"] == "results/run_21_fair_271re_tdl"
    assert tdl_cfg["smoke_output_dir"] == "results/run_21_fair_271re_tdl_smoke"

    for key in ("pilot_tier", "pilot_mode", "num_pilots", "input_mode", "norm_mode", "loss", "training", "baselines", "models"):
        assert tdl_cfg[key] == cdl_cfg[key], f"Mismatch in {key}"


def test_build_model_from_cfg_leaky_relu_and_unbounded_outputs() -> None:
    """Verify _build_model_from_cfg builds LeakyReLU(0.01) for MLP1/YeDNN with signed outputs."""
    cfg = _load_tdl_cfg()
    expected_params = {
        "olp_271_ls_interp_pci_linear": 2217600,
        "olp_271_ls_interp_pci_mlp1_lrelu": 1576576,
        "yednn_271_pci_drop01_lrelu": 1350190,
        "mlpmixer_271_pci": 60392,
        "vit_blind_271_pci": 155160,
    }

    torch.manual_seed(42)
    x_flat = torch.randn(4, 1924, dtype=torch.float32)
    pci_b = torch.tensor([0, 1, 2, 3], dtype=torch.int64)

    for m_cfg in cfg["models"]:
        mk = m_cfg["method_key"]
        model = _build_model_from_cfg(m_cfg)
        model.eval()
        assert count_parameters(model) == expected_params[mk]

        if mk in ("olp_271_ls_interp_pci_mlp1_lrelu", "yednn_271_pci_drop01_lrelu"):
            lrelus = [mod for mod in model.modules() if isinstance(mod, torch.nn.LeakyReLU)]
            assert lrelus, f"Expected LeakyReLU module in {mk}"
            assert all(mod.negative_slope == pytest.approx(0.01) for mod in lrelus)

        x_in = _reshape_input_for_model(x_flat, m_cfg)
        with torch.no_grad():
            out = _model_forward_576(model, x_in, pci_b, m_cfg)
        assert out.shape == (4, 2, 576, 1)
        assert torch.isfinite(out).all()
        assert float(out.min().item()) < 0.0
        assert float(out.max().item()) > 0.0


def _create_synthetic_tdl_h5(
    path: Path,
    split_specs: Sequence[tuple[str, Sequence[str], int]],
    *,
    rid_offset: int = 0,
    seed: int = 42,
) -> None:
    """Create a minimal rf_impairments_baked=True HDF5 with specified splits and TDL profiles."""
    rng = np.random.default_rng(seed)
    splits_list: List[str] = []
    model_list: List[str] = []
    for split_name, profiles, count in split_specs:
        for i in range(count):
            splits_list.append(split_name)
            model_list.append(profiles[i % len(profiles)])

    n_total = len(splits_list)
    rx_arr = np.empty((n_total, 1, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex64)
    ht_arr = np.empty((n_total, 1, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex64)
    pci_arr = np.empty((n_total,), dtype=np.int32)
    ssb_arr = np.empty((n_total,), dtype=np.int32)
    snr_arr = np.empty((n_total,), dtype=np.float32)
    nv_arr = np.empty((n_total,), dtype=np.float32)
    ds_arr = np.empty((n_total,), dtype=np.float32)
    dop_arr = np.empty((n_total,), dtype=np.float32)
    cfo_arr = np.zeros((n_total,), dtype=np.float32)
    sto_arr = np.zeros((n_total,), dtype=np.float32)
    rid_arr = np.arange(rid_offset, rid_offset + n_total, dtype=np.int64)

    k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
    snr_grid = np.linspace(-10.0, 8.0, 8)

    for idx in range(n_total):
        prof = model_list[idx]
        pci = int(idx % 16)
        ssb_idx = int(idx % 4)
        pci_arr[idx] = pci
        ssb_arr[idx] = ssb_idx

        snr_db = float(snr_grid[idx % len(snr_grid)])
        snr_arr[idx] = snr_db
        nv = float(10.0 ** (-snr_db / 10.0))
        nv_arr[idx] = nv
        ds_arr[idx] = 60.0 if prof in ("TDL-A", "TDL-B") else 180.0
        dop_arr[idx] = 50.0 if (idx % 4 < 2) else 250.0

        amp = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2.0)
        h_grid = amp * np.exp(-2j * np.pi * k * 30e3 * 80e-9) * np.exp(1j * 0.02 * l)
        tx = build_ssb_grid(pci=pci, i_bar_ssb=ssb_idx)
        noise = np.sqrt(nv / 2.0) * (
            rng.standard_normal(h_grid.shape) + 1j * rng.standard_normal(h_grid.shape)
        )
        ht_arr[idx, 0] = h_grid.astype(np.complex64)
        rx_arr[idx, 0] = (tx * h_grid + noise).astype(np.complex64)

    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as h5f:
        h5f.create_dataset("rx", data=rx_arr, dtype=np.complex64)
        h5f.create_dataset("h_true", data=ht_arr, dtype=np.complex64)
        h5f.create_dataset("pci", data=pci_arr, dtype=np.int32)
        h5f.create_dataset("ssb_index", data=ssb_arr, dtype=np.int32)
        h5f.create_dataset("snr_db", data=snr_arr, dtype=np.float32)
        h5f.create_dataset("nv_true", data=nv_arr, dtype=np.float32)
        h5f.create_dataset("delay_spread_ns", data=ds_arr, dtype=np.float32)
        h5f.create_dataset("doppler_hz", data=dop_arr, dtype=np.float32)
        h5f.create_dataset("cfo_hz", data=cfo_arr, dtype=np.float32)
        h5f.create_dataset("sto_samples", data=sto_arr, dtype=np.float32)
        h5f.create_dataset("channel_model", data=model_list, dtype=str_dtype)
        h5f.create_dataset("realization_id", data=rid_arr, dtype=np.int64)
        h5f.create_dataset("split", data=splits_list, dtype=str_dtype)

        h5f.attrs["rf_impairments_baked"] = True
        h5f.attrs["n_fft"] = 1024
        h5f.attrs["n_cp"] = 72
        h5f.attrs["fs_hz"] = 30.72e6
        h5f.attrs["carrier_frequency_hz"] = 3.5e9


def test_end_to_end_271re_tdl_smoke_and_nrdump_ckpt_compat(tmp_path: Path) -> None:
    """Run 3-epoch synthetic 271-RE TDL benchmark and verify outputs & eval_nrdump_271re_cdl compatibility."""
    main_h5 = tmp_path / "tdl_bcd_source_val.h5"
    ood_cov_h5 = tmp_path / "tdl_ae_cov_cal.h5"
    id_test_h5 = tmp_path / "tdl_bcd_id_test.h5"

    _create_synthetic_tdl_h5(
        main_h5,
        [
            ("train", ["TDL-B", "TDL-C", "TDL-D"], 9),
            ("val", ["TDL-B", "TDL-C", "TDL-D"], 6),
            ("test", ["TDL-A", "TDL-E"], 6),
        ],
        rid_offset=0,
        seed=42,
    )
    _create_synthetic_tdl_h5(
        ood_cov_h5,
        [("train", ["TDL-A", "TDL-E"], 6)],
        rid_offset=1000,
        seed=43,
    )
    _create_synthetic_tdl_h5(
        id_test_h5,
        [("test", ["TDL-B", "TDL-C", "TDL-D"], 6)],
        rid_offset=2000,
        seed=44,
    )

    raw_val = load_raw_split(main_h5, "val", max_samples=16)
    raw_test_ood = load_raw_split(main_h5, "test", max_samples=16)
    raw_test_id = load_raw_split(id_test_h5, "test", max_samples=16)
    assert set(raw_val["realization_ids"].tolist()).isdisjoint(set(raw_test_ood["realization_ids"].tolist()))
    assert set(raw_val["realization_ids"].tolist()).isdisjoint(set(raw_test_id["realization_ids"].tolist()))

    cfg = _load_tdl_cfg()
    out_dir = tmp_path / "out_full"
    smoke_dir = tmp_path / "out_smoke"
    cfg["dataset_path"] = str(main_h5)
    cfg["ood_cov_cal_dataset_path"] = str(ood_cov_h5)
    cfg["id_test_dataset_path"] = str(id_test_h5)
    cfg["output_dir"] = str(out_dir)
    cfg["smoke_output_dir"] = str(smoke_dir)
    cfg["training"]["batch_size"] = 4

    cfg_path = tmp_path / "bench_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    run_benchmark(
        cfg,
        device=torch.device("cpu"),
        epochs=3,
        max_samples=16,
        resume=False,
        fast_smoke=True,
    )

    expected_pngs = [
        "plot_training_curves_fair_271re_tdl.png",
        "plot_tdl_id_vs_ood_nmse.png",
        "plot_tdl_snr_nmse_curves.png",
        "plot_complexity_vs_nmse_pareto.png",
        "plot_tdl_channel_breakdowns.png",
    ]
    expected_files = [
        "summary.json",
        "benchmark_report.md",
        "complexity.csv",
        "test_id_split_summary.csv",
        "test_ood_split_summary.csv",
        "test_id_breakdowns.json",
        "test_ood_breakdowns.json",
    ] + expected_pngs
    for fname in expected_files:
        assert (smoke_dir / fname).is_file(), f"Missing {fname}"

    report_text = (smoke_dir / "benchmark_report.md").read_text(encoding="utf-8")
    assert "271-RE" in report_text

    # Verify best.pt compatibility with eval_nrdump_271re_cdl.py
    sample_rx = raw_test_id["rx_grid"][0]
    sample_meta = {
        "pci": int(raw_test_id["pcis"][0]),
        "ssb_index": int(raw_test_id["ssb_indices"][0]),
    }
    for m_cfg in cfg["models"]:
        ckpt_path = smoke_dir / m_cfg["run_name"] / "best.pt"
        assert ckpt_path.is_file()
        assert (smoke_dir / m_cfg["run_name"] / "training_curve.png").is_file()
        est_fn, est_meta = build_nrdump_271_dl_estimator(ckpt_path, device=torch.device("cpu"))
        assert est_meta["method_key"] == m_cfg["method_key"]
        h_est = est_fn(sample_rx, sample_meta)
        assert h_est.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
        assert np.isfinite(h_est).all()

    summary = json.loads((smoke_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["pilot_mode"] == "dmrs_sss"
    assert summary["n_models_trained"] == 5

    for split_key in ("test_id_split_summary", "test_ood_split_summary"):
        rows = summary[split_key]
        method_keys = {r["method_key"] for r in rows}
        assert "ls_interp_271" in method_keys
        assert "ideal_lmmse_271" in method_keys
        assert len(method_keys) == 7
        assert all("gain_vs_ls_271_db" in r for r in rows)

    # Verify --plots-only regenerates PNGs cleanly
    for png in expected_pngs:
        (smoke_dir / png).unlink()
        assert not (smoke_dir / png).exists()

    benchmark_main(["--config", str(cfg_path), "--fast-smoke", "--plots-only"])
    for png in expected_pngs:
        assert (smoke_dir / png).is_file(), f"--plots-only failed to regenerate {png}"
