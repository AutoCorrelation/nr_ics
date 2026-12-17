"""Unit and end-to-end smoke tests for the 271-RE CDL-C/D benchmark pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
import pytest
import torch

from scripts.run_fair_271re_cdl_benchmark import (
    _build_model_from_cfg_271,
    main as benchmark_main,
    run_benchmark,
)
from scripts.run_fair_398re_tdl_benchmark import (
    _model_forward_576,
    _reshape_input_for_model,
)
from scripts.run_one_layer_mlp_benchmark import load_raw_split
from src.models.factory import count_parameters
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS, build_ssb_grid

_CONFIG_PATH = Path("configs/benchmark_fair_271re_cdl.json")


def _load_cfg() -> Dict[str, Any]:
    return json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))


def test_config_exact_five_models_and_protocol() -> None:
    """Verify configs/benchmark_fair_271re_cdl.json matches the 5-model 271-RE protocol."""
    cfg = _load_cfg()
    assert cfg["pilot_mode"] == "dmrs_sss"
    assert cfg["num_pilots"] == 271
    assert cfg["input_mode"] == "ls_interp_pci"
    assert cfg["norm_mode"] == "rms_only"
    assert cfg["training"]["seed"] == 42

    models = cfg["models"]
    assert len(models) == 5

    families = [m["model_family"] for m in models]
    assert "reesnet" not in families

    method_keys = [m["method_key"] for m in models]
    assert method_keys == [
        "olp_271_ls_interp_pci_linear",
        "olp_271_ls_interp_pci_mlp1_lrelu",
        "yednn_271_pci_drop01_lrelu",
        "mlpmixer_271_pci",
        "vit_blind_271_pci",
    ]
    assert all("drop00" not in k for k in method_keys)

    # Verify LeakyReLU 0.01 on MLP1 and YeDNN (drop=0.1)
    mlp1 = models[1]
    assert mlp1["activation"] == "leaky_relu"
    assert mlp1["negative_slope"] == pytest.approx(0.01)

    yednn = models[2]
    assert yednn["model_kwargs"]["dropout"] == pytest.approx(0.1)
    assert yednn["model_kwargs"]["activation"] == "leaky_relu"
    assert yednn["model_kwargs"]["negative_slope"] == pytest.approx(0.01)


def test_all_five_models_instantiate_and_unbounded_outputs() -> None:
    """Verify all 5 models instantiate from config with expected params and signed outputs."""
    cfg = _load_cfg()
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
        model = _build_model_from_cfg_271(m_cfg)
        model.eval()
        assert count_parameters(model) == expected_params[mk]

        x_in = _reshape_input_for_model(x_flat, m_cfg)
        with torch.no_grad():
            out = _model_forward_576(model, x_in, pci_b, m_cfg)
        assert out.shape == (4, 2, 576, 1)
        assert torch.isfinite(out).all()
        assert float(out.min().item()) < 0.0
        assert float(out.max().item()) > 0.0


def _create_synthetic_cdl_h5(path: Path, n_per_split: int = 8) -> None:
    """Create a minimal rf_impairments_baked=True HDF5 with CDL-C and CDL-D splits."""
    rng = np.random.default_rng(42)
    splits_list: List[str] = (
        ["train"] * n_per_split + ["val"] * n_per_split + ["test"] * n_per_split
    )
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
    model_list: List[str] = []
    rid_arr = np.arange(n_total, dtype=np.int64)

    k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
    snr_grid = np.linspace(-10.0, 8.0, n_per_split)

    for idx in range(n_total):
        prof = "CDL-C" if (idx % 2 == 0) else "CDL-D"
        model_list.append(prof)
        pci = int(idx % 16)
        ssb_idx = int(idx % 4)
        pci_arr[idx] = pci
        ssb_arr[idx] = ssb_idx

        snr_db = float(snr_grid[idx % n_per_split])
        snr_arr[idx] = snr_db
        nv = float(10.0 ** (-snr_db / 10.0))
        nv_arr[idx] = nv
        ds_arr[idx] = 60.0 if prof == "CDL-C" else 180.0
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


def test_end_to_end_smoke_and_plots_only(tmp_path: Path) -> None:
    """Run 2-epoch synthetic CDL-C/D benchmark end-to-end and verify --plots-only."""
    h5_path = tmp_path / "synth_cdl_cd.h5"
    _create_synthetic_cdl_h5(h5_path, n_per_split=8)

    raw_val = load_raw_split(h5_path, "val", max_samples=16)
    raw_test = load_raw_split(h5_path, "test", max_samples=16)
    assert set(raw_val["realization_ids"].tolist()).isdisjoint(
        set(raw_test["realization_ids"].tolist())
    )

    cfg = _load_cfg()
    out_dir = tmp_path / "out_full"
    smoke_dir = tmp_path / "out_smoke"
    cfg["dataset_path"] = str(h5_path)
    cfg["output_dir"] = str(out_dir)
    cfg["smoke_output_dir"] = str(smoke_dir)
    cfg["training"]["batch_size"] = 4

    cfg_path = tmp_path / "bench_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    run_benchmark(
        cfg,
        device=torch.device("cpu"),
        epochs=2,
        max_samples=16,
        resume=False,
        fast_smoke=True,
    )

    expected_pngs = [
        "plot_training_curves_fair_271re_cdl.png",
        "plot_271re_cdl_nmse_bars.png",
        "plot_271re_cdl_snr_nmse_curves.png",
        "plot_complexity_vs_nmse_pareto.png",
        "plot_cdl_channel_breakdowns.png",
    ]
    for fname in ["summary.json", "benchmark_report.md", "complexity.csv", "test_split_summary.csv", "test_breakdowns.json"] + expected_pngs:
        assert (smoke_dir / fname).is_file(), f"Missing {fname}"

    for m_cfg in cfg["models"]:
        ckpt_path = smoke_dir / m_cfg["run_name"] / "best.pt"
        assert ckpt_path.is_file()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert "model_cfg" in ckpt
        rebuilt = _build_model_from_cfg_271(ckpt["model_cfg"])
        rebuilt.load_state_dict(ckpt["model_state_dict"])

    summary = json.loads((smoke_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["pilot_mode"] == "dmrs_sss"
    assert summary["n_models_trained"] == 5
    method_keys = {r["method_key"] for r in summary["test_split_summary"]}
    assert "ls_interp_271" in method_keys
    assert "ideal_lmmse_271" in method_keys
    assert len(method_keys) == 7

    # Verify --plots-only regenerates PNGs cleanly
    for png in expected_pngs:
        (smoke_dir / png).unlink()
        assert not (smoke_dir / png).exists()

    benchmark_main(["--config", str(cfg_path), "--fast-smoke", "--plots-only"])
    for png in expected_pngs:
        assert (smoke_dir / png).is_file(), f"--plots-only failed to regenerate {png}"
