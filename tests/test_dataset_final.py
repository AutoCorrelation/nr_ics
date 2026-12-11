"""Tests for dataset_final.h5 generation, mixture sampling, stratified splits, and RF impairments."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from scripts.generate_dataset_final import main as gen_final_main
from scripts.generate_dataset_final import run_sanity_checks
from src.data.channel import (
    SUPPORTED_CHANNEL_MODELS,
    ChannelConfig,
    SionnaSSBChannelGenerator,
    quantize_doppler_adaptive,
)
from src.data.dataset import SSBChannelDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
FINAL_CONFIG_PATH = REPO_ROOT / "configs" / "data_final.json"


def test_data_final_config_parses() -> None:
    """Verify configs/data_final.json parses cleanly and matches sim9Newplan.md."""
    assert FINAL_CONFIG_PATH.is_file(), f"Missing {FINAL_CONFIG_PATH}"
    cfg = ChannelConfig.from_json(FINAL_CONFIG_PATH)
    assert cfg.carrier_frequency_hz == pytest.approx(3.55e9)
    assert cfg.subcarrier_spacing_hz == pytest.approx(30e3)
    assert cfg.num_bursts == 1
    assert cfg.n_fft == 1024
    assert set(cfg.models) == set(SUPPORTED_CHANNEL_MODELS)
    assert cfg.rf_impairments is False
    assert cfg.delay_spread_mixture_ns == (
        (50.0, 150.0, 0.55),
        (150.0, 450.0, 0.35),
        (30.0, 50.0, 0.05),
        (450.0, 1000.0, 0.05),
    )
    assert cfg.doppler_mixture_hz == (
        (0.0, 30.0, 0.45),
        (30.0, 100.0, 0.35),
        (100.0, 200.0, 0.15),
        (200.0, 400.0, 0.05),
    )
    assert cfg.snr_mixture_db == (
        (0.0, 20.0, 0.60),
        (-10.0, 0.0, 0.20),
        (20.0, 25.0, 0.15),
        (-15.0, -10.0, 0.05),
    )
    assert cfg.residual_cfo_hz_range == (-150.0, 150.0)
    assert cfg.residual_sto_samples_range == (-6.0, 6.0)


def test_mixture_sampling_proportions_and_independence() -> None:
    """Verify mixture tier fractions (N=4000) match targets within +/-4% and bounds."""
    base_cfg = ChannelConfig.from_json(FINAL_CONFIG_PATH)
    cfg = replace(base_cfg, device="cpu", seed=20261210)
    gen = SionnaSSBChannelGenerator(config=cfg, seed=20261210)

    n_samples = 4000
    params = [gen.sample_params(realization_id=i) for i in range(n_samples)]
    ds_ns = np.array([p.delay_spread_ns for p in params])
    doppler_hz = np.array([p.doppler_hz for p in params])
    snr_db = np.array([p.snr_db for p in params])
    cfo_hz = np.array([p.cfo_hz for p in params])
    sto_samples = np.array([p.sto_samples for p in params])

    # DS mixture: 55% [50,150], 35% (150,450], 5% [30,50), 5% (450,1000]
    assert np.mean((ds_ns >= 50.0) & (ds_ns <= 150.0)) == pytest.approx(0.55, abs=0.04)
    assert np.mean((ds_ns > 150.0) & (ds_ns <= 450.0)) == pytest.approx(0.35, abs=0.04)
    assert np.mean((ds_ns >= 30.0) & (ds_ns < 50.0)) == pytest.approx(0.05, abs=0.025)
    assert np.mean((ds_ns > 450.0) & (ds_ns <= 1000.0)) == pytest.approx(0.05, abs=0.025)

    # Doppler mixture: 45% [0,30], 35% (30,100], 15% (100,200], 5% (200,400]
    assert np.mean((doppler_hz >= 0.0) & (doppler_hz <= 30.0)) == pytest.approx(0.45, abs=0.04)
    assert np.mean((doppler_hz > 30.0) & (doppler_hz <= 100.0)) == pytest.approx(0.35, abs=0.04)
    assert np.mean((doppler_hz > 100.0) & (doppler_hz <= 200.0)) == pytest.approx(0.15, abs=0.03)
    assert np.mean((doppler_hz > 200.0) & (doppler_hz <= 400.0)) == pytest.approx(0.05, abs=0.025)

    # SNR mixture: 60% [0,20], 20% [-10,0), 15% (20,25], 5% [-15,-10)
    assert np.mean((snr_db >= 0.0) & (snr_db <= 20.0)) == pytest.approx(0.60, abs=0.04)
    assert np.mean((snr_db >= -10.0) & (snr_db < 0.0)) == pytest.approx(0.20, abs=0.035)
    assert np.mean((snr_db > 20.0) & (snr_db <= 25.0)) == pytest.approx(0.15, abs=0.03)
    assert np.mean((snr_db >= -15.0) & (snr_db < -10.0)) == pytest.approx(0.05, abs=0.025)

    # CFO & STO bounds
    assert cfo_hz.min() >= -150.0 and cfo_hz.max() <= 150.0
    assert sto_samples.min() >= -6.0 and sto_samples.max() <= 6.0


def test_quantize_doppler_adaptive() -> None:
    """Verify adaptive Doppler quantization: 0->0, (0,30]->1 Hz, (30,100]->2 Hz, >100->5 Hz."""
    assert quantize_doppler_adaptive(0.0) == 0.0
    assert quantize_doppler_adaptive(12.4) == 12.0
    assert quantize_doppler_adaptive(12.6) == 13.0
    assert quantize_doppler_adaptive(30.0) == 30.0
    assert quantize_doppler_adaptive(31.1) == 32.0
    assert quantize_doppler_adaptive(99.2) == 100.0
    assert quantize_doppler_adaptive(103.0) == 105.0
    assert quantize_doppler_adaptive(388.0) == 390.0


def test_clean_vs_baked_equivalence_and_sanity_checks(tmp_path: Path) -> None:
    """Verify N=100 stratified clean vs baked HDF5 equivalence, guard, and 4 sanity checks."""
    clean_h5 = tmp_path / "clean_final.h5"
    baked_h5 = tmp_path / "baked_final.h5"

    rc_clean = gen_final_main(
        [
            "--out",
            str(clean_h5),
            "--config",
            str(FINAL_CONFIG_PATH),
            "--num-realizations",
            "100",
            "--device",
            "cpu",
            "--batch-size",
            "32",
            "--seed",
            "20261210",
        ]
    )
    assert rc_clean == 0
    assert clean_h5.is_file()

    rc_baked = gen_final_main(
        [
            "--out",
            str(baked_h5),
            "--config",
            str(FINAL_CONFIG_PATH),
            "--num-realizations",
            "100",
            "--device",
            "cpu",
            "--batch-size",
            "32",
            "--seed",
            "20261210",
            "--bake-rf-impairment",
        ]
    )
    assert rc_baked == 0
    assert baked_h5.is_file()

    # Check stratified split counts: 100 samples -> 10 per profile -> 8 train / 1 val / 1 test
    summary = run_sanity_checks(clean_h5)
    assert summary["split_counts"] == {"train": 80, "val": 10, "test": 10}
    for prof in SUPPORTED_CHANNEL_MODELS:
        assert summary["profile_split_counts"][prof] == {
            "total": 10,
            "train": 8,
            "val": 1,
            "test": 1,
        }

    # Check Clean (on-the-fly) vs Baked equivalence
    with (
        SSBChannelDataset(
            clean_h5,
            split=None,
            mode="single_ssb",
            load_in_memory=True,
            apply_rf_impairment=True,
        ) as ds_clean_imp,
        SSBChannelDataset(
            baked_h5,
            split=None,
            mode="single_ssb",
            load_in_memory=True,
            apply_rf_impairment=False,
        ) as ds_baked,
    ):
        for i in range(10):
            item_c = ds_clean_imp[i]
            item_b = ds_baked[i]
            assert torch.allclose(item_c["rx"], item_b["rx"], atol=1e-5, rtol=1e-5)
            assert torch.allclose(item_c["h_true"], item_b["h_true"], atol=1e-5, rtol=1e-5)
            assert item_c["cfo_hz"] == pytest.approx(item_b["cfo_hz"])
            assert item_c["sto_samples"] == pytest.approx(item_b["sto_samples"])

    # Guard against double application on baked HDF5
    with pytest.raises(ValueError, match="rf_impairments_baked=True"):
        SSBChannelDataset(
            baked_h5,
            split=None,
            mode="single_ssb",
            apply_rf_impairment=True,
        )

    with h5py.File(clean_h5, "r") as h5f:
        assert bool(h5f.attrs["rf_impairments_baked"]) is False
        assert bool(h5f.attrs["stratified_by_model"]) is True
