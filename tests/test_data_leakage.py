"""Tests for generalized Sionna 2.2 multi-burst SSB channel generation and zero Data Leakage."""

from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.channel import (
    SUPPORTED_CHANNEL_MODELS,
    ChannelConfig,
    RealizationParams,
    SionnaSSBChannelGenerator,
    doppler_hz_to_speed_mps,
    generate_default_tx_grid,
)
from src.data.dataset import (
    REQUIRED_HDF5_DATASETS,
    SSBChannelDataset,
    assign_splits,
    build_dataset_hdf5,
    split_realization_ids,
    verify_no_data_leakage,
    write_dataset_hdf5,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "data_default.json"


def test_default_json_config_loads() -> None:
    """Verify configs/data_default.json parses cleanly and preserves generalized defaults."""
    assert DEFAULT_CONFIG_PATH.exists(), f"Missing {DEFAULT_CONFIG_PATH}"
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    cfg = ChannelConfig.from_json(DEFAULT_CONFIG_PATH)
    assert cfg.carrier_frequency_hz == pytest.approx(3.5e9)
    assert cfg.subcarrier_spacing_hz == pytest.approx(30e3)
    assert cfg.num_ssb_subcarriers == 240
    assert cfg.num_ssb_symbols == 4
    assert cfg.num_bursts == 2
    assert cfg.t_ssb_ms == pytest.approx(20.0)
    assert cfg.snr_db_range == (-15.0, 25.0)
    assert cfg.delay_spread_ns_range == (30.0, 1000.0)
    assert cfg.doppler_hz_range == (0.0, 100.0)
    assert cfg.pci_range == (0, 1007)
    assert cfg.ssb_index_range == (0, 7)
    assert set(cfg.models) == set(SUPPORTED_CHANNEL_MODELS)
    assert cfg.rf_impairments is False

    split_cfg = raw["split"]
    assert split_cfg["train_ratio"] == pytest.approx(0.8)
    assert split_cfg["val_ratio"] == pytest.approx(0.1)
    assert split_cfg["test_ratio"] == pytest.approx(0.1)
    assert split_cfg["group_by"] == "realization_id"


def test_generalized_parameter_sampling() -> None:
    """Verify wide generalized sampling across SNR, log-uniform DS, Doppler, PCI mod 4, and TDL/CDL."""
    cfg = ChannelConfig.from_json(DEFAULT_CONFIG_PATH)
    gen = SionnaSSBChannelGenerator(config=cfg, seed=1234)
    n_samples = 300
    params_list = [gen.sample_params(realization_id=i) for i in range(n_samples)]

    snrs = np.array([p.snr_db for p in params_list])
    ds_ns = np.array([p.delay_spread_ns for p in params_list])
    dopplers = np.array([p.doppler_hz for p in params_list])
    pcis = np.array([p.pci for p in params_list])
    ssb_indices = np.array([p.ssb_index for p in params_list])
    models = {p.channel_model for p in params_list}

    # Range bounds
    assert snrs.min() >= -15.0 and snrs.max() <= 25.0
    assert ds_ns.min() >= 30.0 and ds_ns.max() <= 1000.0
    assert dopplers.min() >= 0.0 and dopplers.max() <= 100.0
    assert pcis.min() >= 0 and pcis.max() <= 1007
    assert ssb_indices.min() >= 0 and ssb_indices.max() <= 7

    # Non-trivial variance (never fixed to a single environment)
    assert float(np.std(snrs)) > 8.0
    assert float(np.std(ds_ns)) > 100.0
    assert float(np.std(dopplers)) > 20.0

    # Log-uniform delay spread check: median should be near sqrt(30 * 1000) ~= 173 ns,
    # clearly below arithmetic midpoint 515 ns
    assert 100.0 < float(np.median(ds_ns)) < 300.0

    # All 4 DM-RS frequency shift values v = pci % 4 covered
    assert set((pcis % 4).tolist()) == {0, 1, 2, 3}
    # Multiple SSB indices covered
    assert len(set(ssb_indices.tolist())) == 8

    # Both TDL and CDL families covered
    tdl_models = {m for m in models if m.startswith("TDL-")}
    cdl_models = {m for m in models if m.startswith("CDL-")}
    assert len(tdl_models) == 5
    assert len(cdl_models) == 5


@pytest.mark.parametrize("rf_impairments", [False, True])
@pytest.mark.parametrize("t_ssb_ms", [5.0, 20.0])
def test_multiburst_channel_generation_shapes_and_impairments(
    rf_impairments: bool,
    t_ssb_ms: float,
) -> None:
    """Verify [K, 240, 4] generation across clean/impaired modes and t_ssb_ms in (5.0, 20.0)."""
    cfg = ChannelConfig(
        num_bursts=2,
        t_ssb_ms=t_ssb_ms,
        rf_impairments=rf_impairments,
        seed=77,
    )
    gen = SionnaSSBChannelGenerator(config=cfg, seed=77)

    # Verify burst symbol stride matches t_ssb_ms * 28 symbols/ms
    expected_stride = int(round(t_ssb_ms * 28.0))
    idx = gen.burst_symbol_indices
    assert idx.shape == (8,)
    assert idx[4] - idx[0] == expected_stride

    # Test with caller-provided TX grid [240, 4]
    custom_tx = generate_default_tx_grid(rng=np.random.default_rng(99))
    sample = gen.generate_realization(realization_id=0, tx_grid=custom_tx)

    assert sample.h_true.shape == (2, 240, 4)
    assert sample.rx.shape == (2, 240, 4)
    assert sample.h_true.dtype == np.complex64
    assert sample.rx.dtype == np.complex64
    assert np.all(np.isfinite(sample.h_true))
    assert np.all(np.isfinite(sample.rx))
    assert sample.nv_true > 0.0
    assert float(np.mean(np.abs(sample.h_true) ** 2)) > 0.0

    if not rf_impairments:
        assert sample.params.sto_ns == 0.0
        assert sample.params.cfo_hz == 0.0
        assert sample.params.rx_gain_db == 0.0
        # Empirical noise power matches nv_true within reasonable statistical tolerance
        residual = sample.rx - sample.h_true * custom_tx[None, :, :]
        emp_nv = float(np.mean(np.abs(residual) ** 2))
        assert emp_nv == pytest.approx(sample.nv_true, rel=0.25)
    else:
        # At least one RF impairment parameter is non-zero with probability 1
        assert (
            abs(sample.params.sto_ns) > 0.0
            or abs(sample.params.cfo_hz) > 0.0
            or abs(sample.params.rx_gain_db) > 0.0
        )


def test_continuous_time_evolution_zero_vs_high_doppler() -> None:
    """Verify 0 Hz Doppler is time-invariant across bursts whereas high Doppler evolves."""
    cfg = ChannelConfig(num_bursts=2, t_ssb_ms=20.0, rf_impairments=False, seed=11)
    gen = SionnaSSBChannelGenerator(config=cfg, seed=11)

    p_static = RealizationParams(
        realization_id=0,
        channel_model="TDL-C",
        snr_db=20.0,
        delay_spread_ns=100.0,
        doppler_hz=0.0,
        ue_speed_mps=0.0,
        pci=0,
        ssb_index=0,
    )
    h_static = gen.generate_channel(p_static)
    static_diff = float(np.max(np.abs(h_static[0] - h_static[1])))
    assert static_diff < 1e-5

    p_mobile = RealizationParams(
        realization_id=1,
        channel_model="TDL-C",
        snr_db=20.0,
        delay_spread_ns=100.0,
        doppler_hz=80.0,
        ue_speed_mps=doppler_hz_to_speed_mps(80.0, 3.5e9),
        pci=1,
        ssb_index=0,
    )
    h_mobile = gen.generate_channel(p_mobile)
    mobile_diff = float(np.mean(np.abs(h_mobile[0] - h_mobile[1])))
    assert mobile_diff > 0.1


def test_hdf5_roundtrip_and_pytorch_dataset_modes(tmp_path: Path) -> None:
    """Verify HDF5 persistence and PyTorch Dataset in both single_ssb and multi_burst modes."""
    cfg = ChannelConfig(
        num_bursts=2,
        t_ssb_ms=20.0,
        rf_impairments=False,
        seed=2026,
    )
    h5_path = tmp_path / "ssb_dataset.h5"
    num_realizations = 20
    build_dataset_hdf5(
        config=cfg,
        output_path=h5_path,
        num_realizations=num_realizations,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        split_seed=42,
    )

    assert h5_path.exists()
    with h5py.File(h5_path, "r") as h5f:
        for name in REQUIRED_HDF5_DATASETS:
            assert name in h5f, f"Missing dataset '{name}' in HDF5"
        assert h5f["rx"].shape == (num_realizations, 2, 240, 4)
        assert h5f["h_true"].shape == (num_realizations, 2, 240, 4)

    with (
        SSBChannelDataset(h5_path, split=None, mode="multi_burst") as ds_multi,
        SSBChannelDataset(h5_path, split=None, mode="single_ssb", burst_index=0) as ds_b0,
        SSBChannelDataset(
            h5_path, split=None, mode="single_ssb", burst_index=1, load_in_memory=True
        ) as ds_b1,
    ):
        assert len(ds_multi) == num_realizations
        assert len(ds_b0) == num_realizations
        assert len(ds_b1) == num_realizations

        item_m = ds_multi[0]
        item_0 = ds_b0[0]
        item_1 = ds_b1[0]

        assert item_m["rx"].shape == (2, 240, 4)
        assert item_m["h_true"].shape == (2, 240, 4)
        assert item_m["rx"].dtype == torch.complex64
        assert item_m["h_true"].dtype == torch.complex64

        assert item_0["rx"].shape == (240, 4)
        assert item_0["h_true"].shape == (240, 4)
        assert item_1["rx"].shape == (240, 4)
        assert item_1["h_true"].shape == (240, 4)

        # single_ssb slices must match the exact same realizations as multi_burst
        assert torch.allclose(item_0["rx"], item_m["rx"][0])
        assert torch.allclose(item_0["h_true"], item_m["h_true"][0])
        assert torch.allclose(item_1["rx"], item_m["rx"][1])
        assert torch.allclose(item_1["h_true"], item_m["h_true"][1])
        assert item_0["realization_id"] == item_m["realization_id"]
        assert item_1["realization_id"] == item_m["realization_id"]
        assert isinstance(item_m["channel_model"], str)
        assert item_m["channel_model"] in SUPPORTED_CHANNEL_MODELS

        # Verify DataLoader batching works in both modes
        batch_m = next(iter(DataLoader(ds_multi, batch_size=4, shuffle=False)))
        assert batch_m["rx"].shape == (4, 2, 240, 4)
        assert batch_m["h_true"].shape == (4, 2, 240, 4)

        batch_s = next(iter(DataLoader(ds_b0, batch_size=4, shuffle=False)))
        assert batch_s["rx"].shape == (4, 240, 4)
        assert batch_s["h_true"].shape == (4, 240, 4)


def test_zero_data_leakage_across_splits(tmp_path: Path) -> None:
    """Verify strict zero realization_id overlap across Train/Val/Test and deterministic grouping."""
    # 1. Deterministic split with duplicate realization_ids (e.g., multiple rows per realization)
    repeated_ids = np.repeat(np.arange(100, dtype=np.int64), 3)
    splits_1 = assign_splits(repeated_ids, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    splits_2 = assign_splits(repeated_ids, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    assert np.array_equal(splits_1, splits_2)

    train_ids = set(repeated_ids[splits_1 == "train"].tolist())
    val_ids = set(repeated_ids[splits_1 == "val"].tolist())
    test_ids = set(repeated_ids[splits_1 == "test"].tolist())

    assert train_ids & val_ids == set()
    assert train_ids & test_ids == set()
    assert val_ids & test_ids == set()
    assert len(train_ids) == 80
    assert len(val_ids) == 10
    assert len(test_ids) == 10

    # 2. Verify intentional leakage is caught by verify_no_data_leakage
    leaked_ids = np.array([0, 1, 2, 1], dtype=np.int64)
    leaked_splits = np.array(["train", "train", "test", "val"], dtype=object)
    with pytest.raises(AssertionError, match="Data leakage detected"):
        verify_no_data_leakage(leaked_ids, leaked_splits)

    # 3. End-to-end HDF5 + SSBChannelDataset split disjointness
    cfg = ChannelConfig(num_bursts=2, t_ssb_ms=20.0, rf_impairments=False, seed=314)
    gen = SionnaSSBChannelGenerator(config=cfg, seed=314)
    samples = gen.generate_batch(num_realizations=30, start_id=1000)

    h5_path = tmp_path / "split_check.h5"
    write_dataset_hdf5(
        output_path=h5_path,
        samples=samples,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        split_seed=42,
    )

    with (
        SSBChannelDataset(h5_path, split="train", mode="multi_burst") as ds_train,
        SSBChannelDataset(h5_path, split="val", mode="multi_burst") as ds_val,
        SSBChannelDataset(h5_path, split="test", mode="multi_burst") as ds_test,
    ):
        s_train = set(ds_train.realization_ids.tolist())
        s_val = set(ds_val.realization_ids.tolist())
        s_test = set(ds_test.realization_ids.tolist())

        assert s_train & s_val == set()
        assert s_train & s_test == set()
        assert s_val & s_test == set()
        assert len(s_train) == 24
        assert len(s_val) == 3
        assert len(s_test) == 3
        assert (s_train | s_val | s_test) == set(range(1000, 1030))


def test_stratified_doppler_0_400_hz_sampling() -> None:
    """Verify stratified 0~400 Hz Doppler sampling populates all 3 strata uniformly."""
    run02_cfg_path = REPO_ROOT / "configs" / "data_run02_tn.json"
    assert run02_cfg_path.is_file(), f"Missing {run02_cfg_path}"

    cfg = ChannelConfig.from_json(run02_cfg_path)
    assert cfg.doppler_hz_range == (0.0, 400.0)
    assert cfg.doppler_strata_hz == ((0.0, 50.0), (50.0, 200.0), (200.0, 400.0))

    # Sample on CPU so this test is fast and device-independent
    cfg_cpu = ChannelConfig(
        models=cfg.models,
        snr_db_range=cfg.snr_db_range,
        delay_spread_ns_range=cfg.delay_spread_ns_range,
        doppler_hz_range=cfg.doppler_hz_range,
        doppler_strata_hz=cfg.doppler_strata_hz,
        device="cpu",
        seed=20261201,
    )
    gen = SionnaSSBChannelGenerator(config=cfg_cpu, seed=20261201)
    n_samples = 900
    dopplers = np.array(
        [gen.sample_params(realization_id=i).doppler_hz for i in range(n_samples)],
        dtype=np.float64,
    )

    assert dopplers.min() >= 0.0 and dopplers.max() <= 400.0

    c_low = int(np.sum((dopplers >= 0.0) & (dopplers < 50.0)))
    c_mid = int(np.sum((dopplers >= 50.0) & (dopplers < 200.0)))
    c_high = int(np.sum((dopplers >= 200.0) & (dopplers <= 400.0)))

    assert c_low + c_mid + c_high == n_samples
    # Each of the 3 strata should receive ~1/3 (~300) of the samples
    for count in (c_low, c_mid, c_high):
        assert 230 <= count <= 370, f"Stratified counts imbalanced: {(c_low, c_mid, c_high)}"

