"""Unit tests for NRdump-calibrated RF v2 impairments in src/features/dump_aware.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.data.channel import RealizationParams, RealizationSample
from src.features.dump_aware import (
    DEFAULT_N_FFT,
    PSS_SC_END,
    PSS_SC_START,
    VALID_V2_MODES,
    apply_dump_aware_v2,
    build_calibrated_dump_like_samples,
)
from src.features.pilots import get_pilot_indices_and_symbols
from src.standard.sequences import pss_sequence


def _make_clean_ssb_tx_grid(pci: int, ssb_index: int) -> np.ndarray:
    """Build a unit-power SSB TX grid with exact 3GPP DM-RS, PSS, and SSS pilots."""
    tx = np.ones((240, 4), dtype=np.complex128)
    k, l, x_p = get_pilot_indices_and_symbols(pci, ssb_index, pilot_mode="dmrs_pss_sss")
    tx[k, l] = x_p
    return tx


def _expected_factor(
    gain: float,
    theta_rad: float,
    dphi_rad: float,
    tau_samples: float,
    n_fft: int = DEFAULT_N_FFT,
) -> np.ndarray:
    k = np.arange(240, dtype=np.float64)[:, None]
    l = np.arange(4, dtype=np.float64)[None, :]
    phase = theta_rad + dphi_rad * l - 2.0 * math.pi * tau_samples * k / float(n_fft)
    return gain * np.exp(1j * phase)


def _make_clean_samples(
    n_samples: int = 6,
    num_bursts: int = 2,
    seed: int = 123,
) -> list[RealizationSample]:
    rng = np.random.default_rng(seed)
    samples: list[RealizationSample] = []
    for i in range(n_samples):
        pci = (23 * i + 7) % 1008
        ssb_idx = i % 8
        snr_db = float(-4.0 + 4.0 * i)
        nv_true = float(10.0 ** (-snr_db / 10.0))
        tx = _make_clean_ssb_tx_grid(pci, ssb_idx).astype(np.complex64)
        h_true = (
            (rng.normal(size=(num_bursts, 240, 4)) + 1j * rng.normal(size=(num_bursts, 240, 4)))
            / math.sqrt(2.0)
        ).astype(np.complex64)
        n_std = math.sqrt(nv_true / 2.0)
        noise = (
            rng.normal(0.0, n_std, size=(num_bursts, 240, 4))
            + 1j * rng.normal(0.0, n_std, size=(num_bursts, 240, 4))
        ).astype(np.complex64)
        rx = (h_true * tx[None, :, :] + noise).astype(np.complex64)
        params = RealizationParams(
            realization_id=2000 + i,
            channel_model="TDL-C" if i % 2 == 0 else "CDL-B",
            snr_db=snr_db,
            delay_spread_ns=90.0 + 15.0 * i,
            doppler_hz=12.0 * i,
            ue_speed_mps=1.2 * i,
            pci=pci,
            ssb_index=ssb_idx,
        )
        samples.append(
            RealizationSample(
                rx=rx,
                h_true=h_true,
                tx_grid=tx,
                nv_true=nv_true,
                params=params,
            )
        )
    return samples


# ---------------------------------------------------------------------------
# 1. Exact TX PSS EPRE boost math (noise NOT boosted, non-PSS/h_imp unaffected)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pci", [0, 42, 503, 1007])
def test_exact_tx_pss_epre_boost_with_pci_preserves_noise_and_channel(pci: int) -> None:
    """Verify rx_imp[56:183, 0] == (beta * h * x_pss + noise) * factor to < 1e-12."""
    rng = np.random.default_rng(7)
    ssb_index = 2
    beta = math.sqrt(2.0)
    gain = 1.65
    theta = -0.83
    dphi = math.radians(11.5)
    tau = 3.25

    tx = _make_clean_ssb_tx_grid(pci, ssb_index)
    h_true = (rng.normal(size=(240, 4)) + 1j * rng.normal(size=(240, 4))) / math.sqrt(2.0)
    noise = 0.25 * (rng.normal(size=(240, 4)) + 1j * rng.normal(size=(240, 4)))
    rx_clean = h_true * tx + noise

    rx_imp, h_imp, info = apply_dump_aware_v2(
        rx_clean,
        h_true,
        rng=np.random.default_rng(0),
        mode="train_v2",
        pci=pci,
        pss_epre_scale=beta,
        gain=gain,
        theta_rad=theta,
        dphi_rad=dphi,
        tau_samples=tau,
        clip_ratio=0.0,
    )

    # Also compare against beta=1.0 baseline
    rx_imp_unit, h_imp_unit, _ = apply_dump_aware_v2(
        rx_clean,
        h_true,
        rng=np.random.default_rng(0),
        mode="train_v2",
        pci=pci,
        pss_epre_scale=1.0,
        gain=gain,
        theta_rad=theta,
        dphi_rad=dphi,
        tau_samples=tau,
        clip_ratio=0.0,
    )

    assert info["pss_epre_scale"] == pytest.approx(beta)
    factor = _expected_factor(gain, theta, dphi, tau)

    # h_imp is 100% unaffected by beta
    np.testing.assert_allclose(h_imp, h_true * factor, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(h_imp, h_imp_unit)

    # PSS REs: exact (beta * h * x_pss + noise) * factor (noise NOT boosted)
    x_pss = pss_sequence(pci % 3).astype(np.complex128)
    expected_pss = (
        beta * h_true[PSS_SC_START:PSS_SC_END, 0] * x_pss
        + noise[PSS_SC_START:PSS_SC_END, 0]
    ) * factor[PSS_SC_START:PSS_SC_END, 0]
    np.testing.assert_allclose(
        rx_imp[PSS_SC_START:PSS_SC_END, 0], expected_pss, atol=1e-12, rtol=1e-12
    )

    # Non-PSS REs are 100% unaffected by beta
    mask_pss = np.zeros((240, 4), dtype=bool)
    mask_pss[PSS_SC_START:PSS_SC_END, 0] = True
    np.testing.assert_allclose(rx_imp[~mask_pss], rx_imp_unit[~mask_pss], atol=1e-12, rtol=1e-12)


def test_pss_epre_boost_fallback_when_pci_is_none() -> None:
    """When pci is None, fallback scales rx_work[56:183, 0] by beta before factor."""
    rng = np.random.default_rng(19)
    h_true = rng.normal(size=(240, 4)) + 1j * rng.normal(size=(240, 4))
    rx_clean = rng.normal(size=(240, 4)) + 1j * rng.normal(size=(240, 4))
    beta = 1.45
    gain = 0.9
    theta = 0.4
    dphi = -0.15
    tau = -2.0

    rx_imp, h_imp, _ = apply_dump_aware_v2(
        rx_clean,
        h_true,
        rng=np.random.default_rng(0),
        mode="test_calibrated",
        pci=None,
        pss_epre_scale=beta,
        gain=gain,
        theta_rad=theta,
        dphi_rad=dphi,
        tau_samples=tau,
        clip_ratio=0.0,
    )
    factor = _expected_factor(gain, theta, dphi, tau)
    np.testing.assert_allclose(h_imp, h_true * factor, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        rx_imp[PSS_SC_START:PSS_SC_END, 0],
        beta * rx_clean[PSS_SC_START:PSS_SC_END, 0] * factor[PSS_SC_START:PSS_SC_END, 0],
        atol=1e-12,
        rtol=1e-12,
    )


# ---------------------------------------------------------------------------
# 2. 2D (240, 4) vs 3D (K, 240, 4) consistency and dtype preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_2d_and_3d_inputs_produce_identical_per_burst_results(dtype: np.dtype) -> None:
    """Verify 2D (240, 4) and 3D (K, 240, 4) produce identical outputs per burst."""
    rng = np.random.default_rng(55)
    pci = 123
    num_bursts = 3
    tx = _make_clean_ssb_tx_grid(pci, 1)
    h_3d = (
        (rng.normal(size=(num_bursts, 240, 4)) + 1j * rng.normal(size=(num_bursts, 240, 4)))
        / math.sqrt(2.0)
    ).astype(dtype)
    noise_3d = (
        0.1 * (rng.normal(size=(num_bursts, 240, 4)) + 1j * rng.normal(size=(num_bursts, 240, 4)))
    ).astype(dtype)
    rx_3d = (h_3d * tx[None, :, :].astype(dtype) + noise_3d).astype(dtype)

    kwargs = dict(
        mode="train_v2",
        pci=pci,
        pss_epre_scale=1.414,
        gain=1.8,
        theta_rad=1.1,
        dphi_rad=-0.2,
        tau_samples=2.5,
        clip_ratio=0.01,
    )

    rx_imp_3d, h_imp_3d, info_3d = apply_dump_aware_v2(
        rx_3d, h_3d, rng=np.random.default_rng(0), **kwargs
    )
    assert rx_imp_3d.shape == (num_bursts, 240, 4)
    assert h_imp_3d.shape == (num_bursts, 240, 4)
    assert rx_imp_3d.dtype == dtype
    assert h_imp_3d.dtype == dtype

    atol = 1e-6 if dtype == np.complex64 else 1e-12
    for b in range(num_bursts):
        rx_imp_2d, h_imp_2d, info_2d = apply_dump_aware_v2(
            rx_3d[b], h_3d[b], rng=np.random.default_rng(0), **kwargs
        )
        assert rx_imp_2d.shape == (240, 4)
        assert h_imp_2d.shape == (240, 4)
        assert rx_imp_2d.dtype == dtype
        assert h_imp_2d.dtype == dtype
        assert info_2d == info_3d
        np.testing.assert_allclose(rx_imp_3d[b], rx_imp_2d, atol=atol, rtol=atol)
        np.testing.assert_allclose(h_imp_3d[b], h_imp_2d, atol=atol, rtol=atol)


# ---------------------------------------------------------------------------
# 3. Statistical distribution checks for train_v2 and test_calibrated
# ---------------------------------------------------------------------------


def test_train_v2_sampling_distributions() -> None:
    """Verify train_v2 sampling bounds and mixture rates over 2000 draws."""
    rng = np.random.default_rng(20261209)
    rx = np.ones((240, 4), dtype=np.complex64)
    h = np.ones((240, 4), dtype=np.complex64)

    n_draws = 2000
    betas = np.empty(n_draws)
    gains = np.empty(n_draws)
    thetas = np.empty(n_draws)
    dphis = np.empty(n_draws)
    taus = np.empty(n_draws)
    clips = np.empty(n_draws)

    for i in range(n_draws):
        _, _, info = apply_dump_aware_v2(rx, h, rng=rng, mode="train_v2", pci=10)
        betas[i] = info["pss_epre_scale"]
        gains[i] = info["gain"]
        thetas[i] = info["theta_rad"]
        dphis[i] = info["dphi_rad"]
        taus[i] = info["tau_samples"]
        clips[i] = info["clip_ratio"]

    assert np.all((betas >= 1.0) & (betas <= 1.80 + 1e-12))
    exact_one_rate = float(np.mean(betas == 1.0))
    assert 0.21 <= exact_one_rate <= 0.29

    assert np.all((gains >= 0.15 - 1e-12) & (gains <= 5.0 + 1e-12))
    assert np.all((thetas >= -math.pi) & (thetas <= math.pi))

    max_dphi = math.radians(45.0)
    core_dphi = math.radians(20.0)
    assert np.all(np.abs(dphis) <= max_dphi + 1e-12)
    assert float(np.mean(np.abs(dphis) <= core_dphi)) > 0.80

    assert np.all(np.abs(taus) <= 10.0 + 1e-12)
    assert float(np.mean(np.abs(taus) <= 6.0)) > 0.80

    clip_pos = clips > 0.0
    clip_rate = float(np.mean(clip_pos))
    assert 0.26 <= clip_rate <= 0.34
    assert np.all(clips[clip_pos] >= 5e-4 - 1e-12)
    assert np.all(clips[clip_pos] <= 4.5e-2 + 1e-12)


def test_test_calibrated_sampling_distributions() -> None:
    """Verify test_calibrated sampling bounds and means over 2000 draws."""
    rng = np.random.default_rng(20261210)
    rx = np.ones((240, 4), dtype=np.complex64)
    h = np.ones((240, 4), dtype=np.complex64)

    n_draws = 2000
    betas = np.empty(n_draws)
    gains = np.empty(n_draws)
    thetas = np.empty(n_draws)
    dphis = np.empty(n_draws)
    taus = np.empty(n_draws)
    clips = np.empty(n_draws)

    for i in range(n_draws):
        _, _, info = apply_dump_aware_v2(rx, h, rng=rng, mode="test_calibrated", pci=10)
        betas[i] = info["pss_epre_scale"]
        gains[i] = info["gain"]
        thetas[i] = info["theta_rad"]
        dphis[i] = info["dphi_rad"]
        taus[i] = info["tau_samples"]
        clips[i] = info["clip_ratio"]

    assert np.all((betas >= 1.05 - 1e-12) & (betas <= 1.80 + 1e-12))
    assert abs(float(np.mean(betas)) - math.sqrt(2.0)) < 0.02

    assert np.all((gains >= 0.20 - 1e-12) & (gains <= 2.80 + 1e-12))
    assert np.all((thetas >= -math.pi) & (thetas <= math.pi))
    assert np.all(np.abs(dphis) <= math.radians(16.0) + 1e-12)
    assert np.all((taus >= -4.0 - 1e-12) & (taus <= 6.0 + 1e-12))

    clip_pos = clips > 0.0
    clip_rate = float(np.mean(clip_pos))
    assert 0.26 <= clip_rate <= 0.34
    assert np.all(clips[clip_pos] >= 5e-4 - 1e-12)
    assert np.all(clips[clip_pos] <= 4.5e-2 + 1e-12)


# ---------------------------------------------------------------------------
# 4. build_calibrated_dump_like_samples tests
# ---------------------------------------------------------------------------


def test_build_calibrated_dump_like_samples_determinism_and_preservation() -> None:
    """Verify determinism, non-mutation, deep-copied params, nv_true scaling, and records."""
    clean = _make_clean_samples(n_samples=6, num_bursts=2, seed=314)
    orig_rx = [s.rx.copy() for s in clean]
    orig_h = [s.h_true.copy() for s in clean]
    orig_nv = [s.nv_true for s in clean]

    samples_a, records_a = build_calibrated_dump_like_samples(clean, seed=20261209)
    samples_b, records_b = build_calibrated_dump_like_samples(clean, seed=20261209)
    samples_c, _ = build_calibrated_dump_like_samples(clean, seed=20261211)

    assert len(samples_a) == len(clean)
    assert len(records_a) == len(clean)
    assert records_a == records_b

    # Non-mutation of input samples
    for i, s in enumerate(clean):
        np.testing.assert_array_equal(s.rx, orig_rx[i])
        np.testing.assert_array_equal(s.h_true, orig_h[i])
        assert s.nv_true == orig_nv[i]

    expected_keys = {
        "pss_epre_scale",
        "gain",
        "theta_rad",
        "dphi_rad",
        "tau_samples",
        "clip_ratio",
    }
    any_diff = False
    for s_in, s_a, s_b, s_c, rec in zip(clean, samples_a, samples_b, samples_c, records_a):
        assert set(rec.keys()) == expected_keys
        np.testing.assert_array_equal(s_a.rx, s_b.rx)
        np.testing.assert_array_equal(s_a.h_true, s_b.h_true)
        assert s_a.nv_true == s_b.nv_true

        if not np.allclose(s_a.h_true, s_c.h_true):
            any_diff = True

        # params preserved and deep-copied
        assert s_a.params == s_in.params
        assert s_a.params is not s_in.params
        np.testing.assert_array_equal(s_a.tx_grid, s_in.tx_grid)
        assert s_a.tx_grid is not s_in.tx_grid

        # nv_true scaled by gain ** 2
        assert s_a.nv_true == pytest.approx(s_in.nv_true * (rec["gain"] ** 2), rel=1e-6)

    assert any_diff


def test_build_calibrated_dump_like_samples_mapping_inputs() -> None:
    """Verify dict/Mapping inputs (e.g. from _load_test_samples) are supported cleanly."""
    clean_rs = _make_clean_samples(n_samples=4, num_bursts=1, seed=404)
    clean_dicts = [
        {
            "rx": s.rx.copy(),
            "h_true": s.h_true.copy(),
            "pci": s.params.pci,
            "ssb_index": s.params.ssb_index,
            "snr_db": s.params.snr_db,
            "nv_true": s.nv_true,
            "nv_est": s.nv_true * 1.1,
            "delay_spread_ns": s.params.delay_spread_ns,
            "doppler_hz": s.params.doppler_hz,
            "channel_model": s.params.channel_model,
            "realization_id": s.params.realization_id,
        }
        for s in clean_rs
    ]
    orig_rx = [d["rx"].copy() for d in clean_dicts]
    orig_h = [d["h_true"].copy() for d in clean_dicts]

    imp_rs, rec_rs = build_calibrated_dump_like_samples(clean_rs, seed=20261209)
    imp_dicts, rec_dicts = build_calibrated_dump_like_samples(clean_dicts, seed=20261209)

    assert rec_dicts == rec_rs
    assert len(imp_dicts) == len(clean_dicts)

    for i, (d_in, d_out, s_out, rec) in enumerate(zip(clean_dicts, imp_dicts, imp_rs, rec_dicts)):
        # Non-mutation of input dicts
        np.testing.assert_array_equal(d_in["rx"], orig_rx[i])
        np.testing.assert_array_equal(d_in["h_true"], orig_h[i])
        # Exact parity with RealizationSample path
        np.testing.assert_array_equal(d_out["rx"], s_out.rx)
        np.testing.assert_array_equal(d_out["h_true"], s_out.h_true)
        assert d_out["nv_true"] == pytest.approx(d_in["nv_true"] * (rec["gain"] ** 2), rel=1e-6)
        assert d_out["nv_est"] == pytest.approx(d_in["nv_est"] * (rec["gain"] ** 2), rel=1e-6)
        assert d_out["pci"] == d_in["pci"]
        assert d_out["realization_id"] == d_in["realization_id"]


# ---------------------------------------------------------------------------
# 5. Error handling
# ---------------------------------------------------------------------------


def test_apply_dump_aware_v2_error_handling() -> None:
    """Verify ValueError on invalid mode, gain, pss_epre_scale, shapes, or n_fft."""
    rng = np.random.default_rng(1)
    rx = np.ones((240, 4), dtype=np.complex64)
    h = np.ones((240, 4), dtype=np.complex64)

    with pytest.raises(ValueError, match="Unsupported mode"):
        apply_dump_aware_v2(rx, h, rng=rng, mode="invalid_mode")
    assert VALID_V2_MODES == ("train_v2", "test_calibrated")

    for bad_gain in (0.0, -1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="gain"):
            apply_dump_aware_v2(rx, h, rng=rng, mode="train_v2", gain=bad_gain)

    for bad_beta in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="pss_epre_scale"):
            apply_dump_aware_v2(rx, h, rng=rng, mode="train_v2", pss_epre_scale=bad_beta)

    with pytest.raises(ValueError, match="must match"):
        apply_dump_aware_v2(rx, np.ones((2, 240, 4), dtype=np.complex64), rng=rng)

    with pytest.raises(ValueError, match="rx_grid"):
        apply_dump_aware_v2(np.ones((120, 4), dtype=np.complex64), h, rng=rng)

    with pytest.raises(ValueError, match="n_fft"):
        apply_dump_aware_v2(rx, h, rng=rng, n_fft=128)
