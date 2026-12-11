"""Unit and statistical NMSE-ordering tests for classical SSB channel baselines.

Covers:
1. Output shape ``(240, 4)``, dtype, finiteness, and pilot counts (144 vs 398 RE)
   across all DM-RS frequency shifts ``v = pci % 4`` in ``{0, 1, 2, 3}``.
2. Noiseless / high-SNR reconstruction accuracy for LS, Practical LMMSE, and
   Oracle LMMSE in both ``"dmrs_only"`` and ``"dmrs_pss_sss"`` modes.
3. Exact RX gain invariance (scaling ``rx_grid`` by 25.0 scales ``H_hat`` by
   25.0 with identical NMSE).
4. Blind noise variance estimator accuracy and quadratic gain scaling.
5. Statistical NMSE ordering on synthetic Sionna 2.2 TDL-B / CDL-B realizations
   at 0 dB and 10 dB SNR:
       mean_nmse(Oracle LMMSE) <= mean_nmse(Practical LMMSE) < mean_nmse(LS)
   and ``398 RE`` improves or matches ``144 RE`` on the full SSB grid.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.baselines.lmmse import estimate_lmmse_oracle, estimate_lmmse_practical
from src.baselines.ls import (
    estimate_ls_interp,
    estimate_noise_variance_blind,
    extract_pilot_ls,
)
from src.data.channel import ChannelConfig, SionnaSSBChannelGenerator
from src.standard.sequences import (
    PBCH_NUM_RE,
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    build_ssb_grid,
)


def compute_nmse(h_hat: np.ndarray, h_true: np.ndarray) -> float:
    """Compute linear Normalized Mean Squared Error ``||H_hat - H_true||_F^2 / ||H_true||_F^2``."""
    num = float(np.sum(np.abs(h_hat - h_true) ** 2))
    den = float(np.sum(np.abs(h_true) ** 2))
    assert den > 0.0
    return num / den


def _random_pbch_qpsk(rng: np.random.Generator) -> np.ndarray:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    re = rng.choice(np.array([-1.0, 1.0]), size=PBCH_NUM_RE)
    im = rng.choice(np.array([-1.0, 1.0]), size=PBCH_NUM_RE)
    return inv_sqrt2 * (re + 1j * im)


def _make_smooth_channel(
    rng: np.random.Generator,
    delay_spread_ns: float = 80.0,
    doppler_hz: float = 5.0,
    num_taps: int = 6,
) -> np.ndarray:
    """Create a smooth multi-tap synthetic frequency-time channel ``[240, 4]``."""
    k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
    scs_hz = 30e3
    sym_dur_s = (1024 + 72) / 30.72e6

    taus = np.linspace(0.0, 2.5 * delay_spread_ns * 1e-9, num_taps)
    powers = np.exp(-taus / max(delay_spread_ns * 1e-9, 1e-12))
    powers /= np.sum(powers)

    h = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)
    for tap_idx in range(num_taps):
        amp = np.sqrt(powers[tap_idx] / 2.0) * (
            rng.standard_normal() + 1j * rng.standard_normal()
        )
        dop_shift = doppler_hz * np.cos(rng.uniform(0.0, 2.0 * math.pi))
        phase = (
            -2.0 * math.pi * k * scs_hz * taus[tap_idx]
            + 2.0 * math.pi * dop_shift * l * sym_dur_s
        )
        h += amp * np.exp(1j * phase)

    h /= np.sqrt(np.mean(np.abs(h) ** 2))
    return h


@pytest.mark.parametrize("pilot_mode,expected_n", [("dmrs_only", 144), ("dmrs_pss_sss", 398)])
@pytest.mark.parametrize("v_shift", [0, 1, 2, 3])
def test_shapes_finiteness_and_noiseless_accuracy(
    pilot_mode: str, expected_n: int, v_shift: int
) -> None:
    """Verify [240, 4] shape, finite outputs, pilot count, and noiseless accuracy across v=0..3."""
    rng = np.random.default_rng(100 + v_shift)
    pci = 40 + v_shift  # pci % 4 == v_shift
    ssb_index = v_shift % 8

    tx_grid = build_ssb_grid(pci, ssb_index, pbch_symbols=_random_pbch_qpsk(rng))
    h_true = _make_smooth_channel(rng, delay_spread_ns=60.0, doppler_hz=2.0)
    rx_grid = h_true * tx_grid  # noiseless

    k_p, l_p, h_ls_p = extract_pilot_ls(rx_grid, pci, ssb_index, pilot_mode=pilot_mode)
    assert k_p.shape == (expected_n,)
    assert l_p.shape == (expected_n,)
    assert h_ls_p.shape == (expected_n,)
    assert np.allclose(h_ls_p, h_true[k_p, l_p], atol=1e-12)

    h_ls = estimate_ls_interp(rx_grid, pci, ssb_index, pilot_mode=pilot_mode)
    h_prac = estimate_lmmse_practical(
        rx_grid, pci, ssb_index, noise_var=None, pilot_mode=pilot_mode
    )
    h_ora = estimate_lmmse_oracle(
        rx_grid,
        pci,
        ssb_index,
        delay_spread_ns=60.0,
        doppler_hz=2.0,
        noise_var=0.0,
        pilot_mode=pilot_mode,
    )

    for name, est in (("ls", h_ls), ("practical_lmmse", h_prac), ("oracle_lmmse", h_ora)):
        assert est.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), name
        assert est.dtype == np.complex128, name
        assert np.all(np.isfinite(est)), name
        nmse = compute_nmse(est, h_true)
        assert nmse < 5e-3, f"{name} ({pilot_mode}, v={v_shift}) noiseless NMSE too high: {nmse}"


@pytest.mark.parametrize("pilot_mode", ["dmrs_only", "dmrs_pss_sss"])
def test_rx_gain_invariance(pilot_mode: str) -> None:
    """Scaling rx_grid by 25.0 must scale H_hat by 25.0 with identical NMSE."""
    rng = np.random.default_rng(2026)
    pci = 273
    ssb_index = 3
    gain = 25.0
    snr_db = 10.0

    tx_grid = build_ssb_grid(pci, ssb_index, pbch_symbols=_random_pbch_qpsk(rng))
    h_true = _make_smooth_channel(rng, delay_spread_ns=120.0, doppler_hz=15.0)
    nv = 10.0 ** (-snr_db / 10.0)
    noise = np.sqrt(nv / 2.0) * (
        rng.standard_normal(h_true.shape) + 1j * rng.standard_normal(h_true.shape)
    )
    rx_base = h_true * tx_grid + noise
    rx_scaled = gain * rx_base
    h_true_scaled = gain * h_true

    # Blind noise variance scales by gain^2
    nv_blind_base = estimate_noise_variance_blind(rx_base, pci, ssb_index)
    nv_blind_scaled = estimate_noise_variance_blind(rx_scaled, pci, ssb_index)
    assert np.isclose(nv_blind_scaled, (gain ** 2) * nv_blind_base, rtol=1e-12)

    # 1. LS + interp
    h_ls_base = estimate_ls_interp(rx_base, pci, ssb_index, pilot_mode=pilot_mode)
    h_ls_scaled = estimate_ls_interp(rx_scaled, pci, ssb_index, pilot_mode=pilot_mode)
    assert np.allclose(h_ls_scaled, gain * h_ls_base, rtol=1e-12, atol=1e-12)
    assert np.isclose(
        compute_nmse(h_ls_scaled, h_true_scaled),
        compute_nmse(h_ls_base, h_true),
        rtol=1e-12,
    )

    # 2. Practical LMMSE (blind noise variance + automatic signal-power scaling)
    h_prac_base = estimate_lmmse_practical(
        rx_base, pci, ssb_index, noise_var=None, pilot_mode=pilot_mode
    )
    h_prac_scaled = estimate_lmmse_practical(
        rx_scaled, pci, ssb_index, noise_var=None, pilot_mode=pilot_mode
    )
    assert np.allclose(h_prac_scaled, gain * h_prac_base, rtol=1e-10, atol=1e-10)
    assert np.isclose(
        compute_nmse(h_prac_scaled, h_true_scaled),
        compute_nmse(h_prac_base, h_true),
        rtol=1e-10,
    )

    # 3. Oracle LMMSE (with true scaled noise_var, auto signal_power=None)
    h_ora_base = estimate_lmmse_oracle(
        rx_base,
        pci,
        ssb_index,
        delay_spread_ns=120.0,
        doppler_hz=15.0,
        noise_var=nv,
        pilot_mode=pilot_mode,
    )
    h_ora_scaled = estimate_lmmse_oracle(
        rx_scaled,
        pci,
        ssb_index,
        delay_spread_ns=120.0,
        doppler_hz=15.0,
        noise_var=(gain ** 2) * nv,
        pilot_mode=pilot_mode,
    )
    assert np.allclose(h_ora_scaled, gain * h_ora_base, rtol=1e-10, atol=1e-10)
    assert np.isclose(
        compute_nmse(h_ora_scaled, h_true_scaled),
        compute_nmse(h_ora_base, h_true),
        rtol=1e-10,
    )


def test_blind_noise_variance_accuracy() -> None:
    """Blind DM-RS noise variance estimator should track true AWGN variance."""
    rng = np.random.default_rng(777)
    pci = 123
    ssb_index = 2
    nv_true = 0.1  # 10 dB SNR for unit-power channel

    tx_grid = build_ssb_grid(pci, ssb_index, pbch_symbols=_random_pbch_qpsk(rng))
    estimates = []
    for _ in range(40):
        h_true = _make_smooth_channel(rng, delay_spread_ns=250.0, doppler_hz=20.0)
        noise = np.sqrt(nv_true / 2.0) * (
            rng.standard_normal(h_true.shape) + 1j * rng.standard_normal(h_true.shape)
        )
        rx_grid = h_true * tx_grid + noise
        estimates.append(estimate_noise_variance_blind(rx_grid, pci, ssb_index))

    mean_est = float(np.mean(estimates))
    assert np.isclose(mean_est, nv_true, rtol=0.15), (
        f"Blind noise variance mean {mean_est:.5f} deviated from true {nv_true:.5f}"
    )


@pytest.mark.parametrize("snr_db", [0.0, 10.0])
def test_statistical_nmse_ordering_sionna_tdl_cdl(snr_db: float) -> None:
    """Verify NMSE ordering on Sionna TDL-B/CDL-B realizations at 0 dB and 10 dB SNR.

    Checks:
    - ``mean_nmse(Oracle LMMSE) <= mean_nmse(Practical LMMSE) < mean_nmse(LS)``
      for both ``dmrs_only`` (144 RE) and ``dmrs_pss_sss`` (398 RE).
    - ``398 RE`` improves or matches ``144 RE`` on the full 240x4 SSB grid for
      both Practical LMMSE and Oracle LMMSE.
    """
    num_trials = 24
    cfg = ChannelConfig(
        num_bursts=1,
        models=("TDL-B", "CDL-B"),
        snr_db_range=(snr_db, snr_db),
        delay_spread_ns_range=(50.0, 500.0),
        doppler_hz_range=(0.0, 100.0),
        rf_impairments=False,
        device="cpu",
        seed=int(1000 + snr_db * 10),
    )
    gen = SionnaSSBChannelGenerator(config=cfg)
    pbch_rng = np.random.default_rng(int(2000 + snr_db * 10))

    def make_tx_grid(params) -> np.ndarray:
        return build_ssb_grid(
            pci=params.pci,
            i_bar_ssb=params.ssb_index,
            pbch_symbols=_random_pbch_qpsk(pbch_rng),
        )

    samples = gen.generate_batch(num_realizations=num_trials, tx_grid_fn=make_tx_grid)

    results: dict[tuple[str, str], list[float]] = {
        (mode, method): []
        for mode in ("dmrs_only", "dmrs_pss_sss")
        for method in ("ls", "practical_lmmse", "oracle_lmmse")
    }

    for sample in samples:
        rx_grid = sample.rx[0].astype(np.complex128)
        h_true = sample.h_true[0].astype(np.complex128)
        p = sample.params

        for mode in ("dmrs_only", "dmrs_pss_sss"):
            h_ls = estimate_ls_interp(rx_grid, p.pci, p.ssb_index, pilot_mode=mode)
            h_prac = estimate_lmmse_practical(
                rx_grid, p.pci, p.ssb_index, noise_var=None, pilot_mode=mode
            )
            h_ora = estimate_lmmse_oracle(
                rx_grid,
                p.pci,
                p.ssb_index,
                delay_spread_ns=p.delay_spread_ns,
                doppler_hz=p.doppler_hz,
                noise_var=sample.nv_true,
                pilot_mode=mode,
            )

            results[(mode, "ls")].append(compute_nmse(h_ls, h_true))
            results[(mode, "practical_lmmse")].append(compute_nmse(h_prac, h_true))
            results[(mode, "oracle_lmmse")].append(compute_nmse(h_ora, h_true))

    mean_nmse = {k: float(np.mean(v)) for k, v in results.items()}

    # Print summary for test report visibility
    print(f"\n[SNR = {snr_db:.1f} dB, N = {num_trials} TDL-B/CDL-B trials]")
    for mode in ("dmrs_only", "dmrs_pss_sss"):
        ls_m = mean_nmse[(mode, "ls")]
        pr_m = mean_nmse[(mode, "practical_lmmse")]
        or_m = mean_nmse[(mode, "oracle_lmmse")]
        print(
            f"  {mode:12s} | LS: {ls_m:.4f} ({10*math.log10(ls_m):6.2f} dB) "
            f"| Practical LMMSE: {pr_m:.4f} ({10*math.log10(pr_m):6.2f} dB) "
            f"| Oracle LMMSE: {or_m:.4f} ({10*math.log10(or_m):6.2f} dB)"
        )

    for mode in ("dmrs_only", "dmrs_pss_sss"):
        assert mean_nmse[(mode, "oracle_lmmse")] <= mean_nmse[(mode, "practical_lmmse")], (
            f"Expected Oracle <= Practical LMMSE at {snr_db} dB ({mode}): "
            f"{mean_nmse[(mode, 'oracle_lmmse')]:.5f} vs {mean_nmse[(mode, 'practical_lmmse')]:.5f}"
        )
        assert mean_nmse[(mode, "practical_lmmse")] < mean_nmse[(mode, "ls")], (
            f"Expected Practical LMMSE < LS at {snr_db} dB ({mode}): "
            f"{mean_nmse[(mode, 'practical_lmmse')]:.5f} vs {mean_nmse[(mode, 'ls')]:.5f}"
        )

    # 398 RE must improve or match 144 RE on the full SSB grid for LMMSE baselines
    assert (
        mean_nmse[("dmrs_pss_sss", "oracle_lmmse")]
        <= mean_nmse[("dmrs_only", "oracle_lmmse")]
    )
    assert (
        mean_nmse[("dmrs_pss_sss", "practical_lmmse")]
        <= mean_nmse[("dmrs_only", "practical_lmmse")]
    )


def test_empirical_oracle_lmmse_strict_lower_bound() -> None:
    """Empirical Oracle LMMSE must beat Practical LMMSE even at low SNR (-5 dB) on TDL-C 300 ns."""
    from src.baselines.lmmse import (
        compute_empirical_covariance,
        estimate_lmmse_empirical_oracle,
    )

    # Independent calibration channels (strictly separate seed)
    cal_cfg = ChannelConfig(
        models=("TDL-C",),
        snr_db_range=(0.0, 0.0),
        delay_spread_ns_range=(300.0, 300.0),
        doppler_hz_range=(9.72, 9.72),
        num_bursts=1,
        rf_impairments=False,
        seed=99001,
    )
    cal_gen = SionnaSSBChannelGenerator(config=cal_cfg)
    cal_samples = cal_gen.generate_batch(num_realizations=300)
    cal_h = np.stack([s.h_true[0] for s in cal_samples], axis=0)
    cov_tdlc = compute_empirical_covariance(cal_h)
    assert cov_tdlc.shape == (960, 960)
    assert np.allclose(cov_tdlc, cov_tdlc.conj().T, atol=1e-10)

    # Disjoint test realizations at -5 dB
    test_cfg = ChannelConfig(
        models=("TDL-C",),
        snr_db_range=(-5.0, -5.0),
        delay_spread_ns_range=(300.0, 300.0),
        doppler_hz_range=(9.72, 9.72),
        num_bursts=1,
        rf_impairments=False,
        seed=99002,
    )
    test_gen = SionnaSSBChannelGenerator(config=test_cfg)
    pbch_rng = np.random.default_rng(7000)
    emp_nmses, prac_nmses = [], []
    for i in range(20):
        p = test_gen.sample_params(realization_id=i)
        tx_grid = build_ssb_grid(p.pci, p.ssb_index, _random_pbch_qpsk(pbch_rng))
        s = test_gen.generate_realization(realization_id=i, tx_grid=tx_grid, params=p)
        rx_g, h_tr = s.rx[0], s.h_true[0]
        h_emp = estimate_lmmse_empirical_oracle(
            rx_g, p.pci, p.ssb_index, cov_tdlc, s.nv_true, pilot_mode="dmrs_pss_sss"
        )
        h_prac = estimate_lmmse_practical(
            rx_g, p.pci, p.ssb_index, noise_var=None, pilot_mode="dmrs_pss_sss"
        )
        emp_nmses.append(compute_nmse(h_emp, h_tr))
        prac_nmses.append(compute_nmse(h_prac, h_tr))

    assert float(np.mean(emp_nmses)) < float(np.mean(prac_nmses))
