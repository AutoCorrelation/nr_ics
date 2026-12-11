"""Unit and 3GPP TD channel tests for DFT-CE, Genie-Aligned Empirical LMMSE, and FLOPs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.baselines import (
    DEFAULT_EXTRA_TAPS,
    DEFAULT_SSB_CP_TAPS,
    PILOT_COUNTS,
    compute_empirical_covariance,
    compute_td_rf_phase_factor,
    derotate_channel_grids,
    estimate_classical_flops,
    estimate_dft_ce,
    estimate_lmmse_empirical_oracle,
    estimate_ls_interp,
)
from src.data.td_channel import (
    SionnaTDSSBChannelGenerator,
    TDChannelConfig,
    TDRealizationParams,
)
from src.standard.sequences import (
    PBCH_NUM_RE,
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    build_ssb_grid,
    ssb_resource_grid_masks,
)


def _compute_nmse(h_hat: np.ndarray, h_true: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        diff = h_hat[mask] - h_true[mask]
        ref = h_true[mask]
    else:
        diff = h_hat - h_true
        ref = h_true
    num = float(np.sum(np.abs(diff) ** 2))
    den = float(np.sum(np.abs(ref) ** 2))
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


@pytest.mark.parametrize("pilot_mode", ["dmrs_only", "dmrs_sss", "dmrs_pss_sss"])
@pytest.mark.parametrize("v_shift", [0, 1, 2, 3])
def test_dft_ce_shapes_modes_and_rx_gain_invariance(
    pilot_mode: str, v_shift: int
) -> None:
    """Verify DFT-CE shapes, modes, v=0..3, 25x RX gain invariance, and invalid bounds."""
    assert DEFAULT_SSB_CP_TAPS == 17
    assert DEFAULT_EXTRA_TAPS == 4

    rng = np.random.default_rng(3100 + v_shift)
    pci = 100 + v_shift
    ssb_index = v_shift % 8
    gain = 25.0

    tx_grid = build_ssb_grid(pci, ssb_index, pbch_symbols=_random_pbch_qpsk(rng))
    h_true = _make_smooth_channel(rng, delay_spread_ns=60.0, doppler_hz=5.0)
    noise = math.sqrt(0.05 / 2.0) * (
        rng.standard_normal(h_true.shape) + 1j * rng.standard_normal(h_true.shape)
    )
    rx_base = h_true * tx_grid + noise
    rx_scaled = gain * rx_base

    h_base = estimate_dft_ce(rx_base, pci, ssb_index, pilot_mode=pilot_mode)
    h_scaled = estimate_dft_ce(rx_scaled, pci, ssb_index, pilot_mode=pilot_mode)

    assert h_base.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
    assert h_base.dtype == np.complex128
    assert np.all(np.isfinite(h_base))
    assert np.allclose(h_scaled, gain * h_base, rtol=1e-12, atol=1e-12)
    assert np.isclose(
        _compute_nmse(h_scaled, gain * h_true),
        _compute_nmse(h_base, h_true),
        rtol=1e-12,
    )

    if pilot_mode in ("dmrs_only", "dmrs_sss"):
        assert np.allclose(h_base[:, 0], h_base[:, 1], atol=1e-12)

    if v_shift == 0 and pilot_mode == "dmrs_only":
        for bad_kwargs in (
            {"l_pos": 0, "l_neg": 4},
            {"l_pos": 241, "l_neg": 0},
            {"l_pos": 21, "l_neg": -1},
            {"l_pos": 1, "l_neg": 240},
            {"l_pos": 200, "l_neg": 41},
            {"sym2_mode": "invalid"},
        ):
            with pytest.raises(ValueError):
                estimate_dft_ce(rx_base, pci, ssb_index, **bad_kwargs)


def test_dft_ce_sym2_freq_only_48_independence_and_gain_invariance() -> None:
    """Verify sym2_mode='freq_only_48' uses zero time-axis info on symbol 2 PBCH bands."""
    rng = np.random.default_rng(3333)
    pci = 17
    ssb_index = 2
    tx_grid = build_ssb_grid(pci, ssb_index, pbch_symbols=_random_pbch_qpsk(rng))
    h_true = _make_smooth_channel(rng, delay_spread_ns=100.0, doppler_hz=10.0)
    rx_base = h_true * tx_grid + math.sqrt(0.05 / 2.0) * (
        rng.standard_normal(h_true.shape) + 1j * rng.standard_normal(h_true.shape)
    )

    h_bridge = estimate_dft_ce(
        rx_base, pci, ssb_index, pilot_mode="dmrs_only", sym2_mode="time_bridge"
    )
    h_freq = estimate_dft_ce(
        rx_base, pci, ssb_index, pilot_mode="dmrs_only", sym2_mode="freq_only_48"
    )
    assert h_freq.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
    assert np.all(np.isfinite(h_freq))
    # Symbols 1 and 3 must be bit-for-bit identical between modes
    assert np.allclose(h_freq[:, 1], h_bridge[:, 1], atol=1e-12)
    assert np.allclose(h_freq[:, 3], h_bridge[:, 3], atol=1e-12)

    # Perturbing symbols 1 and 3 must NOT change symbol 2 PBCH bands (0..47, 192..239) in freq_only_48!
    rx_pert = rx_base.copy()
    rx_pert[:, 1] *= 5.0
    rx_pert[:, 3] *= -3.0
    h_freq_pert = estimate_dft_ce(
        rx_pert, pci, ssb_index, pilot_mode="dmrs_only", sym2_mode="freq_only_48"
    )
    assert np.allclose(h_freq_pert[:48, 2], h_freq[:48, 2], atol=1e-12)
    assert np.allclose(h_freq_pert[192:, 2], h_freq[192:, 2], atol=1e-12)

    # Exact 25x RX gain invariance
    h_freq_scaled = estimate_dft_ce(
        25.0 * rx_base, pci, ssb_index, pilot_mode="dmrs_only", sym2_mode="freq_only_48"
    )
    assert np.allclose(h_freq_scaled, 25.0 * h_freq, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sto_samples", [8.0, -8.0])
def test_dft_ce_preserves_late_and_early_sto(sto_samples: float) -> None:
    """2-sided DFT-CE (l_neg=4) avoids late-STO (+8) catastrophic loss of 1-sided (l_neg=0)."""
    rng = np.random.default_rng(4200 + int(sto_samples))
    pci = 42
    ssb_index = 1
    tx_grid = build_ssb_grid(pci, ssb_index, pbch_symbols=_random_pbch_qpsk(rng))

    # Synthetic causal multipath channel rotated by exact TD STO phase
    h_freq = _make_smooth_channel(rng, delay_spread_ns=150.0, doppler_hz=10.0)
    rot, cfo_att = compute_td_rf_phase_factor(cfo_hz=0.0, sto_samples=sto_samples)
    h_true = cfo_att * rot * h_freq

    # 1) Noiseless check
    rx_clean = h_true * tx_grid
    h_2sided_clean = estimate_dft_ce(
        rx_clean, pci, ssb_index, pilot_mode="dmrs_only", l_pos=21, l_neg=4
    )
    h_1sided_clean = estimate_dft_ce(
        rx_clean, pci, ssb_index, pilot_mode="dmrs_only", l_pos=21, l_neg=0
    )
    nmse_2s_clean = _compute_nmse(h_2sided_clean, h_true)
    nmse_1s_clean = _compute_nmse(h_1sided_clean, h_true)

    assert nmse_2s_clean < 0.02, (
        f"2-sided DFT-CE noiseless NMSE too high at STO={sto_samples}: {nmse_2s_clean:.4f}"
    )
    if sto_samples > 0.0:
        assert nmse_1s_clean > 0.5, (
            f"Expected 1-sided DFT-CE catastrophic failure at late STO={sto_samples}, "
            f"got {nmse_1s_clean:.4f}"
        )
        assert nmse_2s_clean < 0.05 * nmse_1s_clean

    # 2) Noisy check (SNR = 5 dB averaged over 8 noise realizations)
    nv = 10.0 ** (-5.0 / 10.0)
    nmses_2s, nmses_1s, nmses_ls = [], [], []
    for _ in range(8):
        noise = math.sqrt(nv / 2.0) * (
            rng.standard_normal(h_true.shape) + 1j * rng.standard_normal(h_true.shape)
        )
        rx_noisy = rx_clean + noise
        h_2sided_noisy = estimate_dft_ce(
            rx_noisy, pci, ssb_index, pilot_mode="dmrs_only", l_pos=21, l_neg=4
        )
        h_1sided_noisy = estimate_dft_ce(
            rx_noisy, pci, ssb_index, pilot_mode="dmrs_only", l_pos=21, l_neg=0
        )
        h_ls_noisy = estimate_ls_interp(
            rx_noisy, pci, ssb_index, pilot_mode="dmrs_only"
        )
        nmses_2s.append(_compute_nmse(h_2sided_noisy, h_true))
        nmses_1s.append(_compute_nmse(h_1sided_noisy, h_true))
        nmses_ls.append(_compute_nmse(h_ls_noisy, h_true))

    nmse_2s_noisy = float(np.mean(nmses_2s))
    nmse_1s_noisy = float(np.mean(nmses_1s))
    nmse_ls_noisy = float(np.mean(nmses_ls))

    assert nmse_2s_noisy < 0.12
    assert nmse_2s_noisy < 0.65 * nmse_ls_noisy
    if sto_samples > 0.0:
        assert nmse_2s_noisy < 0.25 * nmse_1s_noisy


def test_td_rf_phase_factor_matches_td_channel_exactly() -> None:
    """Verify derotate_channel_grids matches SionnaTDSSBChannelGenerator impaired vs clean CIR."""
    seed = 54321
    n_samples = 6
    tx_rng = np.random.default_rng(7777)

    base_params = [
        TDRealizationParams(
            realization_id=i,
            channel_model="CDL-C",
            snr_db=10.0,
            delay_spread_ns=300.0,
            ue_speed_kmh=30.0,
            ue_speed_mps=30.0 / 3.6,
            doppler_hz=(30.0 / 3.6) * 3.5e9 / 299_792_458.0,
            pci=100 + i,
            ssb_index=i % 8,
            cfo_bs_hz=0.0,
            cfo_ue_hz=0.0,
            cfo_hz=0.0,
            sto_samples=0.0,
        )
        for i in range(n_samples)
    ]
    cfos = np.array([-525.0, -210.5, 0.0, 125.0, 380.2, 525.0], dtype=np.float64)
    stos = np.array([-8.0, -3.4, 0.0, 2.7, 5.5, 8.0], dtype=np.float64)
    impaired_params = [
        TDRealizationParams(
            realization_id=p.realization_id,
            channel_model=p.channel_model,
            snr_db=p.snr_db,
            delay_spread_ns=p.delay_spread_ns,
            ue_speed_kmh=p.ue_speed_kmh,
            ue_speed_mps=p.ue_speed_mps,
            doppler_hz=p.doppler_hz,
            pci=p.pci,
            ssb_index=p.ssb_index,
            cfo_bs_hz=float(cfos[i]),
            cfo_ue_hz=0.0,
            cfo_hz=float(cfos[i]),
            sto_samples=float(stos[i]),
        )
        for i, p in enumerate(base_params)
    ]
    fixed_tx = {
        p.pci: build_ssb_grid(p.pci, p.ssb_index, _random_pbch_qpsk(tx_rng))
        for p in base_params
    }

    cfg_clean = TDChannelConfig(
        models=("CDL-C",),
        td_impairments_enabled=False,
        device="cpu",
        seed=seed,
    )
    gen_clean = SionnaTDSSBChannelGenerator(config=cfg_clean, seed=seed)
    clean_samples = gen_clean.generate_batch(
        params_list=base_params,
        tx_grid_fn=lambda p: fixed_tx[p.pci],
        add_noise=False,
    )

    cfg_imp = TDChannelConfig(
        models=("CDL-C",),
        td_impairments_enabled=True,
        device="cpu",
        seed=seed,
    )
    gen_imp = SionnaTDSSBChannelGenerator(config=cfg_imp, seed=seed)
    imp_samples = gen_imp.generate_batch(
        params_list=impaired_params,
        tx_grid_fn=lambda p: fixed_tx[p.pci],
        add_noise=False,
    )

    h_clean = np.stack([s.h_true[0] for s in clean_samples], axis=0).astype(np.complex128)
    h_imp = np.stack([s.h_true[0] for s in imp_samples], axis=0).astype(np.complex128)
    h_derot = derotate_channel_grids(h_imp, cfo_hz=cfos, sto_samples=stos)

    max_err = float(np.max(np.abs(h_derot - h_clean)))
    assert max_err < 1e-5, f"Derotated H_true mismatch vs clean TD H_true: {max_err}"

    # Also verify single-sample compute_td_rf_phase_factor matches vectorized derotation
    for i in range(n_samples):
        rot_i, att_i = compute_td_rf_phase_factor(float(cfos[i]), float(stos[i]))
        assert np.allclose(np.abs(rot_i), 1.0, atol=1e-12)
        h_single = h_imp[i] * rot_i.conj() / att_i
        assert np.allclose(h_single, h_derot[i], atol=1e-12)


@pytest.mark.parametrize("snr_db", [0.0, -5.0])
def test_genie_aligned_empirical_oracle_beats_unaligned_and_dft_and_ls_on_3gpp_td(
    snr_db: float,
) -> None:
    """Verify strict 576-RE PBCH+DM-RS NMSE ordering on 3GPP CDL-C 300ns 30km/h TD channel."""
    # Disjoint calibration seed for empirical covariance
    cal_cfg = TDChannelConfig(
        models=("CDL-C",),
        delay_spread_ns_range=(300.0, 300.0),
        ue_speed_kmh_range=(30.0, 30.0),
        ue_speed_mixture_kmh=None,
        snr_db_range=(10.0, 10.0),
        td_impairments_enabled=True,
        cfo_bs_ppm_range=(-0.05, 0.05),
        cfo_ue_ppm_range=(-0.1, 0.1),
        sto_samples_range=(-8.0, 8.0),
        device="cpu",
        seed=88001,
    )
    cal_gen = SionnaTDSSBChannelGenerator(config=cal_cfg, seed=88001)
    cal_pbch_rng = np.random.default_rng(88101)
    cal_samples = cal_gen.generate_batch(
        num_realizations=350,
        tx_grid_fn=lambda p: build_ssb_grid(
            p.pci, p.ssb_index, _random_pbch_qpsk(cal_pbch_rng)
        ),
        batch_size=32,
        add_noise=False,
    )
    cal_h = np.stack([s.h_true[0] for s in cal_samples], axis=0)
    cal_cfo = np.array([s.params.cfo_hz for s in cal_samples], dtype=np.float64)
    cal_sto = np.array([s.params.sto_samples for s in cal_samples], dtype=np.float64)

    cov_unaligned = compute_empirical_covariance(cal_h)
    cov_aligned = compute_empirical_covariance(
        derotate_channel_grids(cal_h, cfo_hz=cal_cfo, sto_samples=cal_sto)
    )

    # Disjoint test split at target SNR
    test_seed = 99001 + int(abs(snr_db) * 10)
    test_cfg = TDChannelConfig(
        models=("CDL-C",),
        delay_spread_ns_range=(300.0, 300.0),
        ue_speed_kmh_range=(30.0, 30.0),
        ue_speed_mixture_kmh=None,
        snr_db_range=(snr_db, snr_db),
        td_impairments_enabled=True,
        cfo_bs_ppm_range=(-0.05, 0.05),
        cfo_ue_ppm_range=(-0.1, 0.1),
        sto_samples_range=(-8.0, 8.0),
        device="cpu",
        seed=test_seed,
    )
    test_gen = SionnaTDSSBChannelGenerator(config=test_cfg, seed=test_seed)
    test_pbch_rng = np.random.default_rng(test_seed + 500)
    test_samples = test_gen.generate_batch(
        num_realizations=24,
        tx_grid_fn=lambda p: build_ssb_grid(
            p.pci, p.ssb_index, _random_pbch_qpsk(test_pbch_rng)
        ),
        batch_size=24,
        add_noise=True,
    )

    nmse_genie: list[float] = []
    nmse_unaligned: list[float] = []
    nmse_dft: list[float] = []
    nmse_ls: list[float] = []

    for s in test_samples:
        rx_g = s.rx[0].astype(np.complex128)
        h_tr = s.h_true[0].astype(np.complex128)
        p = s.params
        masks = ssb_resource_grid_masks(p.pci)
        mask_576 = masks["pbch"] | masks["dmrs"]

        h_genie = estimate_lmmse_empirical_oracle(
            rx_g,
            p.pci,
            p.ssb_index,
            cov_aligned,
            s.nv_true,
            pilot_mode="dmrs_only",
            cfo_hz=p.cfo_hz,
            sto_samples=p.sto_samples,
        )
        h_unaligned = estimate_lmmse_empirical_oracle(
            rx_g,
            p.pci,
            p.ssb_index,
            cov_unaligned,
            s.nv_true,
            pilot_mode="dmrs_only",
        )
        h_dft = estimate_dft_ce(rx_g, p.pci, p.ssb_index, pilot_mode="dmrs_only")
        h_ls = estimate_ls_interp(rx_g, p.pci, p.ssb_index, pilot_mode="dmrs_only")

        nmse_genie.append(_compute_nmse(h_genie, h_tr, mask_576))
        nmse_unaligned.append(_compute_nmse(h_unaligned, h_tr, mask_576))
        nmse_dft.append(_compute_nmse(h_dft, h_tr, mask_576))
        nmse_ls.append(_compute_nmse(h_ls, h_tr, mask_576))

    m_genie = float(np.mean(nmse_genie))
    m_unaligned = float(np.mean(nmse_unaligned))
    m_dft = float(np.mean(nmse_dft))
    m_ls = float(np.mean(nmse_ls))

    print(
        f"\n[CDL-C 300ns 30km/h TD, SNR={snr_db:+.1f} dB, 576-RE PBCH+DM-RS NMSE]\n"
        f"  Genie-Aligned Empirical Oracle : {m_genie:.5f} ({10*math.log10(m_genie):6.2f} dB)\n"
        f"  Unaligned Empirical LMMSE      : {m_unaligned:.5f} ({10*math.log10(m_unaligned):6.2f} dB)\n"
        f"  2-Sided DFT-CE                 : {m_dft:.5f} ({10*math.log10(m_dft):6.2f} dB)\n"
        f"  LS + 2D Interp                 : {m_ls:.5f} ({10*math.log10(m_ls):6.2f} dB)"
    )

    assert m_genie < m_unaligned
    assert m_genie < m_dft < m_ls


@pytest.mark.parametrize("n_out", [576, 960])
def test_classical_flops_calculator(n_out: int) -> None:
    """Verify FLOPs breakdown accounting and strict complexity ordering."""
    for pilot_mode, expected_np in PILOT_COUNTS.items():
        for method in (
            "ls_interp",
            "dft_ce_freq_only",
            "dft_ce",
            "empirical_oracle_lmmse",
            "practical_lmmse",
            "oracle_lmmse",
        ):
            for include_chol in (True, False):
                res = estimate_classical_flops(
                    method=method,
                    pilot_mode=pilot_mode,
                    n_out=n_out,
                    include_cholesky=include_chol,
                )
                assert set(res.keys()) == {
                    "method",
                    "pilot_mode",
                    "n_pilots",
                    "n_out",
                    "total_flops",
                    "mflops",
                    "breakdown",
                    "notes",
                }
                assert res["method"] == method
                assert res["pilot_mode"] == pilot_mode
                assert res["n_pilots"] == expected_np
                assert res["n_out"] == n_out
                assert isinstance(res["total_flops"], int)
                assert res["total_flops"] == sum(res["breakdown"].values())
                assert res["mflops"] == res["total_flops"] / 1e6
                assert isinstance(res["notes"], str) and len(res["notes"]) > 0

        f_ls = estimate_classical_flops("ls_interp", pilot_mode=pilot_mode, n_out=n_out)
        f_dft_freq = estimate_classical_flops(
            "dft_ce_freq_only", pilot_mode=pilot_mode, n_out=n_out
        )
        f_dft = estimate_classical_flops("dft_ce", pilot_mode=pilot_mode, n_out=n_out)
        f_emp_pre = estimate_classical_flops(
            "empirical_oracle_lmmse",
            pilot_mode=pilot_mode,
            n_out=n_out,
            include_cholesky=False,
        )
        f_emp_chol = estimate_classical_flops(
            "empirical_oracle_lmmse",
            pilot_mode=pilot_mode,
            n_out=n_out,
            include_cholesky=True,
        )
        if pilot_mode == "dmrs_only":
            if n_out == 576:
                assert "time_linear_interp" not in f_ls["breakdown"]
                assert f_ls["total_flops"] == 3456
            else:
                assert f_ls["breakdown"].get("time_linear_interp") == 576
                assert f_ls["total_flops"] == 4032
            assert "time_linear_interp" not in f_dft_freq["breakdown"]
            assert f_dft_freq["total_flops"] < f_dft["total_flops"]
            print(
                f"\n[FLOPs dmrs_only, n_out={n_out}] "
                f"LS={f_ls['total_flops']} ({f_ls['mflops']:.4f}M) < "
                f"DFT-1DFreq={f_dft_freq['total_flops']} ({f_dft_freq['mflops']:.4f}M) < "
                f"DFT-Bridge={f_dft['total_flops']} ({f_dft['mflops']:.4f}M) < "
                f"LMMSE(pre)={f_emp_pre['total_flops']} ({f_emp_pre['mflops']:.4f}M) < "
                f"LMMSE(chol)={f_emp_chol['total_flops']} ({f_emp_chol['mflops']:.4f}M)"
            )
        assert (
            f_ls["total_flops"]
            < f_dft_freq["total_flops"]
            <= f_dft["total_flops"]
            < f_emp_pre["total_flops"]
            < f_emp_chol["total_flops"]
        )

    with pytest.raises(ValueError):
        estimate_classical_flops("unknown_method")
    with pytest.raises(ValueError):
        estimate_classical_flops("dft_ce", n_out=0)
    with pytest.raises(ValueError):
        estimate_classical_flops("dft_ce", l_pos=200, l_neg=50)
