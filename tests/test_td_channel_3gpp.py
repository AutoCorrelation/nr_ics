"""Unit and integration tests for 3GPP 3.5 GHz (n78) 1T1R TD SSB channel generator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from scripts.generate_data import make_3gpp_tx_grid_fn
from scripts.generate_dataset_3gpp_3p5g import main as generate_main
from scripts.generate_dataset_3gpp_3p5g import run_sanity_checks
from src.data.dataset import SSBChannelDataset, verify_no_data_leakage
from src.data.td_channel import (
    SionnaTDSSBChannelGenerator,
    TDChannelConfig,
    TDRealizationParams,
    kmh_to_mps,
    speed_mps_to_doppler_hz,
)


def _active_mask(tx_grid: np.ndarray) -> np.ndarray:
    return np.abs(tx_grid) > 0.0


def _make_fixed_params(
    *,
    realization_id: int = 0,
    channel_model: str = "CDL-C",
    snr_db: float = 20.0,
    delay_spread_ns: float = 30.0,
    ue_speed_kmh: float = 0.0,
    cfo_hz: float = 0.0,
    sto_samples: float = 0.0,
    pci: int = 123,
    ssb_index: int = 2,
) -> TDRealizationParams:
    speed_mps = kmh_to_mps(ue_speed_kmh)
    return TDRealizationParams(
        realization_id=realization_id,
        channel_model=channel_model,
        snr_db=snr_db,
        delay_spread_ns=delay_spread_ns,
        ue_speed_kmh=ue_speed_kmh,
        ue_speed_mps=speed_mps,
        doppler_hz=speed_mps_to_doppler_hz(speed_mps, 3.5e9),
        pci=pci,
        ssb_index=ssb_index,
        cfo_bs_hz=0.0,
        cfo_ue_hz=cfo_hz,
        cfo_hz=cfo_hz,
        sto_samples=sto_samples,
    )


def test_td_config_from_dict_and_json(tmp_path: Path) -> None:
    """Verify TDChannelConfig supports both flat and nested JSON schemas."""
    nested_cfg = {
        "seed": 20261215,
        "carrier_frequency_hz": 3.5e9,
        "ofdm": {
            "subcarrier_spacing_hz": 30e3,
            "n_fft": 1024,
            "n_cp": 72,
            "sampling_frequency_hz": 30.72e6,
            "pad_adjacent_symbols": True,
        },
        "channel": {
            "models": ["CDL-C", "CDL-D"],
            "stratified_models": True,
            "delay_spread_ns_range": [50.0, 400.0],
            "ue_speed_kmh_range": [0.0, 150.0],
            "ue_speed_mixture_kmh": [
                [0.0, 10.0, 0.30],
                [10.0, 50.0, 0.40],
                [50.0, 150.0, 0.30],
            ],
            "snr_db_range": [-15.0, 10.0],
            "normalize_channel": True,
            "device": "auto",
        },
        "residual_rf": {
            "cfo_bs_ppm_range": [-0.05, 0.05],
            "cfo_ue_ppm_range": [-0.1, 0.1],
            "sto_samples_range": [-8.0, 8.0],
        },
    }
    cfg_path = tmp_path / "data_3gpp_3p5g.json"
    cfg_path.write_text(json.dumps(nested_cfg), encoding="utf-8")

    cfg = TDChannelConfig.from_json(cfg_path)
    assert cfg.carrier_frequency_hz == pytest.approx(3.5e9)
    assert cfg.n_fft == 1024
    assert cfg.n_cp == 72
    assert cfg.sampling_frequency_hz == pytest.approx(30.72e6)
    assert cfg.models == ("CDL-C", "CDL-D")
    assert cfg.stratified_models is True
    assert cfg.delay_spread_ns_range == (50.0, 400.0)
    assert cfg.snr_db_range == (-15.0, 10.0)
    assert cfg.cfo_bs_ppm_range == (-0.05, 0.05)
    assert cfg.cfo_ue_ppm_range == (-0.1, 0.1)
    assert cfg.sto_samples_range == (-8.0, 8.0)

    repo_cfg = Path(__file__).resolve().parents[1] / "configs" / "data_3gpp_3p5g.json"
    assert repo_cfg.is_file(), f"Expected canonical config at {repo_cfg}"
    cfg_repo = TDChannelConfig.from_json(repo_cfg)
    assert cfg_repo.carrier_frequency_hz == pytest.approx(3.5e9)
    assert cfg_repo.subcarrier_spacing_hz == pytest.approx(30e3)
    assert cfg_repo.n_fft == 1024
    assert cfg_repo.n_cp == 72
    assert cfg_repo.sampling_frequency_hz == pytest.approx(30.72e6)
    assert cfg_repo.num_ssb_subcarriers == 240
    assert cfg_repo.num_ssb_symbols == 4
    assert cfg_repo.num_bursts == 1
    assert cfg_repo.num_tx_ant == 1
    assert cfg_repo.num_rx_ant == 1
    assert cfg_repo.antenna_config_label == "1T1R"
    assert cfg_repo.models == ("CDL-C", "CDL-D")
    assert cfg_repo.stratified_models is True
    assert cfg_repo.delay_spread_ns_range == (50.0, 400.0)
    assert cfg_repo.delay_spread_distribution == "log_uniform"
    assert cfg_repo.ue_speed_kmh_range == (0.0, 150.0)
    assert cfg_repo.ue_speed_mixture_kmh == (
        (0.0, 10.0, 0.30),
        (10.0, 50.0, 0.40),
        (50.0, 150.0, 0.30),
    )
    assert cfg_repo.snr_db_range == (-15.0, 10.0)
    assert cfg_repo.snr_definition == "per_active_ssb_re_rx_snr_es_n0"
    assert cfg_repo.pci_range == (0, 1007)
    assert cfg_repo.ssb_index_range == (0, 7)
    assert cfg_repo.normalize_channel is True
    assert cfg_repo.device == "auto"
    assert cfg_repo.td_impairments_enabled is True
    assert cfg_repo.include_cp_isi is True
    assert cfg_repo.include_cfo_ici is True
    assert cfg_repo.pad_adjacent_symbols is True
    assert cfg_repo.cfo_bs_ppm_range == (-0.05, 0.05)
    assert cfg_repo.cfo_ue_ppm_range == (-0.1, 0.1)
    assert cfg_repo.sto_samples_range == (-8.0, 8.0)
    assert cfg_repo.sto_sign_convention == "positive_late_fft_window"
    assert cfg_repo.seed == 20261215

    # Verify unsupported config overrides raise ValueError rather than silently defaulting
    with pytest.raises(ValueError, match="num_bursts"):
        TDChannelConfig.from_dict({"num_bursts": 2})
    with pytest.raises(ValueError, match="1T1R"):
        TDChannelConfig.from_dict({"antenna": {"num_tx_ant": 1, "num_rx_ant": 4}})
    with pytest.raises(ValueError, match="sto_sign_convention"):
        TDChannelConfig.from_dict(
            {"time_domain_impairments": {"sto_sign_convention": "negative_late_fft_window"}}
        )
    with pytest.raises(ValueError, match="include_cp_isi"):
        TDChannelConfig.from_dict({"time_domain_impairments": {"include_cp_isi": False}})

    # Verify l_max covers CDL-D max path delay at 400 ns (5.01 us -> ~154 samples) without truncation
    gen_check = SionnaTDSSBChannelGenerator(config=cfg_repo, seed=42)
    ch_d = gen_check._build_sionna_channel("CDL-D", 0.0)
    _, tau_d = ch_d(
        batch_size=1,
        num_time_steps=1,
        sampling_frequency=cfg_repo.sampling_frequency_hz,
    )
    max_lag_cdl_d_400ns = float(tau_d.max().item()) * 4.0 * cfg_repo.sampling_frequency_hz
    assert gen_check.l_max >= max_lag_cdl_d_400ns + 6.0, (
        f"l_max={gen_check.l_max} truncates CDL-D 400 ns max lag ({max_lag_cdl_d_400ns:.2f})"
    )


def test_sto_sign_and_fractional_accuracy_noiseless() -> None:
    """Test 1: Exact noiseless STO sign and fractional accuracy (< 1e-3, NMSE < -60 dB)."""
    cfg = TDChannelConfig(seed=101, pad_adjacent_symbols=True)
    tx_grid_fn = make_3gpp_tx_grid_fn(seed=101)
    p_base = _make_fixed_params(
        channel_model="CDL-C",
        delay_spread_ns=30.0,
        ue_speed_kmh=0.0,
        cfo_hz=0.0,
        sto_samples=0.0,
    )
    tx_grid = tx_grid_fn(p_base)
    mask = _active_mask(tx_grid)

    # 1A) Real CDL-C 30 ns static channel: early STO inside CP stays zero-ISI
    # At sto=-7.3 (sto_int=-7 <= l_min=-6), even non-causal sinc taps stay strictly inside symbol l
    gen_73 = SionnaTDSSBChannelGenerator(config=cfg, seed=202)
    sample_73 = gen_73.generate_realization(
        realization_id=0,
        tx_grid=tx_grid,
        params=_make_fixed_params(
            channel_model="CDL-C",
            delay_spread_ns=30.0,
            ue_speed_kmh=0.0,
            cfo_hz=0.0,
            sto_samples=-7.3,
        ),
        add_noise=False,
    )
    h_est_73 = sample_73.rx[0][mask] / tx_grid[mask]
    h_ref_73 = sample_73.h_true[0][mask]
    rel_err_73 = float(np.max(np.abs(h_est_73 - h_ref_73)) / np.mean(np.abs(h_ref_73)))
    nmse_73_db = 10.0 * math.log10(
        float(np.mean(np.abs(h_est_73 - h_ref_73) ** 2) / np.mean(np.abs(h_ref_73) ** 2))
    )
    assert rel_err_73 < 1e-3, f"STO=-7.3: rel_err={rel_err_73:.4e} >= 1e-3"
    assert nmse_73_db < -60.0, f"STO=-7.3: NMSE={nmse_73_db:.2f} dB >= -60 dB"

    # At sto=-4.0 (sto_int=-4), only 2 non-causal l_min=-6 sidelobe samples touch l+1 (< -50 dB)
    gen_40 = SionnaTDSSBChannelGenerator(config=cfg, seed=202)
    sample_40 = gen_40.generate_realization(
        realization_id=0,
        tx_grid=tx_grid,
        params=_make_fixed_params(
            channel_model="CDL-C",
            delay_spread_ns=30.0,
            ue_speed_kmh=0.0,
            cfo_hz=0.0,
            sto_samples=-4.0,
        ),
        add_noise=False,
    )
    h_est_40 = sample_40.rx[0][mask] / tx_grid[mask]
    h_ref_40 = sample_40.h_true[0][mask]
    nmse_40_db = 10.0 * math.log10(
        float(np.mean(np.abs(h_est_40 - h_ref_40) ** 2) / np.mean(np.abs(h_ref_40) ** 2))
    )
    assert nmse_40_db < -50.0, f"STO=-4.0: NMSE={nmse_40_db:.2f} dB >= -50 dB"

    # 1B) Early/late physical asymmetry on active 4-symbol SSB + phase slope sign check
    k_rel = np.arange(-120, 120, dtype=np.float64)
    p_ref0 = _make_fixed_params(delay_spread_ns=30.0, sto_samples=-4.0)
    gen_ref0 = SionnaTDSSBChannelGenerator(config=cfg, seed=777)
    s_ref0 = gen_ref0.generate_realization(0, tx_grid=tx_grid, params=p_ref0, add_noise=False)
    h_clean_no_sto = s_ref0.h_true[0] * np.exp(
        -1j * 2.0 * math.pi * k_rel[:, None] * (-4.0) / float(cfg.n_fft)
    )

    for sto in (-7.3, -4.0, 0.0, 4.25, 7.8):
        gen = SionnaTDSSBChannelGenerator(config=cfg, seed=777)
        p = _make_fixed_params(delay_spread_ns=30.0, sto_samples=sto)
        s = gen.generate_realization(0, tx_grid=tx_grid, params=p, add_noise=False)
        h_eq = s.rx[0] / np.where(mask, tx_grid, 1.0 + 0j)
        # Estimate STO from unwrapped phase slope on symbol 1 (all 240 SCs active)
        ratio_l1 = h_eq[:, 1] / h_clean_no_sto[:, 1]
        phase_l1 = np.unwrap(np.angle(ratio_l1))
        slope, _ = np.polyfit(k_rel, phase_l1, 1)
        est_sto = slope * float(cfg.n_fft) / (2.0 * math.pi)
        assert abs(est_sto - sto) < 0.05, (
            f"STO sign/slope mismatch for sto={sto}: estimated {est_sto:.4f}"
        )
        if sto >= 4.0:
            # Late FFT window steps into symbol l+1, producing genuine post-cursor ISI
            res_db = 10.0 * math.log10(
                float(
                    np.mean(np.abs(s.rx[0][mask] - s.h_true[0][mask] * tx_grid[mask]) ** 2)
                    / np.mean(np.abs(s.h_true[0][mask]) ** 2)
                )
            )
            assert -28.0 < res_db < -15.0, (
                f"Expected genuine post-cursor ISI for late STO={sto}, got {res_db:.2f} dB"
            )

    # 1C) Zero-ISI cyclic-extension verification across ALL 5 STOs (both signs) to < 1e-3
    gen_cyc = SionnaTDSSBChannelGenerator(config=cfg, seed=777)
    # Build a static short-delay FIR tap vector directly from generator's Sionna CDL-C 30ns
    ch = gen_cyc._build_sionna_channel("CDL-C", 0.0)
    a, tau = ch(batch_size=1, num_time_steps=gen_cyc.l_td, sampling_frequency=cfg.sampling_frequency_hz)
    tau_scaled = tau * (30.0 / 100.0)
    h_time_raw = gen_cyc._compute_discrete_taps(a, tau_scaled)
    c_norm = torch.sqrt(h_time_raw.abs().square().sum(dim=-1).mean(dim=-1))
    h_time = h_time_raw / c_norm.view(1, 1, 1)  # [1, L_td, L_taps]

    # Single-symbol cyclic buffer (period = n_fft = 1024 repeated 6 times) eliminates symbol boundary ISI
    spec_1 = torch.zeros((1, cfg.n_fft), dtype=torch.complex64, device=gen_cyc.device)
    spec_1[0, gen_cyc._fft_idx_t] = torch.as_tensor(
        tx_grid[:, 1], dtype=torch.complex64, device=gen_cyc.device
    )
    x_1024 = torch.fft.ifft(spec_1, n=cfg.n_fft, dim=-1, norm="ortho")  # [1, 1024]
    # Tile 7x and slice l_td samples starting so index n_ref aligns with x_1024[0]
    offset_in_tile = cfg.n_fft - (gen_cyc.n_ref % cfg.n_fft)
    x_cyc = x_1024.repeat(1, 8)[:, offset_in_tile : offset_in_tile + gen_cyc.l_td]
    y_cyc = gen_cyc._convolve_time_varying(h_time, x_cyc)[0]  # [L_td]

    h_freq_cyc = torch.matmul(h_time[0, gen_cyc.n_ref, :], gen_cyc._w_dtft)  # [240]
    for sto in (-7.3, -4.0, 0.0, 4.25, 7.8):
        sto_int = int(round(sto))
        sto_frac = sto - sto_int
        start = gen_cyc.n_ref + sto_int
        y_win = y_cyc[start : start + cfg.n_fft]
        y_ssb = torch.fft.fft(y_win, n=cfg.n_fft, norm="ortho")[gen_cyc._fft_idx_t]
        y_ssb = y_ssb * torch.exp(
            1j * 2.0 * math.pi * gen_cyc._k_rel_f64 * sto_frac / float(cfg.n_fft)
        ).to(torch.complex64)
        h_ref = (
            h_freq_cyc
            * torch.exp(1j * 2.0 * math.pi * gen_cyc._k_rel_f64 * sto / float(cfg.n_fft)).to(
                torch.complex64
            )
        ).cpu().numpy()
        h_est = y_ssb.cpu().numpy() / tx_grid[:, 1]
        rel_err = float(np.max(np.abs(h_est - h_ref)) / np.mean(np.abs(h_ref)))
        nmse_db = 10.0 * math.log10(
            float(np.mean(np.abs(h_est - h_ref) ** 2) / np.mean(np.abs(h_ref) ** 2))
        )
        assert rel_err < 1e-3, f"Cyclic STO={sto}: rel_err={rel_err:.4e} >= 1e-3"
        assert nmse_db < -60.0, f"Cyclic STO={sto}: NMSE={nmse_db:.2f} dB >= -60 dB"


def test_cp_overflow_isi_on_cdl_c_300ns() -> None:
    """Test 2: Verify real CP-overflow ISI on CDL-C 300 ns (noiseless, cfo=0)."""
    cfg = TDChannelConfig(seed=202, pad_adjacent_symbols=True)
    tx_grid = make_3gpp_tx_grid_fn(seed=202)(_make_fixed_params())
    mask = _active_mask(tx_grid)

    # Short-DS early-STO baseline (zero CP overflow)
    gen_short = SionnaTDSSBChannelGenerator(config=cfg, seed=202)
    s_short = gen_short.generate_realization(
        0,
        tx_grid=tx_grid,
        params=_make_fixed_params(
            channel_model="CDL-C", delay_spread_ns=30.0, sto_samples=-7.3, cfo_hz=0.0
        ),
        add_noise=False,
    )
    res_short = float(
        np.mean(np.abs(s_short.rx[0][mask] - s_short.h_true[0][mask] * tx_grid[mask]) ** 2)
    )

    # CDL-C 300 ns with late (+8.0) and early (-8.0 -> 2.08 us CP margin < 2.60 us max tap) STO
    gen_late = SionnaTDSSBChannelGenerator(config=cfg, seed=202)
    s_late = gen_late.generate_realization(
        0,
        tx_grid=tx_grid,
        params=_make_fixed_params(
            channel_model="CDL-C", delay_spread_ns=300.0, sto_samples=8.0, cfo_hz=0.0
        ),
        add_noise=False,
    )
    res_late = float(
        np.mean(np.abs(s_late.rx[0][mask] - s_late.h_true[0][mask] * tx_grid[mask]) ** 2)
    )
    res_late_db = 10.0 * math.log10(
        res_late / float(np.mean(np.abs(s_late.h_true[0][mask]) ** 2))
    )
    assert res_late > 0.0
    assert res_late > 1000.0 * res_short
    assert res_late_db > -25.0, f"Unexpectedly small ISI at late STO=+8.0: {res_late_db:.2f} dB"

    gen_early = SionnaTDSSBChannelGenerator(config=cfg, seed=202)
    s_early = gen_early.generate_realization(
        0,
        tx_grid=tx_grid,
        params=_make_fixed_params(
            channel_model="CDL-C", delay_spread_ns=300.0, sto_samples=-8.0, cfo_hz=0.0
        ),
        add_noise=False,
    )
    res_early = float(
        np.mean(np.abs(s_early.rx[0][mask] - s_early.h_true[0][mask] * tx_grid[mask]) ** 2)
    )
    assert res_early > 0.0
    assert res_early > res_short, (
        f"Expected CP-tail overflow at CDL-C 300ns STO=-8.0 ({res_early:.3e}) > "
        f"DS=30ns STO=-7.3 ({res_short:.3e})"
    )


def test_cfo_ici_and_intersymbol_phase_noiseless() -> None:
    """Test 3: Verify time-domain CFO ICI (< -25 dB) and exact inter-symbol phase."""
    cfg = TDChannelConfig(seed=303, pad_adjacent_symbols=True)
    tx_grid = make_3gpp_tx_grid_fn(seed=303)(_make_fixed_params())
    mask = _active_mask(tx_grid)

    cfo_hz = 525.0
    gen_cfo = SionnaTDSSBChannelGenerator(config=cfg, seed=303)
    s_cfo = gen_cfo.generate_realization(
        0,
        tx_grid=tx_grid,
        params=_make_fixed_params(
            channel_model="CDL-C", delay_spread_ns=30.0, cfo_hz=cfo_hz, sto_samples=0.0
        ),
        add_noise=False,
    )
    gen_zero = SionnaTDSSBChannelGenerator(config=cfg, seed=303)
    s_zero = gen_zero.generate_realization(
        0,
        tx_grid=tx_grid,
        params=_make_fixed_params(
            channel_model="CDL-C", delay_spread_ns=30.0, cfo_hz=0.0, sto_samples=0.0
        ),
        add_noise=False,
    )

    h_eq = s_cfo.rx[0][mask] / tx_grid[mask]
    h_ref = s_cfo.h_true[0][mask]
    nmse_db = 10.0 * math.log10(
        float(np.mean(np.abs(h_eq - h_ref) ** 2) / np.mean(np.abs(h_ref) ** 2))
    )
    assert nmse_db < -25.0, f"CFO ICI residual too large: {nmse_db:.2f} dB"

    # Inter-symbol phase progression across l=0..3 due to 525 Hz CFO
    n_sym = cfg.n_fft + cfg.n_cp
    fs = cfg.sampling_frequency_hz
    for l in range(1, 4):
        expected_delta = 2.0 * math.pi * cfo_hz * (l * n_sym) / fs
        # Compare symbol l vs symbol 0 phase shift relative to zero-CFO realization
        r_l = np.vdot(s_zero.rx[0][:, l], s_cfo.rx[0][:, l])
        r_0 = np.vdot(s_zero.rx[0][:, 0], s_cfo.rx[0][:, 0])
        measured_delta = float(np.angle(r_l / r_0))
        phase_err = abs((measured_delta - expected_delta + math.pi) % (2 * math.pi) - math.pi)
        assert phase_err < 0.02, (
            f"Symbol l={l} CFO phase mismatch: got {measured_delta:.4f}, expected {expected_delta:.4f}"
        )


@pytest.mark.parametrize("snr_db", [0.0, 10.0])
def test_per_re_rx_snr_calibration(snr_db: float) -> None:
    """Test 4: Verify empirical noise variance matches nv_true = 10^(-snr_db/10)."""
    cfg = TDChannelConfig(seed=404 + int(snr_db), pad_adjacent_symbols=True)
    gen = SionnaTDSSBChannelGenerator(config=cfg, seed=404 + int(snr_db))
    tx_grid_fn = make_3gpp_tx_grid_fn(seed=404)

    params_list = [
        _make_fixed_params(
            realization_id=i,
            channel_model="CDL-C",
            snr_db=snr_db,
            delay_spread_ns=30.0,
            ue_speed_kmh=0.0,
            cfo_hz=0.0,
            sto_samples=-4.0,
            pci=(i * 17) % 1008,
            ssb_index=i % 8,
        )
        for i in range(16)
    ]
    samples = gen.generate_batch(params_list=params_list, tx_grid_fn=tx_grid_fn, batch_size=8)

    expected_nv = 10.0 ** (-snr_db / 10.0)
    active_noise_powers = []
    for s in samples:
        assert s.nv_true == pytest.approx(expected_nv, rel=1e-6)
        mask = _active_mask(s.tx_grid)
        res = s.rx[0][mask] - s.h_true[0][mask] * s.tx_grid[mask]
        active_noise_powers.append(float(np.mean(np.abs(res) ** 2)))

    emp_nv = float(np.mean(active_noise_powers))
    assert emp_nv == pytest.approx(expected_nv, rel=0.10), (
        f"SNR={snr_db} dB: empirical nv={emp_nv:.5f} vs expected={expected_nv:.5f}"
    )


def test_end_to_end_cli_sanity_checks_and_dataset_roundtrip(tmp_path: Path) -> None:
    """Test 5: End-to-end CLI (N=40), sanity checks, and SSBChannelDataset baked guard."""
    h5_path = tmp_path / "td_test_40.h5"
    rc = generate_main(
        [
            "--out",
            str(h5_path),
            "--num-realizations",
            "40",
            "--seed",
            "20261215",
            "--batch-size",
            "16",
        ]
    )
    assert rc == 0
    assert h5_path.is_file()

    report_path = tmp_path / "td_test_40_sanity_report.txt"
    summary_path = tmp_path / "td_test_40_sanity_summary.json"
    assert report_path.is_file()
    assert summary_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["num_samples"] == 40
    assert summary["rf_impairments_baked"] is True
    assert summary["dmrs_check"]["correlation"] > 0.90
    assert summary["double_apply_guard_verified"] is True

    # Stratified 80/10/10 on 20 CDL-C + 20 CDL-D => 16/2/2 each
    for prof in ("CDL-C", "CDL-D"):
        counts = summary["profile_split_counts"][prof]
        assert counts == {"total": 20, "train": 16, "val": 2, "test": 2}

    with h5py.File(h5_path, "r") as h5f:
        assert h5f["rx"].shape == (40, 1, 240, 4)
        assert h5f["h_true"].shape == (40, 1, 240, 4)
        for ds_name in ("cfo_bs_hz", "cfo_ue_hz", "cfo_hz", "sto_samples", "ue_speed_kmh"):
            assert ds_name in h5f
            assert h5f[ds_name].shape == (40,)
        assert int(h5f.attrs["n_fft"]) == 1024
        assert int(h5f.attrs["n_cp"]) == 72
        assert float(h5f.attrs["fs_hz"]) == pytest.approx(30.72e6)
        assert bool(h5f.attrs["cp_isi_enabled"]) is True
        assert bool(h5f.attrs["cfo_ici_enabled"]) is True
        assert h5f.attrs["sto_sign_convention"] == "positive_late_fft_window"
        assert h5f.attrs["snr_definition"] == "per_active_ssb_re_rx_snr_es_n0"
        assert bool(h5f.attrs["rf_impairments_baked"]) is True

        verify_no_data_leakage(h5f["realization_id"][:], h5f["split"][:])

    # Dataset roundtrip + baked double-application guard
    with SSBChannelDataset(
        h5_path, split="train", mode="single_ssb", burst_index=0, apply_rf_impairment=False
    ) as ds_train:
        assert len(ds_train) == 32
        item = ds_train[0]
        assert tuple(item["rx"].shape) == (240, 4)
        assert tuple(item["h_true"].shape) == (240, 4)
        assert torch.is_complex(item["rx"])
        assert torch.is_complex(item["h_true"])

    with pytest.raises(ValueError, match="rf_impairments_baked=True"):
        SSBChannelDataset(
            h5_path, split=None, mode="single_ssb", burst_index=0, apply_rf_impairment=True
        )

    # Also verify --verify-only standalone
    summary2 = run_sanity_checks(h5_path)
    assert summary2["num_samples"] == 40
