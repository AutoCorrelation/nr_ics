"""Unit tests for OAI Pre-CE SSB synchronization and read-only NRdump loader."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.data.nrdump import (
    NRDumpCapture,
    discover_nrdump_files,
    load_nrdump_capture,
)
from src.standard.sync import (
    LENGTH_PSS_NR,
    LENGTH_SSS_NR,
    OAISyncConfig,
    PSS_SSS_SUB_CARRIER_START,
    compute_symbol_rotation_rx,
    generate_pbch_dmrs_conj,
    generate_pss_sequence,
    generate_sss_sequences,
    oai_ssb_pre_ce_sync,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
LGU_DAT_PATH = REPO_ROOT / "NRdump" / "dump_00" / "lgu_40ms.dat"
LGU_JSON_PATH = REPO_ROOT / "NRdump" / "dump_00" / "lgu_40ms.json"


def _inverse_oai_fftshift(arr: np.ndarray, nbins: int, n_fft: int) -> np.ndarray:
    """Inverse of OAI fftshift_inplace along the last axis."""
    half = nbins // 2
    # Forward moved [n_fft - half : n_fft] -> [0 : half] and [0 : n_fft - half] -> [half : n_fft]
    return np.concatenate([arr[..., half:], arr[..., :half]], axis=-1)


def _synthesize_ssb_waveform(
    cfg: OAISyncConfig,
    nid_cell: int,
    i_ssb: int,
    n_hf: int = 0,
    ssb_time_offset: int = 1000,
    cfo_hz: float = 0.0,
    total_samples: int = 20000,
    snr_db: float | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a clean (or noisy) 4-symbol NR SSB OFDM waveform with known CFO."""
    rng = np.random.default_rng(seed)
    nid2 = nid_cell % 3
    nid1 = nid_cell // 3

    # Frequency-domain SSB grid in OAI fftshifted coordinates: shape (4, N_FFT)
    grid_shifted = np.zeros((4, cfg.N_FFT), dtype=np.complex128)

    # Symbol 0: PSS (127 subcarriers at ssb_start + 56)
    k_pss = cfg.ssb_start_subcarrier + PSS_SSS_SUB_CARRIER_START
    grid_shifted[0, k_pss : k_pss + LENGTH_PSS_NR] = generate_pss_sequence(nid2)

    # Symbol 2: SSS (127 subcarriers at ssb_start + 56)
    d_sss = generate_sss_sequences(nid2)[nid1]
    grid_shifted[2, k_pss : k_pss + LENGTH_SSS_NR] = d_sss

    # Symbols 1, 2, 3: PBCH DM-RS (144 REs) + random QPSK PBCH data on remaining REs
    dmrs_tx = np.conj(generate_pbch_dmrs_conj(nid_cell, i_ssb, n_hf))
    k_shift = nid_cell % 4
    base_sc = cfg.ssb_start_subcarrier + k_shift

    m_full = np.arange(60)
    m_mid = np.concatenate([np.arange(12), np.arange(48, 60)])
    sc_sym1 = base_sc + 4 * m_full
    sc_sym2 = base_sc + 4 * m_mid
    sc_sym3 = base_sc + 4 * m_full

    # Fill PBCH data REs with unit-power QPSK first, then overwrite DM-RS REs
    def _rand_qpsk(n: int) -> np.ndarray:
        bits = rng.integers(0, 2, size=(n, 2))
        return ((1.0 - 2.0 * bits[:, 0]) + 1j * (1.0 - 2.0 * bits[:, 1])) / np.sqrt(2.0)

    s0 = cfg.ssb_start_subcarrier
    grid_shifted[1, s0 : s0 + 240] = _rand_qpsk(240)
    grid_shifted[2, s0 : s0 + 48] = _rand_qpsk(48)
    grid_shifted[2, s0 + 192 : s0 + 240] = _rand_qpsk(48)
    grid_shifted[3, s0 : s0 + 240] = _rand_qpsk(240)

    grid_shifted[1, sc_sym1] = dmrs_tx[:60]
    grid_shifted[2, sc_sym2] = dmrs_tx[60:84]
    grid_shifted[3, sc_sym3] = dmrs_tx[84:144]

    # TX symbol phase rotation (conjugate of RX table)
    sym_rot_tx = np.conj(compute_symbol_rotation_rx(cfg))

    tx_buf = np.zeros(total_samples, dtype=np.complex128)
    n_cp = cfg.nb_prefix_samples
    n_fft = cfg.N_FFT
    sqrt_nfft = np.sqrt(n_fft)

    for symb in range(4):
        freq_unshifted = _inverse_oai_fftshift(
            grid_shifted[symb] * sym_rot_tx[symb], cfg.nbins, n_fft
        )
        time_sym = np.fft.ifft(freq_unshifted) * sqrt_nfft
        cp_sym = np.concatenate([time_sym[-n_cp:], time_sym])
        pos = ssb_time_offset + symb * (n_cp + n_fft)
        tx_buf[pos : pos + n_cp + n_fft] = cp_sym

    # Apply known CFO: exp(+1j * 2*pi * cfo_hz * n / sampling_rate)
    if cfo_hz != 0.0:
        n = np.arange(total_samples, dtype=np.float64)
        tx_buf *= np.exp(1j * 2.0 * np.pi * cfo_hz * n / cfg.sampling_rate)

    if snr_db is not None:
        sig_power = np.mean(
            np.abs(tx_buf[ssb_time_offset : ssb_time_offset + 4 * (n_cp + n_fft)]) ** 2
        )
        noise_var = sig_power / (10.0 ** (snr_db / 10.0))
        noise = np.sqrt(noise_var / 2.0) * (
            rng.standard_normal(total_samples) + 1j * rng.standard_normal(total_samples)
        )
        tx_buf = tx_buf + noise

    return tx_buf


def _file_fingerprint(path: Path) -> tuple[str, int, int]:
    """Return (sha256, size_bytes, mtime_ns) for read-only integrity verification."""
    stat = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest(), stat.st_size, stat.st_mtime_ns


def test_oai_sync_synthetic_clean_and_known_cfo() -> None:
    """Verify OAI Pre-CE sync detects PCI, top SSB index, and +4300 Hz CFO accurately."""
    cfg = OAISyncConfig(
        dl_CarrierFreq=3_450_000_000.0,
        mu=1,
        N_RB_DL=51,
        ssb_start_subcarrier=210,
        Lmax=8,
    )
    true_pci = 508  # nid2=1, nid1=169
    true_i_ssb = 5
    true_cfo_hz = 4300.0
    ssb_time_offset = 4096
    true_pss_start = ssb_time_offset + cfg.nb_prefix_samples  # 4168 (divisible by 4)

    rx = _synthesize_ssb_waveform(
        cfg=cfg,
        nid_cell=true_pci,
        i_ssb=true_i_ssb,
        n_hf=0,
        ssb_time_offset=ssb_time_offset,
        cfo_hz=true_cfo_hz,
        total_samples=32768,
        snr_db=None,
    )

    out = oai_ssb_pre_ce_sync(rx, cfg)

    assert out.cell_detected is True
    assert out.nid_cell == true_pci
    assert out.nid2 == true_pci % 3
    assert out.nid1 == true_pci // 3
    assert abs(out.sync_pos - true_pss_start) <= cfg.pss_step
    assert abs(out.freq_offset_total - true_cfo_hz) < 50.0
    assert out.rxdataF_ssb is not None
    assert out.rxdataF_ssb.shape == (4, 1, cfg.N_FFT)

    grid = out.extract_ssb_grid(cfg.ssb_start_subcarrier)
    assert grid is not None
    assert grid.shape == (1, 240, 4)

    assert len(out.best_ssb) == 8
    assert out.best_ssb[0].i_ssb == true_i_ssb
    assert out.best_ssb[0].n_hf == 0
    assert out.best_ssb[0].metric > 5.0 * out.best_ssb[1].metric


def test_oai_sync_initial_fo_and_recompensate_toggle() -> None:
    """Verify Step 0 initial_fo compensation and Step 5 recompensate_sss_fo toggle."""
    true_pci = 960
    true_i_ssb = 4
    true_cfo_hz = 4300.0

    cfg_base = OAISyncConfig(
        dl_CarrierFreq=3_450_000_000.0,
        mu=1,
        N_RB_DL=51,
        ssb_start_subcarrier=210,
        Lmax=8,
        initial_fo=4000.0,
        recompensate_sss_fo=True,
    )
    rx = _synthesize_ssb_waveform(
        cfg=cfg_base,
        nid_cell=true_pci,
        i_ssb=true_i_ssb,
        ssb_time_offset=2048,
        cfo_hz=true_cfo_hz,
        total_samples=24576,
        snr_db=25.0,
    )

    out = oai_ssb_pre_ce_sync(rx, cfg_base)
    assert out.cell_detected is True
    assert out.nid_cell == true_pci
    assert out.best_ssb[0].i_ssb == true_i_ssb
    assert abs(out.freq_offset_total - true_cfo_hz) < 100.0
    assert np.isclose(
        out.freq_offset_total,
        cfg_base.initial_fo + out.freq_offset_pss + out.freq_offset_sss,
    )


def test_oai_sync_lmax4_half_frame_detection() -> None:
    """Verify Lmax=4 tests 8 (n_hf, i_ssb) hypotheses and ranks the true pair first."""
    cfg = OAISyncConfig(
        dl_CarrierFreq=2_600_000_000.0,
        mu=1,
        N_RB_DL=51,
        ssb_start_subcarrier=186,
        Lmax=4,
    )
    true_pci = 325
    true_i_ssb = 2
    true_n_hf = 1

    rx = _synthesize_ssb_waveform(
        cfg=cfg,
        nid_cell=true_pci,
        i_ssb=true_i_ssb,
        n_hf=true_n_hf,
        ssb_time_offset=2048,
        cfo_hz=-2500.0,
        total_samples=24576,
        snr_db=None,
    )

    out = oai_ssb_pre_ce_sync(rx, cfg)
    assert out.cell_detected is True
    assert out.nid_cell == true_pci
    assert len(out.best_ssb) == 8
    assert out.best_ssb[0].i_ssb == true_i_ssb
    assert out.best_ssb[0].n_hf == true_n_hf
    assert out.best_ssb[0].metric > 5.0 * out.best_ssb[1].metric


def test_nrdump_loader_lgu_40ms_readonly() -> None:
    """Verify read-only NRdump loader extracts K=2 windows, PCI=960, and leaves files untouched."""
    assert LGU_DAT_PATH.is_file(), f"Missing NRdump file: {LGU_DAT_PATH}"
    assert LGU_JSON_PATH.is_file(), f"Missing NRdump JSON: {LGU_JSON_PATH}"

    dat_before = _file_fingerprint(LGU_DAT_PATH)
    json_before = _file_fingerprint(LGU_JSON_PATH)

    capture = load_nrdump_capture(LGU_DAT_PATH, dtype=np.complex64)

    assert isinstance(capture, NRDumpCapture)
    assert capture.ssb_grids.shape == (2, 240, 4)
    assert capture.ssb_grids.dtype == np.complex64
    assert np.all(np.isfinite(capture.ssb_grids))

    assert len(capture.windows) == 2
    assert capture.folder == "dump_00"
    assert capture.operator == "LG U+"
    assert capture.file_id == "dump_00/lgu_40ms"
    assert capture.file_group_id == "dump_00/lgu_40ms"
    assert capture.folder_group_id == "dump_00"
    assert capture.split == "holdout_test"

    for k, win in enumerate(capture.windows):
        assert win.window_index == k
        assert win.success is True
        assert win.pci == 960
        assert win.ssb_index == 4
        assert np.isfinite(win.cfo_hz)
        assert win.sync_pos >= 0
        assert win.folder == "dump_00"
        assert win.operator == "LG U+"
        assert win.file_id == "dump_00/lgu_40ms"
        assert win.file_group_id == "dump_00/lgu_40ms"
        assert win.folder_group_id == "dump_00"
        assert win.split == "holdout_test"
        assert np.linalg.norm(capture.ssb_grids[k]) > 0.0

    # Verify NRdump discovery finds all expected captures without touching them
    discovered = discover_nrdump_files(REPO_ROOT / "NRdump")
    assert any(dat == LGU_DAT_PATH for dat, _ in discovered)

    # Confirm NRdump files are 100% untouched (identical SHA-256, size, and mtime)
    assert _file_fingerprint(LGU_DAT_PATH) == dat_before
    assert _file_fingerprint(LGU_JSON_PATH) == json_before
