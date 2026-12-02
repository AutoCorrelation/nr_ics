"""OpenAirInterface 5G (OAI) Pre-CE SSB Synchronization Pipeline (Steps 0-6).

Faithful Python (NumPy/SciPy) implementation of the OAI UE initial SSB search
pipeline up to PBCH DM-RS correlation ranking (immediately before PBCH channel
estimation), following docs/OAI_SSB_PRE_CE_MATLAB_PORT_PROMPT_KO.md and
3GPP TS 38.211 (Sections 5.2.1, 5.4, 7.4.2.2, 7.4.2.3, 7.4.3.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import correlate


LENGTH_PSS_NR = 127
LENGTH_SSS_NR = 127
PSS_SSS_SUB_CARRIER_START = 56
SSB_NUM_SUBCARRIERS = 240
SSB_NUM_SYMBOLS = 4
PBCH_DMRS_NUM_PILOTS = 144
GOLD_NC = 1600

# OAI 15-phase hypothesis table for SSS detection
SSS_PHASE_TO_TRY = (0, 2, -2, 4, -4, 6, -6, 8, -8, 10, -10, 12, -12, 14, -14)


@dataclass
class OAISyncConfig:
    """Configuration mirroring OAI NR_DL_FRAME_PARMS and nr_ssb_search_params_t."""

    dl_CarrierFreq: float = 0.0
    mu: int = 1
    N_RB_DL: int = 51
    threequarter_fs: int = 0
    ofdm_offset_divisor: int = 8
    ssb_start_subcarrier: int = 210
    Lmax: int = 8
    apply_freq_offset: bool = True
    fo_flag: bool = True
    target_nid_cell: int = -1
    initial_fo: float = 0.0
    round_freq_offset: bool = False
    recompensate_sss_fo: bool = False
    pss_step: int = 4
    pss_threshold: float = 5.0
    sss_metric_floor: float = 3.0

    # Derived OAI nr_set_scs_parameters fields (populated in __post_init__)
    N_FFT: int = field(init=False)
    scs: int = field(init=False)
    sampling_rate: int = field(init=False)
    nbins: int = field(init=False)
    first_carrier_offset: int = field(init=False)
    nb_prefix_samples: int = field(init=False)
    nb_prefix_samples0: int = field(init=False)

    def __post_init__(self) -> None:
        if self.Lmax not in (4, 8):
            raise ValueError(f"Lmax must be 4 or 8, got {self.Lmax}")
        if self.mu < 0:
            raise ValueError(f"mu must be non-negative, got {self.mu}")
        if self.ofdm_offset_divisor <= 0:
            raise ValueError(
                f"ofdm_offset_divisor must be positive, got {self.ofdm_offset_divisor}"
            )
        if self.pss_step <= 0:
            raise ValueError(f"pss_step must be positive, got {self.pss_step}")

        self.nbins = self.N_RB_DL * 12
        n_fft = 512
        while n_fft < self.nbins:
            n_fft *= 2
        if self.threequarter_fs == 1:
            threeq = (n_fft * 3) // 4
            n_fft = threeq * 2 if threeq < self.nbins else threeq

        self.N_FFT = n_fft
        self.scs = 15000 * (1 << self.mu)
        self.sampling_rate = self.N_FFT * self.scs
        self.first_carrier_offset = self.N_FFT - (self.nbins // 2)
        self.nb_prefix_samples = (self.N_FFT * 9) // 128
        self.nb_prefix_samples0 = (self.N_FFT * (9 + (1 << self.mu))) // 128


@dataclass
class PBCHDMRSHypothesis:
    """Single PBCH DM-RS correlation hypothesis entry."""

    i_ssb: int
    n_hf: int
    metric: float
    pilot_conj: Optional[np.ndarray] = None


@dataclass
class PSSCandidate:
    """Intermediate PSS correlation search result for one N_ID^(2)."""

    nid2: int
    success: bool
    peak_pos: int
    peak_val: float
    avg: float
    freq_offset_pss: float


@dataclass
class OAISyncOutput:
    """Output of OAI Pre-CE SSB synchronization, ready for channel estimation."""

    cell_detected: bool
    nid2: int = -1
    nid1: int = -1
    nid_cell: int = -1
    sync_pos: int = -1
    ssb_time_offset: int = -1
    freq_offset_pss: float = 0.0
    freq_offset_sss: float = 0.0
    freq_offset_total: float = 0.0
    rxdataF_ssb: Optional[np.ndarray] = None  # [4, nb_antennas_rx, N_FFT]
    best_ssb: List[PBCHDMRSHypothesis] = field(default_factory=list)
    pss_peak_val: float = 0.0
    pss_avg: float = 0.0
    sss_metric_ratio: float = 0.0

    def extract_ssb_grid(self, ssb_start_subcarrier: int) -> Optional[np.ndarray]:
        """Extract [nb_antennas_rx, 240, 4] complex SSB frequency-time grid."""
        if self.rxdataF_ssb is None:
            return None
        # rxdataF_ssb is [4, nb_antennas_rx, N_FFT]
        sliced = self.rxdataF_ssb[
            :, :, ssb_start_subcarrier : ssb_start_subcarrier + SSB_NUM_SUBCARRIERS
        ]
        # Transpose to [nb_antennas_rx, 240, 4]
        return np.transpose(sliced, (1, 2, 0)).copy()


# ---------------------------------------------------------------------------
# 3GPP TS 38.211 Sequence Generators (self-contained)
# ---------------------------------------------------------------------------


def generate_pss_sequence(nid2: int) -> np.ndarray:
    """Generate 3GPP TS 38.211 Section 7.4.2.2 PSS BPSK sequence (length 127)."""
    if nid2 not in (0, 1, 2):
        raise ValueError(f"nid2 must be 0, 1, or 2, got {nid2}")
    x = np.zeros(LENGTH_PSS_NR, dtype=np.int8)
    x[:7] = (0, 1, 1, 0, 1, 1, 1)
    for i in range(LENGTH_PSS_NR - 7):
        x[i + 7] = (x[i + 4] + x[i]) & 1
    m = (np.arange(LENGTH_PSS_NR) + 43 * nid2) % LENGTH_PSS_NR
    return (1.0 - 2.0 * x[m]).astype(np.float64)


def generate_sss_sequences(nid2: int) -> np.ndarray:
    """Generate 3GPP TS 38.211 Section 7.4.2.3 SSS sequences for all N_ID^(1)=0..335.

    Returns:
        Array of shape (336, 127), dtype float64, values in {-1.0, +1.0}.
    """
    if nid2 not in (0, 1, 2):
        raise ValueError(f"nid2 must be 0, 1, or 2, got {nid2}")

    x0 = np.zeros(LENGTH_SSS_NR, dtype=np.int8)
    x0[0] = 1
    for i in range(LENGTH_SSS_NR - 7):
        x0[i + 7] = (x0[i + 4] + x0[i]) & 1

    x1 = np.zeros(LENGTH_SSS_NR, dtype=np.int8)
    x1[0] = 1
    for i in range(LENGTH_SSS_NR - 7):
        x1[i + 7] = (x1[i + 1] + x1[i]) & 1

    n = np.arange(LENGTH_SSS_NR)[None, :]  # (1, 127)
    nid1 = np.arange(336)[:, None]  # (336, 1)
    m0 = 15 * (nid1 // 112) + 5 * nid2
    m1 = nid1 % 112

    seq0 = 1.0 - 2.0 * x0[(n + m0) % LENGTH_SSS_NR]
    seq1 = 1.0 - 2.0 * x1[(n + m1) % LENGTH_SSS_NR]
    return (seq0 * seq1).astype(np.float64)


def generate_gold_sequence(c_init: int, length: int) -> np.ndarray:
    """Generate 3GPP TS 38.211 Section 5.2.1 pseudo-random Gold sequence c(0..length-1)."""
    total = GOLD_NC + length
    x1 = np.zeros(total, dtype=np.uint8)
    x1[0] = 1
    for n in range(total - 31):
        x1[n + 31] = (x1[n + 3] + x1[n]) & 1

    x2 = np.zeros(total, dtype=np.uint8)
    c_val = int(c_init)
    for i in range(31):
        x2[i] = (c_val >> i) & 1
    for n in range(total - 31):
        x2[n + 31] = (x2[n + 3] + x2[n + 2] + x2[n + 1] + x2[n]) & 1

    return (x1[GOLD_NC:] ^ x2[GOLD_NC:]).astype(np.uint8)


def generate_pbch_dmrs_conj(nid_cell: int, i_ssb: int, n_hf: int) -> np.ndarray:
    """Generate 144 QPSK conjugate PBCH DM-RS pilots matching OAI nr_pbch_dmrs_rx(..., true).

    pilot(p) = ((1 - 2*c(2p)) - j*(1 - 2*c(2p+1))) / sqrt(2), p = 0..143.
    """
    i_ssb2 = i_ssb + 4 * n_hf
    c_init = (
        (1 << 11) * (i_ssb2 + 1) * ((nid_cell // 4) + 1)
        + (1 << 6) * (i_ssb2 + 1)
        + (nid_cell % 4)
    )
    c = generate_gold_sequence(c_init, 2 * PBCH_DMRS_NUM_PILOTS)
    re = 1.0 - 2.0 * c[0::2].astype(np.float64)
    im = 1.0 - 2.0 * c[1::2].astype(np.float64)
    return (re - 1j * im) / np.sqrt(2.0)


# ---------------------------------------------------------------------------
# OAI Pre-CE Pipeline Building Blocks (Steps 0 - 6)
# ---------------------------------------------------------------------------


def compensate_freq_offset(
    rxdata: np.ndarray, offset_hz: float, sampling_rate: float
) -> np.ndarray:
    """Step 0 & Step 3: Compensate carrier frequency offset in time domain.

    rx[:, n] *= exp(-1j * 2*pi * offset_hz * n / sampling_rate), n = 0..N-1.
    """
    if offset_hz == 0.0:
        return rxdata
    n = np.arange(rxdata.shape[-1], dtype=np.float64)
    phase = (-2.0 * np.pi * offset_hz / sampling_rate) * n
    rot = np.exp(1j * phase)
    return rxdata * rot


def generate_pss_time(nid2: int, cfg: OAISyncConfig) -> np.ndarray:
    """Step 1: Generate OAI time-domain PSS reference (length N_FFT).

    Places 127-length d_pss at k0 = (first_carrier_offset + ssb_start_subcarrier + 56) % N_FFT
    in unshifted FFT buffer and applies unitary IDFT: ifft(synchroF) * sqrt(N_FFT).
    """
    d_pss = generate_pss_sequence(nid2)
    k0 = (
        cfg.first_carrier_offset + cfg.ssb_start_subcarrier + PSS_SSS_SUB_CARRIER_START
    ) % cfg.N_FFT
    synchro_f = np.zeros(cfg.N_FFT, dtype=np.complex128)
    idx = (k0 + np.arange(LENGTH_PSS_NR)) % cfg.N_FFT
    synchro_f[idx] = d_pss
    return np.fft.ifft(synchro_f) * np.sqrt(cfg.N_FFT)


def pss_search_time(rx: np.ndarray, cfg: OAISyncConfig) -> List[PSSCandidate]:
    """Step 2: Sliding time-domain PSS correlation (PSS_STEP=4) and half-symbol FFO."""
    nb_antennas_rx, rxdata_size = rx.shape
    n_fft = cfg.N_FFT
    step = cfg.pss_step

    if rxdata_size < n_fft:
        return []

    trials = (rxdata_size - n_fft) // step + 1
    if cfg.target_nid_cell != -1:
        nid2_list = [cfg.target_nid_cell % 3]
    else:
        nid2_list = [0, 1, 2]

    candidates: List[PSSCandidate] = []
    half_fft = n_fft // 2

    for nid2 in nid2_list:
        pss_time = generate_pss_time(nid2, cfg)

        # FFT-based cross-correlation: correlate(rx[a], pss_time, mode='valid')[k]
        # = sum_{m=0}^{N_FFT-1} rx[a, k + m] * conj(pss_time[m])
        corr_power = np.zeros(trials, dtype=np.float64)
        for a in range(nb_antennas_rx):
            c_full = correlate(rx[a], pss_time, mode="valid", method="fft")
            c_stepped = c_full[::step][:trials]
            corr_power += (c_stepped.real * c_stepped.real) + (
                c_stepped.imag * c_stepped.imag
            )

        avg = float(np.sum(corr_power) / (trials * nb_antennas_rx))
        peak_idx = int(np.argmax(corr_power))
        peak_pos = peak_idx * step
        peak_val = float(corr_power[peak_idx] / nb_antennas_rx)

        pss_found = (peak_pos >= cfg.nb_prefix_samples) and (
            peak_val > cfg.pss_threshold * avg
        )

        freq_offset_pss = 0.0
        if cfg.fo_flag and pss_found:
            rx_seg = rx[0, peak_pos : peak_pos + n_fft]
            # np.vdot(u, v) computes sum(conj(u) * v)
            r1 = np.vdot(pss_time[:half_fft], rx_seg[:half_fft])
            r2 = np.vdot(pss_time[half_fft:], rx_seg[half_fft:])
            prod = np.conj(r1) * r2
            freq_offset_pss = float(
                cfg.scs * np.arctan2(np.imag(prod), np.real(prod)) / np.pi
            )
            if cfg.round_freq_offset:
                freq_offset_pss = float(np.round(freq_offset_pss))

        candidates.append(
            PSSCandidate(
                nid2=nid2,
                success=pss_found,
                peak_pos=peak_pos,
                peak_val=peak_val,
                avg=avg,
                freq_offset_pss=freq_offset_pss,
            )
        )

    # Sort descending by peak_val (cmp_pss_peak)
    candidates.sort(key=lambda c: c.peak_val, reverse=True)
    return candidates


def oai_fftshift_inplace(arr: np.ndarray, nbins: int, n_fft: int) -> np.ndarray:
    """OAI fftshift_inplace: move last half=nbins//2 bins to front, shift rest right.

    Valid nbins subcarriers end up contiguously at indices 0..nbins-1.
    Operates along the last axis.
    """
    half = nbins // 2
    return np.concatenate([arr[..., n_fft - half :], arr[..., : n_fft - half]], axis=-1)


def compute_symbol_rotation_rx(cfg: OAISyncConfig) -> np.ndarray:
    """OAI perform_symbol_rotation RX conjugate table for SSB symbols l=0..3 (slot=0).

    Returns array of length 4 with rot2(l) = exp(+1j * 2*pi*(tl + Ncp*Tc)*dl_CarrierFreq).
    """
    if cfg.dl_CarrierFreq == 0.0:
        return np.ones(SSB_NUM_SYMBOLS, dtype=np.complex128)

    tc = 1.0 / (480000.0 * 4096.0)
    nu = 2048.0 * 64.0 / (1 << cfg.mu)
    ncp0 = 16.0 * 64.0 + 144.0 * 64.0 / (1 << cfg.mu)
    ncp1 = 144.0 * 64.0 / (1 << cfg.mu)

    rot_rx = np.empty(SSB_NUM_SYMBOLS, dtype=np.complex128)
    tl = 0.0
    for symb in range(SSB_NUM_SYMBOLS):
        ncp = ncp0 if symb == 0 else ncp1
        poff = 2.0 * np.pi * (tl + ncp * tc) * cfg.dl_CarrierFreq
        # TX uses exp(-1j * poff); RX applies conj -> exp(+1j * poff)
        rot_rx[symb] = np.exp(1j * poff)
        tl += (nu + ncp) * tc
    return rot_rx


def compute_timeshift_rotation(cfg: OAISyncConfig) -> np.ndarray:
    """OAI init_timeshift_rotation (+j sign) after OAI fftshift_inplace.

    Returns array of length N_FFT (first nbins entries apply to valid subcarriers).
    """
    sample_offset = cfg.nb_prefix_samples // cfg.ofdm_offset_divisor
    i = np.arange(cfg.N_FFT, dtype=np.float64)
    # poff = -i * 2*pi * sample_offset / N_FFT
    # cos(poff) + 1j * sin(-poff) = exp(+1j * 2*pi * i * sample_offset / N_FFT)
    rot = np.exp(1j * (2.0 * np.pi * sample_offset / cfg.N_FFT) * i)
    return oai_fftshift_inplace(rot, cfg.nbins, cfg.N_FFT)


def demodulate_ssb_symbols(
    rx: np.ndarray, ssb_time_offset: int, cfg: OAISyncConfig
) -> np.ndarray:
    """Step 4: Demodulate 4 SSB OFDM symbols with 1/8 CP back-off and phase compensations.

    Returns:
        rxdataF_ssb of shape (4, nb_antennas_rx, N_FFT), complex128.
    """
    nb_antennas_rx = rx.shape[0]
    n_fft = cfg.N_FFT
    nbins = cfg.nbins
    cp_backoff = cfg.nb_prefix_samples // cfg.ofdm_offset_divisor

    sym_rot_rx = compute_symbol_rotation_rx(cfg)
    ts_rot_shifted = compute_timeshift_rotation(cfg)[:nbins]

    rxdata_f_ssb = np.empty((SSB_NUM_SYMBOLS, nb_antennas_rx, n_fft), dtype=np.complex128)
    inv_sqrt_nfft = 1.0 / np.sqrt(n_fft)

    for symb in range(SSB_NUM_SYMBOLS):
        sample_off = (
            ssb_time_offset
            + cfg.nb_prefix_samples
            + symb * (cfg.nb_prefix_samples + n_fft)
            - cp_backoff
        )
        rx_sym = rx[:, sample_off : sample_off + n_fft]
        rx_f = np.fft.fft(rx_sym, axis=-1) * inv_sqrt_nfft
        rx_f_shifted = oai_fftshift_inplace(rx_f, nbins, n_fft)

        # Apply 1/8 CP timeshift compensation and symbol phase rotation to valid nbins
        combined_rot = ts_rot_shifted * sym_rot_rx[symb]
        rx_f_shifted[:, :nbins] *= combined_rot[None, :]
        rxdata_f_ssb[symb] = rx_f_shifted

    return rxdata_f_ssb


def detect_sss(
    rxdata_f_ssb: np.ndarray, nid2: int, cfg: OAISyncConfig
) -> Tuple[bool, int, float, float]:
    """Step 5: PSS-equalized SSS detection with 15-phase hypothesis search & residual FFO.

    Returns:
        (success, nid1, freq_offset_sss, metric_ratio)
    """
    k_start = cfg.ssb_start_subcarrier + PSS_SSS_SUB_CARRIER_START
    pss_ext = rxdata_f_ssb[0, :, k_start : k_start + LENGTH_SSS_NR]
    sss_ext = rxdata_f_ssb[2, :, k_start : k_start + LENGTH_SSS_NR]

    d_pss = generate_pss_sequence(nid2)
    h_pss_conj = np.conj(pss_ext) * d_pss[None, :]
    sss_comp = np.sum(sss_ext * h_pss_conj, axis=0)  # (127,)

    base_power = float(np.sqrt(np.sum(np.abs(sss_comp) ** 2)))
    if base_power <= 0.0:
        return False, -1, 0.0, 0.0

    d_sss_all = generate_sss_sequences(nid2)  # (336, 127)
    if cfg.target_nid_cell != -1:
        target_nid1 = cfg.target_nid_cell // 3
        candidate_nid1s = np.array([target_nid1], dtype=np.int32)
        d_sss_mat = d_sss_all[target_nid1 : target_nid1 + 1]
    else:
        candidate_nid1s = np.arange(336, dtype=np.int32)
        d_sss_mat = d_sss_all

    best_metric = -np.inf
    best_nid1 = -1

    for phase_val in SSS_PHASE_TO_TRY:
        angle = (np.pi / 3.0 / 15.0) * phase_val
        rot = np.exp(1j * angle)
        # Re(rot * sss_comp) == rot.r * sss_comp.r - rot.i * sss_comp.i
        rot_real = rot.real * sss_comp.real - rot.imag * sss_comp.imag
        metrics = d_sss_mat @ rot_real
        idx = int(np.argmax(metrics))
        val = float(metrics[idx])
        if val > best_metric:
            best_metric = val
            best_nid1 = int(candidate_nid1s[idx])
        if (best_metric / base_power) >= cfg.sss_metric_floor:
            break

    metric_ratio = best_metric / base_power
    if metric_ratio < cfg.sss_metric_floor:
        return False, -1, 0.0, metric_ratio

    # Residual FFO estimate from SSS
    sig_sum = np.sum(d_sss_all[best_nid1] * sss_comp)
    freq_offset_sss = float(
        cfg.scs * np.arctan2(np.imag(sig_sum), np.real(sig_sum)) / (4.3 * np.pi)
    )
    if cfg.round_freq_offset:
        freq_offset_sss = float(np.round(freq_offset_sss))

    return True, best_nid1, freq_offset_sss, metric_ratio


def rank_pbch_dmrs_hypotheses(
    rxdata_f_ssb: np.ndarray,
    nid_cell: int,
    cfg: OAISyncConfig,
    include_pilots: bool = True,
) -> List[PBCHDMRSHypothesis]:
    """Step 6: PBCH DM-RS correlation ranking across all (n_hf, i_ssb) hypotheses."""
    n_l = 4 if cfg.Lmax == 4 else 8
    n_hf_count = 2 if cfg.Lmax == 4 else 1

    k_shift = nid_cell % 4
    base_sc = cfg.ssb_start_subcarrier + k_shift

    # Precompute RE subcarrier indices for the 3 PBCH symbols (symb=1, 2, 3)
    m_full = np.arange(60)
    m_mid = np.concatenate([np.arange(12), np.arange(48, 60)])

    sc_sym1 = base_sc + 4 * m_full  # 60 REs (pilots 0..59)
    sc_sym2 = base_sc + 4 * m_mid  # 24 REs (pilots 60..83)
    sc_sym3 = base_sc + 4 * m_full  # 60 REs (pilots 84..143)

    # Extract received REs across all RX antennas: shape (nb_antennas_rx, 144)
    rx_dmrs = np.concatenate(
        [
            rxdata_f_ssb[1][:, sc_sym1],
            rxdata_f_ssb[2][:, sc_sym2],
            rxdata_f_ssb[3][:, sc_sym3],
        ],
        axis=-1,
    )

    hypotheses: List[PBCHDMRSHypothesis] = []
    for hf in range(n_hf_count):
        for l_idx in range(n_l):
            i_ssb = l_idx % cfg.Lmax
            pilot_conj = generate_pbch_dmrs_conj(nid_cell, i_ssb, hf)
            # Per-antenna coherent sum across 144 REs, non-coherent sum of |cumul|^2 across antennas
            cumul_per_ant = rx_dmrs @ pilot_conj
            metric = float(np.sum(np.abs(cumul_per_ant) ** 2))
            hypotheses.append(
                PBCHDMRSHypothesis(
                    i_ssb=i_ssb,
                    n_hf=hf,
                    metric=metric,
                    pilot_conj=pilot_conj if include_pilots else None,
                )
            )

    hypotheses.sort(key=lambda h: h.metric, reverse=True)
    return hypotheses


# ---------------------------------------------------------------------------
# Top-Level Entry Point
# ---------------------------------------------------------------------------


def oai_ssb_pre_ce_sync(
    rxdata: np.ndarray,
    cfg: OAISyncConfig,
    include_pilots: bool = True,
) -> OAISyncOutput:
    """Run OAI Pre-CE SSB synchronization pipeline (Steps 0-6).

    Args:
        rxdata: Complex time-domain IQ array of shape (N,) or (nb_antennas_rx, N).
        cfg: OAISyncConfig specifying carrier/numerology/search parameters.
        include_pilots: Whether to attach the 144-RE conjugate DM-RS array to
            each hypothesis in `best_ssb`.

    Returns:
        OAISyncOutput containing cell detection status, PCI, timing, CFOs,
        4-symbol SSB frequency grid `rxdataF_ssb`, and ranked `best_ssb`.
    """
    rx = np.asarray(rxdata, dtype=np.complex128)
    if rx.ndim == 1:
        rx = rx[None, :]
    elif rx.ndim != 2:
        raise ValueError(f"rxdata must be 1D or 2D, got shape {rx.shape}")
    rx = rx.copy()

    # Step 0: Initial frequency offset compensation
    if cfg.initial_fo != 0.0:
        rx = compensate_freq_offset(rx, cfg.initial_fo, cfg.sampling_rate)

    # Step 1 & Step 2: Time-domain PSS search & FFO estimation
    candidates = pss_search_time(rx, cfg)
    if not candidates:
        return OAISyncOutput(cell_detected=False)

    rxdata_size = rx.shape[1]
    cp_backoff = cfg.nb_prefix_samples // cfg.ofdm_offset_divisor
    applied_pss_fo = 0.0
    rx_work = rx

    # Step 3 - Step 6: Iterate over detected PSS candidates in descending peak order
    for cand in candidates:
        if not cand.success:
            continue

        sync_pos = cand.peak_pos
        ssb_time_offset = sync_pos - cfg.nb_prefix_samples

        # Buffer boundary check
        if (
            ssb_time_offset < 0
            or (ssb_time_offset + cfg.nb_prefix_samples - cp_backoff) < 0
            or (ssb_time_offset + 4 * (cfg.N_FFT + cfg.nb_prefix_samples))
            >= rxdata_size
        ):
            continue

        # Step 3: PSS CFO compensation (with cumulative offset revert across candidates)
        if cfg.apply_freq_offset:
            delta_fo = cand.freq_offset_pss - applied_pss_fo
            if delta_fo != 0.0:
                rx_work = compensate_freq_offset(rx_work, delta_fo, cfg.sampling_rate)
                applied_pss_fo = cand.freq_offset_pss

        # Step 4: 4-symbol SSB OFDM demodulation + phase rotations
        rxdata_f_ssb = demodulate_ssb_symbols(rx_work, ssb_time_offset, cfg)

        # Step 5: SSS detection & residual CFO
        sss_ok, nid1, freq_offset_sss, metric_ratio = detect_sss(
            rxdata_f_ssb, cand.nid2, cfg
        )
        if not sss_ok:
            continue

        nid_cell = cand.nid2 + 3 * nid1

        # Optional re-compensation of residual SSS CFO (toggle; OAI baseline is False)
        if cfg.recompensate_sss_fo and cfg.apply_freq_offset and freq_offset_sss != 0.0:
            rx_recomp = compensate_freq_offset(
                rx_work, freq_offset_sss, cfg.sampling_rate
            )
            rxdata_f_ssb = demodulate_ssb_symbols(rx_recomp, ssb_time_offset, cfg)

        # Step 6: PBCH DM-RS correlation ranking
        best_ssb = rank_pbch_dmrs_hypotheses(
            rxdata_f_ssb, nid_cell, cfg, include_pilots=include_pilots
        )

        freq_offset_total = cfg.initial_fo + cand.freq_offset_pss + freq_offset_sss

        return OAISyncOutput(
            cell_detected=True,
            nid2=cand.nid2,
            nid1=nid1,
            nid_cell=nid_cell,
            sync_pos=sync_pos,
            ssb_time_offset=ssb_time_offset,
            freq_offset_pss=cand.freq_offset_pss,
            freq_offset_sss=freq_offset_sss,
            freq_offset_total=freq_offset_total,
            rxdataF_ssb=rxdata_f_ssb,
            best_ssb=best_ssb,
            pss_peak_val=cand.peak_val,
            pss_avg=cand.avg,
            sss_metric_ratio=metric_ratio,
        )

    best_cand = candidates[0]
    return OAISyncOutput(
        cell_detected=False,
        pss_peak_val=best_cand.peak_val,
        pss_avg=best_cand.avg,
    )
