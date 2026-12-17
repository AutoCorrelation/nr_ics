"""100% GPU-capable PyTorch OAI Pre-CE SSB Synchronization (Steps 0-6, zero SciPy)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

from src.standard.sequences import (
    NUM_PBCH_DMRS_RES,
    NUM_PSS_RES,
    NUM_SSB_SUBCARRIERS,
    NUM_SSB_SYMBOLS,
    NUM_SSS_RES,
    pbch_dmrs_sequence_batch,
    pss_sequence,
    ssb_re_indices,
    sss_sequence,
)
from src.utils.device import resolve_device

# Standard aliases
SSB_NUM_SUBCARRIERS = NUM_SSB_SUBCARRIERS
SSB_NUM_SYMBOLS = NUM_SSB_SYMBOLS
PSS_LENGTH = NUM_PSS_RES
SSS_LENGTH = NUM_SSS_RES
PBCH_DMRS_LENGTH = NUM_PBCH_DMRS_RES

# OAI 15-phase hypothesis search in units of pi/16 (approx [-2.75, +2.75] rad)
SSS_PHASE_TO_TRY: Tuple[int, ...] = (0, 2, -2, 4, -4, 6, -6, 8, -8, 10, -10, 12, -12, 14, -14)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


@dataclass
class OAISyncConfig:
    """Configuration mirroring OAI ``NR_DL_FRAME_PARMS`` and ``nr_ssb_search_params_t``."""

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
    recompensate_sss_fo: bool = False
    pss_step: int = 4
    pss_threshold: float = 5.0
    sss_metric_floor: float = 3.0

    # Derived OAI frame parameters (populated in __post_init__)
    N_FFT: int = 0
    scs: float = 0.0
    sampling_rate: float = 0.0
    nbins: int = 0
    first_carrier_offset: int = 0
    nb_prefix_samples: int = 0
    nb_prefix_samples0: int = 0

    def __post_init__(self) -> None:
        if self.mu not in (0, 1, 2, 3):
            raise ValueError(f"mu must be in {{0, 1, 2, 3}}, got {self.mu}.")
        if self.N_RB_DL <= 0:
            raise ValueError(f"N_RB_DL must be positive, got {self.N_RB_DL}.")
        if self.Lmax not in (4, 8, 64):
            raise ValueError(f"Lmax must be one of {{4, 8, 64}}, got {self.Lmax}.")

        self.scs = 15000.0 * (2 ** self.mu)
        self.nbins = self.N_RB_DL * 12

        n_fft = 128
        while n_fft < self.nbins:
            n_fft *= 2
        if self.threequarter_fs:
            n_fft = (n_fft * 3) // 4
        self.N_FFT = n_fft
        self.sampling_rate = float(self.N_FFT) * self.scs
        self.first_carrier_offset = self.N_FFT - (self.nbins // 2)
        self.nb_prefix_samples = (144 * self.N_FFT) // 2048
        self.nb_prefix_samples0 = ((144 + 16 * (2 ** self.mu)) * self.N_FFT) // 2048


@dataclass
class PSSCandidate:
    """Result of Step 2 PSS time-domain correlation & half-symbol FFO estimation."""

    nid2: int
    time_offset: int
    peak_metric: float
    peak_power: float
    avg_power: float
    freq_offset_hz: float


@dataclass
class PBCHDMRSHypothesis:
    """Ranked PBCH DM-RS (n_hf, i_ssb) hypothesis."""

    n_hf: int
    i_ssb: int
    i_ssb_bar: int
    metric: float


@dataclass
class OAISyncOutput:
    """Complete output of OAI Pre-CE SSB synchronization (Steps 0-6)."""

    cell_detected: bool
    nid_cell: int
    nid1: int
    nid2: int
    ssb_index: int
    n_hf: int
    ssb_time_offset: int
    freq_offset_hz: float
    pss_peak_metric: float
    sss_metric: float
    dmrs_metric: float
    rxdataF_ssb: torch.Tensor
    cfg: OAISyncConfig
    pss_candidate: Optional[PSSCandidate] = None
    dmrs_hypotheses: Optional[List[PBCHDMRSHypothesis]] = None

    def extract_ssb_grid(self, ssb_start_subcarrier: Optional[int] = None) -> torch.Tensor:
        """Extract ``[nb_antennas_rx, 240, 4]`` SSB resource grid on ``rxdataF_ssb.device``."""
        start_sc = (
            self.cfg.ssb_start_subcarrier
            if ssb_start_subcarrier is None
            else int(ssb_start_subcarrier)
        )
        k_idx = (
            self.cfg.first_carrier_offset
            + start_sc
            + torch.arange(SSB_NUM_SUBCARRIERS, device=self.rxdataF_ssb.device, dtype=torch.int64)
        ) % self.cfg.N_FFT
        # rxdataF_ssb: [4, nb_antennas_rx, N_FFT] -> [nb_antennas_rx, 240, 4]
        grid = self.rxdataF_ssb[:, :, k_idx]  # [4, nb_antennas_rx, 240]
        return grid.permute(1, 2, 0).contiguous()


def compensate_freq_offset(
    rxdata: torch.Tensor,
    offset_hz: float,
    sampling_rate: float,
) -> torch.Tensor:
    """Apply GPU phase rotation ``exp(-1j * 2*pi * offset_hz * n / sampling_rate)`` with float64 phase."""
    if offset_hz == 0.0:
        return rxdata
    n = torch.arange(rxdata.shape[-1], device=rxdata.device, dtype=torch.float64)
    phase = (-2.0 * math.pi * float(offset_hz) / float(sampling_rate)) * n
    rot = torch.complex(torch.cos(phase), torch.sin(phase)).to(dtype=rxdata.dtype)
    return rxdata * rot


def generate_pss_time(
    nid2: int,
    cfg: OAISyncConfig,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Generate time-domain PSS reference of length ``N_FFT`` on ``device``."""
    dev = resolve_device(device)
    d_pss = pss_sequence(nid2=nid2, device=dev, dtype=torch.complex64)
    synchro_f = torch.zeros(cfg.N_FFT, device=dev, dtype=torch.complex64)
    k_idx = (
        cfg.first_carrier_offset
        + cfg.ssb_start_subcarrier
        + 56
        + torch.arange(PSS_LENGTH, device=dev, dtype=torch.int64)
    ) % cfg.N_FFT
    synchro_f[k_idx] = d_pss
    return torch.fft.ifft(synchro_f) * math.sqrt(cfg.N_FFT)


def _estimate_pss_ffo(
    rx: torch.Tensor,
    time_offset: int,
    pss_t: torch.Tensor,
    cfg: OAISyncConfig,
) -> float:
    """Estimate half-symbol fractional frequency offset (Hz) from PSS correlation halves."""
    half = cfg.N_FFT // 2
    seg = rx[:, time_offset : time_offset + cfg.N_FFT]
    r1 = (seg[:, :half] * torch.conj(pss_t[:half])).sum(dim=-1)
    r2 = (seg[:, half:] * torch.conj(pss_t[half:])).sum(dim=-1)
    cross = (torch.conj(r1) * r2).sum()
    angle = torch.atan2(cross.imag, cross.real)
    return float((angle * (cfg.scs / math.pi)).item())


def pss_search_time(
    rx: torch.Tensor,
    cfg: OAISyncConfig,
) -> PSSCandidate:
    """GPU FFT-based valid cross-correlation PSS search + half-symbol FFO estimation."""
    if rx.ndim == 1:
        rx_2d = rx.unsqueeze(0)
    elif rx.ndim == 2:
        rx_2d = rx
    else:
        raise ValueError(f"rx must be 1D or 2D, got shape {tuple(rx.shape)}.")

    dev = rx_2d.device
    num_samples = rx_2d.shape[-1]
    if num_samples < cfg.N_FFT:
        raise ValueError(f"rx length ({num_samples}) must be >= N_FFT ({cfg.N_FFT}).")

    nid2_list = [cfg.target_nid_cell % 3] if cfg.target_nid_cell >= 0 else [0, 1, 2]
    pss_refs = torch.stack([generate_pss_time(n2, cfg, device=dev) for n2 in nid2_list], dim=0)

    valid_len = num_samples - cfg.N_FFT + 1
    l_fft = _next_pow2(num_samples + cfg.N_FFT - 1)

    rx_f = torch.fft.fft(rx_2d.to(dtype=torch.complex64), n=l_fft, dim=-1)  # [A, L_fft]
    pss_f = torch.fft.fft(pss_refs, n=l_fft, dim=-1)  # [K, L_fft]

    # Valid linear cross-correlation: corr[a, k, t]
    corr = torch.fft.ifft(rx_f.unsqueeze(1) * torch.conj(pss_f).unsqueeze(0), dim=-1)[..., :valid_len]
    power = (corr.real * corr.real + corr.imag * corr.imag).sum(dim=0)  # [K, valid_len]

    step = max(1, int(cfg.pss_step))
    power_sub = power[:, ::step]
    avg_power_per_nid2 = power_sub.mean(dim=-1)
    peak_vals_sub, peak_idx_sub = power_sub.max(dim=-1)
    metrics_sub = peak_vals_sub / (avg_power_per_nid2 + 1e-12)

    best_k = int(torch.argmax(metrics_sub).item())
    coarse_offset = int(peak_idx_sub[best_k].item()) * step

    # Refine within +/- step around coarse peak on full-resolution power
    lo = max(0, coarse_offset - step)
    hi = min(valid_len, coarse_offset + step + 1)
    local_slice = power[best_k, lo:hi]
    local_best = int(torch.argmax(local_slice).item())
    best_offset = lo + local_best
    peak_power = float(power[best_k, best_offset].item())
    avg_power = float(avg_power_per_nid2[best_k].item())
    peak_metric = peak_power / (avg_power + 1e-12)

    best_nid2 = nid2_list[best_k]
    fo_hz = _estimate_pss_ffo(rx_2d, best_offset, pss_refs[best_k], cfg)

    return PSSCandidate(
        nid2=best_nid2,
        time_offset=best_offset,
        peak_metric=peak_metric,
        peak_power=peak_power,
        avg_power=avg_power,
        freq_offset_hz=fo_hz,
    )


def oai_fftshift_inplace(arr: torch.Tensor, nbins: int, n_fft: int) -> torch.Tensor:
    """Shift DC-centered ``[nbins]`` spectrum into OAI DC-at-0 ``[n_fft]`` layout (or vice versa)."""
    return torch.fft.fftshift(arr, dim=-1)


def compute_symbol_rotation_rx(cfg: OAISyncConfig, device: Optional[Union[str, torch.device]] = None) -> torch.Tensor:
    """Compute per-symbol phase compensation for carrier frequency ``dl_CarrierFreq``."""
    dev = resolve_device(device)
    if cfg.dl_CarrierFreq == 0.0:
        return torch.ones(SSB_NUM_SYMBOLS, device=dev, dtype=torch.complex64)
    # Continuous-phase OFDM CP phase increment across symbols: 2*pi * f_c * T_cp
    # Note: for baseband / carrier-aligned captures this is 1.0 unless carrier-phase tracking is needed.
    sym_idx = torch.arange(SSB_NUM_SYMBOLS, device=dev, dtype=torch.float64)
    t_cp = float(cfg.nb_prefix_samples) / float(cfg.sampling_rate)
    phase = -2.0 * math.pi * float(cfg.dl_CarrierFreq) * t_cp * sym_idx
    return torch.complex(torch.cos(phase), torch.sin(phase)).to(dtype=torch.complex64)


def compute_timeshift_rotation(
    cfg: OAISyncConfig,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Compute frequency-domain phase ramp compensating the ``1/ofdm_offset_divisor`` CP back-off."""
    dev = resolve_device(device)
    backoff = cfg.nb_prefix_samples // max(1, cfg.ofdm_offset_divisor)
    if backoff == 0:
        return torch.ones(cfg.N_FFT, device=dev, dtype=torch.complex64)
    k = torch.arange(cfg.N_FFT, device=dev, dtype=torch.float64)
    phase = (2.0 * math.pi * float(backoff) / float(cfg.N_FFT)) * k
    return torch.complex(torch.cos(phase), torch.sin(phase)).to(dtype=torch.complex64)


def demodulate_ssb_symbols(
    rx: torch.Tensor,
    ssb_time_offset: int,
    cfg: OAISyncConfig,
) -> torch.Tensor:
    """Demodulate the 4 SSB OFDM symbols on GPU with ``1/ofdm_offset_divisor`` CP back-off.

    Returns ``rxdataF_ssb`` of shape ``[4, nb_antennas_rx, N_FFT]``.
    """
    if rx.ndim == 1:
        rx_2d = rx.unsqueeze(0)
    elif rx.ndim == 2:
        rx_2d = rx
    else:
        raise ValueError(f"rx must be 1D or 2D, got shape {tuple(rx.shape)}.")

    dev = rx_2d.device
    nb_rx, total_samples = rx_2d.shape
    backoff = cfg.nb_prefix_samples // max(1, cfg.ofdm_offset_divisor)
    sym_stride = cfg.N_FFT + cfg.nb_prefix_samples

    rxdataF_ssb = torch.zeros((SSB_NUM_SYMBOLS, nb_rx, cfg.N_FFT), device=dev, dtype=torch.complex64)
    timeshift_rot = compute_timeshift_rotation(cfg, device=dev)
    scale = 1.0 / math.sqrt(cfg.N_FFT)

    for l in range(SSB_NUM_SYMBOLS):
        start = ssb_time_offset + l * sym_stride - backoff
        end = start + cfg.N_FFT
        if start < 0 or end > total_samples:
            seg = torch.zeros((nb_rx, cfg.N_FFT), device=dev, dtype=torch.complex64)
            src_start = max(0, start)
            src_end = min(total_samples, end)
            if src_end > src_start:
                dst_start = src_start - start
                seg[:, dst_start : dst_start + (src_end - src_start)] = rx_2d[:, src_start:src_end]
        else:
            seg = rx_2d[:, start:end].to(dtype=torch.complex64)

        rxdataF_ssb[l] = torch.fft.fft(seg, dim=-1) * scale * timeshift_rot

    return rxdataF_ssb


def sss_sequences_for_nid2(
    nid2: int,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Generate all 336 SSS sequences ``[336, 127]`` for a given ``nid2`` on ``device``."""
    nid2_int = int(nid2)
    if nid2_int not in (0, 1, 2):
        raise ValueError(f"nid2 must be in {{0, 1, 2}}, got {nid2}.")
    dev = resolve_device(device)

    x0 = [1, 0, 0, 0, 0, 0, 0] + [0] * 120
    x1 = [1, 0, 0, 0, 0, 0, 0] + [0] * 120
    for i in range(120):
        x0[i + 7] = (x0[i + 4] + x0[i]) & 1
        x1[i + 7] = (x1[i + 1] + x1[i]) & 1

    x0_t = torch.tensor(x0, device=dev, dtype=torch.float32)
    x1_t = torch.tensor(x1, device=dev, dtype=torch.float32)

    nid1 = torch.arange(336, device=dev, dtype=torch.int64)
    m0 = (15 * (nid1 // 112) + 5 * nid2_int).unsqueeze(1)
    m1 = (nid1 % 112).unsqueeze(1)
    n = torch.arange(SSS_LENGTH, device=dev, dtype=torch.int64).unsqueeze(0)

    d_sss = (1.0 - 2.0 * x0_t[(n + m0) % 127]) * (1.0 - 2.0 * x1_t[(n + m1) % 127])
    return d_sss.to(dtype=dtype)


def detect_sss(
    rxdata_f_ssb: torch.Tensor,
    nid2: int,
    cfg: OAISyncConfig,
) -> Tuple[int, float, float]:
    """GPU vectorized 15-phase SSS detection across 336 ``nid1`` candidates.

    Returns ``(nid1, sss_metric, residual_fo_hz)``.
    """
    dev = rxdata_f_ssb.device
    k_idx = (
        cfg.first_carrier_offset
        + cfg.ssb_start_subcarrier
        + 56
        + torch.arange(SSS_LENGTH, device=dev, dtype=torch.int64)
    ) % cfg.N_FFT

    d_pss = pss_sequence(nid2=nid2, device=dev, dtype=torch.complex64)
    rx_pss = rxdata_f_ssb[0, :, k_idx]  # [A, 127]
    rx_sss = rxdata_f_ssb[2, :, k_idx]  # [A, 127]

    # Channel estimate from PSS symbol 0
    h_hat = rx_pss * torch.conj(d_pss).unsqueeze(0)
    rx_sss_eq = (rx_sss * torch.conj(h_hat)).sum(dim=0)  # [127]

    if cfg.target_nid_cell >= 0 and (cfg.target_nid_cell % 3) == nid2:
        nid1_cand = cfg.target_nid_cell // 3
        d_sss_one = sss_sequence(pci=cfg.target_nid_cell, device=dev, dtype=torch.complex64)
        corr_val = (rx_sss_eq * torch.conj(d_sss_one)).sum()
        # Normalize against noise floor via full 336 correlations
        d_sss_all = sss_sequences_for_nid2(nid2=nid2, device=dev, dtype=torch.complex64)
        corr_all = torch.matmul(d_sss_all.conj(), rx_sss_eq)
        mean_abs = float(corr_all.abs().mean().item())
        metric = float(corr_val.abs().item()) / (mean_abs + 1e-12)
        angle = float(torch.atan2(corr_val.imag, corr_val.real).item())
        residual_fo = cfg.scs * angle / (4.3 * math.pi)
        return nid1_cand, metric, residual_fo

    d_sss_all = sss_sequences_for_nid2(nid2=nid2, device=dev, dtype=torch.complex64)  # [336, 127]
    corr_all = torch.matmul(d_sss_all.conj(), rx_sss_eq)  # [336] complex

    # 15-phase hypothesis search (each step in pi/16)
    phases = torch.tensor(SSS_PHASE_TO_TRY, device=dev, dtype=torch.float32) * (math.pi / 16.0)
    phase_rot = torch.complex(torch.cos(-phases), torch.sin(-phases))  # [15]
    real_scores = (corr_all.unsqueeze(0) * phase_rot.unsqueeze(1)).real  # [15, 336]

    max_per_nid1, _ = real_scores.max(dim=0)  # [336]
    best_nid1 = int(torch.argmax(max_per_nid1).item())

    corr_best = corr_all[best_nid1]
    mean_abs = float(corr_all.abs().mean().item())
    sss_metric = float(corr_best.abs().item()) / (mean_abs + 1e-12)
    angle = float(torch.atan2(corr_best.imag, corr_best.real).item())
    residual_fo = cfg.scs * angle / (4.3 * math.pi)
    return best_nid1, sss_metric, residual_fo


def rank_pbch_dmrs_hypotheses(
    rxdata_f_ssb: torch.Tensor,
    nid_cell: int,
    cfg: OAISyncConfig,
) -> List[PBCHDMRSHypothesis]:
    """GPU batched dot-product ranking across all ``(n_hf, i_ssb)`` PBCH DM-RS hypotheses."""
    dev = rxdata_f_ssb.device
    idx = ssb_re_indices(pci=nid_cell, device=dev)
    k_dmrs, l_dmrs = idx["dmrs"]

    k_fft = (cfg.first_carrier_offset + cfg.ssb_start_subcarrier + k_dmrs) % cfg.N_FFT
    # rxdata_f_ssb: [4, A, N_FFT] -> gather [A, 144]
    rx_dmrs = rxdata_f_ssb[l_dmrs, :, k_fft].permute(1, 0).contiguous()  # [A, 144]

    n_hf_vals = (0, 1) if cfg.Lmax == 4 else (0,)
    hyp_n_hf: List[int] = []
    hyp_i_ssb: List[int] = []
    hyp_i_ssb_bar: List[int] = []

    for n_hf in n_hf_vals:
        for i_ssb in range(cfg.Lmax):
            hyp_n_hf.append(n_hf)
            hyp_i_ssb.append(i_ssb)
            i_bar = (i_ssb & 0x3) + 4 * n_hf if cfg.Lmax == 4 else (i_ssb & 0x7)
            hyp_i_ssb_bar.append(i_bar)

    dmrs_all = pbch_dmrs_sequence_batch(
        pci=nid_cell,
        ssb_index=hyp_i_ssb,
        l_max=cfg.Lmax,
        n_hf=hyp_n_hf,
        device=dev,
        dtype=torch.complex64,
    )  # [H, 144]

    # Non-coherent combining across receive antennas: sum_a |<rx_dmrs[a], dmrs[h]>|^2
    corr = torch.matmul(rx_dmrs, dmrs_all.conj().T)  # [A, H]
    scores = (corr.real * corr.real + corr.imag * corr.imag).sum(dim=0)  # [H]

    order = torch.argsort(scores, descending=True).tolist()
    return [
        PBCHDMRSHypothesis(
            n_hf=hyp_n_hf[idx_h],
            i_ssb=hyp_i_ssb[idx_h],
            i_ssb_bar=hyp_i_ssb_bar[idx_h],
            metric=float(scores[idx_h].item()),
        )
        for idx_h in order
    ]


def oai_ssb_pre_ce_sync(
    rxdata: Union[torch.Tensor, np.ndarray],
    cfg: Optional[OAISyncConfig] = None,
    include_pilots: bool = True,
    device: Optional[Union[str, torch.device]] = None,
) -> OAISyncOutput:
    """Execute end-to-end OAI Pre-CE SSB synchronization (Steps 0-6) on GPU/CPU PyTorch."""
    sync_cfg = OAISyncConfig() if cfg is None else cfg
    dev = resolve_device(device if device is not None else (rxdata.device if isinstance(rxdata, torch.Tensor) else None))

    if isinstance(rxdata, np.ndarray):
        rx_t = torch.from_numpy(np.ascontiguousarray(rxdata)).to(device=dev, dtype=torch.complex64)
    elif isinstance(rxdata, torch.Tensor):
        rx_t = rxdata.to(device=dev, dtype=torch.complex64)
    else:
        raise TypeError(f"rxdata must be torch.Tensor or np.ndarray, got {type(rxdata)!r}.")

    if rx_t.ndim == 1:
        rx_t = rx_t.unsqueeze(0)
    elif rx_t.ndim != 2:
        raise ValueError(f"rxdata must be 1D or 2D, got shape {tuple(rx_t.shape)}.")

    # Step 0: Initial frequency offset compensation
    total_fo = float(sync_cfg.initial_fo) if sync_cfg.apply_freq_offset else 0.0
    rx_comp = compensate_freq_offset(rx_t, total_fo, sync_cfg.sampling_rate) if total_fo != 0.0 else rx_t

    # Step 1 & 2: PSS time-domain search & half-symbol FFO
    pss_cand = pss_search_time(rx_comp, sync_cfg)
    if sync_cfg.fo_flag and sync_cfg.apply_freq_offset:
        rx_comp = compensate_freq_offset(rx_comp, pss_cand.freq_offset_hz, sync_cfg.sampling_rate)
        total_fo += pss_cand.freq_offset_hz

    # Step 3: Demodulate 4 SSB OFDM symbols
    rxdataF_ssb = demodulate_ssb_symbols(rx_comp, pss_cand.time_offset, sync_cfg)

    # Step 4: SSS detection (336 nid1 x 15 phases)
    nid1, sss_metric, residual_fo = detect_sss(rxdataF_ssb, pss_cand.nid2, sync_cfg)
    nid_cell = 3 * nid1 + pss_cand.nid2

    if sync_cfg.recompensate_sss_fo and sync_cfg.apply_freq_offset and residual_fo != 0.0:
        rx_comp = compensate_freq_offset(rx_comp, residual_fo, sync_cfg.sampling_rate)
        total_fo += residual_fo
        rxdataF_ssb = demodulate_ssb_symbols(rx_comp, pss_cand.time_offset, sync_cfg)

    # Step 5 & 6: PBCH DM-RS hypothesis ranking
    dmrs_hyps: Optional[List[PBCHDMRSHypothesis]] = None
    best_ssb_idx = 0
    best_n_hf = 0
    dmrs_metric = 0.0
    if include_pilots:
        dmrs_hyps = rank_pbch_dmrs_hypotheses(rxdataF_ssb, nid_cell, sync_cfg)
        if dmrs_hyps:
            best_ssb_idx = dmrs_hyps[0].i_ssb
            best_n_hf = dmrs_hyps[0].n_hf
            dmrs_metric = dmrs_hyps[0].metric

    cell_detected = (
        pss_cand.peak_metric >= sync_cfg.pss_threshold
        and sss_metric >= sync_cfg.sss_metric_floor
    )

    return OAISyncOutput(
        cell_detected=cell_detected,
        nid_cell=nid_cell,
        nid1=nid1,
        nid2=pss_cand.nid2,
        ssb_index=best_ssb_idx,
        n_hf=best_n_hf,
        ssb_time_offset=pss_cand.time_offset,
        freq_offset_hz=total_fo,
        pss_peak_metric=pss_cand.peak_metric,
        sss_metric=sss_metric,
        dmrs_metric=dmrs_metric,
        rxdataF_ssb=rxdataF_ssb,
        cfg=sync_cfg,
        pss_candidate=pss_cand,
        dmrs_hypotheses=dmrs_hyps,
    )


__all__ = [
    "OAISyncConfig",
    "OAISyncOutput",
    "PBCHDMRSHypothesis",
    "PBCH_DMRS_LENGTH",
    "PSSCandidate",
    "PSS_LENGTH",
    "SSB_NUM_SUBCARRIERS",
    "SSB_NUM_SYMBOLS",
    "SSS_LENGTH",
    "SSS_PHASE_TO_TRY",
    "compensate_freq_offset",
    "compute_symbol_rotation_rx",
    "compute_timeshift_rotation",
    "demodulate_ssb_symbols",
    "detect_sss",
    "generate_pss_time",
    "oai_fftshift_inplace",
    "oai_ssb_pre_ce_sync",
    "pss_search_time",
    "rank_pbch_dmrs_hypotheses",
    "sss_sequences_for_nid2",
]
