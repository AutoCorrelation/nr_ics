"""Deterministic 3GPP-aware Stage A signal-processing front-end for 144-RE SSB CE.

Implements Section 4 of ``docs/LIGHTWEIGHT_SP_DL_CE_DESIGN_KO.md`` strictly on the
144 PBCH DM-RS REs (``dmrs_only``) without accessing ``l=0`` (PSS/guard) or
``l=2, k=48..191`` (SSS/guard) or any Oracle channel metadata:
1. Comb-4 LS extraction & ``rms_only`` gain-invariant normalization.
2. Acyclic pre-alignment noise variance ``sigma_n_pre`` -> confidence gating
   ``alpha_conf`` -> clamped blind phase slopes ``(omega_f, dphi_t)`` ->
   576-RE phase table ``p_576`` and pilot derotation ``h_tilde_a``.
3. Gap-aware Comb-4 60-pt IFFT -> balanced symmetric 25-tap window
   ``(l_pos=13, l_neg=12)`` with exact ``v = pci % 4`` tap-phase compensation ->
   240-pt FFT initial estimate ``H_DFT_576``.
4. 5-channel canonical 576-RE tensor ``x_sp`` (``[5, 576, 1]``), 4D blind SP
   conditioning vector ``z_sp`` (``[4]``), train-only Z-score helpers, and
   exact unitary inverse-phase restoration in PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from src.features.pilots import (
    PBCH_DMRS_NUM_RE,
    extract_pbch_576_from_grid,
    scatter_pbch_576_to_grid,  # noqa: F401 - canonical 576-RE grid helper per project spec
)
from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    pbch_dmrs_indices,
    pbch_dmrs_sequence,
)

STAGE_A_FLOPS_BREAKDOWN: dict[str, int] = {
    "pilot_ls_extraction": 864,
    "rms_only_norm": 866,
    "pre_alignment_noise_var": 265,
    "phase_corr_and_gating": 1636,
    "phase_table_and_align_restore": 9238,
    "sym2_time_bridge_36": 144,
    "ifft_60_3sym": 5316,
    "v_shift_tap_phase_25": 450,
    "fft_240_3sym": 28464,
    "pilot_residual_144": 288,
    "blind_z_sp_and_zscore": 1844,
}
STAGE_A_TOTAL_FLOPS: int = 49375
assert sum(STAGE_A_FLOPS_BREAKDOWN.values()) == STAGE_A_TOTAL_FLOPS

_COMB4_LEN: int = SSB_NUM_SUBCARRIERS // 4  # 60 Comb-4 subcarriers
_L2_LOW_END: int = 48
_L2_HIGH_START: int = 192
_L2_GAP_M_START: int = _L2_LOW_END // 4  # 12
_L2_GAP_M_END: int = _L2_HIGH_START // 4  # 48


@dataclass(frozen=True)
class SPFrontendConfig:
    """Configuration for the deterministic Stage A blind SP front-end."""

    l_pos: int = 13
    l_neg: int = 12
    tau_low: float = 0.90
    tau_gate: float = 0.25
    omega_f_max: float = 0.15
    dphi_t_max: float = 0.25
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if isinstance(self.l_pos, bool) or not isinstance(self.l_pos, int):
            raise TypeError(f"l_pos must be an int, got {type(self.l_pos).__name__}")
        if isinstance(self.l_neg, bool) or not isinstance(self.l_neg, int):
            raise TypeError(f"l_neg must be an int, got {type(self.l_neg).__name__}")
        if self.l_pos <= 0 or self.l_neg < 0 or (self.l_pos + self.l_neg) > _COMB4_LEN:
            raise ValueError(
                f"Require l_pos > 0, l_neg >= 0, and l_pos + l_neg <= {_COMB4_LEN}, "
                f"got l_pos={self.l_pos}, l_neg={self.l_neg}"
            )
        if not np.isfinite(self.tau_low) or self.tau_low <= 0.0:
            raise ValueError(f"tau_low must be positive and finite, got {self.tau_low}")
        if not np.isfinite(self.tau_gate) or self.tau_gate <= 0.0:
            raise ValueError(f"tau_gate must be positive and finite, got {self.tau_gate}")
        if not np.isfinite(self.omega_f_max) or self.omega_f_max < 0.0:
            raise ValueError(f"omega_f_max must be non-negative and finite, got {self.omega_f_max}")
        if not np.isfinite(self.dphi_t_max) or self.dphi_t_max < 0.0:
            raise ValueError(f"dphi_t_max must be non-negative and finite, got {self.dphi_t_max}")
        if not np.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"eps must be positive and finite, got {self.eps}")


def extract_sp_frontend_sample(
    rx_grid: np.ndarray,
    pci: int,
    ssb_index: int,
    cfg: SPFrontendConfig | None = None,
) -> dict[str, Any]:
    """Run deterministic Stage A blind SP front-end on a single ``(240, 4)`` SSB grid.

    Strictly reads only the 144 PBCH DM-RS pilot REs returned by
    :func:`src.standard.sequences.pbch_dmrs_indices` and never accesses ``l=0``
    or ``l=2, k=48..191``.
    """
    conf = SPFrontendConfig() if cfg is None else cfg
    rx_arr = np.asarray(rx_grid)
    if rx_arr.shape != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"rx_grid must have shape ({SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), "
            f"got {rx_arr.shape}"
        )
    if not np.iscomplexobj(rx_arr):
        raise ValueError(f"rx_grid must be complex-valued, got dtype {rx_arr.dtype}")

    k_p, l_p = pbch_dmrs_indices(pci)
    x_dmrs = pbch_dmrs_sequence(pci, ssb_index).astype(np.complex128, copy=False)
    v = int(pci) % 4

    # Step 1: Comb-4 LS extraction & rms_only normalization (strictly 144 REs).
    h_ls_144 = rx_arr[k_p, l_p].astype(np.complex128) / x_dmrs
    rms = float(np.sqrt(np.mean(np.abs(h_ls_144) ** 2)))
    s = max(rms, float(conf.eps))
    h_tilde_ls = h_ls_144 / s

    # Map the 144 pilots onto symbol-indexed Comb-4 arrays (m = (k - v) // 4).
    m_p = (k_p - v) // 4
    mask_l1 = l_p == 1
    mask_l2 = l_p == 2
    mask_l2_lo = mask_l2 & (k_p < _L2_LOW_END)
    mask_l2_hi = mask_l2 & (k_p >= _L2_HIGH_START)
    mask_l3 = l_p == 3

    h_ls_sym1 = np.zeros(_COMB4_LEN, dtype=np.complex128)
    h_ls_sym1[m_p[mask_l1]] = h_tilde_ls[mask_l1]
    h_ls_sym3 = np.zeros(_COMB4_LEN, dtype=np.complex128)
    h_ls_sym3[m_p[mask_l3]] = h_tilde_ls[mask_l3]

    m_l2 = m_p[mask_l2]
    h_ls_l2 = h_tilde_ls[mask_l2]
    h_ls_l2_lo = h_tilde_ls[mask_l2_lo]
    h_ls_l2_hi = h_tilde_ls[mask_l2_hi]

    # Step 2a: Acyclic pre-alignment noise variance on l=2 outer 24 subcarriers.
    d_123_raw = h_ls_l2 - 0.5 * (h_ls_sym1[m_l2] + h_ls_sym3[m_l2])
    sigma_n_pre = max(float(np.mean((np.abs(d_123_raw) ** 2) / 1.5)), float(conf.eps))

    # Step 2b: Blind phase slopes & confidence gating.
    # 140 non-gap-crossing adjacent Comb-4 pairs: 59 (l=1) + 11 (l=2_lo) + 11 (l=2_hi) + 59 (l=3).
    r_f = (
        np.sum(h_ls_sym1[1:] * np.conj(h_ls_sym1[:-1]))
        + np.sum(h_ls_l2_lo[1:] * np.conj(h_ls_l2_lo[:-1]))
        + np.sum(h_ls_l2_hi[1:] * np.conj(h_ls_l2_hi[:-1]))
        + np.sum(h_ls_sym3[1:] * np.conj(h_ls_sym3[:-1]))
    )
    omega_f_raw = 0.25 * float(np.angle(r_f)) if abs(r_f) > conf.eps else 0.0

    r_t13 = np.sum(h_ls_sym3 * np.conj(h_ls_sym1))
    dphi_t_raw = 0.5 * float(np.angle(r_t13)) if abs(r_t13) > conf.eps else 0.0

    if sigma_n_pre >= conf.tau_low:
        alpha_conf = 0.0
    else:
        alpha_conf = float(np.clip(max(1.0 - sigma_n_pre, 0.0) / conf.tau_gate, 0.0, 1.0))

    omega_f = float(alpha_conf * np.clip(omega_f_raw, -conf.omega_f_max, conf.omega_f_max))
    dphi_t = float(alpha_conf * np.clip(dphi_t_raw, -conf.dphi_t_max, conf.dphi_t_max))

    k_grid = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l_grid = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
    p_grid = np.exp(-1j * (omega_f * k_grid + dphi_t * l_grid))

    p_576_c128 = extract_pbch_576_from_grid(p_grid)
    p_576 = p_576_c128.astype(np.complex64)
    p_576_ri = np.stack([p_576.real, p_576.imag], axis=0)[:, :, None].astype(np.float32)

    h_tilde_a = h_tilde_ls * p_grid[k_p, l_p]

    # Step 3: Gap-aware Comb-4 60/240 balanced 2-sided DFT.
    z_1 = np.zeros(_COMB4_LEN, dtype=np.complex128)
    z_1[m_p[mask_l1]] = h_tilde_a[mask_l1]
    z_3 = np.zeros(_COMB4_LEN, dtype=np.complex128)
    z_3[m_p[mask_l3]] = h_tilde_a[mask_l3]
    z_2 = np.zeros(_COMB4_LEN, dtype=np.complex128)
    z_2[m_l2] = h_tilde_a[mask_l2]
    z_2[_L2_GAP_M_START:_L2_GAP_M_END] = 0.5 * (
        z_1[_L2_GAP_M_START:_L2_GAP_M_END] + z_3[_L2_GAP_M_START:_L2_GAP_M_END]
    )

    h_dft_grid = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)
    n_signed = np.arange(-conf.l_neg, conf.l_pos, dtype=np.int64)
    n_mod_60 = n_signed % _COMB4_LEN
    n_mod_240 = n_signed % SSB_NUM_SUBCARRIERS
    v_phase = np.exp(
        1j * (2.0 * math.pi * float(v) / float(SSB_NUM_SUBCARRIERS)) * n_signed
    )

    for sym_idx, z_sym in ((1, z_1), (2, z_2), (3, z_3)):
        g_60 = np.fft.ifft(z_sym, n=_COMB4_LEN)
        g_240 = np.zeros(SSB_NUM_SUBCARRIERS, dtype=np.complex128)
        g_240[n_mod_240] = g_60[n_mod_60] * v_phase
        h_dft_grid[:, sym_idx] = np.fft.fft(g_240, n=SSB_NUM_SUBCARRIERS)

    h_dft_576 = extract_pbch_576_from_grid(h_dft_grid).astype(np.complex128, copy=False)

    # Step 4: 5-channel x_sp and 4D blind z_sp.
    pilot_res_grid = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)
    pilot_res_grid[k_p, l_p] = h_tilde_a - h_dft_grid[k_p, l_p]
    dmrs_mask_grid = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32)
    dmrs_mask_grid[k_p, l_p] = 1.0

    pilot_res_576 = extract_pbch_576_from_grid(pilot_res_grid)
    dmrs_mask_576 = extract_pbch_576_from_grid(dmrs_mask_grid)

    x_sp = np.stack(
        [
            h_dft_576.real,
            h_dft_576.imag,
            pilot_res_576.real,
            pilot_res_576.imag,
            dmrs_mask_576,
        ],
        axis=0,
    )[:, :, None].astype(np.float32)

    # Post-alignment orthogonal time differences on h_tilde_a (60 + 24 = 84 subcarriers).
    h_a_l2 = h_tilde_a[mask_l2]
    d_13 = z_3 - z_1
    d_123 = h_a_l2 - 0.5 * (z_1[m_l2] + z_3[m_l2])
    est_13 = (np.abs(d_13) ** 2) / 2.0
    est_123 = (np.abs(d_123) ** 2) / 1.5
    sigma_n = max(float(np.mean(np.concatenate([est_13, est_123]))), float(conf.eps))

    # Delta k = 32 (m -> m+8) across 112 non-gap-crossing pairs on h_tilde_ls.
    p_next = np.concatenate(
        [h_ls_sym1[8:], h_ls_sym3[8:], h_ls_l2_lo[8:], h_ls_l2_hi[8:]]
    )
    p_prev = np.concatenate(
        [h_ls_sym1[:-8], h_ls_sym3[:-8], h_ls_l2_lo[:-8], h_ls_l2_hi[:-8]]
    )
    r_f32 = np.sum(p_next * np.conj(p_prev))
    e_pair32 = float(0.5 * np.sum(np.abs(p_next) ** 2 + np.abs(p_prev) ** 2))

    z0 = float(np.clip(math.log10(max(1.0 - sigma_n, conf.eps) / sigma_n), -2.5, 2.5))
    denom_32 = max(e_pair32 - 112.0 * sigma_n, 0.05 * e_pair32, float(conf.eps))
    rho_f32 = float(np.clip(abs(r_f32) / denom_32, 0.0, 1.0))
    z1 = 1.0 - rho_f32
    z2 = math.sqrt(max(float(np.mean(est_13)) - float(np.mean(est_123)), 0.0))
    z3 = abs(omega_f)
    z_sp = np.array([z0, z1, z2, z3], dtype=np.float32)

    h_dft_576_unaligned = (h_dft_576 * np.conj(p_576_c128) * s).astype(np.complex64)

    return {
        "x_sp": x_sp,
        "z_sp": z_sp,
        "p_576": p_576,
        "p_576_ri": p_576_ri,
        "scale": float(s),
        "h_dft_576_unaligned": h_dft_576_unaligned,
        "omega_f": float(omega_f),
        "dphi_t": float(dphi_t),
        "alpha_conf": float(alpha_conf),
        "sigma_n_pre": float(sigma_n_pre),
        "sigma_n": float(sigma_n),
    }


def apply_sp_inverse_phase_torch(
    h_aligned: torch.Tensor,
    p_576_ri: torch.Tensor,
) -> torch.Tensor:
    """Restore aligned 576-RE estimate via unitary multiplication ``h_aligned * conj(p_576)``.

    Expects ``h_aligned`` of shape ``[B, 2, 576, 1]`` and ``p_576_ri`` of shape
    ``[B, 2, 576, 1]`` (or ``[2, 576, 1]`` / ``[1, 2, 576, 1]`` broadcastable across batch).
    """
    if h_aligned.ndim != 4 or h_aligned.shape[1:] != (2, PBCH_DMRS_NUM_RE, 1):
        raise ValueError(
            f"h_aligned must have shape [B, 2, {PBCH_DMRS_NUM_RE}, 1], got {tuple(h_aligned.shape)}"
        )
    if p_576_ri.ndim == 3 and p_576_ri.shape == (2, PBCH_DMRS_NUM_RE, 1):
        p_ri = p_576_ri.unsqueeze(0)
    elif p_576_ri.ndim == 4 and p_576_ri.shape[1:] == (2, PBCH_DMRS_NUM_RE, 1):
        if p_576_ri.shape[0] not in (1, h_aligned.shape[0]):
            raise ValueError(
                f"p_576_ri batch size {p_576_ri.shape[0]} incompatible with h_aligned batch size {h_aligned.shape[0]}"
            )
        p_ri = p_576_ri
    else:
        raise ValueError(
            f"p_576_ri must have shape [B, 2, {PBCH_DMRS_NUM_RE}, 1] or [2, {PBCH_DMRS_NUM_RE}, 1], "
            f"got {tuple(p_576_ri.shape)}"
        )

    p_ri = p_ri.to(device=h_aligned.device, dtype=h_aligned.dtype)
    h_re = h_aligned[:, 0:1]
    h_im = h_aligned[:, 1:2]
    p_re = p_ri[:, 0:1]
    p_im = p_ri[:, 1:2]

    out_re = h_re * p_re + h_im * p_im
    out_im = h_im * p_re - h_re * p_im
    return torch.cat([out_re, out_im], dim=1)


def compute_sp_zscore_stats(z_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute train-only feature mean and clamped std (``>= 1e-6``) for ``z_sp``."""
    z_arr = np.asarray(z_train, dtype=np.float64)
    if z_arr.ndim != 2 or z_arr.shape[0] < 1 or z_arr.shape[1] < 1:
        raise ValueError(f"z_train must be a non-empty 2D array, got shape {z_arr.shape}")
    mean = np.mean(z_arr, axis=0).astype(np.float32)
    std = np.maximum(np.std(z_arr, axis=0), 1e-6).astype(np.float32)
    return mean, std


def apply_sp_zscore(
    z: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Standardize ``z_sp`` features using precomputed ``(mean, std)``."""
    z_arr = np.asarray(z, dtype=np.float32)
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.maximum(np.asarray(std, dtype=np.float32), np.float32(1e-6))
    return ((z_arr - mean_arr) / std_arr).astype(np.float32)


__all__ = [
    "SPFrontendConfig",
    "STAGE_A_FLOPS_BREAKDOWN",
    "STAGE_A_TOTAL_FLOPS",
    "apply_sp_inverse_phase_torch",
    "apply_sp_zscore",
    "compute_sp_zscore_stats",
    "extract_sp_frontend_sample",
]
