"""Invertible channel normalization and blind phase alignment for 5G NR SSB grids.

Provides:
- ``NormState``: immutable record of scale and blind phase alignment parameters.
- ``norm_mode="rms_only"`` (default): scales by pilot RMS amplitude ``s = max(sqrt(mean(|h_ls|^2)), eps)``.
- ``norm_mode="blind_align"``: additionally estimates blind frequency-axis timing
  phase slope ``omega_f`` from adjacent PBCH DM-RS pilots and blind inter-symbol
  phase step ``dphi_t`` across symbols ``l in {1, 2, 3}``, derotates and scales,
  and restores the exact inverse phase and scale on ``[240, 4]``.

For multi-burst inputs ``[K, 240, 4]``, ``NormState`` is computed strictly on the
fixed reference burst (``target_burst_idx = K - 1`` by default) and the exact same
``NormState`` is applied to all ``K`` bursts so inter-burst relative amplitude and
phase evolution are preserved without distortion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
import torch

from src.features.pilots import get_pilot_indices, validate_pilot_mode
from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    pbch_dmrs_indices,
)

VALID_NORM_MODES: Tuple[str, ...] = ("rms_only", "blind_align")
ArrayLike = Union[np.ndarray, torch.Tensor]


def validate_norm_mode(norm_mode: str) -> str:
    """Validate ``norm_mode`` against supported normalization modes."""
    if norm_mode not in VALID_NORM_MODES:
        raise ValueError(
            f"Unsupported norm_mode '{norm_mode}'. Expected one of {VALID_NORM_MODES}."
        )
    return norm_mode


def resolve_target_burst_idx(num_bursts: int, target_burst_idx: int = -1) -> int:
    """Resolve possibly-negative ``target_burst_idx`` into ``[0, num_bursts - 1]``."""
    if num_bursts < 1:
        raise ValueError(f"num_bursts must be >= 1, got {num_bursts}")
    if isinstance(target_burst_idx, bool) or not isinstance(target_burst_idx, (int, np.integer)):
        raise TypeError(f"target_burst_idx must be an int, got {type(target_burst_idx).__name__}")
    idx = int(target_burst_idx)
    resolved = idx + num_bursts if idx < 0 else idx
    if not (0 <= resolved < num_bursts):
        raise IndexError(
            f"target_burst_idx={idx} out of bounds for num_bursts={num_bursts}"
        )
    return resolved


@dataclass(frozen=True)
class NormState:
    """Invertible normalization and blind alignment parameters for an SSB grid."""

    norm_mode: str = "rms_only"
    scale: float = 1.0
    omega_f: float = 0.0
    dphi_t: float = 0.0
    target_burst_idx: int = 0
    eps: float = 1e-8

    def __post_init__(self) -> None:
        validate_norm_mode(self.norm_mode)
        if self.scale <= 0.0 or not np.isfinite(self.scale):
            raise ValueError(f"scale must be positive and finite, got {self.scale}")
        if not np.isfinite(self.omega_f) or not np.isfinite(self.dphi_t):
            raise ValueError(
                f"omega_f ({self.omega_f}) and dphi_t ({self.dphi_t}) must be finite"
            )


def _phase_grid(omega_f: float, dphi_t: float) -> np.ndarray:
    """Compute linear phase grid ``omega_f * k + dphi_t * l`` of shape ``(240, 4)``."""
    k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
    return omega_f * k + dphi_t * l


def _estimate_blind_phase_params(
    h_ref: np.ndarray,
    pci: int,
    eps: float = 1e-8,
) -> Tuple[float, float]:
    """Estimate blind frequency-axis slope ``omega_f`` and inter-symbol step ``dphi_t``.

    Uses only 3GPP PBCH DM-RS positions from :func:`src.standard.sequences.pbch_dmrs_indices`:
    - ``omega_f``: estimated from adjacent DM-RS pairs on the same OFDM symbol
      separated by ``dk = 4`` subcarriers.
    - ``dphi_t``: estimated from matching-subcarrier DM-RS pairs across consecutive
      OFDM symbols ``(l=1 -> l=2)`` and ``(l=2 -> l=3)``.
    """
    k_dmrs, l_dmrs = pbch_dmrs_indices(pci)

    # 1. Adjacent frequency pairs (same symbol, dk = 4)
    same_sym = l_dmrs[1:] == l_dmrs[:-1]
    adj_freq = (k_dmrs[1:] - k_dmrs[:-1]) == 4
    freq_pair_mask = same_sym & adj_freq

    k_prev = k_dmrs[:-1][freq_pair_mask]
    k_next = k_dmrs[1:][freq_pair_mask]
    l_pair = l_dmrs[:-1][freq_pair_mask]

    r_f = np.sum(h_ref[k_next, l_pair] * np.conj(h_ref[k_prev, l_pair]))
    omega_f = float(np.angle(r_f) / 4.0) if np.abs(r_f) > eps else 0.0

    # 2. Consecutive symbol pairs (l=1 -> l=2 and l=2 -> l=3) at common DM-RS subcarriers
    k_l2 = k_dmrs[l_dmrs == 2]
    r_t_12 = np.sum(h_ref[k_l2, 2] * np.conj(h_ref[k_l2, 1]))
    r_t_23 = np.sum(h_ref[k_l2, 3] * np.conj(h_ref[k_l2, 2]))
    r_t = r_t_12 + r_t_23
    dphi_t = float(np.angle(r_t)) if np.abs(r_t) > eps else 0.0

    return omega_f, dphi_t


def estimate_norm_state(
    h_grid: ArrayLike,
    pci: int,
    pilot_mode: str = "dmrs_only",
    norm_mode: str = "rms_only",
    target_burst_idx: int = -1,
    eps: float = 1e-8,
) -> NormState:
    """Estimate invertible :class:`NormState` from a single-burst or multi-burst grid.

    Parameters
    ----------
    h_grid : np.ndarray | torch.Tensor
        Complex channel or LS pilot grid of shape ``(240, 4)`` or ``(K, 240, 4)``.
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    pilot_mode : str, default ``"dmrs_only"``
        Pilot set used to compute the reference RMS amplitude ``s``.
    norm_mode : str, default ``"rms_only"``
        ``"rms_only"`` or ``"blind_align"``.
    target_burst_idx : int, default ``-1``
        Reference burst index for multi-burst grids (resolved to ``K - 1`` by default).
    eps : float, default ``1e-8``
        Numerical floor for RMS amplitude and phase correlation magnitude.

    Returns
    -------
    NormState
        Estimated normalization/alignment state.
    """
    mode = validate_norm_mode(norm_mode)
    validate_pilot_mode(pilot_mode)

    arr = h_grid.detach().cpu().numpy() if isinstance(h_grid, torch.Tensor) else np.asarray(h_grid)
    if arr.ndim == 2 and arr.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        h_ref = arr.astype(np.complex128, copy=False)
        ref_idx = 0
    elif arr.ndim == 3 and arr.shape[1:] == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        ref_idx = resolve_target_burst_idx(arr.shape[0], target_burst_idx)
        h_ref = arr[ref_idx].astype(np.complex128, copy=False)
    else:
        raise ValueError(
            f"h_grid must have shape (240, 4) or (K, 240, 4), got {arr.shape}"
        )

    k_p, l_p = get_pilot_indices(pci, pilot_mode=pilot_mode)
    pilot_vals = h_ref[k_p, l_p]
    rms = float(np.sqrt(np.mean(np.abs(pilot_vals) ** 2)))
    scale = max(rms, float(eps))

    if mode == "rms_only":
        return NormState(
            norm_mode=mode,
            scale=scale,
            omega_f=0.0,
            dphi_t=0.0,
            target_burst_idx=ref_idx,
            eps=float(eps),
        )

    omega_f, dphi_t = _estimate_blind_phase_params(h_ref, pci=pci, eps=float(eps))
    return NormState(
        norm_mode=mode,
        scale=scale,
        omega_f=omega_f,
        dphi_t=dphi_t,
        target_burst_idx=ref_idx,
        eps=float(eps),
    )


def apply_norm(h_grid: ArrayLike, state: NormState) -> np.ndarray | torch.Tensor:
    """Apply an existing :class:`NormState` to ``[240, 4]`` or ``[K, 240, 4]`` complex grid."""
    is_torch = isinstance(h_grid, torch.Tensor)
    orig_device = h_grid.device if is_torch else None
    orig_dtype = h_grid.dtype if is_torch else np.asarray(h_grid).dtype

    arr = h_grid.detach().cpu().numpy() if is_torch else np.asarray(h_grid)
    if arr.ndim not in (2, 3) or arr.shape[-2:] != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"h_grid must have shape (240, 4) or (K, 240, 4), got {arr.shape}"
        )

    h_c = arr.astype(np.complex128, copy=False)
    if state.norm_mode == "rms_only":
        out = h_c / state.scale
    else:
        derot = np.exp(-1j * _phase_grid(state.omega_f, state.dphi_t))
        if h_c.ndim == 3:
            derot = derot[None, :, :]
        out = (h_c * derot) / state.scale

    if is_torch:
        return torch.from_numpy(out).to(device=orig_device, dtype=orig_dtype)
    if np.issubdtype(orig_dtype, np.complexfloating):
        return out.astype(orig_dtype, copy=False)
    return out


def normalize(
    h_grid: ArrayLike,
    pci: int,
    pilot_mode: str = "dmrs_only",
    norm_mode: str = "rms_only",
    target_burst_idx: int = -1,
    eps: float = 1e-8,
    state: Optional[NormState] = None,
) -> Tuple[np.ndarray | torch.Tensor, NormState]:
    """Normalize (and optionally blind-align) a single-burst or multi-burst SSB grid.

    If ``state`` is ``None``, estimates :class:`NormState` from ``h_grid`` (using
    ``target_burst_idx`` when ``h_grid`` has shape ``[K, 240, 4]``). If ``state``
    is provided, applies that exact ``NormState`` without re-estimating.

    Returns
    -------
    tuple[np.ndarray | torch.Tensor, NormState]
        ``(h_norm, state)`` with the same container type and shape as ``h_grid``.
    """
    norm_state = (
        state
        if state is not None
        else estimate_norm_state(
            h_grid,
            pci=pci,
            pilot_mode=pilot_mode,
            norm_mode=norm_mode,
            target_burst_idx=target_burst_idx,
            eps=eps,
        )
    )
    return apply_norm(h_grid, norm_state), norm_state


def restore(h_norm: ArrayLike, state: NormState) -> np.ndarray | torch.Tensor:
    """Invert :func:`normalize` using ``state`` to recover the original scale and phase.

    Supports both:
    - Complex grids of shape ``(..., 240, 4)`` (e.g., ``(240, 4)``, ``(K, 240, 4)``).
    - Real-valued 2-channel ``(Re, Im)`` grids of shape ``(..., 2, 240, 4)``.
    """
    is_torch = isinstance(h_norm, torch.Tensor)
    orig_device = h_norm.device if is_torch else None
    orig_dtype = h_norm.dtype if is_torch else np.asarray(h_norm).dtype

    arr = h_norm.detach().cpu().numpy() if is_torch else np.asarray(h_norm)
    is_two_channel = (
        not np.iscomplexobj(arr)
        and arr.ndim >= 3
        and arr.shape[-3:] == (2, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
    )

    if is_two_channel:
        h_c = arr[..., 0, :, :].astype(np.float64) + 1j * arr[..., 1, :, :].astype(np.float64)
    elif arr.ndim >= 2 and arr.shape[-2:] == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        h_c = arr.astype(np.complex128, copy=False)
    else:
        raise ValueError(
            "h_norm must have shape (..., 240, 4) [complex] or (..., 2, 240, 4) [Re, Im], "
            f"got {arr.shape}"
        )

    if state.norm_mode == "rms_only":
        restored_c = h_c * state.scale
    else:
        rot = np.exp(1j * _phase_grid(state.omega_f, state.dphi_t))
        restored_c = (h_c * state.scale) * rot

    if is_two_channel:
        restored_ri = np.stack([np.real(restored_c), np.imag(restored_c)], axis=-3)
        if is_torch:
            return torch.from_numpy(restored_ri).to(device=orig_device, dtype=orig_dtype)
        return restored_ri.astype(orig_dtype, copy=False)

    if is_torch:
        return torch.from_numpy(restored_c).to(device=orig_device, dtype=orig_dtype)
    if np.issubdtype(orig_dtype, np.complexfloating):
        return restored_c.astype(orig_dtype, copy=False)
    return restored_c


__all__ = [
    "NormState",
    "VALID_NORM_MODES",
    "apply_norm",
    "estimate_norm_state",
    "normalize",
    "resolve_target_burst_idx",
    "restore",
    "validate_norm_mode",
]
