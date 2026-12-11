"""Single-SSB and Multi-Burst feature builder with phase-wrap-free conjugate products.

Builds model-ready features from received SSB grids:
- ``single_ssb``: ``[240, 4]`` (or sliced at ``target_burst_idx`` from ``[K, 240, 4]``)
- ``multi_burst``: ``[K, 240, 4]``

Supports:
- Sequence view: ``[K, 3, 240, 4]`` (or ``[K, 5, 240, 4]`` when ``include_conjugate_diff=True``)
- Channel-concat view: ``[3 * K, 240, 4]`` (or ``[3 * K + 2 * (K - 1), 240, 4]`` when
  ``include_conjugate_diff=True``)
- Inter-burst differential feature via the **Complex Conjugate Product**
  ``P_k = H_k * conj(H_{k-1}) / sqrt(|H_k|^2 * |H_{k-1}|^2 + eps)`` at pilot REs,
  encoded as ``(Real(P_k), Imag(P_k))`` without ``np.angle()`` to avoid ``+/-pi``
  phase-wrapping discontinuities.
- Fixed reference burst index (``target_burst_idx = -1``, resolved to ``K - 1``)
  returning target ``h_true`` of shape ``[2, 240, 4]`` (``Re``, ``Im``) so
  ``single_ssb`` and ``multi_burst`` are evaluated on strictly identical targets.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

from src.features.pilots import (
    compute_ls_grid,
    ls_grid_to_tensor,
    validate_input_repr,
    validate_pilot_mode,
)
from src.features.preprocessing import (
    NormState,
    apply_norm,
    normalize,
    resolve_target_burst_idx,
    validate_norm_mode,
)
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS

VALID_TEMPORAL_MODES: Tuple[str, ...] = ("single_ssb", "multi_burst")
ArrayLike = Union[np.ndarray, torch.Tensor]


def validate_temporal_mode(temporal_mode: str) -> str:
    """Validate ``temporal_mode`` against supported modes."""
    if temporal_mode not in VALID_TEMPORAL_MODES:
        raise ValueError(
            f"Unsupported temporal_mode '{temporal_mode}'. "
            f"Expected one of {VALID_TEMPORAL_MODES}."
        )
    return temporal_mode


def _to_numpy(arr: ArrayLike) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def complex_grid_to_two_channel(h_grid: ArrayLike) -> np.ndarray:
    """Convert a complex ``(240, 4)`` SSB channel grid to float32 ``(2, 240, 4)`` ``(Re, Im)``."""
    arr = _to_numpy(h_grid)
    if arr.shape != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"h_grid must have shape ({SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), got {arr.shape}"
        )
    out = np.empty((2, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32)
    out[0] = np.real(arr).astype(np.float32)
    out[1] = np.imag(arr).astype(np.float32)
    return out


def compute_conjugate_product(
    h_ls_bursts: ArrayLike,
    mask: ArrayLike,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute normalized inter-burst complex conjugate products at pilot REs.

    For each burst ``k = 1..K-1``:
        ``P_k = (H_k * conj(H_{k-1})) / sqrt(|H_k|^2 * |H_{k-1}|^2 + eps)``
    masked to zero at non-pilot REs. Never uses ``np.angle()``, so phase evolution
    across ``+/-pi`` remains smooth and continuous in ``(Re(P_k), Im(P_k))``.

    Parameters
    ----------
    h_ls_bursts : np.ndarray | torch.Tensor
        Complex LS grids of shape ``(K, 240, 4)``.
    mask : np.ndarray | torch.Tensor
        Binary pilot mask of shape ``(240, 4)``.
    eps : float, default ``1e-8``
        Stabilization constant in denominator.

    Returns
    -------
    np.ndarray
        Complex128 array of shape ``(K - 1, 240, 4)`` containing ``P_1 .. P_{K-1}``.
        If ``K == 1``, returns empty array of shape ``(0, 240, 4)``.
    """
    h_np = _to_numpy(h_ls_bursts).astype(np.complex128, copy=False)
    m_np = _to_numpy(mask).astype(np.float64, copy=False)

    if h_np.ndim != 3 or h_np.shape[1:] != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"h_ls_bursts must have shape (K, {SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), "
            f"got {h_np.shape}"
        )
    if m_np.shape != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"mask must have shape ({SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), got {m_np.shape}"
        )

    k_bursts = h_np.shape[0]
    if k_bursts <= 1:
        return np.zeros((0, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)

    h_curr = h_np[1:]
    h_prev = h_np[:-1]
    raw_prod = h_curr * np.conj(h_prev)
    denom = np.sqrt((np.abs(h_curr) ** 2) * (np.abs(h_prev) ** 2) + float(eps))
    p_norm = (raw_prod / denom) * m_np[None, :, :]
    return p_norm


def to_sequence_view(
    h_ls_bursts: ArrayLike,
    mask: ArrayLike,
    include_conjugate_diff: bool = False,
    eps: float = 1e-8,
    input_repr: str = "zero_filled",
    pci: Optional[int] = None,
    pilot_mode: str = "dmrs_only",
) -> np.ndarray:
    """Build sequence-view tensor ``[K, C, 240, 4]`` (float32).

    - ``input_repr="zero_filled"`` / ``"interp_mask_3ch"``: base ``C = 3``
      (``Re(H_k), Im(H_k), Mask``).
    - ``input_repr="interp_2ch"``: base ``C = 2`` (``Re(H_interp_k), Im(H_interp_k)``).
    - ``include_conjugate_diff=True``: appends ``(Re(P_k), Im(P_k))`` (+2 channels),
      with ``P_0 = 0`` for the initial burst ``k = 0``.
    """
    repr_mode = validate_input_repr(input_repr)
    h_np = _to_numpy(h_ls_bursts)
    m_np = _to_numpy(mask)
    if h_np.ndim != 3 or h_np.shape[1:] != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"h_ls_bursts must have shape (K, {SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), "
            f"got {h_np.shape}"
        )

    k_bursts = h_np.shape[0]
    base = np.stack(
        [
            ls_grid_to_tensor(
                h_np[k],
                m_np,
                input_repr=repr_mode,
                pci=pci,
                pilot_mode=pilot_mode,
            )
            for k in range(k_bursts)
        ],
        axis=0,
    )
    if not include_conjugate_diff:
        return base

    diff_channels = np.zeros((k_bursts, 2, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32)
    if k_bursts > 1:
        p_diff = compute_conjugate_product(h_np, m_np, eps=eps)
        diff_channels[1:, 0] = np.real(p_diff).astype(np.float32)
        diff_channels[1:, 1] = np.imag(p_diff).astype(np.float32)

    return np.concatenate([base, diff_channels], axis=1)


def to_concat_view(
    h_ls_bursts: ArrayLike,
    mask: ArrayLike,
    include_conjugate_diff: bool = False,
    eps: float = 1e-8,
    input_repr: str = "zero_filled",
    pci: Optional[int] = None,
    pilot_mode: str = "dmrs_only",
) -> np.ndarray:
    """Build channel-concatenated tensor ``[C_total, 240, 4]`` (float32).

    Let ``C_b = 2`` for ``input_repr="interp_2ch"`` and ``3`` otherwise:
    - ``include_conjugate_diff=False``: shape ``[C_b * K, 240, 4]``.
    - ``include_conjugate_diff=True``: appends ``(Re(P_k), Im(P_k))`` for ``k = 1..K-1``,
      yielding shape ``[C_b * K + 2 * (K - 1), 240, 4]``.
    """
    repr_mode = validate_input_repr(input_repr)
    h_np = _to_numpy(h_ls_bursts)
    m_np = _to_numpy(mask)
    if h_np.ndim != 3 or h_np.shape[1:] != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"h_ls_bursts must have shape (K, {SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), "
            f"got {h_np.shape}"
        )

    k_bursts = h_np.shape[0]
    base = np.stack(
        [
            ls_grid_to_tensor(
                h_np[k],
                m_np,
                input_repr=repr_mode,
                pci=pci,
                pilot_mode=pilot_mode,
            )
            for k in range(k_bursts)
        ],
        axis=0,
    )
    c_per_burst = int(base.shape[1])
    concat_base = base.reshape(c_per_burst * k_bursts, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
    if not include_conjugate_diff or k_bursts <= 1:
        return concat_base

    p_diff = compute_conjugate_product(h_np, m_np, eps=eps)
    diff_re_im = np.empty(
        (2 * (k_bursts - 1), SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32
    )
    for idx in range(k_bursts - 1):
        diff_re_im[2 * idx] = np.real(p_diff[idx]).astype(np.float32)
        diff_re_im[2 * idx + 1] = np.imag(p_diff[idx]).astype(np.float32)

    return np.concatenate([concat_base, diff_re_im], axis=0)


def build_multiburst_features(
    rx_grid: ArrayLike,
    pci: int,
    ssb_index: int,
    h_true: Optional[ArrayLike] = None,
    pilot_mode: str = "dmrs_only",
    norm_mode: str = "rms_only",
    temporal_mode: str = "multi_burst",
    target_burst_idx: int = -1,
    include_conjugate_diff: bool = True,
    eps: float = 1e-8,
    input_repr: str = "zero_filled",
) -> Dict[str, Any]:
    """Build normalized single-SSB or multi-burst feature views and aligned target.

    Parameters
    ----------
    rx_grid : np.ndarray | torch.Tensor
        Complex received SSB grid of shape ``[K, 240, 4]`` (``multi_burst`` or ``single_ssb``)
        or ``[240, 4]`` (``single_ssb``).
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    ssb_index : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``.
    h_true : np.ndarray | torch.Tensor | None, optional
        Ground-truth complex channel grid of shape ``[K, 240, 4]`` or ``[240, 4]``.
    pilot_mode : str, default ``"dmrs_only"``
        ``"dmrs_only"`` (144 REs) or ``"dmrs_pss_sss"`` (398 REs).
    norm_mode : str, default ``"rms_only"``
        ``"rms_only"`` or ``"blind_align"``.
    temporal_mode : str, default ``"multi_burst"``
        ``"single_ssb"`` or ``"multi_burst"``.
    target_burst_idx : int, default ``-1``
        Reference burst index (resolved to ``K - 1`` by default).
    include_conjugate_diff : bool, default ``True``
        Whether to append complex conjugate product channels in ``multi_burst`` mode.
    eps : float, default ``1e-8``
        Numerical floor for normalization and conjugate product denominator.
    input_repr : str, default ``"zero_filled"``
        Feature representation applied to normalized LS pilots:
        ``"zero_filled"`` (``[3, 240, 4]``), ``"interp_2ch"`` (``[2, 240, 4]``),
        or ``"interp_mask_3ch"`` (``[3, 240, 4]``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``"sequence"``: ``[K, C, 240, 4]`` float32.
        - ``"concat"``: ``[C_total, 240, 4]`` float32.
        - ``"norm_state"``: :class:`NormState` estimated strictly on ``target_burst_idx``.
        - ``"target_burst_idx"``: resolved non-negative reference burst index.
        - ``"mask"``: ``[240, 4]`` float32 binary pilot mask.
        - ``"target"``: ``[2, 240, 4]`` float32 ``(Re, Im)`` raw ``h_true`` at ``target_burst_idx``
          (``None`` if ``h_true`` is ``None``).
        - ``"target_norm"``: ``[2, 240, 4]`` float32 ``(Re, Im)`` normalized ``h_true`` using the
          exact same ``norm_state`` (``None`` if ``h_true`` is ``None``).
    """
    validate_pilot_mode(pilot_mode)
    validate_norm_mode(norm_mode)
    mode = validate_temporal_mode(temporal_mode)
    repr_mode = validate_input_repr(input_repr)

    rx_np = _to_numpy(rx_grid)

    if mode == "single_ssb":
        if rx_np.ndim == 3 and rx_np.shape[1:] == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
            ref_idx = resolve_target_burst_idx(rx_np.shape[0], target_burst_idx)
            rx_single = rx_np[ref_idx]
        elif rx_np.ndim == 2 and rx_np.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
            ref_idx = 0
            rx_single = rx_np
        else:
            raise ValueError(
                f"In single_ssb mode, rx_grid must have shape (240, 4) or (K, 240, 4), "
                f"got {rx_np.shape}"
            )

        h_ls_single, mask = compute_ls_grid(rx_single, pci, ssb_index, pilot_mode=pilot_mode)
        h_ls_norm, norm_state = normalize(
            h_ls_single,
            pci=pci,
            pilot_mode=pilot_mode,
            norm_mode=norm_mode,
            target_burst_idx=0,
            eps=eps,
        )
        # Preserve resolved reference index in metadata when sliced from [K, 240, 4]
        norm_state = NormState(
            norm_mode=norm_state.norm_mode,
            scale=norm_state.scale,
            omega_f=norm_state.omega_f,
            dphi_t=norm_state.dphi_t,
            target_burst_idx=ref_idx,
            eps=norm_state.eps,
        )
        h_ls_bursts_norm = h_ls_norm[None, :, :]
        seq_view = to_sequence_view(
            h_ls_bursts_norm,
            mask,
            include_conjugate_diff=False,
            eps=eps,
            input_repr=repr_mode,
            pci=pci,
            pilot_mode=pilot_mode,
        )
        concat_view = to_concat_view(
            h_ls_bursts_norm,
            mask,
            include_conjugate_diff=False,
            eps=eps,
            input_repr=repr_mode,
            pci=pci,
            pilot_mode=pilot_mode,
        )
    else:
        if rx_np.ndim != 3 or rx_np.shape[1:] != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
            raise ValueError(
                f"In multi_burst mode, rx_grid must have shape (K, 240, 4), got {rx_np.shape}"
            )
        k_bursts = rx_np.shape[0]
        ref_idx = resolve_target_burst_idx(k_bursts, target_burst_idx)

        h_ls_list = []
        mask = None
        for k in range(k_bursts):
            h_ls_k, mask_k = compute_ls_grid(rx_np[k], pci, ssb_index, pilot_mode=pilot_mode)
            h_ls_list.append(h_ls_k)
            if mask is None:
                mask = mask_k
        h_ls_bursts = np.stack(h_ls_list, axis=0)
        assert mask is not None

        h_ls_bursts_norm, norm_state = normalize(
            h_ls_bursts,
            pci=pci,
            pilot_mode=pilot_mode,
            norm_mode=norm_mode,
            target_burst_idx=ref_idx,
            eps=eps,
        )
        seq_view = to_sequence_view(
            h_ls_bursts_norm,
            mask,
            include_conjugate_diff=include_conjugate_diff,
            eps=eps,
            input_repr=repr_mode,
            pci=pci,
            pilot_mode=pilot_mode,
        )
        concat_view = to_concat_view(
            h_ls_bursts_norm,
            mask,
            include_conjugate_diff=include_conjugate_diff,
            eps=eps,
            input_repr=repr_mode,
            pci=pci,
            pilot_mode=pilot_mode,
        )

    target_raw: Optional[np.ndarray] = None
    target_norm: Optional[np.ndarray] = None
    if h_true is not None:
        h_true_np = _to_numpy(h_true)
        if h_true_np.ndim == 3 and h_true_np.shape[1:] == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
            h_true_ref = h_true_np[resolve_target_burst_idx(h_true_np.shape[0], target_burst_idx)]
        elif h_true_np.ndim == 2 and h_true_np.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
            h_true_ref = h_true_np
        else:
            raise ValueError(
                f"h_true must have shape (240, 4) or (K, 240, 4), got {h_true_np.shape}"
            )
        target_raw = complex_grid_to_two_channel(h_true_ref)
        target_norm = complex_grid_to_two_channel(apply_norm(h_true_ref, norm_state))

    return {
        "sequence": seq_view,
        "concat": concat_view,
        "norm_state": norm_state,
        "target_burst_idx": ref_idx,
        "mask": mask,
        "target": target_raw,
        "target_norm": target_norm,
    }


__all__ = [
    "VALID_TEMPORAL_MODES",
    "build_multiburst_features",
    "complex_grid_to_two_channel",
    "compute_conjugate_product",
    "to_concat_view",
    "to_sequence_view",
    "validate_temporal_mode",
]
