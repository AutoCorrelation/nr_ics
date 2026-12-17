"""Pilot extraction, LS channel estimation, and model input adapters for 5G NR SSB.

Supports:
- ``pilot_mode="dmrs_only"``: 144 PBCH DM-RS REs (3GPP TS 38.211 Table 7.4.3.1-1).
- ``pilot_mode="dmrs_sss"``: 271 REs combining PBCH DM-RS (144) + SSS (127)
  with equal EPRE per 3GPP TS 38.213 Section 4.1.
- ``pilot_mode="dmrs_pss_sss"``: 398 REs combining PBCH DM-RS (144) + PSS (127)
  + SSS (127) with equal EPRE per 3GPP TS 38.213 Section 4.1.

All 3GPP resource element mappings and reference sequences are imported directly
from :mod:`src.standard.sequences`.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import torch

from src.standard.sequences import (
    PBCH_DMRS_LENGTH,
    PSS_LENGTH,
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    SSS_LENGTH,
    pbch_dmrs_indices,
    pbch_dmrs_sequence,
    pss_indices,
    pss_sequence,
    sss_indices,
    sss_sequence,
)

VALID_PILOT_MODES: Tuple[str, ...] = ("dmrs_only", "dmrs_sss", "dmrs_pss_sss")
VALID_INPUT_REPRS: Tuple[str, ...] = ("zero_filled", "interp_2ch", "interp_mask_3ch")
VALID_ONE_LAYER_INPUT_MODES: Tuple[str, ...] = (
    "flat_pilots",
    "flat_pilots_pci",
    "ls_interp",
    "ls_interp_pci",
    "zf_mask_grid",
)
VALID_ONE_LAYER_NORM_MODES: Tuple[str, ...] = ("none", "rms_only", "blind_align")
DMRS_ONLY_NUM_PILOTS: int = PBCH_DMRS_LENGTH  # 144
DMRS_SSS_NUM_PILOTS: int = PBCH_DMRS_LENGTH + SSS_LENGTH  # 271
DMRS_PSS_SSS_NUM_PILOTS: int = PBCH_DMRS_LENGTH + PSS_LENGTH + SSS_LENGTH  # 398
PBCH_DMRS_NUM_RE: int = 576
PBCH_DMRS_NUM_RBS: int = 48

ArrayLike = Union[np.ndarray, torch.Tensor]


def _to_numpy(arr: ArrayLike) -> np.ndarray:
    """Convert a NumPy array or PyTorch tensor to a NumPy array without unnecessary copies."""
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def validate_pilot_mode(pilot_mode: str) -> str:
    """Validate ``pilot_mode`` against supported modes."""
    if pilot_mode not in VALID_PILOT_MODES:
        raise ValueError(
            f"Unsupported pilot_mode '{pilot_mode}'. Expected one of {VALID_PILOT_MODES}."
        )
    return pilot_mode


def validate_input_repr(input_repr: str) -> str:
    """Validate ``input_repr`` against supported feature representations."""
    if input_repr not in VALID_INPUT_REPRS:
        raise ValueError(
            f"Unsupported input_repr '{input_repr}'. Expected one of {VALID_INPUT_REPRS}."
        )
    return input_repr


def channels_per_burst_for_input_repr(input_repr: str = "zero_filled") -> int:
    """Return the number of channels per SSB burst for ``input_repr`` (2 or 3)."""
    repr_mode = validate_input_repr(input_repr)
    return 2 if repr_mode == "interp_2ch" else 3


def num_pilots_for_mode(pilot_mode: str = "dmrs_only") -> int:
    """Return the exact number of pilot REs for ``pilot_mode`` (144, 271, or 398)."""
    mode = validate_pilot_mode(pilot_mode)
    if mode == "dmrs_only":
        return DMRS_ONLY_NUM_PILOTS
    if mode == "dmrs_sss":
        return DMRS_SSS_NUM_PILOTS
    return DMRS_PSS_SSS_NUM_PILOTS


def get_pilot_indices(
    pci: int,
    pilot_mode: str = "dmrs_only",
) -> Tuple[np.ndarray, np.ndarray]:
    """Return 0-based ``(k, l)`` indices for the selected pilot REs on the 240x4 SSB grid.

    Parameters
    ----------
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    pilot_mode : str, default ``"dmrs_only"``
        ``"dmrs_only"`` (144 REs), ``"dmrs_sss"`` (271 REs), or ``"dmrs_pss_sss"`` (398 REs).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(k, l)`` int64 arrays of length 144, 271, or 398.
    """
    mode = validate_pilot_mode(pilot_mode)
    k_dmrs, l_dmrs = pbch_dmrs_indices(pci)
    if mode == "dmrs_only":
        return k_dmrs, l_dmrs

    k_sss, l_sss = sss_indices()
    if mode == "dmrs_sss":
        k = np.concatenate([k_dmrs, k_sss])
        l = np.concatenate([l_dmrs, l_sss])
        return k, l

    k_pss, l_pss = pss_indices()
    k = np.concatenate([k_dmrs, k_pss, k_sss])
    l = np.concatenate([l_dmrs, l_pss, l_sss])
    return k, l


def get_pilot_indices_and_symbols(
    pci: int,
    ssb_index: int,
    pilot_mode: str = "dmrs_only",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(k, l, x_pilots)`` for the selected pilot REs with equal EPRE.

    Parameters
    ----------
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    ssb_index : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``.
    pilot_mode : str, default ``"dmrs_only"``
        ``"dmrs_only"`` (144 REs), ``"dmrs_sss"`` (271 REs), or ``"dmrs_pss_sss"`` (398 REs).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(k, l, x_pilots)`` where ``x_pilots`` is ``complex128`` with unit magnitude per RE.
    """
    mode = validate_pilot_mode(pilot_mode)
    k_dmrs, l_dmrs = pbch_dmrs_indices(pci)
    x_dmrs = pbch_dmrs_sequence(pci, ssb_index).astype(np.complex128)
    if mode == "dmrs_only":
        return k_dmrs, l_dmrs, x_dmrs

    k_sss, l_sss = sss_indices()
    x_sss = sss_sequence(pci).astype(np.complex128)
    if mode == "dmrs_sss":
        k = np.concatenate([k_dmrs, k_sss])
        l = np.concatenate([l_dmrs, l_sss])
        x = np.concatenate([x_dmrs, x_sss])
        return k, l, x

    k_pss, l_pss = pss_indices()
    x_pss = pss_sequence(int(pci) % 3).astype(np.complex128)

    k = np.concatenate([k_dmrs, k_pss, k_sss])
    l = np.concatenate([l_dmrs, l_pss, l_sss])
    x = np.concatenate([x_dmrs, x_pss, x_sss])
    return k, l, x


def build_pilot_mask(
    pci: int,
    pilot_mode: str = "dmrs_only",
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Build binary pilot mask of shape ``(240, 4)`` with 1.0 at pilot REs and 0.0 elsewhere."""
    k, l = get_pilot_indices(pci, pilot_mode=pilot_mode)
    mask = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=dtype)
    mask[k, l] = 1
    return mask


def compute_ls_pilots(
    rx_grid: ArrayLike,
    pci: int,
    ssb_index: int,
    pilot_mode: str = "dmrs_only",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute LS channel estimates ``Y[k, l] / X[k, l]`` at selected pilot REs.

    Parameters
    ----------
    rx_grid : np.ndarray | torch.Tensor
        Complex received SSB grid of shape ``(240, 4)``.
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    ssb_index : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``.
    pilot_mode : str, default ``"dmrs_only"``
        ``"dmrs_only"`` (144 REs), ``"dmrs_sss"`` (271 REs), or ``"dmrs_pss_sss"`` (398 REs).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(h_ls_vals, k, l)`` where ``h_ls_vals`` is ``complex128`` of shape ``(N_p,)``.
    """
    rx_np = _to_numpy(rx_grid)
    if rx_np.shape != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"rx_grid must have shape ({SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), "
            f"got {rx_np.shape}"
        )

    k, l, x_pilots = get_pilot_indices_and_symbols(pci, ssb_index, pilot_mode=pilot_mode)
    h_ls_vals = rx_np[k, l].astype(np.complex128) / x_pilots
    return h_ls_vals, k, l


def compute_ls_grid(
    rx_grid: ArrayLike,
    pci: int,
    ssb_index: int,
    pilot_mode: str = "dmrs_only",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute zero-filled complex LS grid ``(240, 4)`` and binary pilot mask ``(240, 4)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        - ``h_ls_grid``: ``complex128`` array of shape ``(240, 4)``, zero-filled at non-pilot REs.
        - ``mask``: ``float32`` array of shape ``(240, 4)``, 1.0 at pilot REs and 0.0 elsewhere.
    """
    h_ls_vals, k, l = compute_ls_pilots(rx_grid, pci, ssb_index, pilot_mode=pilot_mode)
    h_ls_grid = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)
    h_ls_grid[k, l] = h_ls_vals

    mask = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32)
    mask[k, l] = 1.0
    return h_ls_grid, mask


def _interp_1d_complex_with_edge_extrap(
    k_target: np.ndarray,
    k_pilots: np.ndarray,
    h_pilots: np.ndarray,
) -> np.ndarray:
    """1D linear interpolation in frequency with nearest-pilot edge extrapolation.

    Matches :func:`src.baselines.ls._interp_1d_complex_with_edge_extrap` exactly.
    """
    order = np.argsort(k_pilots)
    kp = k_pilots[order].astype(np.float64)
    hp = h_pilots[order]
    kt = k_target.astype(np.float64)

    re = np.interp(kt, kp, hp.real, left=float(hp[0].real), right=float(hp[-1].real))
    im = np.interp(kt, kp, hp.imag, left=float(hp[0].imag), right=float(hp[-1].imag))
    return re + 1j * im


def interpolate_ls_grid(
    h_ls_grid: ArrayLike,
    pci: Optional[int] = None,
    pilot_mode: str = "dmrs_only",
    mask: Optional[ArrayLike] = None,
) -> np.ndarray:
    """2D linear interpolation of pilot LS estimates across the full ``[240, 4]`` SSB grid.

    Matches :func:`src.baselines.ls.estimate_ls_interp` exactly:
    - Symbols 1 and 3: 1D frequency linear interpolation + nearest-pilot edge extrapolation.
    - Symbol 2:
      - ``"dmrs_only"``: independent lower/upper PBCH band frequency interpolation +
        time-axis linear interpolation ``0.5 * (H[:, 1] + H[:, 3])`` across the central SSS gap.
      - ``"dmrs_sss"`` / ``"dmrs_pss_sss"``: full-band 1D frequency linear interpolation across DM-RS + SSS.
    - Symbol 0:
      - ``"dmrs_only"`` / ``"dmrs_sss"``: time-axis extrapolation from symbol 1 (``H[:, 0] = H[:, 1]``).
      - ``"dmrs_pss_sss"``: time-axis extrapolation from symbol 1 on outer guard bands
        and 1D frequency linear interpolation across PSS subcarriers ``k = 56..182``.

    Operates directly on ``h_ls_grid`` (which may already be normalized via ``rms_only``
    or ``blind_align``), preserving exact linearity and gain invariance.
    """
    h_np = _to_numpy(h_ls_grid).astype(np.complex128, copy=False)
    if h_np.shape != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"h_ls_grid must have shape ({SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), got {h_np.shape}"
        )

    if pci is not None:
        mode = validate_pilot_mode(pilot_mode)
        k_p, l_p = get_pilot_indices(pci, pilot_mode=mode)
    elif mask is not None:
        m_np = _to_numpy(mask)
        if m_np.shape != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
            raise ValueError(
                f"mask must have shape ({SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), got {m_np.shape}"
            )
        k_p, l_p = np.nonzero(m_np > 0.5)
        if np.any(l_p == 0):
            mode = "dmrs_pss_sss"
        elif int(np.sum(l_p == 2)) > 24:
            mode = "dmrs_sss"
        else:
            mode = "dmrs_only"
    else:
        raise ValueError("Either pci or mask must be provided to interpolate_ls_grid.")

    h_ls_p = h_np[k_p, l_p]
    k_all = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.int64)
    h_hat = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)

    # 1. Symbols 1 and 3 always have full-band PBCH DM-RS (60 pilots each).
    for sym in (1, 3):
        sym_mask = l_p == sym
        h_hat[:, sym] = _interp_1d_complex_with_edge_extrap(
            k_all, k_p[sym_mask], h_ls_p[sym_mask]
        )

    # 2. Symbol 2: handle SSS gap cleanly depending on pilot_mode.
    mask_l2 = l_p == 2
    k_l2 = k_p[mask_l2]
    h_l2 = h_ls_p[mask_l2]

    if mode == "dmrs_only":
        k_sss, _ = sss_indices()
        sss_min = int(k_sss[0])
        sss_max = int(k_sss[-1])

        low_mask = k_l2 < sss_min
        high_mask = k_l2 > sss_max

        k_low_pilots = k_l2[low_mask]
        h_low_pilots = h_l2[low_mask]
        k_high_pilots = k_l2[high_mask]
        h_high_pilots = h_l2[high_mask]

        low_band_end = int(k_low_pilots.max()) + (4 - int(k_low_pilots.min()) % 4)
        high_band_start = int(k_high_pilots.min()) - (int(k_high_pilots.min()) % 4)

        k_low_target = np.arange(0, low_band_end, dtype=np.int64)
        k_high_target = np.arange(high_band_start, SSB_NUM_SUBCARRIERS, dtype=np.int64)

        h_hat[k_low_target, 2] = _interp_1d_complex_with_edge_extrap(
            k_low_target, k_low_pilots, h_low_pilots
        )
        h_hat[k_high_target, 2] = _interp_1d_complex_with_edge_extrap(
            k_high_target, k_high_pilots, h_high_pilots
        )
        h_hat[low_band_end:high_band_start, 2] = 0.5 * (
            h_hat[low_band_end:high_band_start, 1]
            + h_hat[low_band_end:high_band_start, 3]
        )
    else:
        h_hat[:, 2] = _interp_1d_complex_with_edge_extrap(k_all, k_l2, h_l2)

    # 3. Symbol 0: time-axis extrapolation (dmrs_only / dmrs_sss) or PSS + time-axis edges.
    if mode in ("dmrs_only", "dmrs_sss"):
        h_hat[:, 0] = h_hat[:, 1]
    else:
        mask_l0 = l_p == 0
        k_l0 = k_p[mask_l0]
        h_l0 = h_ls_p[mask_l0]
        k_l0_min = int(k_l0.min())
        k_l0_max = int(k_l0.max())

        h_hat[:, 0] = h_hat[:, 1]
        k_pss_span = np.arange(k_l0_min, k_l0_max + 1, dtype=np.int64)
        h_hat[k_pss_span, 0] = _interp_1d_complex_with_edge_extrap(
            k_pss_span, k_l0, h_l0
        )

    return h_hat


def ls_grid_to_tensor(
    h_ls_grid: ArrayLike,
    mask: ArrayLike,
    *,
    input_repr: str = "zero_filled",
    pci: Optional[int] = None,
    pilot_mode: str = "dmrs_only",
) -> np.ndarray:
    """Pack a complex LS grid ``(240, 4)`` and binary mask ``(240, 4)`` into a float32 tensor.

    Supported ``input_repr`` modes:
    - ``"zero_filled"`` (default): ``(3, 240, 4)`` = ``[Re(H_ls), Im(H_ls), Mask]``.
    - ``"interp_2ch"``: ``(2, 240, 4)`` = ``[Re(H_interp), Im(H_interp)]``.
    - ``"interp_mask_3ch"``: ``(3, 240, 4)`` = ``[Re(H_interp), Im(H_interp), Mask]``.
    """
    repr_mode = validate_input_repr(input_repr)
    h_np = _to_numpy(h_ls_grid)
    m_np = _to_numpy(mask)
    if h_np.shape != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"h_ls_grid must have shape ({SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), got {h_np.shape}"
        )
    if m_np.shape != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"mask must have shape ({SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), got {m_np.shape}"
        )

    if repr_mode == "zero_filled":
        grid_use = h_np
    else:
        grid_use = interpolate_ls_grid(
            h_np,
            pci=pci,
            pilot_mode=pilot_mode,
            mask=m_np,
        )

    if repr_mode == "interp_2ch":
        out = np.empty((2, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32)
        out[0] = np.real(grid_use).astype(np.float32)
        out[1] = np.imag(grid_use).astype(np.float32)
        return out

    out = np.empty((3, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32)
    out[0] = np.real(grid_use).astype(np.float32)
    out[1] = np.imag(grid_use).astype(np.float32)
    out[2] = m_np.astype(np.float32)
    return out


def build_pilot_grid_tensor(
    rx_grid: ArrayLike,
    pci: int,
    ssb_index: int,
    pilot_mode: str = "dmrs_only",
    input_repr: str = "zero_filled",
) -> np.ndarray:
    """Build the full SSB grid feature tensor ``[2|3, 240, 4]`` (float32).

    - ``input_repr="zero_filled"`` (default): ``[3, 240, 4]`` = ``[Re(H_ls), Im(H_ls), Mask]``.
    - ``input_repr="interp_2ch"``: ``[2, 240, 4]`` = ``[Re(H_interp), Im(H_interp)]``.
    - ``input_repr="interp_mask_3ch"``: ``[3, 240, 4]`` = ``[Re(H_interp), Im(H_interp), Mask]``.
    """
    h_ls_grid, mask = compute_ls_grid(rx_grid, pci, ssb_index, pilot_mode=pilot_mode)
    return ls_grid_to_tensor(
        h_ls_grid,
        mask,
        input_repr=input_repr,
        pci=pci,
        pilot_mode=pilot_mode,
    )


def _split_real_imag_grid(grid: ArrayLike) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Extract ``(real, imag, is_batched)`` from ``[3, 240, 4]``, ``[2, 240, 4]``, or complex ``[240, 4]``."""
    arr = _to_numpy(grid)
    if np.iscomplexobj(arr):
        if arr.ndim == 2 and arr.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
            return np.real(arr).astype(np.float32), np.imag(arr).astype(np.float32), False
        if arr.ndim == 3 and arr.shape[1:] == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
            return np.real(arr).astype(np.float32), np.imag(arr).astype(np.float32), True
        raise ValueError(
            f"Complex grid must have shape (240, 4) or (B, 240, 4), got {arr.shape}"
        )

    if arr.ndim == 3 and arr.shape[0] in (2, 3) and arr.shape[1:] == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        return arr[0].astype(np.float32), arr[1].astype(np.float32), False
    if arr.ndim == 4 and arr.shape[1] in (2, 3) and arr.shape[2:] == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        return arr[:, 0].astype(np.float32), arr[:, 1].astype(np.float32), True

    raise ValueError(
        "Real-valued grid must have shape (2|3, 240, 4) or (B, 2|3, 240, 4), "
        f"got {arr.shape}"
    )


def to_flat_vector(
    feature_grid: ArrayLike,
    pci: int,
    pilot_mode: str = "dmrs_only",
) -> np.ndarray:
    """Adapter for MLP / YeDNN: flatten pilot LS estimates to ``[2 * N_p]`` float32.

    Produces length ``288`` for ``pilot_mode="dmrs_only"`` (144 REs), ``542``
    for ``pilot_mode="dmrs_sss"`` (271 REs), and ``796`` for
    ``pilot_mode="dmrs_pss_sss"`` (398 REs), ordered as ``[Re(H_p), Im(H_p)]``.
    Also supports batched input ``[B, 3, 240, 4]`` -> ``[B, 2 * N_p]``.
    """
    k, l = get_pilot_indices(pci, pilot_mode=pilot_mode)
    re, im, is_batched = _split_real_imag_grid(feature_grid)
    if is_batched:
        return np.concatenate([re[:, k, l], im[:, k, l]], axis=1).astype(np.float32)
    return np.concatenate([re[k, l], im[k, l]], axis=0).astype(np.float32)


def to_dmrs_compact_grid(
    feature_grid: ArrayLike,
    pci: int,
) -> np.ndarray:
    """Adapter for ReEsNet: extract compact PBCH DM-RS grid ``[2, 60, 3]`` float32.

    Maps the 144 PBCH DM-RS REs on symbols ``l in {1, 2, 3}`` into a compact
    60x3 grid indexed by ``f_idx = (k - v) // 4`` (``0..59``, where ``v = pci % 4``)
    and ``t_idx = l - 1`` (``0..2``). The middle SSS gap on symbol ``l = 2``
    (``f_idx in 12..47``, 36 positions) is zero-filled.
    Also supports batched input ``[B, 3, 240, 4]`` -> ``[B, 2, 60, 3]``.
    """
    k_dmrs, l_dmrs = pbch_dmrs_indices(pci)
    v = int(pci) % 4
    f_idx = (k_dmrs - v) // 4
    t_idx = l_dmrs - 1

    re, im, is_batched = _split_real_imag_grid(feature_grid)
    if is_batched:
        batch = re.shape[0]
        compact = np.zeros((batch, 2, 60, 3), dtype=np.float32)
        compact[:, 0, f_idx, t_idx] = re[:, k_dmrs, l_dmrs]
        compact[:, 1, f_idx, t_idx] = im[:, k_dmrs, l_dmrs]
        return compact

    compact = np.zeros((2, 60, 3), dtype=np.float32)
    compact[0, f_idx, t_idx] = re[k_dmrs, l_dmrs]
    compact[1, f_idx, t_idx] = im[k_dmrs, l_dmrs]
    return compact


def extract_pbch_576_from_grid(grid: ArrayLike) -> np.ndarray:
    """Extract the 576 PBCH+DM-RS REs in canonical 48-RB order from ``(..., 240, 4)``.

    Canonical 48-RB ordering (3GPP TS 38.211 Table 7.4.3.1-1, 12 REs per RB):
    - Indices ``0..239``   (20 RBs, tokens  0..19): symbol ``l = 1``, ``k = 0..239``
    - Indices ``240..287`` ( 4 RBs, tokens 20..23): symbol ``l = 2``, ``k = 0..47``
    - Indices ``288..335`` ( 4 RBs, tokens 24..27): symbol ``l = 2``, ``k = 192..239``
    - Indices ``336..575`` (20 RBs, tokens 28..47): symbol ``l = 3``, ``k = 0..239``

    Excludes the 32 non-PBCH RBs (``l = 0`` PSS/guard and ``l = 2, k = 48..191`` SSS/guard).
    """
    arr = _to_numpy(grid)
    if arr.ndim < 2 or arr.shape[-2:] != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"grid must have trailing shape ({SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), "
            f"got {arr.shape}"
        )
    parts = (
        arr[..., :, 1],
        arr[..., :48, 2],
        arr[..., 192:, 2],
        arr[..., :, 3],
    )
    return np.concatenate(parts, axis=-1)


def scatter_pbch_576_to_grid(pbch_576: ArrayLike) -> np.ndarray:
    """Scatter canonical 48-RB (576-RE) PBCH+DM-RS values back onto ``(..., 240, 4)``.

    Accepts trailing shape ``(576,)`` or ``(576, 1)``. Non-PBCH REs (``l = 0`` and
    ``l = 2, k = 48..191``) are strictly zero-filled.
    """
    arr = _to_numpy(pbch_576)
    if arr.ndim >= 2 and arr.shape[-2:] == (PBCH_DMRS_NUM_RE, 1):
        arr = arr[..., 0]
    if arr.ndim < 1 or arr.shape[-1] != PBCH_DMRS_NUM_RE:
        raise ValueError(
            f"pbch_576 must have trailing shape ({PBCH_DMRS_NUM_RE},) or "
            f"({PBCH_DMRS_NUM_RE}, 1), got {arr.shape}"
        )
    out = np.zeros((*arr.shape[:-1], SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=arr.dtype)
    out[..., :, 1] = arr[..., 0:240]
    out[..., :48, 2] = arr[..., 240:288]
    out[..., 192:, 2] = arr[..., 288:336]
    out[..., :, 3] = arr[..., 336:576]
    return out


def build_pbch_576_ls_1d_interp_features(
    rx_grid: ArrayLike,
    pci: int,
    ssb_index: int,
    h_true: Optional[ArrayLike] = None,
    norm_mode: str = "rms_only",
    eps: float = 1e-8,
) -> dict[str, object]:
    """Build pure 576-RE PBCH+DM-RS ``LS + 1D Freq Linear Interp`` I/Q features.

    Uses ``dmrs_only`` (144 PBCH DM-RS REs) strictly on symbols ``l in {1, 2, 3}``
    with pure 1D frequency linear interpolation + nearest-pilot edge extrapolation
    on the 48 PBCH RBs only (zero interpolation/compute on the 32 non-PBCH RBs,
    exact 3,456 real FLOPs). Normalizes via ``rms_only`` over the 144 DM-RS pilots.

    Returns
    -------
    dict[str, object]
        - ``"x"``: float32 array of shape ``(2, 576, 1)`` (``[Re, Im]`` normalized).
        - ``"y"``: float32 array of shape ``(2, 576, 1)`` (normalized ``h_true``) or ``None``.
        - ``"scale"``: float ``rms_only`` pilot RMS amplitude scale.
        - ``"norm_state"``: :class:`src.features.preprocessing.NormState`.
        - ``"h_interp_576"``: complex128 array of shape ``(576,)`` unnormalized LS+1D interp.
    """
    if norm_mode != "rms_only":
        raise ValueError(
            f"build_pbch_576_ls_1d_interp_features supports norm_mode='rms_only', got {norm_mode!r}"
        )
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be positive and finite, got {eps}")

    from src.features.preprocessing import NormState

    h_ls_p, k_p, l_p = compute_ls_pilots(
        rx_grid, pci=pci, ssb_index=ssb_index, pilot_mode="dmrs_only"
    )
    rms = float(np.sqrt(np.mean(np.abs(h_ls_p) ** 2)))
    scale = max(rms, float(eps))
    norm_state = NormState(
        norm_mode="rms_only",
        scale=scale,
        omega_f=0.0,
        dphi_t=0.0,
        target_burst_idx=0,
        eps=float(eps),
    )

    k_full = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.int64)
    k_l2_lo_target = np.arange(0, 48, dtype=np.int64)
    k_l2_hi_target = np.arange(192, SSB_NUM_SUBCARRIERS, dtype=np.int64)

    m_l1 = l_p == 1
    m_l2_lo = (l_p == 2) & (k_p < 48)
    m_l2_hi = (l_p == 2) & (k_p >= 192)
    m_l3 = l_p == 3

    h_l1 = _interp_1d_complex_with_edge_extrap(k_full, k_p[m_l1], h_ls_p[m_l1])
    h_l2_lo = _interp_1d_complex_with_edge_extrap(k_l2_lo_target, k_p[m_l2_lo], h_ls_p[m_l2_lo])
    h_l2_hi = _interp_1d_complex_with_edge_extrap(k_l2_hi_target, k_p[m_l2_hi], h_ls_p[m_l2_hi])
    h_l3 = _interp_1d_complex_with_edge_extrap(k_full, k_p[m_l3], h_ls_p[m_l3])

    h_interp_576 = np.concatenate([h_l1, h_l2_lo, h_l2_hi, h_l3], axis=0)
    h_interp_norm = h_interp_576 / scale

    x = np.empty((2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
    x[0, :, 0] = h_interp_norm.real.astype(np.float32)
    x[1, :, 0] = h_interp_norm.imag.astype(np.float32)

    y: Optional[np.ndarray] = None
    if h_true is not None:
        h_true_576 = extract_pbch_576_from_grid(h_true).astype(np.complex128, copy=False)
        h_true_norm = h_true_576 / scale
        y = np.empty((2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
        y[0, :, 0] = h_true_norm.real.astype(np.float32)
        y[1, :, 0] = h_true_norm.imag.astype(np.float32)

    return {
        "x": x,
        "y": y,
        "scale": scale,
        "norm_state": norm_state,
        "h_interp_576": h_interp_576,
    }


def _validate_one_layer_args(
    pilot_mode: str,
    input_mode: str,
    norm_mode: str,
) -> tuple[str, str, str]:
    """Validate ``(pilot_mode, input_mode, norm_mode)`` for 1-layer unified feature builders."""
    if pilot_mode not in VALID_PILOT_MODES:
        raise ValueError(
            f"Unsupported pilot_mode '{pilot_mode}' for 1-layer MLP features. "
            f"Expected one of {VALID_PILOT_MODES}."
        )
    if input_mode not in VALID_ONE_LAYER_INPUT_MODES:
        raise ValueError(
            f"Unsupported input_mode '{input_mode}'. "
            f"Expected one of {VALID_ONE_LAYER_INPUT_MODES}."
        )
    if norm_mode not in VALID_ONE_LAYER_NORM_MODES:
        raise ValueError(
            f"Unsupported norm_mode '{norm_mode}'. "
            f"Expected one of {VALID_ONE_LAYER_NORM_MODES}."
        )
    return pilot_mode, input_mode, norm_mode


def build_one_layer_input_features(
    rx_grid: ArrayLike,
    pci: int,
    ssb_index: int,
    h_true: Optional[ArrayLike] = None,
    pilot_mode: str = "dmrs_only",
    input_mode: str = "flat_pilots",
    norm_mode: str = "none",
    eps: float = 1e-8,
) -> dict[str, object]:
    """Build unified 1-layer MLP input, normalization, and blind-alignment features.

    Supports ``pilot_mode`` in :data:`VALID_PILOT_MODES` (``{"dmrs_only", "dmrs_sss", "dmrs_pss_sss"}``),
    ``input_mode`` in :data:`VALID_ONE_LAYER_INPUT_MODES`, and ``norm_mode`` in
    :data:`VALID_ONE_LAYER_NORM_MODES`.
    Normalization and blind phase derotation are applied strictly to the complex LS
    estimates before formatting ``x``, while auxiliary metadata (``pci % 4`` one-hot
    and binary pilot mask) remain untouched.
    """
    p_mode, in_mode, n_mode = _validate_one_layer_args(pilot_mode, input_mode, norm_mode)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be positive and finite, got {eps}")

    from src.features.preprocessing import NormState, apply_norm, estimate_norm_state

    h_ls_p, k_p, l_p = compute_ls_pilots(
        rx_grid, pci=pci, ssb_index=ssb_index, pilot_mode=p_mode
    )
    h_ls_grid = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)
    h_ls_grid[k_p, l_p] = h_ls_p
    mask = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32)
    mask[k_p, l_p] = 1.0

    if n_mode == "none":
        scale = 1.0
        omega_f = 0.0
        dphi_t = 0.0
        norm_state: Optional[NormState] = None
        h_ls_grid_proc = h_ls_grid
        h_ls_p_proc = h_ls_p
    elif n_mode == "rms_only":
        rms = float(np.sqrt(np.mean(np.abs(h_ls_p) ** 2)))
        scale = max(rms, float(eps))
        omega_f = 0.0
        dphi_t = 0.0
        norm_state = NormState(
            norm_mode="rms_only",
            scale=scale,
            omega_f=0.0,
            dphi_t=0.0,
            target_burst_idx=0,
            eps=float(eps),
        )
        h_ls_grid_proc = h_ls_grid / scale
        h_ls_p_proc = h_ls_p / scale
    else:
        norm_state = estimate_norm_state(
            h_ls_grid,
            pci=pci,
            pilot_mode=p_mode,
            norm_mode="blind_align",
            eps=float(eps),
        )
        scale = float(norm_state.scale)
        omega_f = float(norm_state.omega_f)
        dphi_t = float(norm_state.dphi_t)
        h_ls_grid_proc = apply_norm(h_ls_grid, norm_state)
        h_ls_p_proc = h_ls_grid_proc[k_p, l_p]

    if in_mode == "flat_pilots":
        x = np.concatenate(
            [h_ls_p_proc.real, h_ls_p_proc.imag], axis=0
        ).astype(np.float32)
    elif in_mode == "flat_pilots_pci":
        one_hot_v = np.zeros(4, dtype=np.float32)
        one_hot_v[int(pci) % 4] = 1.0
        x = np.concatenate(
            [
                h_ls_p_proc.real.astype(np.float32),
                h_ls_p_proc.imag.astype(np.float32),
                one_hot_v,
            ],
            axis=0,
        )
    elif in_mode in ("ls_interp", "ls_interp_pci"):
        if p_mode == "dmrs_only":
            k_full = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.int64)
            k_l2_lo_target = np.arange(0, 48, dtype=np.int64)
            k_l2_hi_target = np.arange(192, SSB_NUM_SUBCARRIERS, dtype=np.int64)

            m_l1 = l_p == 1
            m_l2_lo = (l_p == 2) & (k_p < 48)
            m_l2_hi = (l_p == 2) & (k_p >= 192)
            m_l3 = l_p == 3

            h_l1 = _interp_1d_complex_with_edge_extrap(
                k_full, k_p[m_l1], h_ls_p_proc[m_l1]
            )
            h_l2_lo = _interp_1d_complex_with_edge_extrap(
                k_l2_lo_target, k_p[m_l2_lo], h_ls_p_proc[m_l2_lo]
            )
            h_l2_hi = _interp_1d_complex_with_edge_extrap(
                k_l2_hi_target, k_p[m_l2_hi], h_ls_p_proc[m_l2_hi]
            )
            h_l3 = _interp_1d_complex_with_edge_extrap(
                k_full, k_p[m_l3], h_ls_p_proc[m_l3]
            )
            h_interp_576 = np.concatenate([h_l1, h_l2_lo, h_l2_hi, h_l3], axis=0)
            x_interp = np.concatenate(
                [h_interp_576.real, h_interp_576.imag], axis=0
            ).astype(np.float32)
        else:
            h_interp_grid = interpolate_ls_grid(
                h_ls_grid_proc, pci=pci, pilot_mode=p_mode
            )
            x_interp = (
                np.stack([h_interp_grid.real, h_interp_grid.imag], axis=0)
                .astype(np.float32)
                .reshape(-1)
            )
        if in_mode == "ls_interp_pci":
            one_hot_v = np.zeros(4, dtype=np.float32)
            one_hot_v[int(pci) % 4] = 1.0
            x = np.concatenate([x_interp, one_hot_v], axis=0)
        else:
            x = x_interp
    else:  # zf_mask_grid
        zf_tensor = ls_grid_to_tensor(
            h_ls_grid_proc,
            mask,
            input_repr="zero_filled",
            pci=pci,
            pilot_mode=p_mode,
        )
        x = zf_tensor.reshape(-1).astype(np.float32, copy=False)

    k_grid = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l_grid = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
    p_grid = np.exp(-1j * (omega_f * k_grid + dphi_t * l_grid))
    p_576 = extract_pbch_576_from_grid(p_grid).astype(np.complex64)
    p_576_ri = np.stack([p_576.real, p_576.imag], axis=0)[:, :, None].astype(np.float32)

    y: Optional[np.ndarray] = None
    if h_true is not None:
        h_true_576 = extract_pbch_576_from_grid(h_true).astype(np.complex128, copy=False)
        h_true_target = h_true_576 if n_mode == "none" else (h_true_576 / scale)
        y = np.empty((2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
        y[0, :, 0] = h_true_target.real.astype(np.float32)
        y[1, :, 0] = h_true_target.imag.astype(np.float32)

    return {
        "x": x,
        "y": y,
        "scale": float(scale),
        "omega_f": float(omega_f),
        "dphi_t": float(dphi_t),
        "p_576_ri": p_576_ri,
        "norm_state": norm_state,
        "in_features": int(x.shape[0]),
    }


def compute_one_layer_preproc_flops(
    pilot_mode: str,
    input_mode: str,
    norm_mode: str,
) -> dict[str, int]:
    """Return exact analytical real-valued preprocessing + inverse-phase FLOP breakdown.

    Supports ``pilot_mode`` in :data:`VALID_PILOT_MODES` (144, 271, or 398 pilots).
    Conventions match :mod:`src.baselines.complexity` (1 complex mult = 6 FLOPs,
    1 complex add = 2 FLOPs, 1 complex MAC = 8 FLOPs). Includes ``stage_a_ref_total_flops``
    (49,375 FLOPs from :data:`src.features.sp_frontend.STAGE_A_TOTAL_FLOPS`) for reference.
    """
    p_mode, in_mode, n_mode = _validate_one_layer_args(pilot_mode, input_mode, norm_mode)
    n_pilots = num_pilots_for_mode(p_mode)

    pilot_ls_flops = 6 * n_pilots
    rms_norm_flops = (6 * n_pilots + 2) if n_mode in ("rms_only", "blind_align") else 0
    # 140 adjacent frequency DM-RS pairs (59 + 22 + 59) + 48 inter-symbol DM-RS pairs (24 + 24)
    blind_phase_est_flops = ((140 + 48) * 8) if n_mode == "blind_align" else 0
    pilot_derotation_flops = (6 * n_pilots) if n_mode == "blind_align" else 0
    if in_mode in ("ls_interp", "ls_interp_pci"):
        freq_interp_flops = 2592 if p_mode == "dmrs_only" else 2694
    else:
        freq_interp_flops = 0
    output_inv_rot_flops = (6 * PBCH_DMRS_NUM_RE) if n_mode == "blind_align" else 0

    total_flops = (
        pilot_ls_flops
        + rms_norm_flops
        + blind_phase_est_flops
        + pilot_derotation_flops
        + freq_interp_flops
        + output_inv_rot_flops
    )
    return {
        "pilot_ls_extraction": int(pilot_ls_flops),
        "rms_norm": int(rms_norm_flops),
        "blind_phase_est": int(blind_phase_est_flops),
        "pilot_derotation": int(pilot_derotation_flops),
        "freq_linear_interp": int(freq_interp_flops),
        "output_inverse_rotation": int(output_inv_rot_flops),
        "total_flops": int(total_flops),
        "stage_a_ref_total_flops": 49375,
    }


def ls_interp_pci_flat_to_grid_6ch(
    x: torch.Tensor,
    grid_freq: int = 240,
    grid_time: int = 4,
) -> torch.Tensor:
    """Reshape flat ``ls_interp_pci`` tensor ``[B, 2*F*T + 4]`` to ``[B, 6, F, T]``.

    The first ``2 * grid_freq * grid_time`` features are reshaped to ``(Re, Im)``
    channels ``[B, 2, F, T]``, and the trailing 4-dim ``PCI mod 4`` one-hot vector is
    broadcast spatially across ``(F, T)`` to form ``[B, 6, F, T]``.
    """
    if grid_freq <= 0 or grid_time <= 0:
        raise ValueError(
            f"grid_freq and grid_time must be positive, got ({grid_freq}, {grid_time})."
        )
    if x.ndim not in (1, 2):
        raise ValueError(
            f"Expected 1D or 2D tensor for ls_interp_pci_flat_to_grid_6ch, "
            f"got shape {tuple(x.shape)} (ndim={x.ndim})."
        )
    expected_dim = 2 * grid_freq * grid_time + 4
    if x.shape[-1] != expected_dim:
        raise ValueError(
            f"Expected last dimension {expected_dim} for grid ({grid_freq}, {grid_time}), "
            f"got {x.shape[-1]}."
        )

    x_2d = x.unsqueeze(0) if x.ndim == 1 else x
    bsz = x_2d.shape[0]
    n_grid = 2 * grid_freq * grid_time
    grid_2ch = x_2d[:, :n_grid].reshape(bsz, 2, grid_freq, grid_time)
    pci_4ch = (
        x_2d[:, n_grid:]
        .unsqueeze(-1)
        .unsqueeze(-1)
        .expand(bsz, 4, grid_freq, grid_time)
    )
    return torch.cat([grid_2ch, pci_4ch], dim=1)


def flat_pilots_144_pci_to_token_grid_6ch(x: torch.Tensor) -> torch.Tensor:
    """Reshape flat 144-RE ``flat_pilots_pci`` ``[B, 292]`` to ``[B, 6, 144, 1]``.

    Maps the 144 ``Re`` and 144 ``Im`` DM-RS pilot values to channels ``0..1``
    with shape ``[B, 2, 144, 1]``, and broadcasts the trailing 4-dim ``PCI mod 4``
    one-hot vector across ``(144, 1)`` to form ``[B, 6, 144, 1]``.
    """
    if x.ndim not in (1, 2):
        raise ValueError(
            f"Expected 1D or 2D tensor for flat_pilots_144_pci_to_token_grid_6ch, "
            f"got shape {tuple(x.shape)} (ndim={x.ndim})."
        )
    if x.shape[-1] != 292:
        raise ValueError(
            f"Expected last dimension 292 for flat_pilots_144_pci_to_token_grid_6ch, "
            f"got {x.shape[-1]}."
        )

    x_2d = x.unsqueeze(0) if x.ndim == 1 else x
    bsz = x_2d.shape[0]
    pilots_2ch = torch.stack([x_2d[:, :144], x_2d[:, 144:288]], dim=1).unsqueeze(-1)
    pci_4ch = (
        x_2d[:, 288:]
        .unsqueeze(-1)
        .unsqueeze(-1)
        .expand(bsz, 4, 144, 1)
    )
    return torch.cat([pilots_2ch, pci_4ch], dim=1)


def flat_pilots_144_pci_to_compact_6ch(x: torch.Tensor) -> torch.Tensor:
    """Reshape flat 144-RE ``flat_pilots_pci`` ``[B, 292]`` to ``[B, 6, 60, 3]``.

    Maps the 144 ``Re`` and 144 ``Im`` DM-RS pilot values into the compact
    ``[2, 60, 3]`` layout matching :func:`to_dmrs_compact_grid` (with the middle
    SSS gap ``f=12..47`` on symbol ``l=2`` zero-filled), and broadcasts the
    trailing 4-dim ``PCI mod 4`` one-hot vector across ``(60, 3)`` to form
    ``[B, 6, 60, 3]``.
    """
    if x.ndim not in (1, 2):
        raise ValueError(
            f"Expected 1D or 2D tensor for flat_pilots_144_pci_to_compact_6ch, "
            f"got shape {tuple(x.shape)} (ndim={x.ndim})."
        )
    if x.shape[-1] != 292:
        raise ValueError(
            f"Expected last dimension 292 for flat_pilots_144_pci_to_compact_6ch, "
            f"got {x.shape[-1]}."
        )

    x_2d = x.unsqueeze(0) if x.ndim == 1 else x
    bsz = x_2d.shape[0]
    out = x_2d.new_zeros((bsz, 6, 60, 3))
    out[:, 0, :, 0] = x_2d[:, 0:60]
    out[:, 1, :, 0] = x_2d[:, 144:204]
    out[:, 0, :12, 1] = x_2d[:, 60:72]
    out[:, 1, :12, 1] = x_2d[:, 204:216]
    out[:, 0, 48:60, 1] = x_2d[:, 72:84]
    out[:, 1, 48:60, 1] = x_2d[:, 216:228]
    out[:, 0, :, 2] = x_2d[:, 84:144]
    out[:, 1, :, 2] = x_2d[:, 228:288]
    out[:, 2:6, :, :] = x_2d[:, 288:].unsqueeze(-1).unsqueeze(-1)
    return out


__all__ = [
    "DMRS_ONLY_NUM_PILOTS",
    "DMRS_SSS_NUM_PILOTS",
    "DMRS_PSS_SSS_NUM_PILOTS",
    "PBCH_DMRS_NUM_RBS",
    "PBCH_DMRS_NUM_RE",
    "VALID_INPUT_REPRS",
    "VALID_ONE_LAYER_INPUT_MODES",
    "VALID_ONE_LAYER_NORM_MODES",
    "VALID_PILOT_MODES",
    "build_one_layer_input_features",
    "build_pbch_576_ls_1d_interp_features",
    "build_pilot_grid_tensor",
    "build_pilot_mask",
    "channels_per_burst_for_input_repr",
    "compute_ls_grid",
    "compute_ls_pilots",
    "compute_one_layer_preproc_flops",
    "extract_pbch_576_from_grid",
    "flat_pilots_144_pci_to_compact_6ch",
    "flat_pilots_144_pci_to_token_grid_6ch",
    "get_pilot_indices",
    "get_pilot_indices_and_symbols",
    "interpolate_ls_grid",
    "ls_grid_to_tensor",
    "ls_interp_pci_flat_to_grid_6ch",
    "num_pilots_for_mode",
    "scatter_pbch_576_to_grid",
    "to_dmrs_compact_grid",
    "to_flat_vector",
    "validate_input_repr",
    "validate_pilot_mode",
]
