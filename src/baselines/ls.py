"""Classical Least-Squares (LS) + 2D interpolation baselines for 5G NR SSB.

Supports two 3GPP-compliant pilot configurations:
- ``"dmrs_only"``: 144 PBCH DM-RS REs on OFDM symbols l = 1, 2, 3.
- ``"dmrs_pss_sss"``: 398 REs combining PBCH DM-RS (144), PSS (127, l = 0),
  and SSS (127, l = 2) assuming equal EPRE per 3GPP TS 38.213 Sec. 4.1.

All 3GPP RE indices and reference sequences are imported directly from
``src.standard.sequences`` without simplification or hardcoding.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    pbch_dmrs_indices,
    pbch_dmrs_sequence,
    pss_indices,
    pss_sequence,
    sss_indices,
    sss_sequence,
)

PilotMode = Literal["dmrs_only", "dmrs_sss", "dmrs_pss_sss"]
VALID_PILOT_MODES: tuple[str, ...] = ("dmrs_only", "dmrs_sss", "dmrs_pss_sss")


def _validate_rx_grid(rx_grid: np.ndarray) -> np.ndarray:
    """Validate and convert ``rx_grid`` to a ``(240, 4)`` complex128 array."""
    arr = np.asarray(rx_grid, dtype=np.complex128)
    expected_shape = (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
    if arr.shape != expected_shape:
        raise ValueError(
            f"rx_grid must have shape {expected_shape}, got {arr.shape}"
        )
    return arr


def _validate_pilot_mode(pilot_mode: str) -> PilotMode:
    if pilot_mode not in VALID_PILOT_MODES:
        raise ValueError(
            f"pilot_mode must be one of {VALID_PILOT_MODES}, got {pilot_mode!r}"
        )
    return pilot_mode  # type: ignore[return-value]


def extract_pilot_ls(
    rx_grid: np.ndarray,
    pci: int,
    ssb_index: int,
    pilot_mode: PilotMode = "dmrs_only",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute raw LS channel estimates on the selected SSB pilot REs.

    Parameters
    ----------
    rx_grid : np.ndarray
        Received 240x4 SSB resource grid (complex).
    pci : int
        Physical-layer cell identity ``N_ID^cell`` in ``[0, 1007]``.
    ssb_index : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``.
    pilot_mode : {"dmrs_only", "dmrs_pss_sss"}, default "dmrs_only"
        Pilot set selection (144 REs vs. 398 REs with equal EPRE).

    Returns
    -------
    k_p : np.ndarray
        1D int64 subcarrier indices of the selected pilot REs.
    l_p : np.ndarray
        1D int64 OFDM symbol indices of the selected pilot REs.
    h_ls_p : np.ndarray
        1D complex128 LS channel estimates ``Y[k_p, l_p] / X_p``.
    """
    rx = _validate_rx_grid(rx_grid)
    mode = _validate_pilot_mode(pilot_mode)

    k_dmrs, l_dmrs = pbch_dmrs_indices(pci)
    x_dmrs = pbch_dmrs_sequence(pci, ssb_index)

    if mode == "dmrs_only":
        k_p = k_dmrs
        l_p = l_dmrs
        x_p = x_dmrs
    elif mode == "dmrs_sss":
        k_sss, l_sss = sss_indices()
        x_sss = sss_sequence(pci).astype(np.complex128)

        k_p = np.concatenate([k_dmrs, k_sss])
        l_p = np.concatenate([l_dmrs, l_sss])
        x_p = np.concatenate([x_dmrs, x_sss])
    else:
        k_pss, l_pss = pss_indices()
        x_pss = pss_sequence(int(pci) % 3).astype(np.complex128)

        k_sss, l_sss = sss_indices()
        x_sss = sss_sequence(pci).astype(np.complex128)

        k_p = np.concatenate([k_pss, k_dmrs, k_sss])
        l_p = np.concatenate([l_pss, l_dmrs, l_sss])
        x_p = np.concatenate([x_pss, x_dmrs, x_sss])

    h_ls_p = rx[k_p, l_p] / x_p
    return k_p, l_p, h_ls_p


def _interp_1d_complex_with_edge_extrap(
    k_target: np.ndarray,
    k_pilots: np.ndarray,
    h_pilots: np.ndarray,
) -> np.ndarray:
    """1D linear interpolation in frequency with nearest-pilot edge extrapolation.

    Nearest-pilot (constant) edge extrapolation is used outside
    ``[k_pilots[0], k_pilots[-1]]`` to prevent noise amplification at the band
    edges while maintaining exact continuity with the boundary pilot.
    """
    order = np.argsort(k_pilots)
    kp = k_pilots[order].astype(np.float64)
    hp = h_pilots[order]
    kt = k_target.astype(np.float64)

    re = np.interp(kt, kp, hp.real, left=float(hp[0].real), right=float(hp[-1].real))
    im = np.interp(kt, kp, hp.imag, left=float(hp[0].imag), right=float(hp[-1].imag))
    return re + 1j * im


def estimate_ls_interp(
    rx_grid: np.ndarray,
    pci: int,
    ssb_index: int,
    pilot_mode: PilotMode = "dmrs_only",
) -> np.ndarray:
    """Estimate the full ``[240, 4]`` SSB channel via LS + 2D linear interpolation.

    Strategy:
    - Symbols 1 and 3: 1D frequency linear interpolation across the 60 DM-RS
      pilots with explicit nearest-pilot edge extrapolation to ``k = 0..239``.
    - Symbol 2:
      - In ``"dmrs_only"`` mode, the lower (``k < 48``) and upper (``k >= 192``)
        PBCH bands are interpolated independently in frequency from their
        respective 12 DM-RS pilots, and the central SSS + guard gap
        (``48 <= k < 192``) is filled by time-axis linear interpolation from
        symbols 1 and 3 (``0.5 * (H[:, 1] + H[:, 3])``), avoiding severe
        frequency-domain error across the 148-subcarrier gap.
      - In ``"dmrs_pss_sss"`` mode, DM-RS and SSS jointly span symbol 2 with
        only small guard gaps (<= 13 subcarriers), so 1D frequency linear
        interpolation + edge extrapolation is applied directly across all
        symbol-2 pilots.
    - Symbol 0:
      - In ``"dmrs_only"`` mode (no pilots on symbol 0), time-axis extrapolation
        from symbol 1 (``H[:, 0] = H[:, 1]``) is used without amplifying noise.
      - In ``"dmrs_pss_sss"`` mode, PSS provides direct LS estimates on
        ``k = 56..182``, while the outer guard bands (``k < 56`` and
        ``k > 182``) are filled by time-axis extrapolation from symbol 1
        (which has full-band DM-RS coverage across ``k = 0..239``).

    Parameters
    ----------
    rx_grid : np.ndarray
        Received 240x4 SSB resource grid.
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    ssb_index : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``.
    pilot_mode : {"dmrs_only", "dmrs_pss_sss"}, default "dmrs_only"
        Pilot set selection.

    Returns
    -------
    np.ndarray
        Estimated channel grid of shape ``(240, 4)``, dtype ``complex128``.
    """
    k_p, l_p, h_ls_p = extract_pilot_ls(rx_grid, pci, ssb_index, pilot_mode=pilot_mode)
    k_all = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.int64)
    h_hat = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)

    # 1. Symbols 1 and 3 always have full-band PBCH DM-RS (60 pilots each).
    for sym in (1, 3):
        mask = l_p == sym
        h_hat[:, sym] = _interp_1d_complex_with_edge_extrap(
            k_all, k_p[mask], h_ls_p[mask]
        )

    # 2. Symbol 2: handle SSS gap cleanly depending on pilot_mode.
    mask_l2 = l_p == 2
    k_l2 = k_p[mask_l2]
    h_l2 = h_ls_p[mask_l2]

    if pilot_mode == "dmrs_only":
        # Split symbol 2 DM-RS into lower band (k < 48) and upper band (k >= 192).
        k_sss, _ = sss_indices()
        sss_min = int(k_sss[0])
        sss_max = int(k_sss[-1])

        low_mask = k_l2 < sss_min
        high_mask = k_l2 > sss_max

        k_low_pilots = k_l2[low_mask]
        h_low_pilots = h_l2[low_mask]
        k_high_pilots = k_l2[high_mask]
        h_high_pilots = h_l2[high_mask]

        # Lower PBCH band: 0 .. 47, upper PBCH band: 192 .. 239.
        # Determine PBCH band boundaries from the pilot extents (DM-RS stride is 4).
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
        # Central SSS + guard gap: linear time interpolation from symbols 1 and 3.
        h_hat[low_band_end:high_band_start, 2] = 0.5 * (
            h_hat[low_band_end:high_band_start, 1]
            + h_hat[low_band_end:high_band_start, 3]
        )
    else:
        h_hat[:, 2] = _interp_1d_complex_with_edge_extrap(k_all, k_l2, h_l2)

    # 3. Symbol 0: time-axis extrapolation (dmrs_only / dmrs_sss) or PSS + time-axis edges.
    if pilot_mode in ("dmrs_only", "dmrs_sss"):
        h_hat[:, 0] = h_hat[:, 1]
    else:
        mask_l0 = l_p == 0
        k_l0 = k_p[mask_l0]
        h_l0 = h_ls_p[mask_l0]
        k_l0_min = int(k_l0.min())
        k_l0_max = int(k_l0.max())

        # Start with time-axis extrapolation from symbol 1 for the outer guard bands
        # (k < 56 and k > 182), then fill [k_l0_min..k_l0_max] via 1D freq interp.
        h_hat[:, 0] = h_hat[:, 1]
        k_pss_span = np.arange(k_l0_min, k_l0_max + 1, dtype=np.int64)
        h_hat[k_pss_span, 0] = _interp_1d_complex_with_edge_extrap(
            k_pss_span, k_l0, h_l0
        )

    return h_hat


def estimate_noise_variance_blind(
    rx_grid: np.ndarray,
    pci: int,
    ssb_index: int,
) -> float:
    """Blindly estimate complex AWGN variance from adjacent PBCH DM-RS differences.

    Uses orthogonal time-adjacent DM-RS pilot differences on matching subcarriers:
    1. ``d_13(k) = h_ls(k, 3) - h_ls(k, 1)`` across all 60 DM-RS subcarriers
       (noise variance = ``2 * sigma_n^2``).
    2. ``d_123(k) = h_ls(k, 2) - 0.5 * (h_ls(k, 1) + h_ls(k, 3))`` across the
       24 outer-band DM-RS subcarriers present on symbol 2 (noise variance =
       ``1.5 * sigma_n^2``, orthogonal to ``d_13(k)``).

    Because ``Delta_k = 0``, this estimator is completely immune to frequency
    selectivity (delay spread up to 1000+ ns) and scales quadratically with any
    RX gain ``g`` (``nv -> g^2 * nv``).

    Parameters
    ----------
    rx_grid : np.ndarray
        Received 240x4 SSB resource grid.
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    ssb_index : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``.

    Returns
    -------
    float
        Non-negative blind estimate of complex noise variance ``sigma_n^2``.
    """
    k_p, l_p, h_ls_p = extract_pilot_ls(rx_grid, pci, ssb_index, pilot_mode="dmrs_only")

    # Map subcarrier -> LS estimate per symbol
    h_sym1 = {int(k): h for k, l, h in zip(k_p, l_p, h_ls_p) if l == 1}
    h_sym2 = {int(k): h for k, l, h in zip(k_p, l_p, h_ls_p) if l == 2}
    h_sym3 = {int(k): h for k, l, h in zip(k_p, l_p, h_ls_p) if l == 3}

    # 1. All 60 subcarriers shared by symbols 1 and 3: Var(w3 - w1) = 2 * nv
    common_13 = sorted(set(h_sym1.keys()) & set(h_sym3.keys()))
    d_13 = np.array([h_sym3[k] - h_sym1[k] for k in common_13], dtype=np.complex128)
    est_13 = (np.abs(d_13) ** 2) / 2.0

    # 2. Outer 24 subcarriers shared by symbols 1, 2, 3: Var(w2 - 0.5*(w1+w3)) = 1.5 * nv
    common_123 = sorted(set(h_sym2.keys()) & set(h_sym1.keys()) & set(h_sym3.keys()))
    d_123 = np.array(
        [h_sym2[k] - 0.5 * (h_sym1[k] + h_sym3[k]) for k in common_123],
        dtype=np.complex128,
    )
    est_123 = (np.abs(d_123) ** 2) / 1.5

    all_estimates = np.concatenate([est_13, est_123])
    nv_hat = float(np.mean(all_estimates))
    return max(nv_hat, 0.0)


__all__ = [
    "PilotMode",
    "VALID_PILOT_MODES",
    "extract_pilot_ls",
    "estimate_ls_interp",
    "estimate_noise_variance_blind",
]
