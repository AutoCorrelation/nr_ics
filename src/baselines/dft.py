"""Paper-faithful 2-Sided CP-Window DFT-CE baseline for 5G NR SSB.

Implements the modified LS channel estimator with a two-sided tap subset
(van de Beek et al., IEEE VTC 1995, Sec. III-B Eqs. (16)-(17) & Sec. IV-A
``LS-K`` keeping ``g_0..g_{L+K-1}`` and ``g_{N-K}..g_{N-1}``) on top of
the 3GPP-compliant 240x4 LS interpolated SSB grid.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from src.baselines.ls import PilotMode, _validate_pilot_mode, estimate_ls_interp
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS

DEFAULT_SSB_CP_TAPS: int = 17  # ceil(T_G * B_ssb) = ceil((72 / 30.72e6) * (240 * 30e3)) = 17
DEFAULT_EXTRA_TAPS: int = 4    # K=4 extra taps/side -> L_pos=21 (2.92 us), L_neg=4 (-0.56 us)
Sym2DFTMode = Literal["time_bridge", "freq_only_48"]
VALID_SYM2_DFT_MODES: tuple[str, ...] = ("time_bridge", "freq_only_48")
_SYM2_EDGE_BAND_SC: int = 48


def _apply_2sided_dft_window_1d(vec: np.ndarray, l_pos: int, l_neg: int) -> np.ndarray:
    """Apply 1D IFFT -> two-sided circular tap window [0:l_pos] U [N-l_neg:N] -> FFT."""
    n_sc = int(vec.shape[0])
    win_mask = np.zeros(n_sc, dtype=bool)
    win_mask[:l_pos] = True
    if l_neg > 0:
        win_mask[n_sc - l_neg :] = True
    h_tau = np.fft.ifft(vec, n=n_sc)
    h_tau_win = np.where(win_mask, h_tau, 0.0)
    return np.fft.fft(h_tau_win, n=n_sc)


def estimate_dft_ce(
    rx_grid: np.ndarray,
    pci: int,
    ssb_index: int,
    pilot_mode: PilotMode = "dmrs_only",
    l_cp: int = DEFAULT_SSB_CP_TAPS,
    k_extra: int = DEFAULT_EXTRA_TAPS,
    l_pos: int | None = None,
    l_neg: int | None = None,
    sym2_mode: Sym2DFTMode = "time_bridge",
) -> np.ndarray:
    """Estimate the 240x4 SSB channel using 2-sided CP-window DFT-CE.

    Parameters
    ----------
    rx_grid : np.ndarray
        Received 240x4 SSB resource grid.
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    ssb_index : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``.
    pilot_mode : {"dmrs_only", "dmrs_sss", "dmrs_pss_sss"}, default "dmrs_only"
        Pilot set selection.
    l_cp : int, default DEFAULT_SSB_CP_TAPS (17)
        Nominal CP delay-domain tap length within the 240-subcarrier SSB band.
    k_extra : int, default DEFAULT_EXTRA_TAPS (4)
        Extra taps ``K`` kept on both causal and anti-causal window edges
        (van de Beek et al., Sec. IV-A ``LS-K``).
    l_pos : int | None, optional
        Override positive-delay window length (defaults to ``l_cp + k_extra``).
    l_neg : int | None, optional
        Override negative-delay window length (defaults to ``k_extra``).
    sym2_mode : {"time_bridge", "freq_only_48"}, default "time_bridge"
        Symbol-2 handling under ``dmrs_only`` (where PBCH occupies only ``0..47``
        and ``192..239``):
        - ``"time_bridge"``: bridges the central SSS gap ``48..191`` via
          ``0.5 * (H[:, 1] + H[:, 3])`` from ``estimate_ls_interp`` before
          applying a full 240-pt DFT-CE window.
        - ``"freq_only_48"``: pure 1D frequency-domain processing with zero
          time-axis interpolation; applies two independent 48-pt 2-sided DFT-CE
          windows to ``0..47`` and ``192..239`` with bandwidth-scaled CP taps.

    Returns
    -------
    np.ndarray
        Estimated channel grid of shape ``(240, 4)``, dtype ``complex128``.
    """
    mode = _validate_pilot_mode(pilot_mode)
    if sym2_mode not in VALID_SYM2_DFT_MODES:
        raise ValueError(
            f"sym2_mode must be one of {VALID_SYM2_DFT_MODES}, got {sym2_mode!r}"
        )
    l_pos_val = (int(l_cp) + int(k_extra)) if l_pos is None else int(l_pos)
    l_neg_val = int(k_extra) if l_neg is None else int(l_neg)

    if not (0 < l_pos_val <= SSB_NUM_SUBCARRIERS):
        raise ValueError(
            f"l_pos must be in (0, {SSB_NUM_SUBCARRIERS}], got {l_pos_val}"
        )
    if not (0 <= l_neg_val < SSB_NUM_SUBCARRIERS):
        raise ValueError(
            f"l_neg must be in [0, {SSB_NUM_SUBCARRIERS}), got {l_neg_val}"
        )
    if l_pos_val + l_neg_val > SSB_NUM_SUBCARRIERS:
        raise ValueError(
            f"l_pos + l_neg must be <= {SSB_NUM_SUBCARRIERS}, "
            f"got {l_pos_val} + {l_neg_val} = {l_pos_val + l_neg_val}"
        )

    # Step 1: Initial LS interpolated grid.
    # On PBCH+DM-RS REs (l=1, l=2 [0..47, 192..239], l=3), estimate_ls_interp uses
    # pure 1D frequency-axis linear interpolation.
    h_init = estimate_ls_interp(rx_grid, pci, ssb_index, pilot_mode=mode)

    # Step 2: Per-symbol 2-sided CP-window DFT-CE.
    active_syms = (0, 1, 2, 3) if mode == "dmrs_pss_sss" else (1, 2, 3)
    h_hat = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)
    for sym in active_syms:
        if sym == 2 and mode == "dmrs_only" and sym2_mode == "freq_only_48":
            # Pure 1D frequency-only 48-pt DFT-CE on lower (0..47) and upper (192..239) PBCH bands.
            scale = _SYM2_EDGE_BAND_SC / float(SSB_NUM_SUBCARRIERS)
            l_cp_48 = max(1, int(math.ceil(int(l_cp) * scale)))
            l_neg_48 = (
                max(1, int(round(l_neg_val * scale))) if l_neg_val > 0 else 0
            )
            l_pos_48 = (
                min(_SYM2_EDGE_BAND_SC - l_neg_48, l_cp_48 + l_neg_48)
                if l_pos is None
                else max(1, min(_SYM2_EDGE_BAND_SC - l_neg_48, int(math.ceil(l_pos_val * scale))))
            )
            h_hat[:, 2] = h_init[:, 2]
            h_hat[:_SYM2_EDGE_BAND_SC, 2] = _apply_2sided_dft_window_1d(
                h_init[:_SYM2_EDGE_BAND_SC, 2], l_pos=l_pos_48, l_neg=l_neg_48
            )
            h_hat[SSB_NUM_SUBCARRIERS - _SYM2_EDGE_BAND_SC :, 2] = (
                _apply_2sided_dft_window_1d(
                    h_init[SSB_NUM_SUBCARRIERS - _SYM2_EDGE_BAND_SC :, 2],
                    l_pos=l_pos_48,
                    l_neg=l_neg_48,
                )
            )
        else:
            h_hat[:, sym] = _apply_2sided_dft_window_1d(
                h_init[:, sym], l_pos=l_pos_val, l_neg=l_neg_val
            )

    if mode in ("dmrs_only", "dmrs_sss"):
        h_hat[:, 0] = h_hat[:, 1]

    return h_hat


__all__ = [
    "DEFAULT_SSB_CP_TAPS",
    "DEFAULT_EXTRA_TAPS",
    "Sym2DFTMode",
    "VALID_SYM2_DFT_MODES",
    "estimate_dft_ce",
]
