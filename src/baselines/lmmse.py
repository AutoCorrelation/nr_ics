"""2D Wiener-filter LMMSE channel estimation baselines for 5G NR SSB.

Implements separable 2D frequency-time LMMSE channel estimation:
    H_hat = R_{all, p} @ solve(R_{p, p} + sigma_n^2 * I, h_ls_p)

with:
- Causal exponential PDP frequency correlation (consistent with 3GPP TDL/CDL
  non-negative tap delays ``tau >= 0`` and ``H(f) = sum a_n exp(-j 2 pi f tau_n)``):
      R_f(dk) = 1 / (1 + 1j * 2 * pi * tau_rms * dk * scs_hz)
- Jakes (Clarke) isotropic scattering time correlation:
      R_t(dl) = J_0(2 * pi * f_d * dl * symbol_duration_s)

Supports both ``pilot_mode="dmrs_only"`` (144x144 solve) and
``pilot_mode="dmrs_pss_sss"`` (398x398 solve), and provides both:
- ``estimate_lmmse_practical``: nominal parameters + blind noise variance and
  automatic signal-power scaling (invariant to arbitrary RX gain).
- ``estimate_lmmse_oracle``: ground-truth channel parameters as a theoretical
  lower-bound reference.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import j0

from src.baselines.ls import (
    PilotMode,
    estimate_noise_variance_blind,
    extract_pilot_ls,
)
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS

DEFAULT_SCS_HZ: float = 30e3
DEFAULT_SYMBOL_DURATION_S: float = (1024 + 72) / 30.72e6  # 30 kHz SCS normal CP (~35.68 us)
_MIN_REL_POWER: float = 1e-6
_MIN_REL_DIAG_REG: float = 1e-10


def _build_separable_covariance(
    k1: np.ndarray,
    l1: np.ndarray,
    k2: np.ndarray,
    l2: np.ndarray,
    delay_spread_ns: float,
    doppler_hz: float,
    scs_hz: float = DEFAULT_SCS_HZ,
    symbol_duration_s: float = DEFAULT_SYMBOL_DURATION_S,
) -> np.ndarray:
    """Compute separable 2D correlation matrix ``R((k1, l1), (k2, l2))``.

    Parameters
    ----------
    k1, l1 : np.ndarray
        1D subcarrier and OFDM symbol index arrays of length ``M``.
    k2, l2 : np.ndarray
        1D subcarrier and OFDM symbol index arrays of length ``N``.
    delay_spread_ns : float
        RMS delay spread in nanoseconds (``>= 0``).
    doppler_hz : float
        Maximum Doppler shift in Hz (``>= 0``).
    scs_hz : float, default 30e3
        Subcarrier spacing in Hz.
    symbol_duration_s : float, default (1024 + 72) / 30.72e6
        OFDM symbol duration including CP in seconds.

    Returns
    -------
    np.ndarray
        Complex128 correlation matrix of shape ``(M, N)`` with unit diagonal
        when ``(k1, l1) == (k2, l2)``.
    """
    if delay_spread_ns < 0.0:
        raise ValueError(f"delay_spread_ns must be >= 0, got {delay_spread_ns}")
    if doppler_hz < 0.0:
        raise ValueError(f"doppler_hz must be >= 0, got {doppler_hz}")

    tau_rms_s = float(delay_spread_ns) * 1e-9
    dk = k1[:, None].astype(np.float64) - k2[None, :].astype(np.float64)
    dl = l1[:, None].astype(np.float64) - l2[None, :].astype(np.float64)

    r_f = 1.0 / (1.0 + 1j * 2.0 * math.pi * tau_rms_s * dk * float(scs_hz))
    r_t = j0(2.0 * math.pi * float(doppler_hz) * dl * float(symbol_duration_s))
    return (r_f * r_t).astype(np.complex128, copy=False)


def _estimate_signal_power(h_ls_p: np.ndarray, noise_var: float) -> float:
    """Estimate channel signal power ``P_h = max(mean(|h_ls|^2) - nv, eps)``.

    Uses a scale-relative floor ``_MIN_REL_POWER * raw_power`` so that
    ``P_h`` scales strictly as ``g^2`` under any RX amplitude scaling ``g``.
    """
    raw_power = float(np.mean(np.abs(h_ls_p) ** 2))
    if raw_power <= 0.0:
        return 0.0
    return max(raw_power - float(noise_var), _MIN_REL_POWER * raw_power)


def _solve_2d_lmmse(
    k_p: np.ndarray,
    l_p: np.ndarray,
    h_ls_p: np.ndarray,
    delay_spread_ns: float,
    doppler_hz: float,
    noise_var: float,
    signal_power: float,
    scs_hz: float = DEFAULT_SCS_HZ,
    symbol_duration_s: float = DEFAULT_SYMBOL_DURATION_S,
) -> np.ndarray:
    """Solve the 2D Wiener-filter LMMSE equations on the full 240x4 SSB grid."""
    if noise_var < 0.0:
        raise ValueError(f"noise_var must be >= 0, got {noise_var}")
    if signal_power <= 0.0:
        return np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)

    # Full 240x4 target grid coordinates (row-major: subcarrier k, symbol l)
    k_grid, l_grid = np.meshgrid(
        np.arange(SSB_NUM_SUBCARRIERS, dtype=np.int64),
        np.arange(SSB_NUM_SYMBOLS, dtype=np.int64),
        indexing="ij",
    )
    k_all = k_grid.ravel()
    l_all = l_grid.ravel()

    r_pp_unit = _build_separable_covariance(
        k_p, l_p, k_p, l_p,
        delay_spread_ns=delay_spread_ns,
        doppler_hz=doppler_hz,
        scs_hz=scs_hz,
        symbol_duration_s=symbol_duration_s,
    )
    r_all_p_unit = _build_separable_covariance(
        k_all, l_all, k_p, l_p,
        delay_spread_ns=delay_spread_ns,
        doppler_hz=doppler_hz,
        scs_hz=scs_hz,
        symbol_duration_s=symbol_duration_s,
    )

    # Scale covariance by signal power so filter is invariant to RX gain.
    # Add a tiny relative diagonal floor (-100 dB) so noiseless + zero-Doppler
    # cases remain strictly Hermitian positive definite.
    r_pp = signal_power * r_pp_unit
    r_all_p = signal_power * r_all_p_unit

    diag_load = float(noise_var) + _MIN_REL_DIAG_REG * signal_power
    a_mat = r_pp + diag_load * np.eye(k_p.size, dtype=np.complex128)

    try:
        c_fac, lower = cho_factor(a_mat, lower=True, check_finite=False)
        weights = cho_solve((c_fac, lower), h_ls_p, check_finite=False)
    except np.linalg.LinAlgError:
        weights = np.linalg.solve(a_mat, h_ls_p)

    h_hat_flat = r_all_p @ weights
    return h_hat_flat.reshape(SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)


def estimate_lmmse_practical(
    rx_grid: np.ndarray,
    pci: int,
    ssb_index: int,
    noise_var: float | None = None,
    pilot_mode: PilotMode = "dmrs_only",
    delay_spread_ns: float = 100.0,
    doppler_hz: float = 5.0,
    scs_hz: float = DEFAULT_SCS_HZ,
    symbol_duration_s: float = DEFAULT_SYMBOL_DURATION_S,
) -> np.ndarray:
    """Practical 2D LMMSE SSB channel estimator using nominal channel statistics.

    When ``noise_var`` is ``None``, estimates the complex AWGN variance blindly
    from time-adjacent PBCH DM-RS pilot differences. Automatically scales the
    channel covariance matrix by the estimated signal power
    ``max(mean(|h_ls|^2) - nv, eps)`` so the estimator is strictly invariant
    to arbitrary RX amplitude scaling.

    Parameters
    ----------
    rx_grid : np.ndarray
        Received 240x4 SSB resource grid.
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    ssb_index : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``.
    noise_var : float | None, optional
        Complex noise variance ``sigma_n^2``. Estimated blindly if ``None``.
    pilot_mode : {"dmrs_only", "dmrs_pss_sss"}, default "dmrs_only"
        Pilot set selection (144 REs vs. 398 REs).
    delay_spread_ns : float, default 100.0
        Nominal RMS delay spread in nanoseconds.
    doppler_hz : float, default 5.0
        Nominal maximum Doppler shift in Hz.
    scs_hz : float, default 30e3
        Subcarrier spacing in Hz.
    symbol_duration_s : float, default (1024 + 72) / 30.72e6
        OFDM symbol duration including CP in seconds.

    Returns
    -------
    np.ndarray
        Estimated channel grid of shape ``(240, 4)``, dtype ``complex128``.
    """
    k_p, l_p, h_ls_p = extract_pilot_ls(rx_grid, pci, ssb_index, pilot_mode=pilot_mode)
    nv = (
        estimate_noise_variance_blind(rx_grid, pci, ssb_index)
        if noise_var is None
        else float(noise_var)
    )
    sig_power = _estimate_signal_power(h_ls_p, nv)
    return _solve_2d_lmmse(
        k_p=k_p,
        l_p=l_p,
        h_ls_p=h_ls_p,
        delay_spread_ns=delay_spread_ns,
        doppler_hz=doppler_hz,
        noise_var=nv,
        signal_power=sig_power,
        scs_hz=scs_hz,
        symbol_duration_s=symbol_duration_s,
    )


def estimate_lmmse_oracle(
    rx_grid: np.ndarray,
    pci: int,
    ssb_index: int,
    delay_spread_ns: float,
    doppler_hz: float,
    noise_var: float,
    pilot_mode: PilotMode = "dmrs_only",
    signal_power: float | None = None,
    scs_hz: float = DEFAULT_SCS_HZ,
    symbol_duration_s: float = DEFAULT_SYMBOL_DURATION_S,
) -> np.ndarray:
    """Oracle 2D LMMSE SSB channel estimator using ground-truth channel parameters.

    Serves as a theoretical lower-bound reference for classical linear channel
    estimation under separable exponential-PDP / Jakes second-order statistics.

    Parameters
    ----------
    rx_grid : np.ndarray
        Received 240x4 SSB resource grid.
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    ssb_index : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``.
    delay_spread_ns : float
        True trial RMS delay spread in nanoseconds.
    doppler_hz : float
        True trial maximum Doppler shift in Hz.
    noise_var : float
        True trial complex noise variance ``nv_true``.
    pilot_mode : {"dmrs_only", "dmrs_pss_sss"}, default "dmrs_only"
        Pilot set selection (144 REs vs. 398 REs).
    signal_power : float | None, optional
        True average channel power ``E[|H|^2]``. If ``None``, estimated from
        ``max(mean(|h_ls|^2) - noise_var, eps)`` to preserve RX gain invariance.
    scs_hz : float, default 30e3
        Subcarrier spacing in Hz.
    symbol_duration_s : float, default (1024 + 72) / 30.72e6
        OFDM symbol duration including CP in seconds.

    Returns
    -------
    np.ndarray
        Estimated channel grid of shape ``(240, 4)``, dtype ``complex128``.
    """
    k_p, l_p, h_ls_p = extract_pilot_ls(rx_grid, pci, ssb_index, pilot_mode=pilot_mode)
    nv = float(noise_var)
    sig_power = (
        _estimate_signal_power(h_ls_p, nv)
        if signal_power is None
        else float(signal_power)
    )
    return _solve_2d_lmmse(
        k_p=k_p,
        l_p=l_p,
        h_ls_p=h_ls_p,
        delay_spread_ns=delay_spread_ns,
        doppler_hz=doppler_hz,
        noise_var=nv,
        signal_power=sig_power,
        scs_hz=scs_hz,
        symbol_duration_s=symbol_duration_s,
    )


def compute_td_rf_phase_factor(
    cfo_hz: float,
    sto_samples: float,
    n_fft: int = 1024,
    n_cp: int = 72,
    fs_hz: float = 30.72e6,
) -> tuple[np.ndarray, float]:
    """Compute exact TD RF phase rotation ``[240, 4]`` and CFO attenuation factor.

    Matches ``src/data/td_channel.py`` lines 809-836 bit-for-bit so that
    ``H_true = cfo_att * rot * H_freq``.
    """
    n_sym = int(n_fft) + int(n_cp)
    k_rel = np.arange(-120, 120, dtype=np.float64)
    l_idx = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)
    sto_int = float(np.rint(float(sto_samples)))
    t_mid = l_idx * float(n_sym) + sto_int + float(n_fft - 1) / 2.0
    phase_cfo = (2.0 * math.pi / float(fs_hz)) * float(cfo_hz) * t_mid
    eps = float(cfo_hz) * (float(n_fft) / float(fs_hz))
    cfo_att = (
        1.0
        if abs(eps) < 1e-9
        else float(
            math.sin(math.pi * eps)
            / (float(n_fft) * math.sin(math.pi * eps / float(n_fft)))
        )
    )
    phase_sto = (2.0 * math.pi / float(n_fft)) * k_rel * float(sto_samples)
    total_phase = phase_sto[:, None] + phase_cfo[None, :]
    rot = (np.cos(total_phase) + 1j * np.sin(total_phase)).astype(
        np.complex128, copy=False
    )
    return rot, cfo_att


def derotate_channel_grids(
    h_grids: np.ndarray,
    cfo_hz: np.ndarray,
    sto_samples: np.ndarray,
    n_fft: int = 1024,
    n_cp: int = 72,
    fs_hz: float = 30.72e6,
) -> np.ndarray:
    """Remove per-realization CFO/STO phase and attenuation from TD channel grids."""
    h_arr = np.asarray(h_grids, dtype=np.complex128)
    if h_arr.ndim == 4 and h_arr.shape[1:] == (1, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        h_arr = h_arr[:, 0, :, :]
    elif h_arr.ndim != 3 or h_arr.shape[1:] != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"h_grids must have shape (N, 240, 4) or (N, 1, 240, 4), got {h_arr.shape}"
        )

    n_samples = int(h_arr.shape[0])
    cfo = np.asarray(cfo_hz, dtype=np.float64)
    sto = np.asarray(sto_samples, dtype=np.float64)
    if cfo.shape != (n_samples,):
        raise ValueError(f"cfo_hz must have shape ({n_samples},), got {cfo.shape}")
    if sto.shape != (n_samples,):
        raise ValueError(
            f"sto_samples must have shape ({n_samples},), got {sto.shape}"
        )

    n_sym = int(n_fft) + int(n_cp)
    k_rel = np.arange(-120, 120, dtype=np.float64)
    l_idx = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)
    sto_int = np.rint(sto)
    t_mid = (
        l_idx[None, :] * float(n_sym)
        + sto_int[:, None]
        + float(n_fft - 1) / 2.0
    )
    phase_cfo = (2.0 * math.pi / float(fs_hz)) * cfo[:, None] * t_mid
    eps = cfo * (float(n_fft) / float(fs_hz))
    safe_eps = np.where(np.abs(eps) < 1e-9, 1.0, eps)
    cfo_att = np.where(
        np.abs(eps) < 1e-9,
        1.0,
        np.sin(math.pi * safe_eps)
        / (float(n_fft) * np.sin(math.pi * safe_eps / float(n_fft))),
    )
    phase_sto = (2.0 * math.pi / float(n_fft)) * sto[:, None] * k_rel[None, :]
    total_phase = phase_sto[:, :, None] + phase_cfo[:, None, :]
    rot = np.cos(total_phase) + 1j * np.sin(total_phase)
    h_aligned = h_arr * rot.conj() / cfo_att[:, None, None]
    return h_aligned.astype(np.complex128, copy=False)


def compute_empirical_covariance(h_grids: np.ndarray) -> np.ndarray:
    """Estimate the exact 960x960 empirical channel covariance ``R_HH = E[h h^H]``.

    Parameters
    ----------
    h_grids : np.ndarray
        Independent ground-truth channel grids of shape ``(N, 240, 4)``
        (or ``(N, K, 240, 4)``, flattened over ``N * K`` bursts). Must come
        from realizations strictly disjoint from any test split (zero leakage).

    Returns
    -------
    np.ndarray
        Hermitian PSD empirical covariance matrix of shape ``(960, 960)``,
        dtype ``complex128``, indexed in row-major order ``idx = k * 4 + l``.
    """
    arr = np.asarray(h_grids, dtype=np.complex128)
    if arr.ndim == 4 and arr.shape[2:] == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        arr = arr.reshape(-1, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
    elif arr.ndim != 3 or arr.shape[1:] != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"h_grids must have shape (N, 240, 4) or (N, K, 240, 4), got {arr.shape}"
        )
    n_samples = int(arr.shape[0])
    if n_samples < 1:
        raise ValueError("h_grids must contain at least 1 realization.")

    h_mat = arr.reshape(n_samples, SSB_NUM_SUBCARRIERS * SSB_NUM_SYMBOLS)  # (N, 960)
    # Row n is h_n^T, so E[h h^H]_{ij} = mean_n(h_{n,i} * conj(h_{n,j})) = (h_mat.T @ h_mat.conj()) / N
    cov = (h_mat.T @ h_mat.conj()) / float(n_samples)
    # Enforce exact Hermitian symmetry for numerical stability
    return 0.5 * (cov + cov.conj().T)


def estimate_lmmse_empirical_oracle(
    rx_grid: np.ndarray,
    pci: int,
    ssb_index: int,
    cov_full: np.ndarray,
    noise_var: float,
    pilot_mode: PilotMode = "dmrs_only",
    signal_power: float | None = None,
    cfo_hz: float | None = None,
    sto_samples: float | None = None,
    n_fft: int = 1024,
    n_cp: int = 72,
    fs_hz: float = 30.72e6,
) -> np.ndarray:
    """True Empirical Oracle 2D LMMSE using sample covariance ``R_HH = E[h h^H]``.

    Unlike the parametric exponential-PDP approximation, this estimator uses the
    exact discrete-tap channel covariance estimated from independent realizations,
    providing a strict theoretical MMSE lower bound across all SNR regimes.
    When ``cfo_hz`` or ``sto_samples`` is provided, aligns pilot LS observations
    to the zero-CFO/STO covariance frame, scales the covariance by
    ``cfo_att ** 2``, solves via Hermitian PD Cholesky, and re-applies the
    exact TD RF phase rotation.

    Parameters
    ----------
    rx_grid : np.ndarray
        Received 240x4 SSB resource grid.
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    ssb_index : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``.
    cov_full : np.ndarray
        Empirical 960x960 Hermitian covariance matrix from
        :func:`compute_empirical_covariance`.
    noise_var : float
        True trial complex noise variance ``nv_true``.
    pilot_mode : {"dmrs_only", "dmrs_sss", "dmrs_pss_sss"}, default "dmrs_only"
        Pilot set selection (144, 271, or 398 REs).
    signal_power : float | None, optional
        Optional true average channel power ``E[|H|^2]`` for RX gain scaling.
        If ``None``, uses the native power of ``cov_full``.
    cfo_hz : float | None, optional
        Residual carrier frequency offset in Hz for genie-aligned covariance.
    sto_samples : float | None, optional
        Residual symbol timing offset in samples for genie-aligned covariance.
    n_fft : int, default 1024
        OFDM FFT size.
    n_cp : int, default 72
        Normal cyclic prefix length in samples.
    fs_hz : float, default 30.72e6
        Time-domain sampling rate in Hz.

    Returns
    -------
    np.ndarray
        Estimated channel grid of shape ``(240, 4)``, dtype ``complex128``.
    """
    cov = np.asarray(cov_full, dtype=np.complex128)
    n_grid = SSB_NUM_SUBCARRIERS * SSB_NUM_SYMBOLS
    if cov.shape != (n_grid, n_grid):
        raise ValueError(f"cov_full must have shape ({n_grid}, {n_grid}), got {cov.shape}")

    k_p, l_p, h_ls_p = extract_pilot_ls(rx_grid, pci, ssb_index, pilot_mode=pilot_mode)
    p_flat = k_p.astype(np.int64) * SSB_NUM_SYMBOLS + l_p.astype(np.int64)

    nv = max(float(noise_var), 1e-12)
    scale = 1.0
    if signal_power is not None:
        cov_pow = float(np.real(np.trace(cov))) / float(n_grid)
        if cov_pow > 1e-12:
            scale = max(float(signal_power), 1e-12) / cov_pow

    if cfo_hz is not None or sto_samples is not None:
        rot, cfo_att = compute_td_rf_phase_factor(
            0.0 if cfo_hz is None else float(cfo_hz),
            0.0 if sto_samples is None else float(sto_samples),
            n_fft=n_fft,
            n_cp=n_cp,
            fs_hz=fs_hz,
        )
        h_ls_solve = h_ls_p * rot[k_p, l_p].conj()
        eff_scale = scale * (cfo_att ** 2)
    else:
        rot = None
        h_ls_solve = h_ls_p
        eff_scale = scale

    r_pp = eff_scale * cov[np.ix_(p_flat, p_flat)]
    r_all_p = eff_scale * cov[:, p_flat]
    a_mat = r_pp + nv * np.eye(p_flat.size, dtype=np.complex128)

    try:
        c_fac, lower = cho_factor(a_mat, lower=True, check_finite=False)
        weights = cho_solve((c_fac, lower), h_ls_solve, check_finite=False)
    except np.linalg.LinAlgError:
        weights = np.linalg.solve(a_mat, h_ls_solve)

    h_est_flat = r_all_p @ weights
    h_est = h_est_flat.reshape(SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
    if rot is not None:
        h_est = h_est * rot
    return h_est


__all__ = [
    "DEFAULT_SCS_HZ",
    "DEFAULT_SYMBOL_DURATION_S",
    "compute_td_rf_phase_factor",
    "derotate_channel_grids",
    "compute_empirical_covariance",
    "estimate_lmmse_practical",
    "estimate_lmmse_oracle",
    "estimate_lmmse_empirical_oracle",
]
