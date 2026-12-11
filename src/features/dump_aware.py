"""RF Dump-Aware impairment injection and Dump-Like test generation for 5G NR SSB.

Models realistic USRP B210 / over-the-air RF front-end impairments observed in
measured ``NRdump`` captures while keeping ground-truth linear channel labels
physically consistent:

- Inter-symbol phase step ``dphi`` (residual CFO / LO phase drift across SSB
  OFDM symbols ``l in {0, 1, 2, 3}``).
- Global carrier phase offset ``theta in [-pi, pi)``.
- Fractional/integer residual symbol timing offset ``tau`` (samples at
  ``N_FFT = 1024``, inducing linear subcarrier phase slope
  ``-2 * pi * tau * k / N_FFT``).
- Broadband AGC / RX front-end amplitude gain ``g`` (Log-Uniform).
- Optional nonlinear time-domain I/Q ADC hard clipping via ``adc_clip_grid``
  applied strictly to ``rx_grid`` (never to ``h_true``), preserving exact
  pre-clipping SNR.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np

from src.data.channel import RealizationSample
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS, pss_sequence

DEFAULT_N_FFT: int = 1024
VALID_IMPAIRMENT_MODES: tuple[str, ...] = ("train", "test_dump_like")
VALID_V2_MODES: tuple[str, ...] = ("train_v2", "test_calibrated")
PSS_SC_START: int = 56
PSS_SC_END: int = 183
# Operator mixture for Dump-Like evaluation: clean, SKT, LGU, KT
DUMP_LIKE_DPHI_CHOICES: tuple[float, ...] = (
    0.0,
    -math.pi / 4.0,
    3.0 * math.pi / 4.0,
    -math.pi,
)


def _sample_log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    """Sample a scalar from ``LogU(lo, hi)``."""
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _validate_grid_shape(arr: np.ndarray, name: str) -> None:
    """Validate that ``arr`` has shape ``(240, 4)`` or ``(B, 240, 4)``."""
    if arr.ndim not in (2, 3) or arr.shape[-2:] != (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
        raise ValueError(
            f"{name} must have shape ({SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}) "
            f"or (B, {SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), got {arr.shape}"
        )


def adc_clip_grid(
    rx_grid: np.ndarray,
    clip_ratio: float,
    n_fft: int = DEFAULT_N_FFT,
) -> np.ndarray:
    """Apply time-domain I/Q ADC hard clipping to a frequency-domain SSB grid.

    Places the 240 SSB subcarriers into the center ``[start:end]`` (``[392:632]``
    for ``n_fft=1024``) of an ``n_fft``-point spectrum, transforms to time domain
    with ``ifft(..., norm="ortho")``, computes the ``(1 - clip_ratio)`` quantile
    threshold over concatenated ``|Re(x)|`` and ``|Im(x)|`` samples, hard-clips
    both I and Q components to ``[-thr, +thr]``, transforms back with
    ``fft(..., norm="ortho")``, and extracts the center 240 subcarriers.

    Parameters
    ----------
    rx_grid : np.ndarray
        Complex received SSB grid of shape ``(240, 4)`` or ``(B, 240, 4)``.
    clip_ratio : float
        Fraction of time-domain I/Q samples to clip in ``[0, 1)``. If
        ``clip_ratio <= 0.0``, returns a copy of ``rx_grid`` unchanged.
    n_fft : int, default 1024
        OFDM FFT size (must be ``>= 240``).

    Returns
    -------
    np.ndarray
        Clipped complex grid with the same shape and complex dtype as ``rx_grid``.
    """
    rx_arr = np.asarray(rx_grid)
    _validate_grid_shape(rx_arr, "rx_grid")

    n_fft_int = int(n_fft)
    if n_fft_int < SSB_NUM_SUBCARRIERS:
        raise ValueError(
            f"n_fft must be >= {SSB_NUM_SUBCARRIERS}, got {n_fft_int}"
        )

    ratio = float(clip_ratio)
    if not math.isfinite(ratio) or ratio >= 1.0:
        raise ValueError(f"clip_ratio must be finite and < 1.0, got {clip_ratio}")

    if ratio <= 0.0:
        return rx_arr.copy()

    was_2d = rx_arr.ndim == 2
    orig_dtype = rx_arr.dtype
    out_dtype = orig_dtype if np.issubdtype(orig_dtype, np.complexfloating) else np.complex128

    y = rx_arr[None, :, :] if was_2d else rx_arr
    y_c = y.astype(np.complex128, copy=False)
    batch_size = y_c.shape[0]

    start = (n_fft_int - SSB_NUM_SUBCARRIERS) // 2
    end = start + SSB_NUM_SUBCARRIERS

    # [B, 4, n_fft]: place 240 subcarriers into center [392:632] for n_fft=1024
    spec = np.zeros((batch_size, SSB_NUM_SYMBOLS, n_fft_int), dtype=np.complex128)
    spec[:, :, start:end] = np.transpose(y_c, (0, 2, 1))

    x_td = np.fft.ifft(spec, axis=2, norm="ortho")
    mag = np.abs(np.concatenate([x_td.real, x_td.imag], axis=2)).reshape(batch_size, -1)
    n_iq = mag.shape[1]
    k_idx = int(np.clip(int((1.0 - ratio) * n_iq), 1, n_iq)) - 1
    thr = np.partition(mag, k_idx, axis=1)[:, k_idx][:, None, None]

    x_clipped = np.clip(x_td.real, -thr, thr) + 1j * np.clip(x_td.imag, -thr, thr)
    y_out = np.fft.fft(x_clipped, axis=2, norm="ortho")[:, :, start:end]
    y_out = np.transpose(y_out, (0, 2, 1))

    if was_2d:
        y_out = y_out[0]
    return y_out.astype(out_dtype, copy=False)


def apply_dump_aware_impairments(
    rx_grid: np.ndarray,
    h_true: np.ndarray,
    rng: np.random.Generator,
    mode: str = "train",
    *,
    gain: Optional[float] = None,
    theta_rad: Optional[float] = None,
    dphi_rad: Optional[float] = None,
    tau_samples: Optional[float] = None,
    clip_ratio: Optional[float] = None,
    n_fft: int = DEFAULT_N_FFT,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Inject RF Dump-Aware impairments into a clean ``(rx_grid, h_true)`` pair.

    Parameters
    ----------
    rx_grid : np.ndarray
        Complex received SSB grid of shape ``(240, 4)`` or ``(K, 240, 4)``.
    h_true : np.ndarray
        Complex true SSB channel grid matching ``rx_grid.shape``.
    rng : np.random.Generator
        NumPy random generator for reproducible sampling.
    mode : {"train", "test_dump_like"}, default "train"
        Sampling regime:
        - ``"train"``: broad Dump-Aware training augmentation.
        - ``"test_dump_like"``: realistic operator-mixture Dump-Like evaluation.
    gain, theta_rad, dphi_rad, tau_samples, clip_ratio : float | None, optional
        Optional explicit overrides for deterministic testing or ablations.
    n_fft : int, default 1024
        FFT size used for timing phase ramp and optional ADC clipping.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, dict[str, float]]
        ``(rx_imp, h_imp, params_dict)`` where ``params_dict`` has keys
        ``gain``, ``theta_rad``, ``dphi_rad``, ``tau_samples``, ``clip_ratio``.
    """
    rx_arr = np.asarray(rx_grid)
    h_arr = np.asarray(h_true)
    _validate_grid_shape(rx_arr, "rx_grid")
    _validate_grid_shape(h_arr, "h_true")
    if rx_arr.shape != h_arr.shape:
        raise ValueError(
            f"rx_grid shape {rx_arr.shape} must match h_true shape {h_arr.shape}"
        )

    if mode == "train":
        if rng.random() < 0.75:
            dphi_s = float(rng.uniform(-math.pi, math.pi))
        else:
            dphi_s = float(rng.normal(0.0, 0.15))
        theta_s = float(rng.uniform(-math.pi, math.pi))
        if rng.random() < 0.70:
            tau_s = float(rng.uniform(-5.0, 5.0))
        else:
            tau_s = float(rng.uniform(-12.0, 12.0))
        g_s = _sample_log_uniform(rng, 1.0, 68.82)
        clip_s = _sample_log_uniform(rng, 5e-4, 3e-2) if rng.random() < 0.25 else 0.0
    elif mode == "test_dump_like":
        dphi_s = float(rng.choice(DUMP_LIKE_DPHI_CHOICES))
        theta_s = float(rng.uniform(-math.pi, math.pi))
        tau_s = float(rng.uniform(-5.0, 5.0))
        g_s = _sample_log_uniform(rng, 2.0, 55.0)
        clip_s = _sample_log_uniform(rng, 5e-4, 3e-2) if rng.random() < 0.25 else 0.0
    else:
        raise ValueError(
            f"Unsupported mode {mode!r}. Expected one of {VALID_IMPAIRMENT_MODES}."
        )

    g = float(g_s if gain is None else gain)
    theta = float(theta_s if theta_rad is None else theta_rad)
    dphi = float(dphi_s if dphi_rad is None else dphi_rad)
    tau = float(tau_s if tau_samples is None else tau_samples)
    c_ratio = float(clip_s if clip_ratio is None else clip_ratio)

    if g <= 0.0 or not math.isfinite(g):
        raise ValueError(f"gain must be positive and finite, got {g}")

    k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
    phase = theta + dphi * l - 2.0 * math.pi * tau * k / float(n_fft)
    factor = g * np.exp(1j * phase)

    if rx_arr.ndim == 3:
        factor_bcast = factor[None, :, :]
    else:
        factor_bcast = factor

    h_imp = h_arr.astype(np.complex128, copy=False) * factor_bcast
    rx_imp = rx_arr.astype(np.complex128, copy=False) * factor_bcast

    if c_ratio > 0.0:
        rx_imp = adc_clip_grid(rx_imp, c_ratio, n_fft=n_fft)

    rx_out_dtype = (
        rx_arr.dtype if np.issubdtype(rx_arr.dtype, np.complexfloating) else np.complex128
    )
    h_out_dtype = (
        h_arr.dtype if np.issubdtype(h_arr.dtype, np.complexfloating) else np.complex128
    )

    info: dict[str, float] = {
        "gain": float(g),
        "theta_rad": float(theta),
        "dphi_rad": float(dphi),
        "tau_samples": float(tau),
        "clip_ratio": float(c_ratio),
    }
    return (
        rx_imp.astype(rx_out_dtype, copy=False),
        h_imp.astype(h_out_dtype, copy=False),
        info,
    )


def apply_residual_cfo_sto(
    rx_grid: np.ndarray,
    h_true: np.ndarray,
    cfo_hz: float,
    sto_samples: float,
    *,
    scs_hz: float = 30e3,
    n_fft: int = DEFAULT_N_FFT,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply residual CFO and STO linear phase ramps to ``(rx_grid, h_true)``.

    Parameters
    ----------
    rx_grid : np.ndarray
        Complex received SSB grid of shape ``(240, 4)`` or ``(K, 240, 4)``.
    h_true : np.ndarray
        Complex true SSB channel grid matching ``rx_grid.shape``.
    cfo_hz : float
        Residual carrier frequency offset in Hz.
    sto_samples : float
        Residual symbol timing offset in samples (at ``n_fft``).
    scs_hz : float, default 30e3
        Subcarrier spacing in Hz (normal CP OFDM symbol duration
        ``t_sym = 1e-3 / (14.0 * (scs_hz / 15e3))``).
    n_fft : int, default 1024
        OFDM FFT size (must be ``>= 240``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(rx_imp, h_imp)`` with preserved SNR and input complex dtypes.
    """
    rx_arr = np.asarray(rx_grid)
    h_arr = np.asarray(h_true)
    _validate_grid_shape(rx_arr, "rx_grid")
    _validate_grid_shape(h_arr, "h_true")
    if rx_arr.shape != h_arr.shape:
        raise ValueError(
            f"rx_grid shape {rx_arr.shape} must match h_true shape {h_arr.shape}"
        )

    cfo_val = float(cfo_hz)
    sto_val = float(sto_samples)
    scs_val = float(scs_hz)
    n_fft_int = int(n_fft)
    if not math.isfinite(cfo_val):
        raise ValueError(f"cfo_hz must be finite, got {cfo_hz}")
    if not math.isfinite(sto_val):
        raise ValueError(f"sto_samples must be finite, got {sto_samples}")
    if not math.isfinite(scs_val) or scs_val <= 0.0:
        raise ValueError(f"scs_hz must be positive and finite, got {scs_hz}")
    if n_fft_int < SSB_NUM_SUBCARRIERS:
        raise ValueError(
            f"n_fft must be >= {SSB_NUM_SUBCARRIERS}, got {n_fft_int}"
        )

    t_sym = 1e-3 / (14.0 * (scs_val / 15e3))
    k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
    dphi_cfo = 2.0 * np.pi * cfo_val * t_sym
    omega_sto = -2.0 * np.pi * sto_val / float(n_fft_int)
    phase = dphi_cfo * l + omega_sto * k
    factor = np.exp(1j * phase)

    factor_bcast = factor[None, :, :] if rx_arr.ndim == 3 else factor

    rx_imp = rx_arr.astype(np.complex128, copy=False) * factor_bcast
    h_imp = h_arr.astype(np.complex128, copy=False) * factor_bcast

    rx_out_dtype = (
        rx_arr.dtype if np.issubdtype(rx_arr.dtype, np.complexfloating) else np.complex128
    )
    h_out_dtype = (
        h_arr.dtype if np.issubdtype(h_arr.dtype, np.complexfloating) else np.complex128
    )
    return (
        rx_imp.astype(rx_out_dtype, copy=False),
        h_imp.astype(h_out_dtype, copy=False),
    )


def build_dump_like_samples(
    clean_samples: Sequence[RealizationSample] | Sequence[Mapping[str, Any]],
    seed: int = 20261205,
) -> list[Any]:
    """Deterministically build a Dump-Like evaluation set from clean SSB samples.

    Applies :func:`apply_dump_aware_impairments` with ``mode="test_dump_like"``
    to each sample in order using ``np.random.default_rng(seed)``, scales
    ``nv_true`` (and ``nv_est`` if present and not ``None``) by ``gain ** 2`` so
    Oracle/Practical LMMSE noise variance remains physically consistent, and
    preserves all remaining metadata fields without mutating ``clean_samples``.

    Supports both :class:`src.data.channel.RealizationSample` objects and
    dictionary/mapping sample records (e.g., from HDF5 evaluation loaders).
    """
    rng = np.random.default_rng(int(seed))
    out_samples: list[Any] = []

    for sample in clean_samples:
        if isinstance(sample, RealizationSample):
            rx_imp, h_imp, info = apply_dump_aware_impairments(
                sample.rx,
                sample.h_true,
                rng=rng,
                mode="test_dump_like",
            )
            gain_sq = info["gain"] ** 2
            new_sample = copy.copy(sample)
            new_sample.rx = rx_imp
            new_sample.h_true = h_imp
            if isinstance(sample.tx_grid, np.ndarray):
                new_sample.tx_grid = sample.tx_grid.copy()
            new_sample.nv_true = float(sample.nv_true) * gain_sq
            if hasattr(sample, "nv_est") and getattr(sample, "nv_est") is not None:
                setattr(new_sample, "nv_est", float(getattr(sample, "nv_est")) * gain_sq)
            out_samples.append(new_sample)
        elif isinstance(sample, Mapping):
            rx_arr = np.asarray(sample["rx"])
            h_arr = np.asarray(sample["h_true"])
            rx_imp, h_imp, info = apply_dump_aware_impairments(
                rx_arr,
                h_arr,
                rng=rng,
                mode="test_dump_like",
            )
            gain_sq = info["gain"] ** 2
            new_dict = dict(sample)
            new_dict["rx"] = rx_imp
            new_dict["h_true"] = h_imp

            if "rx_bursts" in sample and sample["rx_bursts"] is not None:
                rx_bursts_arr = np.asarray(sample["rx_bursts"])
                rx_b_imp, _, _ = apply_dump_aware_impairments(
                    rx_bursts_arr,
                    rx_bursts_arr,
                    rng=np.random.default_rng(0),
                    mode="test_dump_like",
                    gain=info["gain"],
                    theta_rad=info["theta_rad"],
                    dphi_rad=info["dphi_rad"],
                    tau_samples=info["tau_samples"],
                    clip_ratio=info["clip_ratio"],
                )
                new_dict["rx_bursts"] = rx_b_imp

            if "nv_true" in sample and sample["nv_true"] is not None:
                new_dict["nv_true"] = float(sample["nv_true"]) * gain_sq
            if "nv_est" in sample and sample["nv_est"] is not None:
                new_dict["nv_est"] = float(sample["nv_est"]) * gain_sq
            if isinstance(sample.get("tx_grid"), np.ndarray):
                new_dict["tx_grid"] = sample["tx_grid"].copy()
            if isinstance(sample.get("payload_bits"), np.ndarray):
                new_dict["payload_bits"] = sample["payload_bits"].copy()
            out_samples.append(new_dict)
        else:
            raise TypeError(
                f"Expected RealizationSample or Mapping, got {type(sample).__name__}"
            )

    return out_samples


def apply_dump_aware_v2(
    rx_grid: np.ndarray,
    h_true: np.ndarray,
    rng: np.random.Generator,
    mode: str = "train_v2",
    *,
    pci: Optional[int] = None,
    pss_epre_scale: Optional[float] = None,
    gain: Optional[float] = None,
    theta_rad: Optional[float] = None,
    dphi_rad: Optional[float] = None,
    tau_samples: Optional[float] = None,
    clip_ratio: Optional[float] = None,
    n_fft: int = DEFAULT_N_FFT,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Inject NRdump-calibrated RF v2 impairments into a clean ``(rx_grid, h_true)`` pair.

    In addition to linear RF gain/phase/CFO/STO and optional time-domain ADC
    clipping, models TX PSS EPRE boost (3GPP TS 38.213 Sec. 4.1) strictly on
    the signal component of ``rx_grid`` when ``pci`` is provided, without
    amplifying AWGN or altering ``h_true``.
    """
    rx_arr = np.asarray(rx_grid)
    h_arr = np.asarray(h_true)
    _validate_grid_shape(rx_arr, "rx_grid")
    _validate_grid_shape(h_arr, "h_true")
    if rx_arr.shape != h_arr.shape:
        raise ValueError(
            f"rx_grid shape {rx_arr.shape} must match h_true shape {h_arr.shape}"
        )

    n_fft_int = int(n_fft)
    if n_fft_int < SSB_NUM_SUBCARRIERS:
        raise ValueError(
            f"n_fft must be >= {SSB_NUM_SUBCARRIERS}, got {n_fft_int}"
        )

    if mode == "train_v2":
        u_pss = rng.random()
        if u_pss < 0.25:
            beta_s = 1.0
        elif u_pss < 0.75:
            beta_s = float(np.clip(rng.normal(math.sqrt(2.0), 0.08), 1.10, 1.80))
        else:
            beta_s = float(rng.uniform(1.00, 1.80))

        if rng.random() < 0.85:
            dphi_s = float(rng.uniform(-math.radians(20.0), math.radians(20.0)))
        else:
            dphi_s = float(rng.uniform(-math.radians(45.0), math.radians(45.0)))

        if rng.random() < 0.85:
            tau_s = float(rng.uniform(-6.0, 6.0))
        else:
            tau_s = float(rng.uniform(-10.0, 10.0))

        theta_s = float(rng.uniform(-math.pi, math.pi))
        g_s = _sample_log_uniform(rng, 0.15, 5.0)
        clip_s = _sample_log_uniform(rng, 5e-4, 4.5e-2) if rng.random() < 0.30 else 0.0
    elif mode == "test_calibrated":
        beta_s = float(np.clip(rng.normal(math.sqrt(2.0), 0.08), 1.05, 1.80))
        dphi_s = float(rng.uniform(-math.radians(16.0), math.radians(16.0)))
        tau_s = float(rng.uniform(-4.0, 6.0))
        theta_s = float(rng.uniform(-math.pi, math.pi))
        g_s = _sample_log_uniform(rng, 0.20, 2.80)
        clip_s = _sample_log_uniform(rng, 5e-4, 4.5e-2) if rng.random() < 0.30 else 0.0
    else:
        raise ValueError(
            f"Unsupported mode {mode!r}. Expected one of {VALID_V2_MODES}."
        )

    beta = float(beta_s if pss_epre_scale is None else pss_epre_scale)
    g = float(g_s if gain is None else gain)
    theta = float(theta_s if theta_rad is None else theta_rad)
    dphi = float(dphi_s if dphi_rad is None else dphi_rad)
    tau = float(tau_s if tau_samples is None else tau_samples)
    c_ratio = float(clip_s if clip_ratio is None else clip_ratio)

    if beta <= 0.0 or not math.isfinite(beta):
        raise ValueError(
            f"pss_epre_scale must be positive and finite, got {beta}"
        )
    if g <= 0.0 or not math.isfinite(g):
        raise ValueError(f"gain must be positive and finite, got {g}")

    rx_work = rx_arr.astype(np.complex128, copy=True)
    h_work = h_arr.astype(np.complex128, copy=False)

    if beta != 1.0:
        if pci is not None:
            x_pss = pss_sequence(int(pci) % 3).astype(np.complex128)
            rx_work[..., PSS_SC_START:PSS_SC_END, 0] = (
                rx_work[..., PSS_SC_START:PSS_SC_END, 0]
                + (beta - 1.0) * h_work[..., PSS_SC_START:PSS_SC_END, 0] * x_pss
            )
        else:
            rx_work[..., PSS_SC_START:PSS_SC_END, 0] *= beta

    k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
    phase = theta + dphi * l - 2.0 * math.pi * tau * k / float(n_fft_int)
    factor = g * np.exp(1j * phase)

    factor_bcast = factor[None, :, :] if rx_arr.ndim == 3 else factor

    h_imp = h_work * factor_bcast
    rx_imp = rx_work * factor_bcast

    if c_ratio > 0.0:
        rx_imp = adc_clip_grid(rx_imp, c_ratio, n_fft=n_fft_int)

    rx_out_dtype = (
        rx_arr.dtype if np.issubdtype(rx_arr.dtype, np.complexfloating) else np.complex128
    )
    h_out_dtype = (
        h_arr.dtype if np.issubdtype(h_arr.dtype, np.complexfloating) else np.complex128
    )

    info: dict[str, float] = {
        "pss_epre_scale": float(beta),
        "gain": float(g),
        "theta_rad": float(theta),
        "dphi_rad": float(dphi),
        "tau_samples": float(tau),
        "clip_ratio": float(c_ratio),
    }
    return (
        rx_imp.astype(rx_out_dtype, copy=False),
        h_imp.astype(h_out_dtype, copy=False),
        info,
    )


def build_calibrated_dump_like_samples(
    samples: Sequence[RealizationSample] | Sequence[Mapping[str, Any]],
    seed: int = 20261209,
    n_fft: int = DEFAULT_N_FFT,
) -> tuple[list[Any], list[dict[str, float]]]:
    """Deterministically build an NRdump-calibrated v2 evaluation set from clean samples.

    Applies :func:`apply_dump_aware_v2` with ``mode="test_calibrated"`` to each
    sample using ``np.random.default_rng(seed)``, scales ``nv_true`` (and
    ``nv_est`` if present) by ``gain ** 2``, preserves all remaining metadata
    fields without mutating ``samples``, and returns
    ``(impaired_samples, impairment_records)``.

    Supports both :class:`src.data.channel.RealizationSample` objects and
    dictionary/mapping sample records (e.g., from HDF5 evaluation loaders).
    """
    rng = np.random.default_rng(int(seed))
    impaired_samples: list[Any] = []
    impairment_records: list[dict[str, float]] = []

    for sample in samples:
        if isinstance(sample, RealizationSample):
            rx_imp, h_imp, info = apply_dump_aware_v2(
                sample.rx,
                sample.h_true,
                rng=rng,
                mode="test_calibrated",
                pci=sample.params.pci,
                n_fft=n_fft,
            )
            gain_sq = info["gain"] ** 2
            new_sample = copy.copy(sample)
            new_sample.rx = rx_imp
            new_sample.h_true = h_imp
            new_sample.params = copy.deepcopy(sample.params)
            if isinstance(sample.tx_grid, np.ndarray):
                new_sample.tx_grid = sample.tx_grid.copy()
            new_sample.nv_true = float(sample.nv_true) * gain_sq
            if hasattr(sample, "nv_est") and getattr(sample, "nv_est") is not None:
                setattr(new_sample, "nv_est", float(getattr(sample, "nv_est")) * gain_sq)
            impaired_samples.append(new_sample)
            impairment_records.append(info)
        elif isinstance(sample, Mapping):
            rx_arr = np.asarray(sample["rx"])
            h_arr = np.asarray(sample["h_true"])
            pci_val = (
                int(sample["pci"])
                if ("pci" in sample and sample["pci"] is not None)
                else None
            )
            rx_imp, h_imp, info = apply_dump_aware_v2(
                rx_arr,
                h_arr,
                rng=rng,
                mode="test_calibrated",
                pci=pci_val,
                n_fft=n_fft,
            )
            gain_sq = info["gain"] ** 2
            new_dict = dict(sample)
            new_dict["rx"] = rx_imp
            new_dict["h_true"] = h_imp

            if "rx_bursts" in sample and sample["rx_bursts"] is not None:
                rx_bursts_arr = np.asarray(sample["rx_bursts"])
                h_for_bursts = h_arr if h_arr.shape == rx_bursts_arr.shape else rx_bursts_arr
                pci_for_bursts = pci_val if h_arr.shape == rx_bursts_arr.shape else None
                rx_b_imp, _, _ = apply_dump_aware_v2(
                    rx_bursts_arr,
                    h_for_bursts,
                    rng=np.random.default_rng(0),
                    mode="test_calibrated",
                    pci=pci_for_bursts,
                    pss_epre_scale=info["pss_epre_scale"],
                    gain=info["gain"],
                    theta_rad=info["theta_rad"],
                    dphi_rad=info["dphi_rad"],
                    tau_samples=info["tau_samples"],
                    clip_ratio=info["clip_ratio"],
                    n_fft=n_fft,
                )
                new_dict["rx_bursts"] = rx_b_imp

            if "nv_true" in sample and sample["nv_true"] is not None:
                new_dict["nv_true"] = float(sample["nv_true"]) * gain_sq
            if "nv_est" in sample and sample["nv_est"] is not None:
                new_dict["nv_est"] = float(sample["nv_est"]) * gain_sq
            if isinstance(sample.get("tx_grid"), np.ndarray):
                new_dict["tx_grid"] = sample["tx_grid"].copy()
            if isinstance(sample.get("payload_bits"), np.ndarray):
                new_dict["payload_bits"] = sample["payload_bits"].copy()
            impaired_samples.append(new_dict)
            impairment_records.append(info)
        else:
            raise TypeError(
                f"Expected RealizationSample or Mapping, got {type(sample).__name__}"
            )

    return impaired_samples, impairment_records


__all__ = [
    "DEFAULT_N_FFT",
    "DUMP_LIKE_DPHI_CHOICES",
    "PSS_SC_END",
    "PSS_SC_START",
    "VALID_IMPAIRMENT_MODES",
    "VALID_V2_MODES",
    "adc_clip_grid",
    "apply_dump_aware_impairments",
    "apply_dump_aware_v2",
    "apply_residual_cfo_sto",
    "build_calibrated_dump_like_samples",
    "build_dump_like_samples",
]
