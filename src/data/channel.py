"""Generalized 3GPP TR 38.901 multi-burst SSB channel generator using Sionna 2.2.

Generates continuous time-evolving frequency-domain SSB channels ``h_true`` of shape
``[K, 240, 4]`` across ``K`` SSB bursts separated by ``t_ssb_ms`` (e.g., 5/10/20 ms)
so ``single_ssb`` and ``multi_burst`` experiments share identical channel realizations.

This module is intentionally self-contained and does not depend on ``src.standard``.
Callers may pass a custom TX SSB grid of shape ``[240, 4]`` (or ``[K, 240, 4]``), or
rely on the built-in unit-power QPSK/BPSK test grid generator.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import sionna.phy
import torch
from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies, tr38901

SPEED_OF_LIGHT_MPS: float = 299_792_458.0

SUPPORTED_CHANNEL_MODELS: Tuple[str, ...] = (
    "TDL-A",
    "TDL-B",
    "TDL-C",
    "TDL-D",
    "TDL-E",
    "CDL-A",
    "CDL-B",
    "CDL-C",
    "CDL-D",
    "CDL-E",
)


def doppler_hz_to_speed_mps(
    doppler_hz: float,
    carrier_frequency_hz: float = 3.5e9,
) -> float:
    """Convert maximum Doppler shift (Hz) to UE speed (m/s)."""
    if doppler_hz < 0.0:
        raise ValueError(f"doppler_hz must be non-negative, got {doppler_hz}")
    if carrier_frequency_hz <= 0.0:
        raise ValueError(
            f"carrier_frequency_hz must be positive, got {carrier_frequency_hz}"
        )
    return float(doppler_hz) * SPEED_OF_LIGHT_MPS / float(carrier_frequency_hz)


def quantize_doppler_adaptive(doppler_hz: float) -> float:
    """Quantize Doppler shift into adaptive bins preserving low-speed resolution."""
    d = float(doppler_hz)
    if d <= 0.0:
        return 0.0
    if d <= 30.0:
        return float(round(d / 1.0) * 1.0)
    if d <= 100.0:
        return float(round(d / 2.0) * 2.0)
    return float(round(d / 5.0) * 5.0)


def _validate_mixture_tiers(
    raw: Optional[Sequence[Sequence[float]]],
    name: str,
    *,
    strictly_positive_lo: bool = False,
    non_negative_lo: bool = False,
) -> Optional[Tuple[Tuple[float, float, float], ...]]:
    """Validate and normalize mixture strata ``(lo, hi, weight)``."""
    if raw is None:
        return None
    tiers: List[Tuple[float, float, float]] = []
    weight_sum = 0.0
    for tier in raw:
        if len(tier) != 3:
            raise ValueError(
                f"Each {name} tier must have length 3 (lo, hi, weight), got {tier}"
            )
        lo, hi, weight = float(tier[0]), float(tier[1]), float(tier[2])
        if strictly_positive_lo and lo <= 0.0:
            raise ValueError(f"{name} tier lo must be > 0, got {(lo, hi, weight)}")
        if non_negative_lo and lo < 0.0:
            raise ValueError(f"{name} tier lo must be >= 0, got {(lo, hi, weight)}")
        if lo > hi:
            raise ValueError(f"{name} tier has lo > hi: {(lo, hi, weight)}")
        if weight <= 0.0:
            raise ValueError(f"{name} tier weight must be > 0, got {(lo, hi, weight)}")
        weight_sum += weight
        tiers.append((lo, hi, weight))
    if not tiers:
        raise ValueError(f"{name} must be non-empty when provided.")
    if not math.isclose(weight_sum, 1.0, abs_tol=1e-6):
        raise ValueError(f"{name} weights must sum to 1.0, got {weight_sum}")
    return tuple(tiers)


def _sample_mixture(
    rng: np.random.Generator,
    mixture: Tuple[Tuple[float, float, float], ...],
    *,
    log_uniform: bool = False,
) -> float:
    """Sample a scalar from a weighted mixture of uniform or log-uniform tiers."""
    weights = np.asarray([t[2] for t in mixture], dtype=np.float64)
    weights = weights / np.sum(weights)
    tier_idx = int(rng.choice(len(mixture), p=weights))
    lo, hi, _ = mixture[tier_idx]
    if log_uniform:
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    return float(rng.uniform(lo, hi))


def generate_default_tx_grid(
    num_subcarriers: int = 240,
    num_symbols: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a self-contained unit-power QPSK/BPSK test SSB grid ``[240, 4]``.

    Symbol 0 uses BPSK (mimicking PSS), symbol 2 uses BPSK/QPSK, and all symbols
    are normalized to unit average RE power (``mean(|x|^2) == 1.0``).
    """
    gen = rng if rng is not None else np.random.default_rng()
    grid = np.empty((num_subcarriers, num_symbols), dtype=np.complex64)

    # Symbol 0: BPSK (+1 / -1)
    bpsk_0 = gen.choice(np.array([-1.0, 1.0], dtype=np.float32), size=num_subcarriers)
    grid[:, 0] = bpsk_0.astype(np.complex64)

    # Remaining symbols: unit-power QPSK ((±1 ± 1j) / sqrt(2))
    scale = np.float32(1.0 / math.sqrt(2.0))
    for sym_idx in range(1, num_symbols):
        re = gen.choice(np.array([-1.0, 1.0], dtype=np.float32), size=num_subcarriers)
        im = gen.choice(np.array([-1.0, 1.0], dtype=np.float32), size=num_subcarriers)
        grid[:, sym_idx] = (re + 1j * im) * scale

    return grid


@dataclass
class ChannelConfig:
    """Configuration for generalized 3GPP TR 38.901 multi-burst SSB channels."""

    carrier_frequency_hz: float = 3.5e9
    subcarrier_spacing_hz: float = 30e3
    num_ssb_subcarriers: int = 240
    num_ssb_symbols: int = 4
    symbols_per_ms: float = 28.0
    num_bursts: int = 2
    t_ssb_ms: float = 20.0
    models: Tuple[str, ...] = SUPPORTED_CHANNEL_MODELS
    snr_db_range: Tuple[float, float] = (-15.0, 25.0)
    delay_spread_ns_range: Tuple[float, float] = (30.0, 1000.0)
    delay_spread_mixture_ns: Optional[Tuple[Tuple[float, float, float], ...]] = None
    doppler_hz_range: Tuple[float, float] = (0.0, 100.0)
    doppler_strata_hz: Optional[Tuple[Tuple[float, float], ...]] = None
    doppler_mixture_hz: Optional[Tuple[Tuple[float, float, float], ...]] = None
    snr_mixture_db: Optional[Tuple[Tuple[float, float, float], ...]] = None
    pci_range: Tuple[int, int] = (0, 1007)
    ssb_index_range: Tuple[int, int] = (0, 7)
    normalize_channel: bool = True
    rf_impairments: bool = False
    sto_ns_range: Tuple[float, float] = (-200.0, 200.0)
    cfo_hz_range: Tuple[float, float] = (-300.0, 300.0)
    rx_gain_db_range: Tuple[float, float] = (-6.0, 6.0)
    adc_clipping_enabled: bool = True
    adc_clip_sigma: float = 4.0
    residual_cfo_hz_range: Optional[Tuple[float, float]] = None
    residual_sto_samples_range: Optional[Tuple[float, float]] = None
    n_fft: int = 1024
    device: str = "cpu"
    seed: int = 42

    def __post_init__(self) -> None:
        self.models = tuple(self.models)
        if not self.models:
            raise ValueError("models must contain at least one TDL/CDL model name.")
        invalid = [m for m in self.models if m not in SUPPORTED_CHANNEL_MODELS]
        if invalid:
            raise ValueError(
                f"Unsupported channel models: {invalid}. "
                f"Supported: {SUPPORTED_CHANNEL_MODELS}"
            )
        if self.num_bursts < 1:
            raise ValueError(f"num_bursts must be >= 1, got {self.num_bursts}")
        if self.t_ssb_ms <= 0.0:
            raise ValueError(f"t_ssb_ms must be > 0, got {self.t_ssb_ms}")
        if self.num_ssb_subcarriers != 240 or self.num_ssb_symbols != 4:
            raise ValueError(
                "3GPP SSB grid dimensions must be 240 subcarriers x 4 symbols; "
                f"got ({self.num_ssb_subcarriers}, {self.num_ssb_symbols})."
            )
        if self.snr_db_range[0] > self.snr_db_range[1]:
            raise ValueError(f"Invalid snr_db_range: {self.snr_db_range}")
        if (
            self.delay_spread_ns_range[0] <= 0.0
            or self.delay_spread_ns_range[0] > self.delay_spread_ns_range[1]
        ):
            raise ValueError(
                f"Invalid delay_spread_ns_range: {self.delay_spread_ns_range}"
            )
        if (
            self.doppler_hz_range[0] < 0.0
            or self.doppler_hz_range[0] > self.doppler_hz_range[1]
        ):
            raise ValueError(f"Invalid doppler_hz_range: {self.doppler_hz_range}")
        if (
            self.pci_range[0] < 0
            or self.pci_range[1] > 1007
            or self.pci_range[0] > self.pci_range[1]
        ):
            raise ValueError(f"Invalid pci_range (must be within 0..1007): {self.pci_range}")
        if (
            self.ssb_index_range[0] < 0
            or self.ssb_index_range[1] > 7
            or self.ssb_index_range[0] > self.ssb_index_range[1]
        ):
            raise ValueError(
                f"Invalid ssb_index_range (must be within 0..7): {self.ssb_index_range}"
            )
        if self.adc_clip_sigma <= 0.0:
            raise ValueError(f"adc_clip_sigma must be > 0, got {self.adc_clip_sigma}")

        self.snr_db_range = (float(self.snr_db_range[0]), float(self.snr_db_range[1]))
        self.delay_spread_ns_range = (
            float(self.delay_spread_ns_range[0]),
            float(self.delay_spread_ns_range[1]),
        )
        self.doppler_hz_range = (
            float(self.doppler_hz_range[0]),
            float(self.doppler_hz_range[1]),
        )
        if self.doppler_strata_hz is not None:
            strata_norm: List[Tuple[float, float]] = []
            for stratum in self.doppler_strata_hz:
                if len(stratum) != 2:
                    raise ValueError(
                        f"Each doppler stratum must have length 2, got {stratum}"
                    )
                lo, hi = float(stratum[0]), float(stratum[1])
                if lo < 0.0 or lo > hi:
                    raise ValueError(f"Invalid doppler stratum: {(lo, hi)}")
                strata_norm.append((lo, hi))
            if not strata_norm:
                raise ValueError("doppler_strata_hz must be non-empty when provided.")
            self.doppler_strata_hz = tuple(strata_norm)
        self.pci_range = (int(self.pci_range[0]), int(self.pci_range[1]))
        self.ssb_index_range = (
            int(self.ssb_index_range[0]),
            int(self.ssb_index_range[1]),
        )
        self.sto_ns_range = (float(self.sto_ns_range[0]), float(self.sto_ns_range[1]))
        self.cfo_hz_range = (float(self.cfo_hz_range[0]), float(self.cfo_hz_range[1]))
        self.rx_gain_db_range = (
            float(self.rx_gain_db_range[0]),
            float(self.rx_gain_db_range[1]),
        )
        self.delay_spread_mixture_ns = _validate_mixture_tiers(
            self.delay_spread_mixture_ns,
            "delay_spread_mixture_ns",
            strictly_positive_lo=True,
        )
        self.doppler_mixture_hz = _validate_mixture_tiers(
            self.doppler_mixture_hz,
            "doppler_mixture_hz",
            non_negative_lo=True,
        )
        self.snr_mixture_db = _validate_mixture_tiers(
            self.snr_mixture_db,
            "snr_mixture_db",
        )
        if self.residual_cfo_hz_range is not None:
            if len(self.residual_cfo_hz_range) != 2 or self.residual_cfo_hz_range[0] > self.residual_cfo_hz_range[1]:
                raise ValueError(
                    f"Invalid residual_cfo_hz_range: {self.residual_cfo_hz_range}"
                )
            self.residual_cfo_hz_range = (
                float(self.residual_cfo_hz_range[0]),
                float(self.residual_cfo_hz_range[1]),
            )
        if self.residual_sto_samples_range is not None:
            if len(self.residual_sto_samples_range) != 2 or self.residual_sto_samples_range[0] > self.residual_sto_samples_range[1]:
                raise ValueError(
                    f"Invalid residual_sto_samples_range: {self.residual_sto_samples_range}"
                )
            self.residual_sto_samples_range = (
                float(self.residual_sto_samples_range[0]),
                float(self.residual_sto_samples_range[1]),
            )
        self.n_fft = int(self.n_fft)
        if self.n_fft < self.num_ssb_subcarriers:
            raise ValueError(
                f"n_fft must be >= {self.num_ssb_subcarriers}, got {self.n_fft}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChannelConfig":
        """Build a ``ChannelConfig`` from either nested JSON config or flat dict."""
        multi_burst = data.get("multi_burst", {})
        channel = data.get("channel", {})
        rf_raw = data.get("rf_impairments", False)

        if isinstance(rf_raw, Mapping):
            rf_enabled = bool(rf_raw.get("enabled", False))
            sto_ns_range = tuple(rf_raw.get("sto_ns_range", (-200.0, 200.0)))
            cfo_hz_range = tuple(rf_raw.get("cfo_hz_range", (-300.0, 300.0)))
            rx_gain_db_range = tuple(rf_raw.get("rx_gain_db_range", (-6.0, 6.0)))
            adc_clipping_enabled = bool(rf_raw.get("adc_clipping_enabled", True))
            adc_clip_sigma = float(rf_raw.get("adc_clip_sigma", 4.0))
        else:
            rf_enabled = bool(rf_raw)
            sto_ns_range = tuple(data.get("sto_ns_range", (-200.0, 200.0)))
            cfo_hz_range = tuple(data.get("cfo_hz_range", (-300.0, 300.0)))
            rx_gain_db_range = tuple(data.get("rx_gain_db_range", (-6.0, 6.0)))
            adc_clipping_enabled = bool(data.get("adc_clipping_enabled", True))
            adc_clip_sigma = float(data.get("adc_clip_sigma", 4.0))

        raw_strata = channel.get(
            "doppler_strata_hz", data.get("doppler_strata_hz", None)
        )
        doppler_strata_hz = (
            tuple((float(s[0]), float(s[1])) for s in raw_strata)
            if raw_strata is not None
            else None
        )
        raw_ds_mix = channel.get(
            "delay_spread_mixture_ns", data.get("delay_spread_mixture_ns", None)
        )
        delay_spread_mixture_ns = (
            tuple((float(s[0]), float(s[1]), float(s[2])) for s in raw_ds_mix)
            if raw_ds_mix is not None
            else None
        )
        raw_dop_mix = channel.get(
            "doppler_mixture_hz", data.get("doppler_mixture_hz", None)
        )
        doppler_mixture_hz = (
            tuple((float(s[0]), float(s[1]), float(s[2])) for s in raw_dop_mix)
            if raw_dop_mix is not None
            else None
        )
        raw_snr_mix = channel.get(
            "snr_mixture_db", data.get("snr_mixture_db", None)
        )
        snr_mixture_db = (
            tuple((float(s[0]), float(s[1]), float(s[2])) for s in raw_snr_mix)
            if raw_snr_mix is not None
            else None
        )
        residual_rf = data.get("residual_rf", {})
        if not isinstance(residual_rf, Mapping):
            residual_rf = {}
        raw_res_cfo = residual_rf.get(
            "cfo_hz_range", data.get("residual_cfo_hz_range", None)
        )
        residual_cfo_hz_range = (
            (float(raw_res_cfo[0]), float(raw_res_cfo[1]))
            if raw_res_cfo is not None
            else None
        )
        raw_res_sto = residual_rf.get(
            "sto_samples_range", data.get("residual_sto_samples_range", None)
        )
        residual_sto_samples_range = (
            (float(raw_res_sto[0]), float(raw_res_sto[1]))
            if raw_res_sto is not None
            else None
        )
        n_fft = int(residual_rf.get("n_fft", data.get("n_fft", 1024)))

        return cls(
            carrier_frequency_hz=float(data.get("carrier_frequency_hz", 3.5e9)),
            subcarrier_spacing_hz=float(data.get("subcarrier_spacing_hz", 30e3)),
            num_ssb_subcarriers=int(data.get("num_ssb_subcarriers", 240)),
            num_ssb_symbols=int(data.get("num_ssb_symbols", 4)),
            symbols_per_ms=float(data.get("symbols_per_ms", 28.0)),
            num_bursts=int(
                multi_burst.get("num_bursts", data.get("num_bursts", 2))
            ),
            t_ssb_ms=float(
                multi_burst.get("t_ssb_ms", data.get("t_ssb_ms", 20.0))
            ),
            models=tuple(
                channel.get("models", data.get("models", SUPPORTED_CHANNEL_MODELS))
            ),
            snr_db_range=tuple(
                channel.get("snr_db_range", data.get("snr_db_range", (-15.0, 25.0)))
            ),
            delay_spread_ns_range=tuple(
                channel.get(
                    "delay_spread_ns_range",
                    data.get("delay_spread_ns_range", (30.0, 1000.0)),
                )
            ),
            delay_spread_mixture_ns=delay_spread_mixture_ns,
            doppler_hz_range=tuple(
                channel.get(
                    "doppler_hz_range", data.get("doppler_hz_range", (0.0, 100.0))
                )
            ),
            doppler_strata_hz=doppler_strata_hz,
            doppler_mixture_hz=doppler_mixture_hz,
            snr_mixture_db=snr_mixture_db,
            pci_range=tuple(
                channel.get("pci_range", data.get("pci_range", (0, 1007)))
            ),
            ssb_index_range=tuple(
                channel.get("ssb_index_range", data.get("ssb_index_range", (0, 7)))
            ),
            normalize_channel=bool(
                channel.get("normalize_channel", data.get("normalize_channel", True))
            ),
            rf_impairments=rf_enabled,
            sto_ns_range=sto_ns_range,
            cfo_hz_range=cfo_hz_range,
            rx_gain_db_range=rx_gain_db_range,
            adc_clipping_enabled=adc_clipping_enabled,
            adc_clip_sigma=adc_clip_sigma,
            residual_cfo_hz_range=residual_cfo_hz_range,
            residual_sto_samples_range=residual_sto_samples_range,
            n_fft=n_fft,
            device=str(channel.get("device", data.get("device", "cpu"))),
            seed=int(data.get("seed", 42)),
        )

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ChannelConfig":
        """Load ``ChannelConfig`` from a JSON file."""
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)


@dataclass(frozen=True)
class RealizationParams:
    """Sampled physical and RF parameters for a single channel realization."""

    realization_id: int
    channel_model: str
    snr_db: float
    delay_spread_ns: float
    doppler_hz: float
    ue_speed_mps: float
    pci: int
    ssb_index: int
    sto_ns: float = 0.0
    cfo_hz: float = 0.0
    rx_gain_db: float = 0.0
    sto_samples: float = 0.0


@dataclass
class RealizationSample:
    """Generated multi-burst SSB realization containing RX, true channel, and metadata."""

    rx: np.ndarray  # complex64, [K, 240, 4]
    h_true: np.ndarray  # complex64, [K, 240, 4]
    tx_grid: np.ndarray  # complex64, [240, 4] or [K, 240, 4]
    nv_true: float
    params: RealizationParams


class SionnaSSBChannelGenerator:
    """Generalized 3GPP TDL/CDL multi-burst SSB channel generator using Sionna 2.2."""

    def __init__(
        self,
        config: Optional[ChannelConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.config = config if config is not None else ChannelConfig()
        self.seed = self.config.seed if seed is None else int(seed)
        self.rng = np.random.default_rng(self.seed)

        # Resolve device string for Sionna 2.2 (expects "cuda:0", not bare "cuda")
        raw_dev = str(self.config.device).strip().lower()
        if raw_dev == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif raw_dev == "cuda":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.config.device

        # Seed Sionna and torch RNGs for reproducible Sionna 2.2 channel realizations
        sionna.phy.config.seed = self.seed
        torch.manual_seed(self.seed)
        if torch.cuda.is_available() and self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(self.seed)

        self._freqs = subcarrier_frequencies(
            self.config.num_ssb_subcarriers,
            self.config.subcarrier_spacing_hz,
            device=self.device,
        )
        # SISO 1x1 antenna arrays for CDL downlink
        self._ut_array = tr38901.PanelArray(
            num_rows_per_panel=1,
            num_cols_per_panel=1,
            polarization="single",
            polarization_type="V",
            antenna_pattern="omni",
            carrier_frequency=self.config.carrier_frequency_hz,
            device=self.device,
        )
        self._bs_array = tr38901.PanelArray(
            num_rows_per_panel=1,
            num_cols_per_panel=1,
            polarization="single",
            polarization_type="V",
            antenna_pattern="38.901",
            carrier_frequency=self.config.carrier_frequency_hz,
            device=self.device,
        )

        self._burst_symbol_indices, self._total_time_steps = (
            self._compute_burst_symbol_indices()
        )
        self._burst_symbol_indices_tensor = torch.as_tensor(
            self._burst_symbol_indices, dtype=torch.long, device=self.device
        )

    def _compute_burst_symbol_indices(self) -> Tuple[np.ndarray, int]:
        """Return continuous OFDM symbol indices for K bursts and total time steps."""
        cfg = self.config
        stride_sym = int(round(cfg.t_ssb_ms * cfg.symbols_per_ms))
        if stride_sym < cfg.num_ssb_symbols:
            raise ValueError(
                f"Burst stride ({stride_sym} symbols) must be >= {cfg.num_ssb_symbols}."
            )
        indices: List[int] = []
        for burst_idx in range(cfg.num_bursts):
            start = burst_idx * stride_sym
            indices.extend(range(start, start + cfg.num_ssb_symbols))
        total_steps = (cfg.num_bursts - 1) * stride_sym + cfg.num_ssb_symbols
        return np.asarray(indices, dtype=np.int64), int(total_steps)

    @property
    def burst_symbol_indices(self) -> np.ndarray:
        """1D array of length ``K * 4`` giving OFDM symbol index for each SSB symbol."""
        return self._burst_symbol_indices.copy()

    def sample_params(
        self,
        realization_id: int,
        channel_model_override: Optional[str] = None,
    ) -> RealizationParams:
        """Sample a generalized set of physical and optional RF parameters."""
        cfg = self.config
        if channel_model_override is not None:
            if channel_model_override not in SUPPORTED_CHANNEL_MODELS:
                raise ValueError(
                    f"Unsupported channel_model_override {channel_model_override!r}"
                )
            channel_model = str(channel_model_override)
        else:
            model_idx = int(self.rng.integers(0, len(cfg.models)))
            channel_model = cfg.models[model_idx]

        if cfg.snr_mixture_db is not None:
            snr_db = _sample_mixture(self.rng, cfg.snr_mixture_db, log_uniform=False)
        else:
            snr_db = float(self.rng.uniform(cfg.snr_db_range[0], cfg.snr_db_range[1]))

        if cfg.delay_spread_mixture_ns is not None:
            delay_spread_ns = _sample_mixture(
                self.rng, cfg.delay_spread_mixture_ns, log_uniform=True
            )
        else:
            # Log-uniform delay spread sampling
            log_ds_low = math.log(cfg.delay_spread_ns_range[0])
            log_ds_high = math.log(cfg.delay_spread_ns_range[1])
            delay_spread_ns = float(math.exp(self.rng.uniform(log_ds_low, log_ds_high)))

        if cfg.doppler_mixture_hz is not None:
            doppler_hz = _sample_mixture(
                self.rng, cfg.doppler_mixture_hz, log_uniform=False
            )
        elif cfg.doppler_strata_hz is not None:
            stratum_idx = int(self.rng.integers(0, len(cfg.doppler_strata_hz)))
            d_low, d_high = cfg.doppler_strata_hz[stratum_idx]
            doppler_hz = float(self.rng.uniform(d_low, d_high))
        else:
            doppler_hz = float(
                self.rng.uniform(cfg.doppler_hz_range[0], cfg.doppler_hz_range[1])
            )
        ue_speed_mps = doppler_hz_to_speed_mps(doppler_hz, cfg.carrier_frequency_hz)

        pci = int(self.rng.integers(cfg.pci_range[0], cfg.pci_range[1] + 1))
        ssb_index = int(
            self.rng.integers(cfg.ssb_index_range[0], cfg.ssb_index_range[1] + 1)
        )

        if cfg.rf_impairments:
            sto_ns = float(self.rng.uniform(cfg.sto_ns_range[0], cfg.sto_ns_range[1]))
            cfo_hz = float(self.rng.uniform(cfg.cfo_hz_range[0], cfg.cfo_hz_range[1]))
            rx_gain_db = float(
                self.rng.uniform(cfg.rx_gain_db_range[0], cfg.rx_gain_db_range[1])
            )
            sto_samples = 0.0
        else:
            sto_ns = 0.0
            rx_gain_db = 0.0
            cfo_hz = (
                float(
                    self.rng.uniform(
                        cfg.residual_cfo_hz_range[0], cfg.residual_cfo_hz_range[1]
                    )
                )
                if cfg.residual_cfo_hz_range is not None
                else 0.0
            )
            sto_samples = (
                float(
                    self.rng.uniform(
                        cfg.residual_sto_samples_range[0],
                        cfg.residual_sto_samples_range[1],
                    )
                )
                if cfg.residual_sto_samples_range is not None
                else 0.0
            )

        return RealizationParams(
            realization_id=int(realization_id),
            channel_model=channel_model,
            snr_db=snr_db,
            delay_spread_ns=delay_spread_ns,
            doppler_hz=doppler_hz,
            ue_speed_mps=ue_speed_mps,
            pci=pci,
            ssb_index=ssb_index,
            sto_ns=sto_ns,
            cfo_hz=cfo_hz,
            rx_gain_db=rx_gain_db,
            sto_samples=sto_samples,
        )

    def _build_sionna_channel(self, params: RealizationParams):
        """Instantiate a Sionna 2.2 SISO 1x1 TDL or CDL channel object."""
        cfg = self.config
        family, profile = params.channel_model.split("-", maxsplit=1)
        delay_spread_s = params.delay_spread_ns * 1e-9

        if family == "TDL":
            return tr38901.TDL(
                model=profile,
                delay_spread=delay_spread_s,
                carrier_frequency=cfg.carrier_frequency_hz,
                min_speed=params.ue_speed_mps,
                max_speed=params.ue_speed_mps,
                num_rx_ant=1,
                num_tx_ant=1,
                device=self.device,
            )
        if family == "CDL":
            return tr38901.CDL(
                model=profile,
                delay_spread=delay_spread_s,
                carrier_frequency=cfg.carrier_frequency_hz,
                ut_array=self._ut_array,
                bs_array=self._bs_array,
                direction="downlink",
                min_speed=params.ue_speed_mps,
                max_speed=params.ue_speed_mps,
                device=self.device,
            )
        raise ValueError(f"Unknown channel family '{family}' in {params.channel_model}")

    @torch.no_grad()
    def generate_channel(self, params: RealizationParams) -> np.ndarray:
        """Generate continuous time-evolving frequency-domain channel ``[K, 240, 4]``."""
        cfg = self.config
        ch = self._build_sionna_channel(params)
        sampling_frequency_hz = cfg.symbols_per_ms * 1000.0

        a, tau = ch(
            batch_size=1,
            num_time_steps=self._total_time_steps,
            sampling_frequency=sampling_frequency_hz,
        )
        # Slice only the K*4 SSB OFDM symbol timestamps before frequency-domain conversion
        a_bursts = a[..., self._burst_symbol_indices_tensor]
        h_freq = cir_to_ofdm_channel(
            self._freqs,
            a_bursts,
            tau,
            normalize=cfg.normalize_channel,
        )
        # h_freq shape: [1, 1, 1, 1, 1, K*4, 240] -> [K, 4, 240] -> [K, 240, 4]
        h_np = (
            h_freq.reshape(cfg.num_bursts, cfg.num_ssb_symbols, cfg.num_ssb_subcarriers)
            .permute(0, 2, 1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.complex64, copy=False)
        )
        return h_np

    def _apply_rf_impairments(
        self,
        h_clean: np.ndarray,
        tx_broadcast: np.ndarray,
        nv_base: float,
        params: RealizationParams,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Apply physical RF impairments consistently to ``h_true``, ``rx``, and ``nv_true``.

        - STO phase slope across subcarriers multiplies ``h_true`` (effective channel).
        - Inter-symbol CFO phase rotation across continuous burst timestamps multiplies ``h_true``.
        - Complex AWGN with variance ``nv_base`` is added to ``h_eff * tx``.
        - RX amplitude gain scales ``h_eff`` and ``rx`` by ``g`` and ``nv_true`` by ``g^2``.
        - Optional ADC clipping clamps I/Q of ``rx`` (signal + noise) only.
        """
        cfg = self.config
        n_sc = cfg.num_ssb_subcarriers
        k_bursts = cfg.num_bursts
        n_sym = cfg.num_ssb_symbols

        # 1. STO linear phase slope across subcarriers: exp(-j 2 pi (k - N/2) df * sto)
        sc_offsets = np.arange(n_sc, dtype=np.float64) - (n_sc / 2.0)
        sto_s = params.sto_ns * 1e-9
        sto_phase = np.exp(
            -1j * 2.0 * math.pi * sc_offsets * cfg.subcarrier_spacing_hz * sto_s
        ).astype(np.complex64)  # [240]

        # 2. Inter-symbol CFO phase rotation across continuous timestamps
        f_sym = cfg.symbols_per_ms * 1000.0
        symbol_times_s = self._burst_symbol_indices.astype(np.float64) / f_sym
        cfo_phase = np.exp(
            1j * 2.0 * math.pi * params.cfo_hz * symbol_times_s
        ).reshape(k_bursts, 1, n_sym).astype(np.complex64)  # [K, 1, 4]

        h_eff = h_clean * sto_phase[None, :, None] * cfo_phase

        # 3. Additive complex Gaussian noise
        noise_std = math.sqrt(nv_base / 2.0)
        noise = (
            self.rng.standard_normal(h_eff.shape)
            + 1j * self.rng.standard_normal(h_eff.shape)
        ).astype(np.complex64) * np.float32(noise_std)
        rx = h_eff * tx_broadcast + noise

        # 4. RX amplitude gain applied consistently to channel, signal+noise, and nv_true
        gain = float(10.0 ** (params.rx_gain_db / 20.0))
        h_eff = (h_eff * np.float32(gain)).astype(np.complex64)
        rx = (rx * np.float32(gain)).astype(np.complex64)
        nv_true = float(nv_base * (gain ** 2))

        # 5. Optional ADC I/Q clipping on received signal + noise
        if cfg.adc_clipping_enabled:
            rms_iq = float(np.sqrt(np.mean(np.abs(rx) ** 2) / 2.0))
            if rms_iq > 0.0:
                clip_level = np.float32(cfg.adc_clip_sigma * rms_iq)
                rx_re = np.clip(rx.real, -clip_level, clip_level)
                rx_im = np.clip(rx.imag, -clip_level, clip_level)
                rx = (rx_re + 1j * rx_im).astype(np.complex64)

        return h_eff, rx, nv_true

    def generate_realization(
        self,
        realization_id: int,
        tx_grid: Optional[np.ndarray] = None,
        params: Optional[RealizationParams] = None,
    ) -> RealizationSample:
        """Generate a single multi-burst SSB realization ``[K, 240, 4]``."""
        cfg = self.config
        sample_params = (
            params if params is not None else self.sample_params(realization_id)
        )

        if tx_grid is None:
            tx_arr = generate_default_tx_grid(
                num_subcarriers=cfg.num_ssb_subcarriers,
                num_symbols=cfg.num_ssb_symbols,
                rng=self.rng,
            )
        else:
            tx_arr = np.asarray(tx_grid, dtype=np.complex64)

        if tx_arr.shape == (cfg.num_ssb_subcarriers, cfg.num_ssb_symbols):
            tx_broadcast = np.broadcast_to(
                tx_arr[None, :, :],
                (cfg.num_bursts, cfg.num_ssb_subcarriers, cfg.num_ssb_symbols),
            )
        elif tx_arr.shape == (
            cfg.num_bursts,
            cfg.num_ssb_subcarriers,
            cfg.num_ssb_symbols,
        ):
            tx_broadcast = tx_arr
        else:
            raise ValueError(
                f"tx_grid must have shape {(cfg.num_ssb_subcarriers, cfg.num_ssb_symbols)} "
                f"or {(cfg.num_bursts, cfg.num_ssb_subcarriers, cfg.num_ssb_symbols)}, "
                f"got {tx_arr.shape}"
            )

        h_clean = self.generate_channel(sample_params)

        tx_power = float(np.mean(np.abs(tx_broadcast) ** 2))
        if tx_power <= 0.0:
            raise ValueError("tx_grid must have positive average power.")
        nv_base = float(tx_power * (10.0 ** (-sample_params.snr_db / 10.0)))

        if cfg.rf_impairments:
            h_true, rx, nv_true = self._apply_rf_impairments(
                h_clean=h_clean,
                tx_broadcast=tx_broadcast,
                nv_base=nv_base,
                params=sample_params,
            )
        else:
            noise_std = math.sqrt(nv_base / 2.0)
            noise = (
                self.rng.standard_normal(h_clean.shape)
                + 1j * self.rng.standard_normal(h_clean.shape)
            ).astype(np.complex64) * np.float32(noise_std)
            h_true = h_clean
            rx = (h_true * tx_broadcast + noise).astype(np.complex64)
            nv_true = nv_base

        return RealizationSample(
            rx=rx,
            h_true=h_true,
            tx_grid=tx_arr,
            nv_true=nv_true,
            params=sample_params,
        )

    @torch.no_grad()
    def _generate_channels_batched(
        self,
        params_list: Sequence[RealizationParams],
        batch_size: int = 256,
        doppler_bin_hz: Optional[float] = None,
    ) -> np.ndarray:
        """Generate ``[N, K, 240, 4]`` channels in GPU/CPU batches via Sionna 2.2.

        Groups realizations by ``(channel_model, quantized_doppler_bin)`` so each
        Sionna TDL/CDL object runs with large ``batch_size`` on ``self.device``
        (e.g. ``cuda:0``), while scaling path delays ``tau`` per sample by the
        exact continuous ``delay_spread_ns / 100.0`` ratio (3GPP TR 38.901).

        Preserves exact ``0.0`` Hz for static channels and exact ``doppler_hz``
        when all samples share a single fixed Doppler shift (e.g., 9.72 Hz or
        388.89 Hz standard velocity slices).
        """
        n_total = len(params_list)
        cfg = self.config
        h_all = np.empty(
            (n_total, cfg.num_bursts, cfg.num_ssb_subcarriers, cfg.num_ssb_symbols),
            dtype=np.complex64,
        )
        if n_total == 0:
            return h_all

        ref_ds_ns = 100.0
        sampling_frequency_hz = cfg.symbols_per_ms * 1000.0

        # Detect single fixed Doppler across the entire batch (preserve exact value)
        unique_dopplers = {round(float(p.doppler_hz), 6) for p in params_list}
        single_fixed_doppler = len(unique_dopplers) == 1

        eff_bin_hz = float(doppler_bin_hz) if doppler_bin_hz is not None else None

        # Group indices by (channel_model, doppler_bin)
        groups: Dict[Tuple[str, float], List[int]] = {}
        for idx, p in enumerate(params_list):
            if p.doppler_hz <= 0.0:
                d_bin = 0.0
            elif single_fixed_doppler:
                d_bin = float(p.doppler_hz)
            elif eff_bin_hz is not None:
                d_bin = float(round(p.doppler_hz / eff_bin_hz) * eff_bin_hz)
            else:
                d_bin = quantize_doppler_adaptive(p.doppler_hz)
            key = (p.channel_model, d_bin)
            groups.setdefault(key, []).append(idx)

        bs = max(1, int(batch_size))
        for (model_name, d_bin_hz), indices in groups.items():
            speed_mps = doppler_hz_to_speed_mps(d_bin_hz, cfg.carrier_frequency_hz)
            ref_params = RealizationParams(
                realization_id=0,
                channel_model=model_name,
                snr_db=0.0,
                delay_spread_ns=ref_ds_ns,
                doppler_hz=d_bin_hz,
                ue_speed_mps=speed_mps,
                pci=0,
                ssb_index=0,
            )
            ch = self._build_sionna_channel(ref_params)

            for start in range(0, len(indices), bs):
                chunk_idx = indices[start : start + bs]
                b_cur = len(chunk_idx)
                a, tau = ch(
                    batch_size=b_cur,
                    num_time_steps=self._total_time_steps,
                    sampling_frequency=sampling_frequency_hz,
                )
                a_bursts = a[..., self._burst_symbol_indices_tensor]

                # Exact per-sample continuous delay spread scaling on device
                ds_scales = torch.tensor(
                    [params_list[i].delay_spread_ns / ref_ds_ns for i in chunk_idx],
                    dtype=tau.dtype,
                    device=self.device,
                ).view(b_cur, *([1] * (tau.ndim - 1)))
                tau_scaled = tau * ds_scales

                h_freq = cir_to_ofdm_channel(
                    self._freqs,
                    a_bursts,
                    tau_scaled,
                    normalize=cfg.normalize_channel,
                )
                h_chunk = (
                    h_freq.reshape(
                        b_cur,
                        cfg.num_bursts,
                        cfg.num_ssb_symbols,
                        cfg.num_ssb_subcarriers,
                    )
                    .permute(0, 1, 3, 2)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.complex64, copy=False)
                )
                for local_i, global_i in enumerate(chunk_idx):
                    h_all[global_i] = h_chunk[local_i]

        return h_all

    def generate_batch(
        self,
        num_realizations: int,
        start_id: int = 0,
        tx_grid_fn: Optional[Callable[[RealizationParams], np.ndarray]] = None,
        batch_size: int = 256,
        stratified_models: bool = False,
    ) -> List[RealizationSample]:
        """Generate a list of ``num_realizations`` independent channel realizations."""
        if num_realizations < 0:
            raise ValueError(
                f"num_realizations must be non-negative, got {num_realizations}"
            )
        if num_realizations == 0:
            return []

        cfg = self.config
        if stratified_models:
            n_models = len(cfg.models)
            if num_realizations % n_models != 0:
                raise ValueError(
                    f"stratified_models=True requires num_realizations ({num_realizations}) "
                    f"to be divisible by len(cfg.models) ({n_models})."
                )
            per_model = num_realizations // n_models
            model_schedule = [m for m in cfg.models for _ in range(per_model)]
            self.rng.shuffle(model_schedule)
            params_list = [
                self.sample_params(
                    realization_id=start_id + offset,
                    channel_model_override=model_schedule[offset],
                )
                for offset in range(num_realizations)
            ]
        else:
            params_list = [
                self.sample_params(realization_id=start_id + offset)
                for offset in range(num_realizations)
            ]
        h_clean_all = self._generate_channels_batched(
            params_list=params_list,
            batch_size=batch_size,
        )

        samples: List[RealizationSample] = []
        for idx, sample_params in enumerate(params_list):
            if tx_grid_fn is not None:
                tx_arr = np.asarray(tx_grid_fn(sample_params), dtype=np.complex64)
            else:
                tx_arr = generate_default_tx_grid(
                    num_subcarriers=cfg.num_ssb_subcarriers,
                    num_symbols=cfg.num_ssb_symbols,
                    rng=self.rng,
                )

            if tx_arr.shape == (cfg.num_ssb_subcarriers, cfg.num_ssb_symbols):
                tx_broadcast = np.broadcast_to(
                    tx_arr[None, :, :],
                    (cfg.num_bursts, cfg.num_ssb_subcarriers, cfg.num_ssb_symbols),
                )
            elif tx_arr.shape == (
                cfg.num_bursts,
                cfg.num_ssb_subcarriers,
                cfg.num_ssb_symbols,
            ):
                tx_broadcast = tx_arr
            else:
                raise ValueError(
                    f"tx_grid must have shape {(cfg.num_ssb_subcarriers, cfg.num_ssb_symbols)} "
                    f"or {(cfg.num_bursts, cfg.num_ssb_subcarriers, cfg.num_ssb_symbols)}, "
                    f"got {tx_arr.shape}"
                )

            h_clean = h_clean_all[idx]
            tx_power = float(np.mean(np.abs(tx_broadcast) ** 2))
            if tx_power <= 0.0:
                raise ValueError("tx_grid must have positive average power.")
            nv_base = float(tx_power * (10.0 ** (-sample_params.snr_db / 10.0)))

            if cfg.rf_impairments:
                h_true, rx, nv_true = self._apply_rf_impairments(
                    h_clean=h_clean,
                    tx_broadcast=tx_broadcast,
                    nv_base=nv_base,
                    params=sample_params,
                )
            else:
                noise_std = math.sqrt(nv_base / 2.0)
                noise = (
                    self.rng.standard_normal(h_clean.shape)
                    + 1j * self.rng.standard_normal(h_clean.shape)
                ).astype(np.complex64) * np.float32(noise_std)
                h_true = h_clean
                rx = (h_true * tx_broadcast + noise).astype(np.complex64)
                nv_true = nv_base

            samples.append(
                RealizationSample(
                    rx=rx,
                    h_true=h_true,
                    tx_grid=tx_arr,
                    nv_true=nv_true,
                    params=sample_params,
                )
            )
        return samples


__all__ = [
    "SPEED_OF_LIGHT_MPS",
    "SUPPORTED_CHANNEL_MODELS",
    "ChannelConfig",
    "RealizationParams",
    "RealizationSample",
    "SionnaSSBChannelGenerator",
    "doppler_hz_to_speed_mps",
    "generate_default_tx_grid",
    "quantize_doppler_adaptive",
]
