"""3GPP 3.5 GHz (n78) 1T1R time-domain OFDM channel generator using Sionna 2.2.

Models physical time-domain OFDM transmission with Normal CP (N_FFT=1024,
N_CP=72, fs=30.72 MHz), time-varying discrete-time convolution over 3GPP TR
38.901 CDL/TDL taps (capturing real CP-overflow ISI), time-domain residual
CFO (inter-symbol phase drift + intra-symbol ICI), time-domain per-RE AWGN
(exact E_s/N_0 calibration on active SSB REs), and integer+fractional STO.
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
import torch.nn.functional as F
from sionna.phy.channel import (
    time_lag_discrete_time_channel,
    tr38901,
)

from src.data.channel import (
    SPEED_OF_LIGHT_MPS,
    SUPPORTED_CHANNEL_MODELS,
    _sample_mixture,
    _validate_mixture_tiers,
    generate_default_tx_grid,
)

DEFAULT_UE_SPEED_MIXTURE_KMH: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 10.0, 0.30),
    (10.0, 50.0, 0.40),
    (50.0, 150.0, 0.30),
)


def kmh_to_mps(speed_kmh: float) -> float:
    """Convert speed in km/h to m/s."""
    if speed_kmh < 0.0:
        raise ValueError(f"speed_kmh must be non-negative, got {speed_kmh}")
    return float(speed_kmh) / 3.6


def speed_mps_to_doppler_hz(
    speed_mps: float,
    carrier_frequency_hz: float = 3.5e9,
) -> float:
    """Convert UE speed (m/s) to maximum Doppler shift (Hz)."""
    if speed_mps < 0.0:
        raise ValueError(f"speed_mps must be non-negative, got {speed_mps}")
    if carrier_frequency_hz <= 0.0:
        raise ValueError(
            f"carrier_frequency_hz must be positive, got {carrier_frequency_hz}"
        )
    return float(speed_mps) * float(carrier_frequency_hz) / SPEED_OF_LIGHT_MPS


def quantize_speed_kmh_adaptive(speed_kmh: float) -> float:
    """Quantize UE speed (km/h) for GPU batching while preserving low-speed bins.

    Bins:
    - ``0`` -> ``0.0``
    - ``(0, 10]`` km/h -> ``1`` km/h resolution (clamped >= 1.0)
    - ``(10, 50]`` km/h -> ``2`` km/h resolution
    - ``> 50`` km/h -> ``5`` km/h resolution
    """
    s = float(speed_kmh)
    if s <= 0.0:
        return 0.0
    if s <= 10.0:
        return float(max(1.0, round(s / 1.0) * 1.0))
    if s <= 50.0:
        return float(max(10.0, round(s / 2.0) * 2.0))
    return float(max(50.0, round(s / 5.0) * 5.0))


@dataclass
class TDChannelConfig:
    """Configuration for 3GPP 3.5 GHz (n78) 1T1R time-domain SSB channel generation."""

    carrier_frequency_hz: float = 3.5e9
    subcarrier_spacing_hz: float = 30e3
    num_ssb_subcarriers: int = 240
    num_ssb_symbols: int = 4
    num_bursts: int = 1
    num_tx_ant: int = 1
    num_rx_ant: int = 1
    antenna_config_label: str = "1T1R"
    n_fft: int = 1024
    n_cp: int = 72
    sampling_frequency_hz: float = 30.72e6
    models: Tuple[str, ...] = ("CDL-C", "CDL-D")
    stratified_models: bool = True
    delay_spread_ns_range: Tuple[float, float] = (50.0, 400.0)
    delay_spread_distribution: str = "log_uniform"
    ue_speed_kmh_range: Tuple[float, float] = (0.0, 150.0)
    ue_speed_mixture_kmh: Optional[Tuple[Tuple[float, float, float], ...]] = (
        DEFAULT_UE_SPEED_MIXTURE_KMH
    )
    snr_db_range: Tuple[float, float] = (-15.0, 10.0)
    snr_definition: str = "per_active_ssb_re_rx_snr_es_n0"
    td_impairments_enabled: bool = True
    include_cp_isi: bool = True
    include_cfo_ici: bool = True
    cfo_bs_ppm_range: Tuple[float, float] = (-0.05, 0.05)
    cfo_ue_ppm_range: Tuple[float, float] = (-0.1, 0.1)
    sto_samples_range: Tuple[float, float] = (-8.0, 8.0)
    sto_sign_convention: str = "positive_late_fft_window"
    pad_adjacent_symbols: bool = True
    normalize_channel: bool = True
    maximum_delay_spread_s: float = 5.5e-6
    pci_range: Tuple[int, int] = (0, 1007)
    ssb_index_range: Tuple[int, int] = (0, 7)
    device: str = "auto"
    seed: int = 20261215

    def __post_init__(self) -> None:
        self.carrier_frequency_hz = float(self.carrier_frequency_hz)
        self.subcarrier_spacing_hz = float(self.subcarrier_spacing_hz)
        self.num_ssb_subcarriers = int(self.num_ssb_subcarriers)
        self.num_ssb_symbols = int(self.num_ssb_symbols)
        self.num_bursts = int(self.num_bursts)
        self.num_tx_ant = int(self.num_tx_ant)
        self.num_rx_ant = int(self.num_rx_ant)
        self.antenna_config_label = str(self.antenna_config_label)
        self.n_fft = int(self.n_fft)
        self.n_cp = int(self.n_cp)
        self.sampling_frequency_hz = float(self.sampling_frequency_hz)
        self.snr_definition = str(self.snr_definition)
        self.td_impairments_enabled = bool(self.td_impairments_enabled)
        self.include_cp_isi = bool(self.include_cp_isi)
        self.include_cfo_ici = bool(self.include_cfo_ici)
        self.sto_sign_convention = str(self.sto_sign_convention)
        self.pad_adjacent_symbols = bool(self.pad_adjacent_symbols)
        self.normalize_channel = bool(self.normalize_channel)
        self.maximum_delay_spread_s = float(self.maximum_delay_spread_s)
        self.seed = int(self.seed)

        if self.num_ssb_subcarriers != 240 or self.num_ssb_symbols != 4:
            raise ValueError(
                "3GPP SSB grid dimensions must be 240 subcarriers x 4 symbols; "
                f"got ({self.num_ssb_subcarriers}, {self.num_ssb_symbols})."
            )
        if self.num_bursts != 1:
            raise ValueError(
                f"TDChannelConfig only supports single-burst (num_bursts=1), got {self.num_bursts}"
            )
        if self.num_tx_ant != 1 or self.num_rx_ant != 1:
            raise ValueError(
                f"TDChannelConfig only supports 1T1R SISO, got {self.num_tx_ant}T{self.num_rx_ant}R"
            )
        expected_ant_label = f"{self.num_tx_ant}T{self.num_rx_ant}R"
        if self.antenna_config_label and self.antenna_config_label != expected_ant_label:
            raise ValueError(
                f"antenna_config_label ({self.antenna_config_label!r}) does not match "
                f"{expected_ant_label!r}"
            )
        if self.snr_definition != "per_active_ssb_re_rx_snr_es_n0":
            raise ValueError(
                f"Unsupported snr_definition: {self.snr_definition!r}. "
                "Expected 'per_active_ssb_re_rx_snr_es_n0'."
            )
        if not self.include_cp_isi:
            raise ValueError(
                "include_cp_isi=False is unsupported: time-domain convolution always models CP-overflow ISI."
            )
        if self.td_impairments_enabled and not self.include_cfo_ici:
            raise ValueError(
                "include_cfo_ici=False is unsupported when time_domain_impairments.enabled=True."
            )
        if self.sto_sign_convention != "positive_late_fft_window":
            raise ValueError(
                f"Unsupported sto_sign_convention: {self.sto_sign_convention!r}. "
                "Expected 'positive_late_fft_window'."
            )
        if self.n_fft < self.num_ssb_subcarriers:
            raise ValueError(
                f"n_fft must be >= {self.num_ssb_subcarriers}, got {self.n_fft}"
            )
        if self.n_cp < 0:
            raise ValueError(f"n_cp must be >= 0, got {self.n_cp}")
        expected_fs = self.n_fft * self.subcarrier_spacing_hz
        if not math.isclose(self.sampling_frequency_hz, expected_fs, rel_tol=1e-6):
            raise ValueError(
                f"sampling_frequency_hz ({self.sampling_frequency_hz}) must equal "
                f"n_fft * subcarrier_spacing_hz ({expected_fs})."
            )
        if self.maximum_delay_spread_s <= 0.0:
            raise ValueError(
                f"maximum_delay_spread_s must be > 0, got {self.maximum_delay_spread_s}"
            )

        self.models = tuple(str(m) for m in self.models)
        if not self.models:
            raise ValueError("models must contain at least one channel model.")
        invalid = [m for m in self.models if m not in SUPPORTED_CHANNEL_MODELS]
        if invalid:
            raise ValueError(
                f"Unsupported channel models: {invalid}. "
                f"Supported: {SUPPORTED_CHANNEL_MODELS}"
            )

        self.delay_spread_ns_range = (
            float(self.delay_spread_ns_range[0]),
            float(self.delay_spread_ns_range[1]),
        )
        if (
            self.delay_spread_ns_range[0] <= 0.0
            or self.delay_spread_ns_range[0] > self.delay_spread_ns_range[1]
        ):
            raise ValueError(
                f"Invalid delay_spread_ns_range: {self.delay_spread_ns_range}"
            )
        if self.delay_spread_distribution not in ("log_uniform", "uniform"):
            raise ValueError(
                f"delay_spread_distribution must be 'log_uniform' or 'uniform', "
                f"got {self.delay_spread_distribution!r}"
            )

        self.ue_speed_kmh_range = (
            float(self.ue_speed_kmh_range[0]),
            float(self.ue_speed_kmh_range[1]),
        )
        if (
            self.ue_speed_kmh_range[0] < 0.0
            or self.ue_speed_kmh_range[0] > self.ue_speed_kmh_range[1]
        ):
            raise ValueError(f"Invalid ue_speed_kmh_range: {self.ue_speed_kmh_range}")

        self.ue_speed_mixture_kmh = _validate_mixture_tiers(
            self.ue_speed_mixture_kmh,
            "ue_speed_mixture_kmh",
            non_negative_lo=True,
        )

        self.snr_db_range = (float(self.snr_db_range[0]), float(self.snr_db_range[1]))
        if self.snr_db_range[0] > self.snr_db_range[1]:
            raise ValueError(f"Invalid snr_db_range: {self.snr_db_range}")

        self.cfo_bs_ppm_range = (
            float(self.cfo_bs_ppm_range[0]),
            float(self.cfo_bs_ppm_range[1]),
        )
        if self.cfo_bs_ppm_range[0] > self.cfo_bs_ppm_range[1]:
            raise ValueError(f"Invalid cfo_bs_ppm_range: {self.cfo_bs_ppm_range}")

        self.cfo_ue_ppm_range = (
            float(self.cfo_ue_ppm_range[0]),
            float(self.cfo_ue_ppm_range[1]),
        )
        if self.cfo_ue_ppm_range[0] > self.cfo_ue_ppm_range[1]:
            raise ValueError(f"Invalid cfo_ue_ppm_range: {self.cfo_ue_ppm_range}")

        self.sto_samples_range = (
            float(self.sto_samples_range[0]),
            float(self.sto_samples_range[1]),
        )
        if self.sto_samples_range[0] > self.sto_samples_range[1]:
            raise ValueError(f"Invalid sto_samples_range: {self.sto_samples_range}")

        self.pci_range = (int(self.pci_range[0]), int(self.pci_range[1]))
        if (
            self.pci_range[0] < 0
            or self.pci_range[1] > 1007
            or self.pci_range[0] > self.pci_range[1]
        ):
            raise ValueError(
                f"Invalid pci_range (must be within 0..1007): {self.pci_range}"
            )

        self.ssb_index_range = (
            int(self.ssb_index_range[0]),
            int(self.ssb_index_range[1]),
        )
        if (
            self.ssb_index_range[0] < 0
            or self.ssb_index_range[1] > 7
            or self.ssb_index_range[0] > self.ssb_index_range[1]
        ):
            raise ValueError(
                f"Invalid ssb_index_range (must be within 0..7): {self.ssb_index_range}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TDChannelConfig":
        """Build ``TDChannelConfig`` from either nested JSON config or flat dict."""
        channel = data.get("channel", {})
        if not isinstance(channel, Mapping):
            channel = {}
        antenna = data.get("antenna", {})
        if not isinstance(antenna, Mapping):
            antenna = {}
        ofdm = data.get("ofdm", data.get("time_domain", {}))
        if not isinstance(ofdm, Mapping):
            ofdm = {}
        td_imp = data.get("time_domain_impairments", {})
        if not isinstance(td_imp, Mapping):
            td_imp = {}
        rf = data.get(
            "residual_rf", data.get("rf_impairments", data.get("impairments", {}))
        )
        if not isinstance(rf, Mapping):
            rf = {}

        def _pick(key: str, default: Any, *sections: Mapping[str, Any]) -> Any:
            for sec in sections:
                if key in sec:
                    return sec[key]
            if key in data:
                return data[key]
            return default

        raw_speed_mix = _pick(
            "ue_speed_mixture_kmh", DEFAULT_UE_SPEED_MIXTURE_KMH, channel
        )
        ue_speed_mixture_kmh = (
            tuple((float(s[0]), float(s[1]), float(s[2])) for s in raw_speed_mix)
            if raw_speed_mix is not None
            else None
        )

        return cls(
            carrier_frequency_hz=float(_pick("carrier_frequency_hz", 3.5e9, channel)),
            subcarrier_spacing_hz=float(_pick("subcarrier_spacing_hz", 30e3, ofdm)),
            num_ssb_subcarriers=int(_pick("num_ssb_subcarriers", 240, ofdm)),
            num_ssb_symbols=int(_pick("num_ssb_symbols", 4, ofdm)),
            num_bursts=int(_pick("num_bursts", 1, ofdm, channel)),
            num_tx_ant=int(_pick("num_tx_ant", 1, antenna)),
            num_rx_ant=int(_pick("num_rx_ant", 1, antenna)),
            antenna_config_label=str(_pick("config_label", "1T1R", antenna)),
            n_fft=int(_pick("n_fft", 1024, ofdm, rf)),
            n_cp=int(_pick("n_cp", 72, ofdm)),
            sampling_frequency_hz=float(
                _pick("sampling_frequency_hz", _pick("fs_hz", 30.72e6, ofdm), ofdm)
            ),
            models=tuple(_pick("models", ("CDL-C", "CDL-D"), channel)),
            stratified_models=bool(_pick("stratified_models", True, channel)),
            delay_spread_ns_range=tuple(
                _pick("delay_spread_ns_range", (50.0, 400.0), channel)
            ),
            delay_spread_distribution=str(
                _pick("delay_spread_distribution", "log_uniform", channel)
            ),
            ue_speed_kmh_range=tuple(
                _pick("ue_speed_kmh_range", (0.0, 150.0), channel)
            ),
            ue_speed_mixture_kmh=ue_speed_mixture_kmh,
            snr_db_range=tuple(_pick("snr_db_range", (-15.0, 10.0), channel)),
            snr_definition=str(
                _pick("snr_definition", "per_active_ssb_re_rx_snr_es_n0", channel)
            ),
            td_impairments_enabled=bool(
                td_imp.get("enabled", data.get("td_impairments_enabled", True))
            ),
            include_cp_isi=bool(_pick("include_cp_isi", True, td_imp, ofdm)),
            include_cfo_ici=bool(_pick("include_cfo_ici", True, td_imp, rf)),
            cfo_bs_ppm_range=tuple(
                _pick("cfo_bs_ppm_range", (-0.05, 0.05), td_imp, rf)
            ),
            cfo_ue_ppm_range=tuple(
                _pick("cfo_ue_ppm_range", (-0.1, 0.1), td_imp, rf)
            ),
            sto_samples_range=tuple(
                _pick("sto_samples_range", (-8.0, 8.0), td_imp, rf)
            ),
            sto_sign_convention=str(
                _pick("sto_sign_convention", "positive_late_fft_window", td_imp, rf)
            ),
            pad_adjacent_symbols=bool(
                _pick("pad_adjacent_symbols", True, td_imp, ofdm)
            ),
            normalize_channel=bool(_pick("normalize_channel", True, channel)),
            maximum_delay_spread_s=float(
                _pick("maximum_delay_spread_s", 5.5e-6, ofdm, channel)
            ),
            pci_range=tuple(_pick("pci_range", (0, 1007), channel)),
            ssb_index_range=tuple(_pick("ssb_index_range", (0, 7), channel)),
            device=str(_pick("device", "auto", channel)),
            seed=int(data.get("seed", 20261215)),
        )

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "TDChannelConfig":
        """Load ``TDChannelConfig`` from a JSON file."""
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
        return cls.from_dict(data)


@dataclass(frozen=True)
class TDRealizationParams:
    """Sampled physical and residual RF parameters for one TD SSB realization."""

    realization_id: int
    channel_model: str
    snr_db: float
    delay_spread_ns: float
    ue_speed_kmh: float
    ue_speed_mps: float
    doppler_hz: float
    pci: int
    ssb_index: int
    cfo_bs_hz: float = 0.0
    cfo_ue_hz: float = 0.0
    cfo_hz: float = 0.0
    sto_samples: float = 0.0


@dataclass
class TDRealizationSample:
    """Generated time-domain SSB realization containing RX, H_true, TX, and metadata."""

    rx: np.ndarray  # complex64, [1, 240, 4]
    h_true: np.ndarray  # complex64, [1, 240, 4]
    tx_grid: np.ndarray  # complex64, [240, 4]
    nv_true: float
    params: TDRealizationParams


class SionnaTDSSBChannelGenerator:
    """3GPP 3.5 GHz 1T1R time-domain OFDM + Normal-CP + ISI + CFO-ICI + STO generator."""

    def __init__(
        self,
        config: Optional[TDChannelConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.config = config if config is not None else TDChannelConfig()
        self.seed = self.config.seed if seed is None else int(seed)
        self.rng = np.random.default_rng(self.seed)

        raw_dev = str(self.config.device).strip().lower()
        if raw_dev in ("auto", "cuda"):
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.config.device

        sionna.phy.config.seed = self.seed
        torch.manual_seed(self.seed)
        if torch.cuda.is_available() and self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(self.seed)

        self._k_rel_np = np.arange(-120, 120, dtype=np.int64)
        self._fft_idx_np = self._k_rel_np % self.config.n_fft
        self._k_rel_f64 = torch.as_tensor(
            self._k_rel_np, dtype=torch.float64, device=self.device
        )
        self._fft_idx_t = torch.as_tensor(
            self._fft_idx_np, dtype=torch.long, device=self.device
        )

        # SISO 1x1 PanelArrays per 3GPP TR 38.901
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

        self.n_sym = self.config.n_fft + self.config.n_cp
        self.l_td = 6 * self.n_sym
        self.n_ref = self.n_sym + self.config.n_cp
        self.l_min, self.l_max = time_lag_discrete_time_channel(
            self.config.sampling_frequency_hz,
            maximum_delay_spread=self.config.maximum_delay_spread_s,
        )
        self._l_taps_t = torch.arange(
            self.l_min,
            self.l_max + 1,
            dtype=torch.float32,
            device=self.device,
        )
        # Precomputed DTFT matrix [L_taps, 240] mapping h_time taps -> SSB subcarriers
        l_taps_f64 = torch.arange(
            self.l_min, self.l_max + 1, dtype=torch.float64, device=self.device
        ).unsqueeze(1)  # [L_taps, 1]
        phase_dtft = (
            -2.0
            * math.pi
            * l_taps_f64
            * self._k_rel_f64.unsqueeze(0)
            / float(self.config.n_fft)
        )
        self._w_dtft = torch.complex(
            torch.cos(phase_dtft), torch.sin(phase_dtft)
        ).to(torch.complex64)

    def sample_params(
        self,
        realization_id: int,
        channel_model_override: Optional[str] = None,
    ) -> TDRealizationParams:
        """Sample physical channel and residual RF parameters for one realization."""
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

        snr_db = float(self.rng.uniform(cfg.snr_db_range[0], cfg.snr_db_range[1]))

        ds_lo, ds_hi = cfg.delay_spread_ns_range
        if cfg.delay_spread_distribution == "log_uniform":
            delay_spread_ns = float(
                math.exp(self.rng.uniform(math.log(ds_lo), math.log(ds_hi)))
            )
        else:
            delay_spread_ns = float(self.rng.uniform(ds_lo, ds_hi))

        if cfg.ue_speed_mixture_kmh is not None:
            ue_speed_kmh = _sample_mixture(
                self.rng, cfg.ue_speed_mixture_kmh, log_uniform=False
            )
        else:
            ue_speed_kmh = float(
                self.rng.uniform(cfg.ue_speed_kmh_range[0], cfg.ue_speed_kmh_range[1])
            )
        ue_speed_mps = kmh_to_mps(ue_speed_kmh)
        doppler_hz = speed_mps_to_doppler_hz(ue_speed_mps, cfg.carrier_frequency_hz)

        pci = int(self.rng.integers(cfg.pci_range[0], cfg.pci_range[1] + 1))
        ssb_index = int(
            self.rng.integers(cfg.ssb_index_range[0], cfg.ssb_index_range[1] + 1)
        )

        if cfg.td_impairments_enabled:
            cfo_bs_ppm = float(
                self.rng.uniform(cfg.cfo_bs_ppm_range[0], cfg.cfo_bs_ppm_range[1])
            )
            cfo_ue_ppm = float(
                self.rng.uniform(cfg.cfo_ue_ppm_range[0], cfg.cfo_ue_ppm_range[1])
            )
            cfo_bs_hz = cfo_bs_ppm * 1e-6 * cfg.carrier_frequency_hz
            cfo_ue_hz = cfo_ue_ppm * 1e-6 * cfg.carrier_frequency_hz
            cfo_hz = cfo_bs_hz + cfo_ue_hz

            sto_samples = float(
                self.rng.uniform(cfg.sto_samples_range[0], cfg.sto_samples_range[1])
            )
        else:
            cfo_bs_hz = 0.0
            cfo_ue_hz = 0.0
            cfo_hz = 0.0
            sto_samples = 0.0

        return TDRealizationParams(
            realization_id=int(realization_id),
            channel_model=channel_model,
            snr_db=snr_db,
            delay_spread_ns=delay_spread_ns,
            ue_speed_kmh=ue_speed_kmh,
            ue_speed_mps=ue_speed_mps,
            doppler_hz=doppler_hz,
            pci=pci,
            ssb_index=ssb_index,
            cfo_bs_hz=cfo_bs_hz,
            cfo_ue_hz=cfo_ue_hz,
            cfo_hz=cfo_hz,
            sto_samples=sto_samples,
        )

    def _build_sionna_channel(self, channel_model: str, speed_mps: float):
        """Instantiate a Sionna 2.2 SISO 1x1 CDL or TDL channel with 100 ns ref DS."""
        cfg = self.config
        family, profile = channel_model.split("-", maxsplit=1)
        ref_delay_spread_s = 100e-9

        if family == "CDL":
            return tr38901.CDL(
                model=profile,
                delay_spread=ref_delay_spread_s,
                carrier_frequency=cfg.carrier_frequency_hz,
                ut_array=self._ut_array,
                bs_array=self._bs_array,
                direction="downlink",
                min_speed=speed_mps,
                max_speed=speed_mps,
                device=self.device,
            )
        if family == "TDL":
            return tr38901.TDL(
                model=profile,
                delay_spread=ref_delay_spread_s,
                carrier_frequency=cfg.carrier_frequency_hz,
                min_speed=speed_mps,
                max_speed=speed_mps,
                num_rx_ant=1,
                num_tx_ant=1,
                device=self.device,
            )
        raise ValueError(f"Unknown channel family '{family}' in {channel_model}")

    def _sample_qpsk_symbols(self, count: int) -> np.ndarray:
        """Sample unit-power QPSK symbols of shape ``[count, 240]``."""
        scale = np.float32(1.0 / math.sqrt(2.0))
        n_sc = self.config.num_ssb_subcarriers
        re = self.rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(count, n_sc))
        im = self.rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(count, n_sc))
        return ((re + 1j * im) * scale).astype(np.complex64, copy=False)

    def _synthesize_time_domain_tx(self, tx_grids: np.ndarray) -> torch.Tensor:
        """Synthesize 6-symbol Normal-CP time-domain OFDM waveform ``[N, 6576]``.

        Symbol order: ``l = -1`` (pre-symbol), ``l = 0..3`` (SSB), ``l = 4`` (post-symbol).
        """
        n_batch = tx_grids.shape[0]
        cfg = self.config
        syms_6 = np.zeros((n_batch, 6, cfg.num_ssb_subcarriers), dtype=np.complex64)
        syms_6[:, 1:5, :] = np.transpose(tx_grids, (0, 2, 1))
        if cfg.pad_adjacent_symbols:
            syms_6[:, 0, :] = self._sample_qpsk_symbols(n_batch)
            syms_6[:, 5, :] = self._sample_qpsk_symbols(n_batch)

        spec = torch.zeros(
            (n_batch, 6, cfg.n_fft), dtype=torch.complex64, device=self.device
        )
        spec[:, :, self._fft_idx_t] = torch.as_tensor(
            syms_6, dtype=torch.complex64, device=self.device
        )
        x_useful = torch.fft.ifft(spec, n=cfg.n_fft, dim=-1, norm="ortho")
        if cfg.n_cp > 0:
            cp = x_useful[:, :, -cfg.n_cp :]
            x_syms = torch.cat([cp, x_useful], dim=-1)
        else:
            x_syms = x_useful
        return x_syms.reshape(n_batch, self.l_td)

    def _compute_discrete_taps(
        self,
        a: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        """Compute discrete-time channel taps ``[B, L_td, L_taps]`` without 8D broadcast.

        Mathematically identical to ``cir_to_time_channel(fs, a, tau, l_min, l_max, normalize=False)``
        for 1T1R SISO, avoiding materializing ``[B, P, L_td, L_taps]`` on GPU.
        """
        fs = self.config.sampling_frequency_hz
        b_cur = a.shape[0]
        tau_bp = tau.reshape(b_cur, -1)  # [B, P]
        l_vec = self._l_taps_t.to(dtype=tau_bp.dtype).view(1, 1, -1)  # [1, 1, L_taps]
        g = torch.sinc(l_vec - tau_bp.unsqueeze(-1) * fs)  # [B, P, L_taps]
        a_s = a[:, 0, 0, 0, 0]  # [B, P, L_td]
        a_t = a_s.transpose(1, 2)  # [B, L_td, P]
        g_t = g.to(dtype=a_t.real.dtype)
        return torch.complex(
            torch.bmm(a_t.real, g_t),
            torch.bmm(a_t.imag, g_t),
        )

    def _convolve_time_varying(
        self,
        h_time: torch.Tensor,
        x_td: torch.Tensor,
    ) -> torch.Tensor:
        """Apply exact time-varying discrete convolution ``[B, L_td, L_taps] * [B, L_td]``."""
        l_taps = self.l_max - self.l_min + 1
        pad_left = max(0, self.l_max)
        pad_right = max(0, -self.l_min)
        x_pad = F.pad(x_td, (pad_left, pad_right))
        # When l_min <= 0 <= l_max, pad_left=l_max and pad_right=-l_min yield exact L_td windows
        start_offset = pad_left - self.l_max
        x_windows = x_pad.unfold(dimension=1, size=l_taps, step=1)
        if start_offset != 0 or x_windows.shape[1] != self.l_td:
            x_windows = x_windows[:, start_offset : start_offset + self.l_td, :]
        # Flip taps along lag axis so window index aligns with lag = l_min..l_max
        return torch.einsum("bnl,bnl->bn", h_time.flip(-1), x_windows)

    @torch.no_grad()
    def _simulate_chunk_from_cir(
        self,
        a: torch.Tensor,
        tau: torch.Tensor,
        x_td_chunk: torch.Tensor,
        chunk_params: Sequence[TDRealizationParams],
        add_noise: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run steps (b)-(f) for a GPU chunk given Sionna CIR ``(a, tau)``."""
        cfg = self.config
        b_cur = len(chunk_params)
        fs = cfg.sampling_frequency_hz
        n_fft = cfg.n_fft
        n_cp = cfg.n_cp

        # Scale path delays continuously per sample (relative to 100 ns reference DS)
        ds_scales = torch.tensor(
            [p.delay_spread_ns / 100.0 for p in chunk_params],
            dtype=tau.dtype,
            device=self.device,
        ).view(b_cur, *([1] * (tau.ndim - 1)))
        tau_scaled = tau * ds_scales

        # Discrete-time FIR taps [B, L_td, L_taps]
        h_time_raw = self._compute_discrete_taps(a, tau_scaled)

        # Normalize ONCE on the discrete-time taps so H_true = DTFT(h_time) shares exact scale
        if cfg.normalize_channel:
            energy_per_t = h_time_raw.abs().square().sum(dim=-1)  # [B, L_td]
            c_norm = torch.sqrt(energy_per_t.mean(dim=-1))  # [B]
            safe_c = torch.where(c_norm > 0, c_norm, torch.ones_like(c_norm))
            h_time = h_time_raw / safe_c.view(b_cur, 1, 1)
        else:
            h_time = h_time_raw

        # (b) Exact time-varying discrete convolution (captures CP-overflow ISI)
        y_clean = self._convolve_time_varying(h_time, x_td_chunk)

        # (c) Time-domain residual CFO (exact inter-symbol phase + intra-symbol ICI)
        cfo_hz_np = np.asarray([p.cfo_hz for p in chunk_params], dtype=np.float64)
        cfo_hz_t = torch.as_tensor(cfo_hz_np, dtype=torch.float64, device=self.device).view(
            b_cur, 1
        )
        n_offset = (
            torch.arange(self.l_td, dtype=torch.float64, device=self.device)
            - float(self.n_ref)
        ).view(1, self.l_td)
        phase_cfo_td = (2.0 * math.pi / fs) * cfo_hz_t * n_offset
        cfo_factor_td = torch.complex(
            torch.cos(phase_cfo_td), torch.sin(phase_cfo_td)
        ).to(torch.complex64)
        y_cfo = y_clean * cfo_factor_td

        # (d) Time-domain AWGN calibrated to per-active-RE Rx SNR E_s / N_0
        nv_np = np.asarray(
            [10.0 ** (-p.snr_db / 10.0) for p in chunk_params], dtype=np.float64
        )
        if add_noise:
            sigma = np.sqrt(nv_np / 2.0)[:, None]
            noise_np = (
                self.rng.standard_normal((b_cur, self.l_td))
                + 1j * self.rng.standard_normal((b_cur, self.l_td))
            ) * sigma
            y_rx = y_cfo + torch.as_tensor(
                noise_np.astype(np.complex64, copy=False),
                dtype=torch.complex64,
                device=self.device,
            )
        else:
            y_rx = y_cfo

        # (e) Residual STO (positive_late_fft_window) + CP removal + 1024-FFT
        sto_np = np.asarray([p.sto_samples for p in chunk_params], dtype=np.float64)
        sto_int_np = np.rint(sto_np).astype(np.int64)
        sto_frac_np = sto_np - sto_int_np.astype(np.float64)

        sym_bases = (np.arange(1, 5, dtype=np.int64) * self.n_sym + n_cp)[None, :]  # [1, 4]
        starts_np = sym_bases + sto_int_np[:, None]  # [B, 4]
        if np.any(starts_np < 0) or np.any(starts_np + n_fft > self.l_td):
            raise ValueError(
                f"STO integer shift out of 6-symbol buffer bounds [0, {self.l_td}]: "
                f"sto_int range=({sto_int_np.min()}, {sto_int_np.max()})"
            )

        starts_t = torch.as_tensor(starts_np, dtype=torch.long, device=self.device)
        u_idx = torch.arange(n_fft, dtype=torch.long, device=self.device)
        gather_idx = starts_t.unsqueeze(-1) + u_idx.view(1, 1, n_fft)  # [B, 4, n_fft]
        y_win = torch.gather(
            y_rx.unsqueeze(1).expand(-1, 4, -1), dim=2, index=gather_idx
        )
        y_fft = torch.fft.fft(y_win, n=n_fft, dim=-1, norm="ortho")
        y_ssb = y_fft[:, :, self._fft_idx_t]  # [B, 4, 240]

        sto_frac_t = torch.as_tensor(
            sto_frac_np, dtype=torch.float64, device=self.device
        ).view(b_cur, 1, 1)
        phase_sto_frac = (2.0 * math.pi / float(n_fft)) * self._k_rel_f64.view(
            1, 1, -1
        ) * sto_frac_t
        sto_frac_factor = torch.complex(
            torch.cos(phase_sto_frac), torch.sin(phase_sto_frac)
        ).to(torch.complex64)
        y_ssb = y_ssb * sto_frac_factor

        # (f) Exact ground-truth effective channel H_true = DTFT(h_time) * CFO * STO
        h_sym_slices = [
            h_time[:, self.n_ref + l * self.n_sym : self.n_ref + l * self.n_sym + n_fft, :].mean(
                dim=1
            )
            for l in range(4)
        ]
        h_time_sym = torch.stack(h_sym_slices, dim=1)  # [B, 4, L_taps]
        h_freq = torch.matmul(h_time_sym, self._w_dtft)  # [B, 4, 240]

        # Exact mean CFO phase + Dirichlet sinc attenuation over each symbol's FFT window
        l_idx = torch.arange(4, dtype=torch.float64, device=self.device).view(1, 4)
        sto_int_t = torch.as_tensor(
            sto_int_np, dtype=torch.float64, device=self.device
        ).view(b_cur, 1)
        t_mid_samples = l_idx * float(self.n_sym) + sto_int_t + float(n_fft - 1) / 2.0
        phase_cfo_sym = (2.0 * math.pi / fs) * cfo_hz_t * t_mid_samples  # [B, 4]
        eps = cfo_hz_t * (float(n_fft) / fs)  # [B, 1]
        att = torch.where(
            eps.abs() < 1e-9,
            torch.ones_like(eps),
            torch.sin(math.pi * eps)
            / (float(n_fft) * torch.sin(math.pi * eps / float(n_fft))),
        )
        cfo_sym_factor = (
            torch.complex(torch.cos(phase_cfo_sym), torch.sin(phase_cfo_sym)) * att
        ).to(torch.complex64).unsqueeze(-1)  # [B, 4, 1]

        sto_t = torch.as_tensor(sto_np, dtype=torch.float64, device=self.device).view(
            b_cur, 1, 1
        )
        phase_sto_tot = (2.0 * math.pi / float(n_fft)) * self._k_rel_f64.view(
            1, 1, -1
        ) * sto_t
        sto_tot_factor = torch.complex(
            torch.cos(phase_sto_tot), torch.sin(phase_sto_tot)
        ).to(torch.complex64)

        h_true = h_freq * cfo_sym_factor * sto_tot_factor  # [B, 4, 240]

        rx_np = (
            y_ssb.permute(0, 2, 1)
            .unsqueeze(1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.complex64, copy=False)
        )
        h_np = (
            h_true.permute(0, 2, 1)
            .unsqueeze(1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.complex64, copy=False)
        )
        return rx_np, h_np, nv_np

    @torch.no_grad()
    def _simulate_batch(
        self,
        params_list: Sequence[TDRealizationParams],
        tx_grids: np.ndarray,
        batch_size: int = 32,
        add_noise: bool = True,
    ) -> List[TDRealizationSample]:
        """Run full time-domain simulation across ``params_list`` in GPU/CPU batches."""
        n_total = len(params_list)
        if n_total == 0:
            return []

        cfg = self.config
        x_td_all = self._synthesize_time_domain_tx(tx_grids)  # [N, L_td]

        unique_speeds = {round(float(p.ue_speed_kmh), 6) for p in params_list}
        single_fixed_speed = len(unique_speeds) == 1

        groups: Dict[Tuple[str, float], List[int]] = {}
        for idx, p in enumerate(params_list):
            if p.ue_speed_kmh <= 0.0:
                s_bin = 0.0
            elif single_fixed_speed:
                s_bin = float(p.ue_speed_kmh)
            else:
                s_bin = quantize_speed_kmh_adaptive(p.ue_speed_kmh)
            groups.setdefault((p.channel_model, s_bin), []).append(idx)

        rx_out = np.empty((n_total, 1, 240, 4), dtype=np.complex64)
        h_out = np.empty((n_total, 1, 240, 4), dtype=np.complex64)
        nv_out = np.empty((n_total,), dtype=np.float64)

        bs = max(1, int(batch_size))
        fs = cfg.sampling_frequency_hz

        for (model_name, s_bin_kmh), indices in groups.items():
            speed_mps = kmh_to_mps(s_bin_kmh)
            ch = self._build_sionna_channel(model_name, speed_mps)

            for start in range(0, len(indices), bs):
                chunk_idx = indices[start : start + bs]
                b_cur = len(chunk_idx)
                chunk_params = [params_list[i] for i in chunk_idx]
                chunk_idx_t = torch.as_tensor(
                    chunk_idx, dtype=torch.long, device=self.device
                )
                x_td_chunk = x_td_all[chunk_idx_t]

                a, tau = ch(
                    batch_size=b_cur,
                    num_time_steps=self.l_td,
                    sampling_frequency=fs,
                )
                rx_chunk, h_chunk, nv_chunk = self._simulate_chunk_from_cir(
                    a=a,
                    tau=tau,
                    x_td_chunk=x_td_chunk,
                    chunk_params=chunk_params,
                    add_noise=add_noise,
                )
                for local_i, global_i in enumerate(chunk_idx):
                    rx_out[global_i] = rx_chunk[local_i]
                    h_out[global_i] = h_chunk[local_i]
                    nv_out[global_i] = nv_chunk[local_i]

        samples: List[TDRealizationSample] = []
        for idx, p in enumerate(params_list):
            samples.append(
                TDRealizationSample(
                    rx=rx_out[idx],
                    h_true=h_out[idx],
                    tx_grid=tx_grids[idx],
                    nv_true=float(nv_out[idx]),
                    params=p,
                )
            )
        return samples

    def generate_realization(
        self,
        realization_id: int,
        tx_grid: Optional[np.ndarray] = None,
        params: Optional[TDRealizationParams] = None,
        add_noise: bool = True,
    ) -> TDRealizationSample:
        """Generate a single 1T1R time-domain SSB realization ``[1, 240, 4]``."""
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
            if tx_arr.shape != (cfg.num_ssb_subcarriers, cfg.num_ssb_symbols):
                raise ValueError(
                    f"tx_grid must have shape {(cfg.num_ssb_subcarriers, cfg.num_ssb_symbols)}, "
                    f"got {tx_arr.shape}"
                )

        return self._simulate_batch(
            params_list=[sample_params],
            tx_grids=tx_arr[None, :, :],
            batch_size=1,
            add_noise=add_noise,
        )[0]

    def generate_batch(
        self,
        num_realizations: Optional[int] = None,
        start_id: int = 0,
        tx_grid_fn: Optional[Callable[[TDRealizationParams], np.ndarray]] = None,
        batch_size: int = 32,
        stratified_models: Optional[bool] = None,
        params_list: Optional[Sequence[TDRealizationParams]] = None,
        add_noise: bool = True,
    ) -> List[TDRealizationSample]:
        """Generate ``num_realizations`` independent time-domain SSB realizations."""
        cfg = self.config
        if params_list is not None:
            resolved_params = list(params_list)
        else:
            if num_realizations is None:
                raise ValueError(
                    "Either num_realizations or params_list must be provided."
                )
            n_real = int(num_realizations)
            if n_real < 0:
                raise ValueError(
                    f"num_realizations must be non-negative, got {n_real}"
                )
            if n_real == 0:
                return []

            use_strat = (
                cfg.stratified_models
                if stratified_models is None
                else bool(stratified_models)
            )
            if use_strat:
                n_models = len(cfg.models)
                if n_real % n_models != 0:
                    raise ValueError(
                        f"stratified_models=True requires num_realizations ({n_real}) "
                        f"to be divisible by len(cfg.models) ({n_models})."
                    )
                per_model = n_real // n_models
                model_schedule = [m for m in cfg.models for _ in range(per_model)]
                self.rng.shuffle(model_schedule)
                resolved_params = [
                    self.sample_params(
                        realization_id=start_id + offset,
                        channel_model_override=model_schedule[offset],
                    )
                    for offset in range(n_real)
                ]
            else:
                resolved_params = [
                    self.sample_params(realization_id=start_id + offset)
                    for offset in range(n_real)
                ]

        n_total = len(resolved_params)
        if n_total == 0:
            return []

        tx_grids = np.empty(
            (n_total, cfg.num_ssb_subcarriers, cfg.num_ssb_symbols),
            dtype=np.complex64,
        )
        for idx, p in enumerate(resolved_params):
            if tx_grid_fn is not None:
                tx_arr = np.asarray(tx_grid_fn(p), dtype=np.complex64)
                if tx_arr.shape != (cfg.num_ssb_subcarriers, cfg.num_ssb_symbols):
                    raise ValueError(
                        f"tx_grid_fn must return shape {(cfg.num_ssb_subcarriers, cfg.num_ssb_symbols)}, "
                        f"got {tx_arr.shape}"
                    )
            else:
                tx_arr = generate_default_tx_grid(
                    num_subcarriers=cfg.num_ssb_subcarriers,
                    num_symbols=cfg.num_ssb_symbols,
                    rng=self.rng,
                )
            tx_grids[idx] = tx_arr

        return self._simulate_batch(
            params_list=resolved_params,
            tx_grids=tx_grids,
            batch_size=batch_size,
            add_noise=add_noise,
        )


__all__ = [
    "DEFAULT_UE_SPEED_MIXTURE_KMH",
    "SPEED_OF_LIGHT_MPS",
    "SUPPORTED_CHANNEL_MODELS",
    "SionnaTDSSBChannelGenerator",
    "TDChannelConfig",
    "TDRealizationParams",
    "TDRealizationSample",
    "kmh_to_mps",
    "quantize_speed_kmh_adaptive",
    "speed_mps_to_doppler_hz",
]
