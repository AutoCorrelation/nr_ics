"""GPU-native Sionna 2.2.1 5G NR SSB/PBCH channel generator.

Supports generalized 3GPP TR 38.901 channel models (TDL-A..E, CDL-A..E, UMi,
UMa, RMa), 1T1R and 1T4R+ antenna configurations, single-SSB and multi-burst
continuous time evolution, and both ``"ofdm"`` and ``"time"`` channel domains
entirely on GPU with zero CPU/NumPy round-trips in the forward loop.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

from sionna.phy import channel as sc
from sionna.phy import ofdm as so
from sionna.phy.channel import tr38901
import torch

from src.utils.device import configure_sionna_device
from src.utils.seed import set_global_seed

SSB_NUM_SUBCARRIERS = 240
SSB_NUM_SYMBOLS = 4
DEFAULT_REF_DELAY_SPREAD_NS = 100.0
SUPPORTED_TDL_MODELS = ("TDL-A", "TDL-B", "TDL-C", "TDL-D", "TDL-E")
SUPPORTED_CDL_MODELS = ("CDL-A", "CDL-B", "CDL-C", "CDL-D", "CDL-E")
SUPPORTED_SYSTEM_MODELS = ("UMi", "UMa", "RMa")
SUPPORTED_CHANNEL_MODELS = SUPPORTED_TDL_MODELS + SUPPORTED_CDL_MODELS + SUPPORTED_SYSTEM_MODELS
SPEED_OF_LIGHT_MPS = 299_792_458.0


def _as_float_tuple(value: Any, name: str) -> Tuple[float, float]:
    if isinstance(value, (int, float)):
        v = float(value)
        return (v, v)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    raise ValueError(f"Expected scalar or 2-element sequence for {name}, got {value!r}")


def _as_int_tuple(value: Any, name: str) -> Tuple[int, int]:
    if isinstance(value, int):
        return (int(value), int(value))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"Expected int or 2-element sequence for {name}, got {value!r}")


@dataclass
class ChannelConfig:
    """Configuration for GPU-native Sionna 5G NR SSB channel generation."""

    carrier_frequency_hz: float = 3.5e9
    subcarrier_spacing_hz: float = 30e3
    n_fft: int = 1024
    n_cp: int = 72
    sampling_frequency_hz: float = 30.72e6

    num_tx_ant: int = 1
    num_rx_ant: int = 1
    ut_polarization: str = "single"
    ut_polarization_type: str = "V"
    ut_antenna_pattern: str = "omni"
    bs_polarization: str = "single"
    bs_polarization_type: str = "V"
    bs_antenna_pattern: str = "38.901"

    num_bursts: int = 1
    t_ssb_ms: float = 20.0
    symbols_per_ms: float = 0.0

    domain: str = "ofdm"
    channel_models: Tuple[str, ...] = ("TDL-A", "TDL-B", "TDL-C", "TDL-D", "TDL-E")
    stratified_models: bool = True

    snr_db_range: Tuple[float, float] = (-10.0, 20.0)
    snr_mixture_db: Optional[Any] = None

    delay_spread_ns_range: Tuple[float, float] = (10.0, 1000.0)
    delay_spread_sampling: str = "log_uniform"
    delay_spread_mixture_ns: Optional[Any] = None

    ue_speed_kmh_range: Tuple[float, float] = (0.0, 120.0)
    ue_speed_mixture_kmh: Optional[Any] = None
    doppler_hz_range: Optional[Tuple[float, float]] = None
    doppler_mixture_hz: Optional[Any] = None

    cfo_hz_range: Tuple[float, float] = (0.0, 0.0)
    cfo_ppm_range: Optional[Tuple[float, float]] = None
    sto_samples_range: Tuple[float, float] = (0.0, 0.0)
    positive_late_fft_window: bool = True

    rx_gain_db_range: Tuple[float, float] = (0.0, 0.0)
    adc_clip_sigma: Optional[float] = None

    maximum_delay_spread_s: float = 3e-6
    o2i_model: str = "low"
    enable_pathloss: bool = False
    enable_shadow_fading: bool = False
    speed_bin_mps: float = 1.0

    pci_range: Tuple[int, int] = (0, 1007)
    num_ssb_indices: int = 8
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        self.domain = str(self.domain).lower()
        if self.domain not in ("ofdm", "time"):
            raise ValueError(f"Unsupported domain {self.domain!r}; expected 'ofdm' or 'time'.")
        if self.num_tx_ant < 1 or self.num_rx_ant < 1:
            raise ValueError("num_tx_ant and num_rx_ant must be >= 1.")
        if self.num_bursts < 1:
            raise ValueError("num_bursts must be >= 1.")
        if self.n_fft < SSB_NUM_SUBCARRIERS:
            raise ValueError(f"n_fft ({self.n_fft}) must be >= {SSB_NUM_SUBCARRIERS}.")

        models = tuple(str(m) for m in self.channel_models)
        if not models:
            raise ValueError("channel_models must be non-empty.")
        for m in models:
            if m not in SUPPORTED_CHANNEL_MODELS:
                raise ValueError(f"Unsupported channel model {m!r}. Supported: {SUPPORTED_CHANNEL_MODELS}")
        self.channel_models = models

        self.snr_db_range = _as_float_tuple(self.snr_db_range, "snr_db_range")
        self.delay_spread_ns_range = _as_float_tuple(self.delay_spread_ns_range, "delay_spread_ns_range")
        self.ue_speed_kmh_range = _as_float_tuple(self.ue_speed_kmh_range, "ue_speed_kmh_range")
        if self.doppler_hz_range is not None:
            self.doppler_hz_range = _as_float_tuple(self.doppler_hz_range, "doppler_hz_range")
        self.cfo_hz_range = _as_float_tuple(self.cfo_hz_range, "cfo_hz_range")
        if self.cfo_ppm_range is not None:
            self.cfo_ppm_range = _as_float_tuple(self.cfo_ppm_range, "cfo_ppm_range")
        self.sto_samples_range = _as_float_tuple(self.sto_samples_range, "sto_samples_range")
        self.rx_gain_db_range = _as_float_tuple(self.rx_gain_db_range, "rx_gain_db_range")
        self.pci_range = _as_int_tuple(self.pci_range, "pci_range")

        if self.symbols_per_ms <= 0.0:
            sym_dur_ms = 1000.0 * (self.n_fft + self.n_cp) / self.sampling_frequency_hz
            self.symbols_per_ms = 1.0 / sym_dur_ms

    @property
    def symbol_duration_s(self) -> float:
        return float(self.n_fft + self.n_cp) / float(self.sampling_frequency_hz)

    @property
    def symbol_rate_hz(self) -> float:
        return 1.0 / self.symbol_duration_s

    @property
    def burst_stride_symbols(self) -> int:
        if self.num_bursts <= 1:
            return SSB_NUM_SYMBOLS
        stride = int(round(self.t_ssb_ms * self.symbols_per_ms))
        return max(SSB_NUM_SYMBOLS, stride)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["channel_models"] = list(self.channel_models)
        return data

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> "ChannelConfig":
        # Allow nested {"channel": {...}} or flat config dictionaries
        raw = cfg.get("channel", cfg) if isinstance(cfg, Mapping) else {}
        if not isinstance(raw, Mapping):
            raise ValueError("Channel configuration must be a mapping.")
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ChannelConfig":
        p = Path(path)
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)


@dataclass
class SSBChannelBatch:
    """GPU tensor container for a batch of 5G NR SSB channel realizations."""

    rx: torch.Tensor
    h_true: torch.Tensor
    tx_grid: torch.Tensor
    nv_true: torch.Tensor
    pci: torch.Tensor
    ssb_index: torch.Tensor
    realization_id: torch.Tensor
    snr_db: torch.Tensor
    delay_spread_ns: torch.Tensor
    doppler_hz: torch.Tensor
    ue_speed_mps: torch.Tensor
    cfo_hz: torch.Tensor
    sto_samples: torch.Tensor
    channel_model: Tuple[str, ...]
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        return int(self.rx.shape[0])

    @property
    def num_bursts(self) -> int:
        return int(self.rx.shape[1])

    @property
    def num_rx_ant(self) -> int:
        return int(self.rx.shape[2])

    @property
    def device(self) -> torch.device:
        return self.rx.device

    def to(self, device: Union[str, torch.device]) -> "SSBChannelBatch":
        target = torch.device(device)
        return SSBChannelBatch(
            rx=self.rx.to(target),
            h_true=self.h_true.to(target),
            tx_grid=self.tx_grid.to(target),
            nv_true=self.nv_true.to(target),
            pci=self.pci.to(target),
            ssb_index=self.ssb_index.to(target),
            realization_id=self.realization_id.to(target),
            snr_db=self.snr_db.to(target),
            delay_spread_ns=self.delay_spread_ns.to(target),
            doppler_hz=self.doppler_hz.to(target),
            ue_speed_mps=self.ue_speed_mps.to(target),
            cfo_hz=self.cfo_hz.to(target),
            sto_samples=self.sto_samples.to(target),
            channel_model=self.channel_model,
            meta=dict(self.meta),
        )


RealizationBatch = SSBChannelBatch


def generate_default_tx_grid_batch(
    batch_size: int,
    num_bursts: int,
    pci: torch.Tensor,
    ssb_index: torch.Tensor,
    *,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Fallback GPU SSB-like QPSK/BPSK TX grid with unit average active-RE power.

    Produces shape ``[B, K, 240, 4]`` (``torch.complex64``) with realistic SSB
    guard bands on symbol 0 (PSS) and symbol 2 (SSS).
    """
    del pci, ssb_index
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    re = torch.randint(0, 2, (batch_size, num_bursts, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), device=device, generator=generator)
    im = torch.randint(0, 2, (batch_size, num_bursts, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), device=device, generator=generator)
    grid = torch.complex(re.float() * 2.0 - 1.0, im.float() * 2.0 - 1.0) * inv_sqrt2

    # PSS (sym 0) and SSS (sym 2) occupy center 127 SCs [56:183] with guard bands
    guard_mask = torch.ones((1, 1, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=torch.bool, device=device)
    guard_mask[:, :, :56, 0] = False
    guard_mask[:, :, 183:, 0] = False
    guard_mask[:, :, :56, 2] = False
    guard_mask[:, :, 183:, 2] = False
    guard_mask[:, :, :48, 2] = True
    guard_mask[:, :, 192:, 2] = True
    return torch.where(guard_mask, grid, torch.zeros_like(grid)).to(torch.complex64)


def _parse_mixture(spec: Any, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Parse mixture spec (list of dicts or dict of values/weights) into GPU tensors."""
    if isinstance(spec, Mapping) and "values" in spec:
        values = [float(v) for v in spec["values"]]
        weights = [float(w) for w in spec.get("weights", [1.0] * len(values))]
    elif isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        values = []
        weights = []
        for item in spec:
            if isinstance(item, Mapping):
                values.append(float(item["value"]))
                weights.append(float(item.get("weight", 1.0)))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                values.append(float(item[0]))
                weights.append(float(item[1]))
            else:
                values.append(float(item))
                weights.append(1.0)
    else:
        raise ValueError(f"Unsupported mixture specification: {spec!r}")

    if not values:
        raise ValueError("Mixture values cannot be empty.")
    val_t = torch.tensor(values, dtype=torch.float32, device=device)
    w_t = torch.tensor(weights, dtype=torch.float32, device=device).clamp_min(0.0)
    if float(w_t.sum().item()) <= 0.0:
        w_t = torch.ones_like(w_t)
    w_t = w_t / w_t.sum()
    return val_t, w_t


def _sample_from_mixture(
    spec: Any,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    values, probs = _parse_mixture(spec, device)
    idx = torch.multinomial(probs, num_samples=batch_size, replacement=True, generator=generator)
    return values[idx]


def _sample_uniform(
    bounds: Tuple[float, float],
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    lo, hi = float(bounds[0]), float(bounds[1])
    if hi <= lo:
        return torch.full((batch_size,), lo, dtype=torch.float32, device=device)
    u = torch.rand((batch_size,), dtype=torch.float32, device=device, generator=generator)
    return lo + (hi - lo) * u


def _sample_log_uniform(
    bounds: Tuple[float, float],
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    lo, hi = max(1e-3, float(bounds[0])), max(1e-3, float(bounds[1]))
    if hi <= lo:
        return torch.full((batch_size,), lo, dtype=torch.float32, device=device)
    log_lo = math.log(lo)
    log_hi = math.log(hi)
    u = torch.rand((batch_size,), dtype=torch.float32, device=device, generator=generator)
    return torch.exp(log_lo + (log_hi - log_lo) * u)


def _compute_empirical_rms_ds_ns(a: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Compute per-batch empirical RMS delay spread [ns] from Sionna (a, tau) on GPU."""
    # a: [B, 1, RxAnt, 1, 1, P, T], tau: [B, 1, 1, P]
    power = a.abs().square().mean(dim=(1, 2, 3, 4, 6)).clamp_min(0.0)  # [B, P]
    delays = tau[:, 0, 0, :]  # [B, P]
    p_sum = power.sum(dim=-1, keepdim=True).clamp_min(1e-18)
    w = power / p_sum
    mean_tau = (w * delays).sum(dim=-1, keepdim=True)
    var_tau = (w * (delays - mean_tau).square()).sum(dim=-1)
    return torch.sqrt(var_tau.clamp_min(0.0)) * 1e9


def _fast_cir_to_time_channel(
    bandwidth: float,
    a: torch.Tensor,
    tau: torch.Tensor,
    l_min: int,
    l_max: int,
    normalize: bool = True,
) -> torch.Tensor:
    """Memory-efficient exact GPU equivalent of Sionna's ``cir_to_time_channel``.

    Avoids materializing the 8D ``[B, 1, RxAnt, 1, TxAnt, P, T, L_tot]``
    broadcast tensor by contracting paths via ``torch.einsum``.
    """
    # a: [B, 1, RxAnt, 1, TxAnt, P, T], tau: [B, 1, 1, P]
    l_tot = l_max - l_min + 1
    l_vec = torch.arange(l_min, l_max + 1, dtype=tau.dtype, device=tau.device)
    # [B, P, L_tot]
    g = torch.sinc(l_vec.view(1, 1, l_tot) - tau[:, 0, 0, :].unsqueeze(-1) * float(bandwidth))
    g_c = torch.complex(g, torch.zeros_like(g)).to(a.dtype)

    bs, _, n_rx, _, n_tx, n_paths, n_t = a.shape
    a_flat = a[:, 0, :, 0, :, :, :].reshape(bs, n_rx * n_tx, n_paths, n_t)
    hm_flat = torch.einsum("bapt,bpl->batl", a_flat, g_c)
    hm = hm_flat.reshape(bs, 1, n_rx, 1, n_tx, n_t, l_tot)

    if normalize:
        c = hm.abs().square().sum(dim=6, keepdim=True).mean(dim=(2, 4, 5), keepdim=True)
        c_sqrt = torch.complex(c.sqrt(), torch.zeros_like(c))
        hm = torch.where(c_sqrt.abs() > 0, hm / c_sqrt, hm)
    return hm


class SionnaSSBChannelGenerator:
    """100% GPU-native Sionna 2.2.1 channel generator for 5G NR SSB/PBCH."""

    def __init__(self, config: Optional[ChannelConfig] = None) -> None:
        self.config = config or ChannelConfig()
        self.device_str = configure_sionna_device(self.config.device, precision="single")
        self.device = torch.device(self.device_str)
        self.base_seed = int(self.config.seed)
        self._call_counter = 0

        cfg = self.config
        self._ssb_sc_start = (cfg.n_fft - SSB_NUM_SUBCARRIERS) // 2
        self._ssb_sc_end = self._ssb_sc_start + SSB_NUM_SUBCARRIERS

        all_freqs = sc.subcarrier_frequencies(cfg.n_fft, cfg.subcarrier_spacing_hz, device=self.device_str)
        self._ssb_freqs = all_freqs[self._ssb_sc_start : self._ssb_sc_end]

        # Centered subcarrier indices [-120 .. 119] for STO phase slope
        self._k_ssb_rel = torch.arange(
            -SSB_NUM_SUBCARRIERS // 2,
            SSB_NUM_SUBCARRIERS // 2,
            dtype=torch.float32,
            device=self.device,
        )

        # Antenna arrays for CDL / UMi / UMa / RMa
        self._bs_array = tr38901.PanelArray(
            num_rows_per_panel=1,
            num_cols_per_panel=cfg.num_tx_ant,
            polarization=cfg.bs_polarization,
            polarization_type=cfg.bs_polarization_type,
            antenna_pattern=cfg.bs_antenna_pattern,
            carrier_frequency=cfg.carrier_frequency_hz,
            device=self.device_str,
        )
        self._ut_array = tr38901.PanelArray(
            num_rows_per_panel=1,
            num_cols_per_panel=cfg.num_rx_ant,
            polarization=cfg.ut_polarization,
            polarization_type=cfg.ut_polarization_type,
            antenna_pattern=cfg.ut_antenna_pattern,
            carrier_frequency=cfg.carrier_frequency_hz,
            device=self.device_str,
        )

        self._awgn = sc.AWGN(device=self.device_str)
        self._l_min, self._l_max = sc.time_lag_discrete_time_channel(
            cfg.sampling_frequency_hz,
            maximum_delay_spread=cfg.maximum_delay_spread_s,
        )
        self._l_tot = self._l_max - self._l_min + 1
        self._td_syms_per_burst = SSB_NUM_SYMBOLS + 2  # 6 symbols: l=-1, 0, 1, 2, 3, 4
        self._td_num_samples = self._td_syms_per_burst * (cfg.n_fft + cfg.n_cp)
        self._ofdm_mod = so.OFDMModulator(cyclic_prefix_length=cfg.n_cp, device=self.device_str)
        self._apply_td = sc.ApplyTimeChannel(
            num_time_samples=self._td_num_samples,
            l_tot=self._l_tot,
            device=self.device_str,
        )
        self._rg_6sym = so.ResourceGrid(
            num_ofdm_symbols=self._td_syms_per_burst,
            fft_size=cfg.n_fft,
            subcarrier_spacing=cfg.subcarrier_spacing_hz,
            cyclic_prefix_length=cfg.n_cp,
            num_tx=1,
            num_streams_per_tx=1,
            device=self.device_str,
        )

        self._model_cache: Dict[Tuple[str, float], Any] = {}

    def _get_or_create_channel(self, model_name: str, speed_mps: float) -> Any:
        cfg = self.config
        speed_bin = round(float(speed_mps) / max(cfg.speed_bin_mps, 1e-3)) * max(cfg.speed_bin_mps, 1e-3)
        key = (model_name, speed_bin)
        if key in self._model_cache:
            return self._model_cache[key]

        ref_ds_s = DEFAULT_REF_DELAY_SPREAD_NS * 1e-9
        if model_name.startswith("TDL-"):
            ch = tr38901.TDL(
                model=model_name.split("-")[1],
                delay_spread=ref_ds_s,
                carrier_frequency=cfg.carrier_frequency_hz,
                min_speed=speed_bin,
                max_speed=speed_bin,
                num_rx_ant=cfg.num_rx_ant,
                num_tx_ant=cfg.num_tx_ant,
                device=self.device_str,
            )
        elif model_name.startswith("CDL-"):
            ch = tr38901.CDL(
                model=model_name.split("-")[1],
                delay_spread=ref_ds_s,
                carrier_frequency=cfg.carrier_frequency_hz,
                ut_array=self._ut_array,
                bs_array=self._bs_array,
                direction="downlink",
                min_speed=speed_bin,
                max_speed=speed_bin,
                device=self.device_str,
            )
        elif model_name == "UMi":
            ch = tr38901.UMi(
                carrier_frequency=cfg.carrier_frequency_hz,
                o2i_model=cfg.o2i_model,
                ut_array=self._ut_array,
                bs_array=self._bs_array,
                direction="downlink",
                enable_pathloss=cfg.enable_pathloss,
                enable_shadow_fading=cfg.enable_shadow_fading,
                device=self.device_str,
            )
        elif model_name == "UMa":
            ch = tr38901.UMa(
                carrier_frequency=cfg.carrier_frequency_hz,
                o2i_model=cfg.o2i_model,
                ut_array=self._ut_array,
                bs_array=self._bs_array,
                direction="downlink",
                enable_pathloss=cfg.enable_pathloss,
                enable_shadow_fading=cfg.enable_shadow_fading,
                device=self.device_str,
            )
        elif model_name == "RMa":
            ch = tr38901.RMa(
                carrier_frequency=cfg.carrier_frequency_hz,
                ut_array=self._ut_array,
                bs_array=self._bs_array,
                direction="downlink",
                enable_pathloss=cfg.enable_pathloss,
                enable_shadow_fading=cfg.enable_shadow_fading,
                device=self.device_str,
            )
        else:
            raise ValueError(f"Unsupported channel model: {model_name!r}")

        self._model_cache[key] = ch
        return ch

    def _sample_parameters(
        self,
        batch_size: int,
        start_realization_id: Optional[int],
        generator: torch.Generator,
    ) -> Dict[str, Any]:
        cfg = self.config
        dev = self.device

        if start_realization_id is None:
            rid_start = self._call_counter * batch_size
            self._call_counter += 1
        else:
            rid_start = int(start_realization_id)
        realization_id = torch.arange(rid_start, rid_start + batch_size, dtype=torch.int64, device=dev)

        pci_lo, pci_hi = cfg.pci_range
        pci = torch.randint(pci_lo, pci_hi + 1, (batch_size,), dtype=torch.int64, device=dev, generator=generator)
        ssb_index = torch.randint(0, max(1, cfg.num_ssb_indices), (batch_size,), dtype=torch.int64, device=dev, generator=generator)

        # Channel model assignment
        n_models = len(cfg.channel_models)
        if cfg.stratified_models:
            model_idx = (realization_id % n_models).tolist()
        else:
            model_idx = torch.randint(0, n_models, (batch_size,), device=dev, generator=generator).tolist()
        model_names = tuple(cfg.channel_models[i] for i in model_idx)

        # SNR
        if cfg.snr_mixture_db is not None:
            snr_db = _sample_from_mixture(cfg.snr_mixture_db, batch_size, dev, generator)
        else:
            snr_db = _sample_uniform(cfg.snr_db_range, batch_size, dev, generator)

        # Delay spread
        if cfg.delay_spread_mixture_ns is not None or cfg.delay_spread_sampling == "mixture":
            ds_ns = _sample_from_mixture(cfg.delay_spread_mixture_ns, batch_size, dev, generator)
        elif cfg.delay_spread_sampling == "log_uniform":
            ds_ns = _sample_log_uniform(cfg.delay_spread_ns_range, batch_size, dev, generator)
        else:
            ds_ns = _sample_uniform(cfg.delay_spread_ns_range, batch_size, dev, generator)

        # Speed / Doppler
        if cfg.doppler_mixture_hz is not None:
            doppler_hz = _sample_from_mixture(cfg.doppler_mixture_hz, batch_size, dev, generator)
            ue_speed_mps = doppler_hz * SPEED_OF_LIGHT_MPS / cfg.carrier_frequency_hz
        elif cfg.doppler_hz_range is not None:
            doppler_hz = _sample_uniform(cfg.doppler_hz_range, batch_size, dev, generator)
            ue_speed_mps = doppler_hz * SPEED_OF_LIGHT_MPS / cfg.carrier_frequency_hz
        elif cfg.ue_speed_mixture_kmh is not None:
            speed_kmh = _sample_from_mixture(cfg.ue_speed_mixture_kmh, batch_size, dev, generator)
            ue_speed_mps = speed_kmh / 3.6
            doppler_hz = ue_speed_mps * cfg.carrier_frequency_hz / SPEED_OF_LIGHT_MPS
        else:
            speed_kmh = _sample_uniform(cfg.ue_speed_kmh_range, batch_size, dev, generator)
            ue_speed_mps = speed_kmh / 3.6
            doppler_hz = ue_speed_mps * cfg.carrier_frequency_hz / SPEED_OF_LIGHT_MPS

        # Residual CFO
        if cfg.cfo_ppm_range is not None:
            ppm = _sample_uniform(cfg.cfo_ppm_range, batch_size, dev, generator)
            cfo_hz = ppm * 1e-6 * cfg.carrier_frequency_hz
        else:
            cfo_hz = _sample_uniform(cfg.cfo_hz_range, batch_size, dev, generator)

        # Residual STO
        sto_samples = _sample_uniform(cfg.sto_samples_range, batch_size, dev, generator)
        if not cfg.positive_late_fft_window:
            sto_samples = -sto_samples

        # RX gain
        rx_gain_db = _sample_uniform(cfg.rx_gain_db_range, batch_size, dev, generator)
        rx_gain_lin = torch.pow(10.0, rx_gain_db / 20.0)

        return {
            "realization_id": realization_id,
            "pci": pci,
            "ssb_index": ssb_index,
            "model_names": model_names,
            "snr_db": snr_db,
            "delay_spread_ns": ds_ns,
            "doppler_hz": doppler_hz,
            "ue_speed_mps": ue_speed_mps,
            "cfo_hz": cfo_hz,
            "sto_samples": sto_samples,
            "rx_gain_lin": rx_gain_lin,
        }

    def _generate_cir_group_ofdm(
        self,
        model_name: str,
        group_indices: Sequence[int],
        ds_ns: torch.Tensor,
        ue_speed_mps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate OFDM-domain ``h_true`` [G, K, RxAnt, 240, 4] and updated ``ds_ns``."""
        cfg = self.config
        g_size = len(group_indices)
        idx_t = torch.tensor(group_indices, dtype=torch.long, device=self.device)
        mean_speed = float(ue_speed_mps[idx_t].mean().item())
        ch = self._get_or_create_channel(model_name, mean_speed)

        total_syms = (cfg.num_bursts - 1) * cfg.burst_stride_symbols + SSB_NUM_SYMBOLS
        sym_rate = cfg.symbol_rate_hz

        if model_name in SUPPORTED_SYSTEM_MODELS:
            scen = model_name.lower()
            v_min = float(ue_speed_mps[idx_t].min().item())
            v_max = max(v_min, float(ue_speed_mps[idx_t].max().item()))
            topo = sc.gen_single_sector_topology(
                batch_size=g_size,
                num_ut=1,
                scenario=scen,
                min_ut_velocity=v_min,
                max_ut_velocity=v_max,
                device=self.device_str,
            )
            ch.set_topology(*topo)
            a, tau = ch(num_time_samples=total_syms, sampling_frequency=sym_rate)
            actual_ds = _compute_empirical_rms_ds_ns(a, tau)
        else:
            a, tau = ch(batch_size=g_size, num_time_steps=total_syms, sampling_frequency=sym_rate)
            scale = (ds_ns[idx_t] / DEFAULT_REF_DELAY_SPREAD_NS).view(g_size, 1, 1, 1)
            tau = tau * scale
            actual_ds = ds_ns[idx_t]

        # Extract burst symbol slices: [G, 1, RxAnt, 1, 1, P, K*4]
        burst_slices = []
        for k in range(cfg.num_bursts):
            s0 = k * cfg.burst_stride_symbols
            burst_slices.append(a[..., s0 : s0 + SSB_NUM_SYMBOLS])
        a_bursts = torch.cat(burst_slices, dim=-1)  # [G, 1, RxAnt, 1, 1, P, K*4]

        # [G, 1, RxAnt, 1, 1, K*4, 240]
        h_freq = sc.cir_to_ofdm_channel(self._ssb_freqs, a_bursts, tau, normalize=True)
        # Reshape to [G, K, RxAnt, 240, 4]
        h_freq = h_freq[:, 0, :, 0, 0, :, :]  # [G, RxAnt, K*4, 240]
        h_freq = h_freq.view(g_size, cfg.num_rx_ant, cfg.num_bursts, SSB_NUM_SYMBOLS, SSB_NUM_SUBCARRIERS)
        h_freq = h_freq.permute(0, 2, 1, 4, 3).contiguous()
        return h_freq.to(torch.complex64), actual_ds

    def _generate_cir_group_time(
        self,
        model_name: str,
        group_indices: Sequence[int],
        ds_ns: torch.Tensor,
        ue_speed_mps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate time-domain taps ``h_t`` [G, K, RxAnt, T_td, L_tot] and updated ``ds_ns``."""
        cfg = self.config
        g_size = len(group_indices)
        idx_t = torch.tensor(group_indices, dtype=torch.long, device=self.device)
        mean_speed = float(ue_speed_mps[idx_t].mean().item())
        ch = self._get_or_create_channel(model_name, mean_speed)

        n_t = self._td_num_samples + self._l_tot - 1
        bw = cfg.sampling_frequency_hz

        if cfg.num_bursts == 1:
            if model_name in SUPPORTED_SYSTEM_MODELS:
                scen = model_name.lower()
                v_min = float(ue_speed_mps[idx_t].min().item())
                v_max = max(v_min, float(ue_speed_mps[idx_t].max().item()))
                topo = sc.gen_single_sector_topology(
                    batch_size=g_size,
                    num_ut=1,
                    scenario=scen,
                    min_ut_velocity=v_min,
                    max_ut_velocity=v_max,
                    device=self.device_str,
                )
                ch.set_topology(*topo)
                a, tau = ch(num_time_samples=n_t, sampling_frequency=bw)
                actual_ds = _compute_empirical_rms_ds_ns(a, tau)
            else:
                a, tau = ch(batch_size=g_size, num_time_steps=n_t, sampling_frequency=bw)
                scale = (ds_ns[idx_t] / DEFAULT_REF_DELAY_SPREAD_NS).view(g_size, 1, 1, 1)
                tau = tau * scale
                actual_ds = ds_ns[idx_t]

            h_t = _fast_cir_to_time_channel(bw, a, tau, self._l_min, self._l_max, normalize=True)
            # [G, 1, RxAnt, n_t, L_tot]
            return h_t[:, 0, :, 0, 0, :, :].unsqueeze(1), actual_ds

        # Multi-burst (K >= 2): evaluate CIR at symbol rate over all bursts,
        # then interpolate each 6-symbol burst window to sample rate on GPU.
        total_syms = (cfg.num_bursts - 1) * cfg.burst_stride_symbols + self._td_syms_per_burst
        sym_rate = cfg.symbol_rate_hz
        if model_name in SUPPORTED_SYSTEM_MODELS:
            scen = model_name.lower()
            v_min = float(ue_speed_mps[idx_t].min().item())
            v_max = max(v_min, float(ue_speed_mps[idx_t].max().item()))
            topo = sc.gen_single_sector_topology(
                batch_size=g_size,
                num_ut=1,
                scenario=scen,
                min_ut_velocity=v_min,
                max_ut_velocity=v_max,
                device=self.device_str,
            )
            ch.set_topology(*topo)
            a_sym, tau = ch(num_time_samples=total_syms, sampling_frequency=sym_rate)
            actual_ds = _compute_empirical_rms_ds_ns(a_sym, tau)
        else:
            a_sym, tau = ch(batch_size=g_size, num_time_steps=total_syms, sampling_frequency=sym_rate)
            scale = (ds_ns[idx_t] / DEFAULT_REF_DELAY_SPREAD_NS).view(g_size, 1, 1, 1)
            tau = tau * scale
            actual_ds = ds_ns[idx_t]

        h_t_bursts = []
        n_rx = cfg.num_rx_ant
        n_paths = a_sym.shape[-2]
        for k in range(cfg.num_bursts):
            s0 = max(0, k * cfg.burst_stride_symbols - 1)
            a_win = a_sym[:, 0, :, 0, 0, :, s0 : s0 + self._td_syms_per_burst]  # [G, Rx, P, 6]
            a_flat = a_win.reshape(g_size * n_rx * n_paths, 1, self._td_syms_per_burst)
            a_re = torch.nn.functional.interpolate(a_flat.real, size=n_t, mode="linear", align_corners=True)
            a_im = torch.nn.functional.interpolate(a_flat.imag, size=n_t, mode="linear", align_corners=True)
            a_td = torch.complex(a_re, a_im).reshape(g_size, 1, n_rx, 1, 1, n_paths, n_t)
            h_t_k = _fast_cir_to_time_channel(bw, a_td, tau, self._l_min, self._l_max, normalize=True)
            h_t_bursts.append(h_t_k[:, 0, :, 0, 0, :, :])
        return torch.stack(h_t_bursts, dim=1), actual_ds

    @staticmethod
    def _apply_adc_clip(x: torch.Tensor, sigma: Optional[float]) -> torch.Tensor:
        if sigma is None or sigma <= 0.0:
            return x
        re_std = x.real.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        im_std = x.imag.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        re = torch.clamp(x.real, -sigma * re_std, sigma * re_std)
        im = torch.clamp(x.imag, -sigma * im_std, sigma * im_std)
        return torch.complex(re, im)

    def _run_ofdm_domain(
        self,
        params: Dict[str, Any],
        tx_grid: torch.Tensor,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.config
        dev = self.device
        h_all = torch.empty(
            (batch_size, cfg.num_bursts, cfg.num_rx_ant, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS),
            dtype=torch.complex64,
            device=dev,
        )
        ds_actual = params["delay_spread_ns"].clone()

        # Group by (channel_model, quantized_speed_bin) for batched GPU generation
        groups: Dict[Tuple[str, float], list[int]] = {}
        speed_bin_step = max(cfg.speed_bin_mps, 1e-3)
        speeds_list = params["ue_speed_mps"].tolist()
        for i, (m_name, spd) in enumerate(zip(params["model_names"], speeds_list)):
            q_spd = round(spd / speed_bin_step) * speed_bin_step
            groups.setdefault((m_name, q_spd), []).append(i)

        for (m_name, _), idxs in groups.items():
            h_grp, ds_grp = self._generate_cir_group_ofdm(
                m_name,
                idxs,
                params["delay_spread_ns"],
                params["ue_speed_mps"],
            )
            idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
            h_all[idx_t] = h_grp
            ds_actual[idx_t] = ds_grp

        # Residual STO phase slope across subcarriers & CFO rotation across symbols/bursts
        sto = params["sto_samples"].view(batch_size, 1, 1, 1, 1)
        k_rel = self._k_ssb_rel.view(1, 1, 1, SSB_NUM_SUBCARRIERS, 1)
        sto_phase = 2.0 * math.pi * k_rel * sto / float(cfg.n_fft)

        burst_idx = torch.arange(cfg.num_bursts, dtype=torch.float32, device=dev).view(1, cfg.num_bursts, 1, 1, 1)
        sym_idx = torch.arange(SSB_NUM_SYMBOLS, dtype=torch.float32, device=dev).view(1, 1, 1, 1, SSB_NUM_SYMBOLS)
        t_syms = (burst_idx * float(cfg.burst_stride_symbols) + sym_idx) * cfg.symbol_duration_s
        cfo = params["cfo_hz"].view(batch_size, 1, 1, 1, 1)
        cfo_phase = 2.0 * math.pi * cfo * t_syms

        phase = sto_phase + cfo_phase
        impairment = torch.complex(torch.cos(phase), torch.sin(phase))
        h_eff = h_all * impairment

        # Apply channel + AWGN + RX gain
        y_clean = h_eff * tx_grid.unsqueeze(2)  # [B, K, RxAnt, 240, 4]
        nv_base = torch.pow(10.0, -params["snr_db"] / 10.0).to(torch.float32)
        rx = self._awgn(y_clean, nv_base.view(batch_size, 1, 1, 1, 1))

        gain = params["rx_gain_lin"]
        rx = rx * gain.view(batch_size, 1, 1, 1, 1)
        h_eff = h_eff * gain.view(batch_size, 1, 1, 1, 1)
        nv_eff = nv_base * (gain ** 2)

        rx = self._apply_adc_clip(rx, cfg.adc_clip_sigma)
        return rx.to(torch.complex64), h_eff.to(torch.complex64), nv_eff.to(torch.float32), ds_actual

    def _run_time_domain(
        self,
        params: Dict[str, Any],
        tx_grid: torch.Tensor,
        batch_size: int,
        generator: torch.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.config
        dev = self.device
        ds_actual = params["delay_spread_ns"].clone()

        h_t_all = torch.empty(
            (batch_size, cfg.num_bursts, cfg.num_rx_ant, self._td_num_samples + self._l_tot - 1, self._l_tot),
            dtype=torch.complex64,
            device=dev,
        )

        groups: Dict[Tuple[str, float], list[int]] = {}
        speed_bin_step = max(cfg.speed_bin_mps, 1e-3)
        speeds_list = params["ue_speed_mps"].tolist()
        for i, (m_name, spd) in enumerate(zip(params["model_names"], speeds_list)):
            q_spd = round(spd / speed_bin_step) * speed_bin_step
            groups.setdefault((m_name, q_spd), []).append(i)

        for (m_name, _), idxs in groups.items():
            h_t_grp, ds_grp = self._generate_cir_group_time(
                m_name,
                idxs,
                params["delay_spread_ns"],
                params["ue_speed_mps"],
            )
            idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
            h_t_all[idx_t] = h_t_grp
            ds_actual[idx_t] = ds_grp

        # Build 6-symbol [B, K, 6, 1024] full OFDM grid with adjacent-symbol energy (l=-1, l=4)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        adj_re = torch.randint(0, 2, (batch_size, cfg.num_bursts, 2, SSB_NUM_SUBCARRIERS), device=dev, generator=generator)
        adj_im = torch.randint(0, 2, (batch_size, cfg.num_bursts, 2, SSB_NUM_SUBCARRIERS), device=dev, generator=generator)
        adj_syms = torch.complex(adj_re.float() * 2.0 - 1.0, adj_im.float() * 2.0 - 1.0) * inv_sqrt2

        full_grid = torch.zeros(
            (batch_size, cfg.num_bursts, self._td_syms_per_burst, cfg.n_fft),
            dtype=torch.complex64,
            device=dev,
        )
        full_grid[:, :, 0, self._ssb_sc_start : self._ssb_sc_end] = adj_syms[:, :, 0, :]
        full_grid[:, :, 1:5, self._ssb_sc_start : self._ssb_sc_end] = tx_grid.permute(0, 1, 3, 2)
        full_grid[:, :, 5, self._ssb_sc_start : self._ssb_sc_end] = adj_syms[:, :, 1, :]

        rx_bursts = []
        h_true_bursts = []
        nv_base = torch.pow(10.0, -params["snr_db"] / 10.0).to(torch.float32)
        sto = params["sto_samples"]
        sto_int = torch.round(sto).to(torch.int64)
        sto_frac = sto - sto_int.float()
        cfo = params["cfo_hz"]

        sym_len = cfg.n_fft + cfg.n_cp
        n_td_out = self._td_num_samples + self._l_tot - 1
        t_samp = torch.arange(n_td_out, dtype=torch.float32, device=dev) / float(cfg.sampling_frequency_hz)
        fft_offsets = torch.arange(cfg.n_fft, dtype=torch.int64, device=dev)

        for k in range(cfg.num_bursts):
            # Modulate [B, 1, 1, 6, 1024] -> [B, 1, 1, 6576]
            x_td = self._ofdm_mod(full_grid[:, k : k + 1, :, :].unsqueeze(1))
            h_t_k = h_t_all[:, k, :, :, :].unsqueeze(1).unsqueeze(3).unsqueeze(4)  # [B, 1, Rx, 1, 1, T, L_tot]
            y_td = self._apply_td(x_td, h_t_k)  # [B, 1, Rx, n_td_out]

            # Time-domain residual CFO across samples + burst offset
            t_burst_offset = k * cfg.burst_stride_symbols * cfg.symbol_duration_s
            cfo_phase_td = 2.0 * math.pi * cfo.view(batch_size, 1) * (t_burst_offset + t_samp.view(1, n_td_out))
            cfo_rot_td = torch.complex(torch.cos(cfo_phase_td), torch.sin(cfo_phase_td)).view(batch_size, 1, 1, n_td_out)
            y_td = y_td * cfo_rot_td

            # Time-domain AWGN (unitary FFT preserves variance per subcarrier)
            y_td = self._awgn(y_td, nv_base.view(batch_size, 1, 1, 1))

            # Integer STO shift via direct time-domain FFT window slicing + fractional STO phase ramp
            # Base start of symbol l in y_td is (-l_min) + l * sym_len + n_cp
            max_idx = y_td.shape[-1] - 1
            sym_grids = []
            for sym_l in range(1, 5):
                base_start = (-self._l_min) + sym_l * sym_len + cfg.n_cp
                starts = (base_start + sto_int).view(batch_size, 1)  # [B, 1]
                win_idx = torch.clamp(starts + fft_offsets.view(1, cfg.n_fft), 0, max_idx)  # [B, 1024]
                win_idx_exp = win_idx.view(batch_size, 1, cfg.n_fft).expand(batch_size, cfg.num_rx_ant, cfg.n_fft)
                y_win = torch.gather(y_td[:, 0, :, :], dim=-1, index=win_idx_exp)
                y_fd = torch.fft.fftshift(torch.fft.fft(y_win, dim=-1, norm="ortho"), dim=-1)
                sym_grids.append(y_fd[:, :, self._ssb_sc_start : self._ssb_sc_end])

            # [B, Rx, 240, 4]
            y_ssb = torch.stack(sym_grids, dim=-1)
            frac_phase = 2.0 * math.pi * self._k_ssb_rel.view(1, 1, SSB_NUM_SUBCARRIERS, 1) * sto_frac.view(batch_size, 1, 1, 1) / float(cfg.n_fft)
            y_ssb = y_ssb * torch.complex(torch.cos(frac_phase), torch.sin(frac_phase))
            rx_bursts.append(y_ssb)

            # Effective ground-truth frequency response for burst k
            h_ofdm_6 = sc.time_to_ofdm_channel(h_t_k, self._rg_6sym, l_min=self._l_min)
            # [B, Rx, 240, 4]
            h_ssb = h_ofdm_6[:, 0, :, 0, 0, 1:5, self._ssb_sc_start : self._ssb_sc_end].permute(0, 1, 3, 2).contiguous()

            # Apply full STO + symbol-center CFO phase to h_true so rx ≈ h_true * tx_grid + noise
            sto_phase_all = 2.0 * math.pi * self._k_ssb_rel.view(1, 1, SSB_NUM_SUBCARRIERS, 1) * sto.view(batch_size, 1, 1, 1) / float(cfg.n_fft)
            sym_l_t = torch.arange(1, 5, dtype=torch.float32, device=dev).view(1, 1, 1, 4)
            t_sym_centers = t_burst_offset + (sym_l_t * sym_len + cfg.n_cp + 0.5 * cfg.n_fft) / float(cfg.sampling_frequency_hz)
            cfo_phase_eff = 2.0 * math.pi * cfo.view(batch_size, 1, 1, 1) * t_sym_centers
            eff_phase = sto_phase_all + cfo_phase_eff
            h_ssb = h_ssb * torch.complex(torch.cos(eff_phase), torch.sin(eff_phase))
            h_true_bursts.append(h_ssb)

        rx = torch.stack(rx_bursts, dim=1)  # [B, K, Rx, 240, 4]
        h_eff = torch.stack(h_true_bursts, dim=1)  # [B, K, Rx, 240, 4]

        gain = params["rx_gain_lin"]
        rx = rx * gain.view(batch_size, 1, 1, 1, 1)
        h_eff = h_eff * gain.view(batch_size, 1, 1, 1, 1)
        nv_eff = nv_base * (gain ** 2)

        rx = self._apply_adc_clip(rx, cfg.adc_clip_sigma)
        return rx.to(torch.complex64), h_eff.to(torch.complex64), nv_eff.to(torch.float32), ds_actual

    @torch.no_grad()
    def generate_batch(
        self,
        batch_size: int,
        *,
        start_realization_id: Optional[int] = None,
        seed: Optional[int] = None,
        tx_grid_fn: Optional[Callable[[int, int, torch.Tensor, torch.Tensor, torch.device], torch.Tensor]] = None,
    ) -> SSBChannelBatch:
        """Generate a batch of 5G NR SSB channel realizations on GPU."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")

        eff_seed = self.base_seed if seed is None else int(seed)
        if seed is not None:
            set_global_seed(eff_seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(eff_seed)

        params = self._sample_parameters(batch_size, start_realization_id, gen)
        if tx_grid_fn is not None:
            tx_grid = tx_grid_fn(
                batch_size,
                self.config.num_bursts,
                params["pci"],
                params["ssb_index"],
                self.device,
            ).to(device=self.device, dtype=torch.complex64)
        else:
            tx_grid = generate_default_tx_grid_batch(
                batch_size,
                self.config.num_bursts,
                params["pci"],
                params["ssb_index"],
                device=self.device,
                generator=gen,
            )

        if self.config.domain == "ofdm":
            rx, h_true, nv_true, ds_actual = self._run_ofdm_domain(params, tx_grid, batch_size)
        else:
            rx, h_true, nv_true, ds_actual = self._run_time_domain(params, tx_grid, batch_size, gen)

        return SSBChannelBatch(
            rx=rx,
            h_true=h_true,
            tx_grid=tx_grid,
            nv_true=nv_true,
            pci=params["pci"],
            ssb_index=params["ssb_index"],
            realization_id=params["realization_id"],
            snr_db=params["snr_db"],
            delay_spread_ns=ds_actual,
            doppler_hz=params["doppler_hz"],
            ue_speed_mps=params["ue_speed_mps"],
            cfo_hz=params["cfo_hz"],
            sto_samples=params["sto_samples"],
            channel_model=params["model_names"],
            meta={
                "domain": self.config.domain,
                "carrier_frequency_hz": self.config.carrier_frequency_hz,
                "num_bursts": self.config.num_bursts,
                "num_rx_ant": self.config.num_rx_ant,
                "num_tx_ant": self.config.num_tx_ant,
                "seed": eff_seed,
            },
        )


def generate_channel_batch(
    config: Union[ChannelConfig, Mapping[str, Any]],
    batch_size: int,
    **kwargs: Any,
) -> SSBChannelBatch:
    """Convenience wrapper to generate a single batch from a config."""
    cfg = config if isinstance(config, ChannelConfig) else ChannelConfig.from_dict(config)
    gen = SionnaSSBChannelGenerator(cfg)
    return gen.generate_batch(batch_size, **kwargs)


__all__ = [
    "ChannelConfig",
    "RealizationBatch",
    "SSBChannelBatch",
    "SSB_NUM_SUBCARRIERS",
    "SSB_NUM_SYMBOLS",
    "SUPPORTED_CDL_MODELS",
    "SUPPORTED_CHANNEL_MODELS",
    "SUPPORTED_SYSTEM_MODELS",
    "SUPPORTED_TDL_MODELS",
    "SionnaSSBChannelGenerator",
    "generate_channel_batch",
    "generate_default_tx_grid_batch",
]
