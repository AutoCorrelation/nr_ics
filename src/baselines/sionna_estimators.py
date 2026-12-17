"""Sionna 2.2.1 built-in GPU-native channel estimators and PBCH equalizer for 5G NR SSB."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (
    LMMSEChannelEstimator,
    LMMSEEqualizer,
    LSChannelEstimator,
    ResourceGrid,
    tdl_freq_cov_mat,
    tdl_time_cov_mat,
)
import torch

from src.features.pilots import (
    VALID_PILOT_MODES,
    _normalize_batch_meta,
    extract_pilot_ls_grid,
)
from src.standard.resource_grid import SSBResourceGridConfig, build_ssb_resource_grid
from src.standard.sequences import (
    NUM_PBCH_DATA_RES,
    NUM_SSB_SUBCARRIERS,
    NUM_SSB_SYMBOLS,
    ssb_re_masks,
)
from src.utils.device import resolve_device

SPEED_OF_LIGHT_MPS = 299_792_458.0
DEFAULT_CARRIER_FREQ_HZ = 3.5e9
DEFAULT_SUBCARRIER_SPACING_HZ = 30e3
DEFAULT_FFT_SIZE = 1024
DEFAULT_CP_LENGTH = 72
DEFAULT_SAMPLING_FREQ_HZ = 30.72e6
DEFAULT_OFDM_SYMBOL_DURATION_S = (DEFAULT_FFT_SIZE + DEFAULT_CP_LENGTH) / DEFAULT_SAMPLING_FREQ_HZ


def _ensure_4d_rx(rx_ssb: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Normalize ``rx_ssb`` to ``[B, RxAnt, 240, 4]``."""
    if rx_ssb.shape[-2:] != (NUM_SSB_SUBCARRIERS, NUM_SSB_SYMBOLS):
        raise ValueError(
            f"Expected trailing shape ({NUM_SSB_SUBCARRIERS}, {NUM_SSB_SYMBOLS}), got {tuple(rx_ssb.shape)}."
        )
    orig_ndim = rx_ssb.ndim
    if orig_ndim == 2:
        return rx_ssb.unsqueeze(0).unsqueeze(0), orig_ndim
    if orig_ndim == 3:
        return rx_ssb.unsqueeze(0), orig_ndim
    if orig_ndim == 4:
        return rx_ssb, orig_ndim
    raise ValueError(f"Expected 2D..4D rx_ssb tensor, got {orig_ndim}D shape {tuple(rx_ssb.shape)}.")


def _restore_4d(tensor_4d: torch.Tensor, orig_ndim: int) -> torch.Tensor:
    if orig_ndim == 2:
        return tensor_4d[0, 0]
    if orig_ndim == 3:
        return tensor_4d[0]
    return tensor_4d


def _prepare_noise_var(
    noise_var: Union[float, torch.Tensor],
    batch_size: int,
    num_rx_ant: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize ``noise_var`` to ``[B, 1, RxAnt]`` float32 on ``device`` for Sionna estimators."""
    if isinstance(noise_var, (int, float)):
        nv = torch.full((batch_size, 1, num_rx_ant), float(noise_var), device=device, dtype=torch.float32)
        return nv.clamp(min=1e-10)

    nv_t = noise_var.to(device=device, dtype=torch.float32)
    if nv_t.ndim == 0:
        nv_t = nv_t.view(1, 1, 1).expand(batch_size, 1, num_rx_ant)
    elif nv_t.ndim == 1:
        if nv_t.shape[0] == 1:
            nv_t = nv_t.view(1, 1, 1).expand(batch_size, 1, num_rx_ant)
        elif nv_t.shape[0] == batch_size:
            nv_t = nv_t.view(batch_size, 1, 1).expand(batch_size, 1, num_rx_ant)
        else:
            raise ValueError(f"1D noise_var must have length 1 or {batch_size}, got {nv_t.shape[0]}.")
    elif nv_t.ndim == 2:
        if nv_t.shape == (batch_size, num_rx_ant):
            nv_t = nv_t.unsqueeze(1)
        elif nv_t.shape == (batch_size, 1):
            nv_t = nv_t.unsqueeze(1).expand(batch_size, 1, num_rx_ant)
        else:
            raise ValueError(
                f"2D noise_var must have shape ({batch_size}, {num_rx_ant}) or ({batch_size}, 1), got {tuple(nv_t.shape)}."
            )
    elif nv_t.ndim == 3:
        if nv_t.shape[0] == 1 and batch_size > 1:
            nv_t = nv_t.expand(batch_size, -1, -1)
        if nv_t.shape[2] == 1 and num_rx_ant > 1:
            nv_t = nv_t.expand(-1, -1, num_rx_ant)
    else:
        raise ValueError(f"Unsupported noise_var ndim={nv_t.ndim}, shape={tuple(nv_t.shape)}.")

    return nv_t.clamp(min=1e-10)


def estimate_noise_variance_blind(
    rx_ssb: torch.Tensor,
    pci: Union[int, Sequence[int], torch.Tensor],
    ssb_index: Union[int, Sequence[int], torch.Tensor] = 0,
    *,
    l_max: int = 8,
    n_hf: int = 0,
) -> torch.Tensor:
    """Blind GPU noise variance estimator from 2nd-order frequency differences on PBCH DM-RS.

    Scale-covariant (``rx * g`` -> ``nv * g^2``) and invariant to linear frequency fading
    and high Doppler. Returns ``[B, RxAnt]`` float32 tensor on ``rx_ssb.device``.
    """
    rx_4d, orig_ndim = _ensure_4d_rx(rx_ssb)
    dev = rx_4d.device
    batch_size, num_rx_ant = rx_4d.shape[0], rx_4d.shape[1]
    pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")

    h_ls, _ = extract_pilot_ls_grid(
        rx_4d,
        pci=pci_t,
        ssb_index=ssb_index,
        pilot_mode="dmrs_only",
        l_max=l_max,
        n_hf=n_hf,
    )

    nv_out = torch.empty((batch_size, num_rx_ant), device=dev, dtype=torch.float32)
    v_all = pci_t % 4
    for v in (0, 1, 2, 3):
        sel = torch.nonzero(v_all == v, as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        # Symbols l=1 and l=3 each have 60 evenly spaced DM-RS subcarriers (k = v, v+4, ..., v+236)
        k_dmrs_sym = torch.arange(v, NUM_SSB_SUBCARRIERS, 4, device=dev, dtype=torch.int64)
        h_l1 = h_ls[sel][:, :, k_dmrs_sym, 1]  # [B_v, RxAnt, 60]
        h_l3 = h_ls[sel][:, :, k_dmrs_sym, 3]  # [B_v, RxAnt, 60]

        d2_l1 = h_l1[..., 2:] - 2.0 * h_l1[..., 1:-1] + h_l1[..., :-2]
        d2_l3 = h_l3[..., 2:] - 2.0 * h_l3[..., 1:-1] + h_l3[..., :-2]

        # E[|h[m+2] - 2*h[m+1] + h[m]|^2] = (1 + 4 + 1) * sigma_n^2 = 6 * sigma_n^2
        p1 = (d2_l1.real.square() + d2_l1.imag.square()).mean(dim=-1)
        p3 = (d2_l3.real.square() + d2_l3.imag.square()).mean(dim=-1)
        nv_out[sel] = ((p1 + p3) * 0.5 / 6.0).clamp(min=1e-10)

    if orig_ndim == 2:
        return nv_out[0, 0]
    if orig_ndim == 3:
        return nv_out[0]
    return nv_out


def build_tr38901_covariance(
    channel_model: str,
    delay_spread_ns: float,
    speed_mps: float,
    carrier_frequency_hz: float = DEFAULT_CARRIER_FREQ_HZ,
    subcarrier_spacing_hz: float = DEFAULT_SUBCARRIER_SPACING_HZ,
    ofdm_symbol_duration_s: float = DEFAULT_OFDM_SYMBOL_DURATION_S,
    num_subcarriers: int = NUM_SSB_SUBCARRIERS,
    num_symbols: int = NUM_SSB_SYMBOLS,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cov_mat_freq, cov_mat_time)`` on GPU for TR 38.901 models.

    Uses Sionna's ``tdl_freq_cov_mat`` and ``tdl_time_cov_mat`` directly for ``TDL-A..E``,
    and causal exponential PDP + Jakes ``J0`` covariance tensors for ``CDL-A..E``,
    ``UMi``, ``UMa``, and ``RMa``.
    """
    dev = resolve_device(device)
    model_upper = str(channel_model).strip().upper()
    delay_spread_s = max(float(delay_spread_ns), 1e-3) * 1e-9
    speed_val = max(float(speed_mps), 0.0)

    if model_upper.startswith("TDL-"):
        profile = model_upper.split("-", 1)[1]
        cov_freq = tdl_freq_cov_mat(
            model=profile,
            subcarrier_spacing=float(subcarrier_spacing_hz),
            fft_size=int(num_subcarriers),
            delay_spread=delay_spread_s,
            precision="single",
            device=dev,
        )
        cov_time = tdl_time_cov_mat(
            model=profile,
            speed=speed_val,
            carrier_frequency=float(carrier_frequency_hz),
            ofdm_symbol_duration=float(ofdm_symbol_duration_s),
            num_ofdm_symbols=int(num_symbols),
            precision="single",
            device=dev,
        )
        return cov_freq, cov_time

    # Causal exponential PDP frequency covariance: R_f[i, j] = 1 / (1 + j * 2*pi * tau_rms * df * (i - j))
    k = torch.arange(int(num_subcarriers), device=dev, dtype=torch.float32)
    dk = k.unsqueeze(1) - k.unsqueeze(0)
    phase_f = 2.0 * math.pi * delay_spread_s * float(subcarrier_spacing_hz) * dk
    denom = torch.complex(torch.ones_like(phase_f), phase_f)
    cov_freq = (1.0 / denom).to(dtype=torch.complex64)

    # Jakes time covariance: R_t[i, j] = J0(2*pi * f_d * dt * (i - j))
    f_d = speed_val * float(carrier_frequency_hz) / SPEED_OF_LIGHT_MPS
    l_idx = torch.arange(int(num_symbols), device=dev, dtype=torch.float32)
    dl = l_idx.unsqueeze(1) - l_idx.unsqueeze(0)
    arg_t = 2.0 * math.pi * f_d * float(ofdm_symbol_duration_s) * dl
    cov_time_real = torch.special.bessel_j0(arg_t)
    cov_time = torch.complex(cov_time_real, torch.zeros_like(cov_time_real)).to(dtype=torch.complex64)
    return cov_freq, cov_time


class SionnaSSBEstimatorSuite:
    """GPU-native Sionna 2.2.1 LS, LMMSE (practical & oracle), and PBCH LMMSE Equalizer suite."""

    def __init__(
        self,
        *,
        fft_size: int = DEFAULT_FFT_SIZE,
        subcarrier_spacing_hz: float = DEFAULT_SUBCARRIER_SPACING_HZ,
        cyclic_prefix_length: int = DEFAULT_CP_LENGTH,
        carrier_frequency_hz: float = DEFAULT_CARRIER_FREQ_HZ,
        sampling_frequency_hz: float = DEFAULT_SAMPLING_FREQ_HZ,
        nominal_channel_model: str = "TDL-C",
        nominal_delay_spread_ns: float = 100.0,
        nominal_speed_mps: float = 3.0,
        l_max: int = 8,
        n_hf: int = 0,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.device = resolve_device(device)
        self.fft_size = int(fft_size)
        self.subcarrier_spacing_hz = float(subcarrier_spacing_hz)
        self.cyclic_prefix_length = int(cyclic_prefix_length)
        self.carrier_frequency_hz = float(carrier_frequency_hz)
        self.sampling_frequency_hz = float(sampling_frequency_hz)
        self.ofdm_symbol_duration_s = float(self.fft_size + self.cyclic_prefix_length) / self.sampling_frequency_hz

        self.nominal_channel_model = str(nominal_channel_model)
        self.nominal_delay_spread_ns = float(nominal_delay_spread_ns)
        self.nominal_speed_mps = float(nominal_speed_mps)
        self.l_max = int(l_max)
        self.n_hf = int(n_hf)

        self.guard_left = (self.fft_size - NUM_SSB_SUBCARRIERS) // 2
        self.guard_right = self.fft_size - NUM_SSB_SUBCARRIERS - self.guard_left
        self._stream_management = StreamManagement(np.array([[1]]), 1)

        self._rg_cache: Dict[Tuple[int, str], ResourceGrid] = {}
        self._ls_cache: Dict[Tuple[int, str, str], LSChannelEstimator] = {}
        self._lmmse_practical_cache: Dict[Tuple[int, str], LMMSEChannelEstimator] = {}
        self._eq_cache: Dict[Tuple[int, str], LMMSEEqualizer] = {}
        self._pbch_in_data_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    def _get_rg(self, v: int, pilot_mode: str) -> ResourceGrid:
        if pilot_mode not in VALID_PILOT_MODES:
            raise ValueError(f"pilot_mode must be one of {VALID_PILOT_MODES}, got {pilot_mode!r}.")
        key = (int(v) % 4, pilot_mode)
        if key not in self._rg_cache:
            cfg = SSBResourceGridConfig(
                fft_size=self.fft_size,
                subcarrier_spacing_hz=self.subcarrier_spacing_hz,
                cyclic_prefix_length=self.cyclic_prefix_length,
                pilot_mode=pilot_mode,
                device=self.device,
            )
            self._rg_cache[key] = build_ssb_resource_grid(
                cfg, pci=int(v) % 4, ssb_index=0, unit_pilots=True
            )
        return self._rg_cache[key]

    def _get_ls_estimator(self, v: int, pilot_mode: str, interpolation_type: str) -> LSChannelEstimator:
        key = (int(v) % 4, pilot_mode, str(interpolation_type))
        if key not in self._ls_cache:
            rg = self._get_rg(v, pilot_mode)
            self._ls_cache[key] = LSChannelEstimator(
                rg, interpolation_type=str(interpolation_type), precision="single", device=self.device
            )
        return self._ls_cache[key]

    def _get_lmmse_practical_estimator(self, v: int, pilot_mode: str) -> LMMSEChannelEstimator:
        key = (int(v) % 4, pilot_mode)
        if key not in self._lmmse_practical_cache:
            rg = self._get_rg(v, pilot_mode)
            cov_freq, cov_time = build_tr38901_covariance(
                channel_model=self.nominal_channel_model,
                delay_spread_ns=self.nominal_delay_spread_ns,
                speed_mps=self.nominal_speed_mps,
                carrier_frequency_hz=self.carrier_frequency_hz,
                subcarrier_spacing_hz=self.subcarrier_spacing_hz,
                ofdm_symbol_duration_s=self.ofdm_symbol_duration_s,
                device=self.device,
            )
            self._lmmse_practical_cache[key] = LMMSEChannelEstimator(
                rg, cov_time, cov_freq, order="t-f", precision="single", device=self.device
            )
        return self._lmmse_practical_cache[key]

    def _get_equalizer(self, v: int, pilot_mode: str) -> Tuple[LMMSEEqualizer, torch.Tensor]:
        key = (int(v) % 4, pilot_mode)
        if key not in self._eq_cache:
            rg = self._get_rg(v, pilot_mode)
            self._eq_cache[key] = LMMSEEqualizer(
                rg, self._stream_management, precision="single", device=self.device
            )
            pilot_mask_lk = rg.pilot_pattern.mask[0, 0].to(dtype=torch.bool, device=self.device)
            pbch_mask_lk = ssb_re_masks(pci=int(v) % 4, device=self.device)["pbch"].T
            self._pbch_in_data_cache[key] = pbch_mask_lk[~pilot_mask_lk]
        return self._eq_cache[key], self._pbch_in_data_cache[key]

    def _embed_to_sionna_rg(self, x_ssb: torch.Tensor) -> torch.Tensor:
        """Embed ``[B, RxAnt, 240, 4]`` into ``[B, 1, RxAnt, 4, fft_size]``."""
        b, rx_ant = x_ssb.shape[0], x_ssb.shape[1]
        grid = torch.zeros(
            (b, 1, rx_ant, NUM_SSB_SYMBOLS, self.fft_size),
            device=x_ssb.device,
            dtype=torch.complex64,
        )
        grid[:, 0, :, :, self.guard_left : self.guard_left + NUM_SSB_SUBCARRIERS] = x_ssb.transpose(-2, -1)
        return grid

    def _prepare_derotated_rx(
        self,
        rx_4d: torch.Tensor,
        pci_t: torch.Tensor,
        ssb_t: torch.Tensor,
        pilot_mode: str,
    ) -> torch.Tensor:
        """De-rotate received pilot REs by ``conj(p_true)`` so unit-pilot Sionna grids apply."""
        h_ls_sparse, pilot_mask = extract_pilot_ls_grid(
            rx_4d,
            pci=pci_t,
            ssb_index=ssb_t,
            pilot_mode=pilot_mode,
            l_max=self.l_max,
            n_hf=self.n_hf,
        )
        return torch.where(pilot_mask, h_ls_sparse, rx_4d.to(dtype=torch.complex64))

    def estimate_ls(
        self,
        rx_ssb: torch.Tensor,
        pci: Union[int, Sequence[int], torch.Tensor],
        ssb_index: Union[int, Sequence[int], torch.Tensor] = 0,
        noise_var: Optional[Union[float, torch.Tensor]] = None,
        *,
        pilot_mode: str = "dmrs_only",
        interpolation_type: str = "nn",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run Sionna ``LSChannelEstimator`` with mixed-PCI GPU batching."""
        rx_4d, orig_ndim = _ensure_4d_rx(rx_ssb)
        rx_4d = rx_4d.to(device=self.device)
        dev = rx_4d.device
        batch_size, num_rx_ant = rx_4d.shape[0], rx_4d.shape[1]
        pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")
        ssb_t = _normalize_batch_meta(ssb_index, batch_size, dev, "ssb_index")

        if noise_var is None:
            nv_raw = estimate_noise_variance_blind(rx_4d, pci_t, ssb_t, l_max=self.l_max, n_hf=self.n_hf)
        else:
            nv_raw = noise_var
        nv_3d = _prepare_noise_var(nv_raw, batch_size, num_rx_ant, dev)

        rx_derot = self._prepare_derotated_rx(rx_4d, pci_t, ssb_t, pilot_mode)
        h_out = torch.empty_like(rx_4d, dtype=torch.complex64)
        e_out = torch.empty(rx_4d.shape, device=dev, dtype=torch.float32)

        v_all = pci_t % 4
        for v in (0, 1, 2, 3):
            sel = torch.nonzero(v_all == v, as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            est = self._get_ls_estimator(v, pilot_mode, interpolation_type)
            y_rg = self._embed_to_sionna_rg(rx_derot[sel])
            h_hat, err_var = est(y_rg, nv_3d[sel])
            h_out[sel] = h_hat[:, 0, :, 0, 0, :, :].transpose(-2, -1)
            e_out[sel] = err_var[:, 0, :, 0, 0, :, :].transpose(-2, -1).real

        return _restore_4d(h_out, orig_ndim), _restore_4d(e_out, orig_ndim)

    def estimate_lmmse_practical(
        self,
        rx_ssb: torch.Tensor,
        pci: Union[int, Sequence[int], torch.Tensor],
        ssb_index: Union[int, Sequence[int], torch.Tensor] = 0,
        noise_var: Optional[Union[float, torch.Tensor]] = None,
        *,
        pilot_mode: str = "dmrs_only",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run Sionna ``LMMSEChannelEstimator`` with cached nominal covariance & blind noise variance."""
        rx_4d, orig_ndim = _ensure_4d_rx(rx_ssb)
        rx_4d = rx_4d.to(device=self.device)
        dev = rx_4d.device
        batch_size, num_rx_ant = rx_4d.shape[0], rx_4d.shape[1]
        pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")
        ssb_t = _normalize_batch_meta(ssb_index, batch_size, dev, "ssb_index")

        if noise_var is None:
            nv_raw = estimate_noise_variance_blind(rx_4d, pci_t, ssb_t, l_max=self.l_max, n_hf=self.n_hf)
        else:
            nv_raw = noise_var
        nv_3d = _prepare_noise_var(nv_raw, batch_size, num_rx_ant, dev)

        rx_derot = self._prepare_derotated_rx(rx_4d, pci_t, ssb_t, pilot_mode)
        h_out = torch.empty_like(rx_4d, dtype=torch.complex64)
        e_out = torch.empty(rx_4d.shape, device=dev, dtype=torch.float32)

        v_all = pci_t % 4
        for v in (0, 1, 2, 3):
            sel = torch.nonzero(v_all == v, as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            est = self._get_lmmse_practical_estimator(v, pilot_mode)
            y_rg = self._embed_to_sionna_rg(rx_derot[sel])
            h_hat, err_var = est(y_rg, nv_3d[sel])
            h_out[sel] = h_hat[:, 0, :, 0, 0, :, :].transpose(-2, -1)
            e_out[sel] = err_var[:, 0, :, 0, 0, :, :].transpose(-2, -1).real

        return _restore_4d(h_out, orig_ndim), _restore_4d(e_out, orig_ndim)

    def estimate_lmmse_oracle(
        self,
        rx_ssb: torch.Tensor,
        pci: Union[int, Sequence[int], torch.Tensor],
        ssb_index: Union[int, Sequence[int], torch.Tensor],
        nv_true: Union[float, torch.Tensor],
        channel_model: Union[str, Sequence[str]],
        delay_spread_ns: Union[float, Sequence[float], torch.Tensor],
        speed_mps: Union[float, Sequence[float], torch.Tensor],
        *,
        pilot_mode: str = "dmrs_only",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run Sionna ``LMMSEChannelEstimator`` using ground-truth channel statistics & ``nv_true``."""
        rx_4d, orig_ndim = _ensure_4d_rx(rx_ssb)
        rx_4d = rx_4d.to(device=self.device)
        dev = rx_4d.device
        batch_size, num_rx_ant = rx_4d.shape[0], rx_4d.shape[1]
        pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")
        ssb_t = _normalize_batch_meta(ssb_index, batch_size, dev, "ssb_index")
        nv_3d = _prepare_noise_var(nv_true, batch_size, num_rx_ant, dev)

        if isinstance(channel_model, str):
            models = [channel_model] * batch_size
        else:
            models = [str(m) for m in channel_model]
            if len(models) == 1 and batch_size > 1:
                models = models * batch_size

        if isinstance(delay_spread_ns, (int, float)):
            ds_list = [float(delay_spread_ns)] * batch_size
        elif isinstance(delay_spread_ns, torch.Tensor):
            ds_list = [float(x) for x in delay_spread_ns.reshape(-1).tolist()]
        else:
            ds_list = [float(x) for x in delay_spread_ns]
        if len(ds_list) == 1 and batch_size > 1:
            ds_list = ds_list * batch_size
        if len(ds_list) != batch_size:
            raise ValueError(f"delay_spread_ns must have length 1 or {batch_size}, got {len(ds_list)}.")

        if isinstance(speed_mps, (int, float)):
            sp_list = [float(speed_mps)] * batch_size
        elif isinstance(speed_mps, torch.Tensor):
            sp_list = [float(x) for x in speed_mps.reshape(-1).tolist()]
        else:
            sp_list = [float(x) for x in speed_mps]
        if len(sp_list) == 1 and batch_size > 1:
            sp_list = sp_list * batch_size
        if len(sp_list) != batch_size:
            raise ValueError(f"speed_mps must have length 1 or {batch_size}, got {len(sp_list)}.")

        rx_derot = self._prepare_derotated_rx(rx_4d, pci_t, ssb_t, pilot_mode)
        h_out = torch.empty_like(rx_4d, dtype=torch.complex64)
        e_out = torch.empty(rx_4d.shape, device=dev, dtype=torch.float32)

        v_list = (pci_t % 4).tolist()
        groups: Dict[Tuple[int, str, float, float], list[int]] = {}
        for i in range(batch_size):
            key = (int(v_list[i]), models[i], ds_list[i], sp_list[i])
            groups.setdefault(key, []).append(i)

        dev_str = resolve_device(dev)
        for (v, model_name, ds_ns, spd_mps), idx_list in groups.items():
            sel = torch.tensor(idx_list, device=dev, dtype=torch.int64)
            rg = self._get_rg(v, pilot_mode)
            cov_freq, cov_time = build_tr38901_covariance(
                channel_model=model_name,
                delay_spread_ns=ds_ns,
                speed_mps=spd_mps,
                carrier_frequency_hz=self.carrier_frequency_hz,
                subcarrier_spacing_hz=self.subcarrier_spacing_hz,
                ofdm_symbol_duration_s=self.ofdm_symbol_duration_s,
                device=dev_str,
            )
            est = LMMSEChannelEstimator(
                rg, cov_time, cov_freq, order="t-f", precision="single", device=dev_str
            )
            y_rg = self._embed_to_sionna_rg(rx_derot[sel])
            h_hat, err_var = est(y_rg, nv_3d[sel])
            h_out[sel] = h_hat[:, 0, :, 0, 0, :, :].transpose(-2, -1)
            e_out[sel] = err_var[:, 0, :, 0, 0, :, :].transpose(-2, -1).real

        return _restore_4d(h_out, orig_ndim), _restore_4d(e_out, orig_ndim)

    def equalize_pbch(
        self,
        rx_ssb: torch.Tensor,
        h_est: torch.Tensor,
        err_var: torch.Tensor,
        pci: Union[int, Sequence[int], torch.Tensor],
        noise_var: Union[float, torch.Tensor],
        *,
        pilot_mode: str = "dmrs_only",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Equalize PBCH REs using Sionna ``LMMSEEqualizer`` (supports 1T1R and 1T4R SIMO).

        Returns ``(eq_pbch [B, 432], no_eff [B, 432])`` on GPU.
        """
        rx_4d, orig_ndim = _ensure_4d_rx(rx_ssb)
        rx_4d = rx_4d.to(device=self.device)
        h_4d, _ = _ensure_4d_rx(h_est)
        h_4d = h_4d.to(device=self.device)
        e_4d, _ = _ensure_4d_rx(err_var)
        e_4d = e_4d.to(device=self.device)
        dev = rx_4d.device
        batch_size, num_rx_ant = rx_4d.shape[0], rx_4d.shape[1]

        pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")
        nv_3d = _prepare_noise_var(noise_var, batch_size, num_rx_ant, dev)

        eq_out = torch.empty((batch_size, NUM_PBCH_DATA_RES), device=dev, dtype=torch.complex64)
        no_out = torch.empty((batch_size, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32)

        v_all = pci_t % 4
        for v in (0, 1, 2, 3):
            sel = torch.nonzero(v_all == v, as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            eq, pbch_in_data = self._get_equalizer(v, pilot_mode)
            y_rg = self._embed_to_sionna_rg(rx_4d[sel])
            h_in = h_4d[sel].transpose(-2, -1).unsqueeze(1).unsqueeze(3).unsqueeze(3)
            e_in = e_4d[sel].transpose(-2, -1).unsqueeze(1).unsqueeze(3).unsqueeze(3).clamp(min=0.0)
            x_hat, no_eff = eq(y_rg, h_in, e_in, nv_3d[sel])
            eq_out[sel] = x_hat[:, 0, 0, pbch_in_data]
            no_out[sel] = no_eff[:, 0, 0, pbch_in_data].real

        if orig_ndim in (2, 3):
            return eq_out[0], no_out[0]
        return eq_out, no_out

    def estimate_multiburst(
        self,
        rx_multiburst: torch.Tensor,
        pci: Union[int, Sequence[int], torch.Tensor],
        ssb_index: Union[int, Sequence[int], torch.Tensor] = 0,
        method: str = "lmmse_practical",
        noise_var: Optional[Union[float, torch.Tensor]] = None,
        *,
        pilot_mode: str = "dmrs_only",
        interpolation_type: str = "nn",
        channel_model: Optional[Union[str, Sequence[str]]] = None,
        delay_spread_ns: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
        speed_mps: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply per-burst channel estimation across ``[B, K, RxAnt, 240, 4]``."""
        if rx_multiburst.ndim != 5:
            raise ValueError(
                f"Expected 5D tensor [B, K, RxAnt, 240, 4], got shape {tuple(rx_multiburst.shape)}."
            )
        b, k, rx_ant, n_sc, n_sym = rx_multiburst.shape
        dev = rx_multiburst.device

        pci_t = _normalize_batch_meta(pci, b, dev, "pci").unsqueeze(1).expand(b, k).reshape(b * k)
        ssb_t = _normalize_batch_meta(ssb_index, b, dev, "ssb_index").unsqueeze(1).expand(b, k).reshape(b * k)
        rx_flat = rx_multiburst.reshape(b * k, rx_ant, n_sc, n_sym)

        nv_flat: Optional[Union[float, torch.Tensor]] = None
        if isinstance(noise_var, torch.Tensor):
            if noise_var.ndim >= 1 and noise_var.shape[0] == b:
                if noise_var.ndim == 1:
                    nv_flat = noise_var.unsqueeze(1).expand(b, k).reshape(b * k)
                elif noise_var.ndim == 2 and noise_var.shape[1] == k:
                    nv_flat = noise_var.reshape(b * k)
                elif noise_var.ndim == 2:
                    nv_flat = noise_var.unsqueeze(1).expand(b, k, -1).reshape(b * k, -1)
                else:
                    nv_flat = noise_var.reshape(b * k, *noise_var.shape[2:])
            else:
                nv_flat = noise_var
        else:
            nv_flat = noise_var

        if method == "ls":
            h_flat, e_flat = self.estimate_ls(
                rx_flat, pci_t, ssb_t, noise_var=nv_flat, pilot_mode=pilot_mode, interpolation_type=interpolation_type
            )
        elif method == "lmmse_practical":
            h_flat, e_flat = self.estimate_lmmse_practical(
                rx_flat, pci_t, ssb_t, noise_var=nv_flat, pilot_mode=pilot_mode
            )
        elif method == "lmmse_oracle":
            if nv_flat is None or channel_model is None or delay_spread_ns is None or speed_mps is None:
                raise ValueError(
                    "lmmse_oracle requires noise_var (nv_true), channel_model, delay_spread_ns, and speed_mps."
                )
            models_flat = (
                channel_model
                if isinstance(channel_model, str)
                else [m for m in channel_model for _ in range(k)]
            )
            if isinstance(delay_spread_ns, torch.Tensor):
                ds_flat: Union[float, Sequence[float], torch.Tensor] = (
                    delay_spread_ns.unsqueeze(1).expand(b, k).reshape(b * k)
                )
            elif isinstance(delay_spread_ns, (int, float)):
                ds_flat = float(delay_spread_ns)
            else:
                ds_seq = [float(x) for x in delay_spread_ns]
                ds_flat = [x for x in ds_seq for _ in range(k)] if len(ds_seq) == b else ds_seq

            if isinstance(speed_mps, torch.Tensor):
                sp_flat: Union[float, Sequence[float], torch.Tensor] = (
                    speed_mps.unsqueeze(1).expand(b, k).reshape(b * k)
                )
            elif isinstance(speed_mps, (int, float)):
                sp_flat = float(speed_mps)
            else:
                sp_seq = [float(x) for x in speed_mps]
                sp_flat = [x for x in sp_seq for _ in range(k)] if len(sp_seq) == b else sp_seq
            h_flat, e_flat = self.estimate_lmmse_oracle(
                rx_flat,
                pci_t,
                ssb_t,
                nv_true=nv_flat,
                channel_model=models_flat,
                delay_spread_ns=ds_flat,
                speed_mps=sp_flat,
                pilot_mode=pilot_mode,
            )
        else:
            raise ValueError(f"Unsupported method {method!r}; expected 'ls', 'lmmse_practical', or 'lmmse_oracle'.")

        return h_flat.reshape(b, k, rx_ant, n_sc, n_sym), e_flat.reshape(b, k, rx_ant, n_sc, n_sym)


__all__ = [
    "SionnaSSBEstimatorSuite",
    "build_tr38901_covariance",
    "estimate_noise_variance_blind",
]
