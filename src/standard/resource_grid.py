"""Sionna 2.2.1 ``sionna.phy.ofdm`` GPU ResourceGrid and OFDM transceiver wrappers for 5G NR SSB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import torch
from sionna.phy.ofdm import (
    OFDMDemodulator,
    OFDMModulator,
    PilotPattern,
    RemoveNulledSubcarriers,
    ResourceGrid,
    ResourceGridMapper,
)

from src.standard.sequences import (
    NUM_SSB_SUBCARRIERS,
    NUM_SSB_SYMBOLS,
    pbch_dmrs_sequence,
    pss_sequence,
    ssb_re_indices,
    ssb_re_masks,
    sss_sequence,
)
from src.utils.device import resolve_device

_VALID_PILOT_MODES = ("dmrs_only", "dmrs_sss", "dmrs_pss_sss")


@dataclass
class SSBResourceGridConfig:
    """Configuration for Sionna ``ResourceGrid`` hosting a 5G NR SSB."""

    fft_size: int = 1024
    subcarrier_spacing_hz: float = 30e3
    cyclic_prefix_length: int = 72
    num_tx: int = 1
    num_streams_per_tx: int = 1
    num_ssb_subcarriers: int = NUM_SSB_SUBCARRIERS
    num_ssb_symbols: int = NUM_SSB_SYMBOLS
    ssb_subcarrier_offset: Optional[int] = None
    pilot_mode: str = "dmrs_only"
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.num_ssb_subcarriers != NUM_SSB_SUBCARRIERS:
            raise ValueError(
                f"num_ssb_subcarriers must be {NUM_SSB_SUBCARRIERS}, got {self.num_ssb_subcarriers}."
            )
        if self.num_ssb_symbols != NUM_SSB_SYMBOLS:
            raise ValueError(f"num_ssb_symbols must be {NUM_SSB_SYMBOLS}, got {self.num_ssb_symbols}.")
        if self.fft_size < self.num_ssb_subcarriers:
            raise ValueError(
                f"fft_size ({self.fft_size}) must be >= num_ssb_subcarriers ({self.num_ssb_subcarriers})."
            )
        if self.ssb_subcarrier_offset is None:
            self.ssb_subcarrier_offset = (self.fft_size - self.num_ssb_subcarriers) // 2
        if not (0 <= self.ssb_subcarrier_offset <= self.fft_size - self.num_ssb_subcarriers):
            raise ValueError(
                f"ssb_subcarrier_offset ({self.ssb_subcarrier_offset}) out of valid range "
                f"[0, {self.fft_size - self.num_ssb_subcarriers}]."
            )
        if self.pilot_mode not in _VALID_PILOT_MODES:
            raise ValueError(f"pilot_mode must be one of {_VALID_PILOT_MODES}, got {self.pilot_mode!r}.")

    @property
    def guard_left(self) -> int:
        assert self.ssb_subcarrier_offset is not None
        return self.ssb_subcarrier_offset

    @property
    def guard_right(self) -> int:
        assert self.ssb_subcarrier_offset is not None
        return self.fft_size - self.num_ssb_subcarriers - self.ssb_subcarrier_offset


def build_ssb_pilot_pattern(
    pci: int,
    ssb_index: int = 0,
    pilot_mode: str = "dmrs_only",
    unit_pilots: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    l_max: int = 8,
    n_hf: int = 0,
) -> PilotPattern:
    """Build a Sionna ``PilotPattern`` for NR SSB (DM-RS, optionally + SSS / + PSS)."""
    if pilot_mode not in _VALID_PILOT_MODES:
        raise ValueError(f"pilot_mode must be one of {_VALID_PILOT_MODES}, got {pilot_mode!r}.")
    dev = resolve_device(device)

    masks = ssb_re_masks(pci=pci, device=dev)
    mask_2d = masks["dmrs"].clone()
    if pilot_mode in ("dmrs_sss", "dmrs_pss_sss"):
        mask_2d = mask_2d | masks["sss"]
    if pilot_mode == "dmrs_pss_sss":
        mask_2d = mask_2d | masks["pss"]

    # Sionna PilotPattern expects [num_tx, num_streams_per_tx, num_ofdm_symbols, num_effective_subcarriers]
    mask_4d = mask_2d.T.unsqueeze(0).unsqueeze(0)

    if unit_pilots:
        num_pilots = int(mask_4d.sum().item())
        pilots = torch.ones((1, 1, num_pilots), device=dev, dtype=torch.complex64)
    else:
        idx = ssb_re_indices(pci=pci, device=dev)
        pilot_grid = torch.zeros((NUM_SSB_SUBCARRIERS, NUM_SSB_SYMBOLS), device=dev, dtype=torch.complex64)
        k_dmrs, l_dmrs = idx["dmrs"]
        pilot_grid[k_dmrs, l_dmrs] = pbch_dmrs_sequence(
            pci=pci, ssb_index=ssb_index, l_max=l_max, n_hf=n_hf, device=dev, dtype=torch.complex64
        )
        if pilot_mode in ("dmrs_sss", "dmrs_pss_sss"):
            k_sss, l_sss = idx["sss"]
            pilot_grid[k_sss, l_sss] = sss_sequence(pci=pci, device=dev, dtype=torch.complex64)
        if pilot_mode == "dmrs_pss_sss":
            k_pss, l_pss = idx["pss"]
            pilot_grid[k_pss, l_pss] = pss_sequence(nid2=pci % 3, device=dev, dtype=torch.complex64)
        # Extract in (l, k) row-major order to match mask_4d
        pilots = pilot_grid.T[mask_2d.T].unsqueeze(0).unsqueeze(0)

    return PilotPattern(mask=mask_4d, pilots=pilots, device=dev)


def build_ssb_resource_grid(
    cfg: SSBResourceGridConfig,
    pci: int = 0,
    ssb_index: int = 0,
    unit_pilots: bool = False,
) -> ResourceGrid:
    """Build a Sionna ``ResourceGrid`` configured for 5G NR SSB."""
    dev = resolve_device(cfg.device)
    pilot_pattern = build_ssb_pilot_pattern(
        pci=pci,
        ssb_index=ssb_index,
        pilot_mode=cfg.pilot_mode,
        unit_pilots=unit_pilots,
        device=dev,
    )
    return ResourceGrid(
        num_ofdm_symbols=cfg.num_ssb_symbols,
        fft_size=cfg.fft_size,
        subcarrier_spacing=cfg.subcarrier_spacing_hz,
        num_tx=cfg.num_tx,
        num_streams_per_tx=cfg.num_streams_per_tx,
        cyclic_prefix_length=cfg.cyclic_prefix_length,
        num_guard_carriers=(cfg.guard_left, cfg.guard_right),
        dc_null=False,
        pilot_pattern=pilot_pattern,
        device=dev,
    )


class SSBOFDMTransceiver:
    """GPU-native Sionna 2.2.1 OFDM transceiver wrapper for 5G NR SSB."""

    def __init__(
        self,
        cfg: Optional[SSBResourceGridConfig] = None,
        pci: int = 0,
        ssb_index: int = 0,
        unit_pilots: bool = False,
    ) -> None:
        self.cfg = cfg if cfg is not None else SSBResourceGridConfig()
        self.device = resolve_device(self.cfg.device)
        self.pci = int(pci)
        self.ssb_index = int(ssb_index)

        self.resource_grid = build_ssb_resource_grid(
            self.cfg, pci=self.pci, ssb_index=self.ssb_index, unit_pilots=unit_pilots
        )
        self.rg_mapper = ResourceGridMapper(self.resource_grid, device=self.device)
        self.ofdm_modulator = OFDMModulator(
            cyclic_prefix_length=self.cfg.cyclic_prefix_length, device=self.device
        )
        self.ofdm_demodulator = OFDMDemodulator(
            fft_size=self.cfg.fft_size,
            l_min=0,
            cyclic_prefix_length=self.cfg.cyclic_prefix_length,
            device=self.device,
        )
        self.remove_nulled = RemoveNulledSubcarriers(self.resource_grid, device=self.device)

    def embed_ssb_to_grid(self, x_ssb: torch.Tensor) -> torch.Tensor:
        """Embed ``[..., 240, 4]`` or ``[..., 4, 240]`` SSB grid into ``[..., 4, fft_size]``."""
        if x_ssb.shape[-2:] == (self.cfg.num_ssb_subcarriers, self.cfg.num_ssb_symbols):
            x_lk = x_ssb.transpose(-2, -1)
        elif x_ssb.shape[-2:] == (self.cfg.num_ssb_symbols, self.cfg.num_ssb_subcarriers):
            x_lk = x_ssb
        else:
            raise ValueError(
                f"Expected trailing shape (240, 4) or (4, 240), got {tuple(x_ssb.shape)}."
            )

        out_shape = (*x_lk.shape[:-1], self.cfg.fft_size)
        grid = torch.zeros(out_shape, device=x_lk.device, dtype=x_lk.dtype)
        start = self.cfg.guard_left
        end = start + self.cfg.num_ssb_subcarriers
        grid[..., start:end] = x_lk
        return grid

    def extract_ssb_from_grid(self, y_rg: torch.Tensor) -> torch.Tensor:
        """Extract ``[..., 240, 4]`` SSB grid from ``[..., 4, fft_size]`` or ``[..., 4, 240]``."""
        if y_rg.shape[-2:] == (self.cfg.num_ssb_symbols, self.cfg.fft_size):
            start = self.cfg.guard_left
            end = start + self.cfg.num_ssb_subcarriers
            y_lk = y_rg[..., start:end]
        elif y_rg.shape[-2:] == (self.cfg.num_ssb_symbols, self.cfg.num_ssb_subcarriers):
            y_lk = y_rg
        else:
            raise ValueError(
                f"Expected trailing shape (4, {self.cfg.fft_size}) or (4, 240), got {tuple(y_rg.shape)}."
            )
        return y_lk.transpose(-2, -1)

    def modulate(self, x_rg: torch.Tensor) -> torch.Tensor:
        """Modulate frequency-domain grid ``[..., 4, fft_size]`` to time-domain OFDM samples."""
        return self.ofdm_modulator(x_rg)

    def demodulate(self, y_time: torch.Tensor, l_min: int = 0) -> torch.Tensor:
        """Demodulate time-domain OFDM samples back to ``[..., 4, fft_size]``."""
        if int(l_min) == 0:
            return self.ofdm_demodulator(y_time)
        demod = OFDMDemodulator(
            fft_size=self.cfg.fft_size,
            l_min=int(l_min),
            cyclic_prefix_length=self.cfg.cyclic_prefix_length,
            device=self.device,
        )
        return demod(y_time)


__all__ = [
    "SSBOFDMTransceiver",
    "SSBResourceGridConfig",
    "build_ssb_pilot_pattern",
    "build_ssb_resource_grid",
]
