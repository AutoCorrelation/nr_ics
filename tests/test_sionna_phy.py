"""Unit tests for Sionna 2.2.1 PHY mapping, ResourceGrid, and OFDM modulation/demodulation."""

from __future__ import annotations

import math

import pytest
import torch
from sionna.phy.mapping import Mapper

from src.standard.bch import generate_ssb_tx_grid_batch, pbch_decode_batch
from src.standard.resource_grid import (
    SSBOFDMTransceiver,
    SSBResourceGridConfig,
    build_ssb_pilot_pattern,
    build_ssb_resource_grid,
)
from src.standard.sequences import map_ssb_grid, ssb_re_indices


def _devices_to_test(cuda_available: bool) -> list[str]:
    return ["cpu", "cuda:0"] if cuda_available else ["cpu"]


def test_sionna_qpsk_mapper_matches_ts38211_sec513(cuda_available: bool) -> None:
    """Verify Sionna Mapper('qam', 2) matches ((1 - 2*b0) + j*(1 - 2*b1)) / sqrt(2)."""
    bits = torch.tensor([[0, 0, 0, 1, 1, 0, 1, 1]], dtype=torch.float32)
    expected = torch.tensor(
        [[1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]], dtype=torch.complex64
    ) / math.sqrt(2.0)

    for dev in _devices_to_test(cuda_available):
        mapper = Mapper("qam", 2, device=dev)
        syms = mapper(bits.to(dev))
        assert torch.allclose(syms.cpu(), expected, atol=1e-6)


@pytest.mark.parametrize(
    ("pilot_mode", "expected_pilots"),
    [
        ("dmrs_only", 144),
        ("dmrs_sss", 144 + 127),
        ("dmrs_pss_sss", 144 + 127 + 127),
    ],
)
def test_build_ssb_pilot_pattern_modes(
    pilot_mode: str, expected_pilots: int, compute_device: str
) -> None:
    pp = build_ssb_pilot_pattern(pci=77, ssb_index=1, pilot_mode=pilot_mode, device=compute_device)
    assert pp.mask.shape == (1, 1, 4, 240)
    assert pp.pilots.shape == (1, 1, expected_pilots)
    assert int(pp.mask.sum().item()) == expected_pilots

    pp_unit = build_ssb_pilot_pattern(
        pci=77, ssb_index=1, pilot_mode=pilot_mode, unit_pilots=True, device=compute_device
    )
    assert torch.allclose(pp_unit.pilots, torch.ones_like(pp_unit.pilots))

    # Verify non-unit pilot symbols match 3GPP TS 38.211 (l, k) frequency-first order in map_ssb_grid
    dummy_pbch = torch.zeros(432, device=compute_device, dtype=torch.complex64)
    tx_grid = map_ssb_grid(pci=77, pbch_symbols=dummy_pbch, ssb_index=1, l_max=8, n_hf=0)
    expected_syms = tx_grid.T[pp.mask[0, 0].to(dtype=torch.bool)]
    assert torch.allclose(pp.pilots[0, 0], expected_syms, atol=1e-6)


def test_build_ssb_resource_grid_config(compute_device: str) -> None:
    cfg = SSBResourceGridConfig(device=compute_device)
    assert cfg.ssb_subcarrier_offset == (1024 - 240) // 2 == 392
    assert cfg.guard_left == 392
    assert cfg.guard_right == 392

    rg = build_ssb_resource_grid(cfg, pci=12, ssb_index=0)
    assert rg.fft_size == 1024
    assert rg.num_ofdm_symbols == 4
    assert rg.num_effective_subcarriers == 240
    assert rg.dc_null is False
    assert tuple(rg.num_guard_carriers) == (392, 392)
    assert rg.num_data_symbols == 960 - 144


def test_ssb_ofdm_transceiver_roundtrip_and_pbch_decode(cuda_available: bool) -> None:
    pci = 205
    ssb_idx = 2
    for dev in _devices_to_test(cuda_available):
        cfg = SSBResourceGridConfig(device=dev)
        txrx = SSBOFDMTransceiver(cfg=cfg, pci=pci, ssb_index=ssb_idx)

        payload = torch.randint(0, 2, (4, 32), device=dev, dtype=torch.int64)
        ssb_grid = generate_ssb_tx_grid_batch(
            payload, pci=pci, ssb_index=ssb_idx, l_max=8, device=dev
        )  # [4, 240, 4]

        x_rg = txrx.embed_ssb_to_grid(ssb_grid)  # [4, 4, 1024]
        assert x_rg.shape == (4, 4, 1024)

        y_time = txrx.modulate(x_rg)
        assert y_time.shape == (4, 4 * (1024 + 72))

        y_rg = txrx.demodulate(y_time)
        assert y_rg.shape == (4, 4, 1024)
        assert torch.allclose(x_rg, y_rg, atol=1e-5)

        rx_ssb = txrx.extract_ssb_from_grid(y_rg)
        assert rx_ssb.shape == (4, 240, 4)
        assert torch.allclose(ssb_grid, rx_ssb, atol=1e-5)

        k_pbch, l_pbch = ssb_re_indices(pci=pci, device=dev)["pbch"]
        rx_pbch = rx_ssb[:, k_pbch, l_pbch]
        decoded, crc_ok = pbch_decode_batch(
            rx_pbch, pci=pci, ssb_index=ssb_idx, l_max=8, noise_var=1e-3, device=dev
        )
        assert torch.all(crc_ok)
        assert torch.equal(decoded, payload)
