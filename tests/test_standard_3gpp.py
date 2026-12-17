"""Unit tests for 3GPP TS 38.211 / 38.212 / 38.213 NR SSB/PBCH/DM-RS standards."""

from __future__ import annotations

import pytest
import torch
from sionna.phy.fec.crc import CRCEncoder
from sionna.phy.nr.utils import generate_prng_seq

from src.standard.bch import (
    BCHDecodeResult,
    bch_encode,
    bch_encode_batch,
    bch_payload_deinterleave,
    bch_payload_generate,
    bch_payload_interleave,
    bch_payload_scramble,
    generate_ssb_tx_grid_batch,
    pbch_decode,
    pbch_decode_batch,
    pbch_encode,
    pbch_encode_batch,
)
from src.standard.sequences import (
    NUM_PBCH_DATA_RES,
    NUM_PBCH_DMRS_RES,
    NUM_PSS_RES,
    NUM_SSB_SUBCARRIERS,
    NUM_SSB_SYMBOLS,
    NUM_SSS_RES,
    NUM_ZERO_RES,
    gold_sequence,
    gold_sequence_batch,
    map_ssb_grid,
    pbch_dmrs_c_init,
    pbch_dmrs_sequence,
    pss_sequence,
    ssb_re_indices,
    ssb_re_masks,
    sss_sequence,
)


def _devices_to_test(cuda_available: bool) -> list[str]:
    return ["cpu", "cuda:0"] if cuda_available else ["cpu"]


@pytest.mark.parametrize("pci", [0, 1, 2, 3, 123, 504, 1007])
def test_ssb_re_counts_and_disjointness(pci: int, compute_device: str) -> None:
    masks = ssb_re_masks(pci=pci, device=compute_device)
    assert int(masks["pss"].sum().item()) == NUM_PSS_RES == 127
    assert int(masks["sss"].sum().item()) == NUM_SSS_RES == 127
    assert int(masks["zero"].sum().item()) == NUM_ZERO_RES == 130
    assert int(masks["dmrs"].sum().item()) == NUM_PBCH_DMRS_RES == 144
    assert int(masks["pbch"].sum().item()) == NUM_PBCH_DATA_RES == 432

    total = 127 + 127 + 130 + 144 + 432
    assert total == 960 == NUM_SSB_SUBCARRIERS * NUM_SSB_SYMBOLS

    # Pairwise disjoint and complete union
    stack = torch.stack(list(masks.values()), dim=0).to(torch.int32)
    assert torch.all(stack.sum(dim=0) == 1)

    # Verify symbol placement
    assert torch.all(masks["pss"][56:183, 0])
    assert torch.all(masks["sss"][56:183, 2])
    assert not torch.any(masks["dmrs"][:, 0])
    assert not torch.any(masks["pbch"][:, 0])


@pytest.mark.parametrize("c_init", [0, 1, 42, 1007, 123456789, (1 << 31) - 1])
def test_gold_sequence_matches_sionna_prng(c_init: int, cuda_available: bool) -> None:
    length = 864
    ref = torch.tensor(generate_prng_seq(length, c_init), dtype=torch.int64)
    for dev in _devices_to_test(cuda_available):
        seq = gold_sequence(length=length, c_init=c_init, device=dev)
        assert seq.device.type == dev.split(":")[0]
        assert torch.equal(seq.cpu(), ref)


def test_gold_sequence_batch_equivalence(cuda_available: bool) -> None:
    c_inits = [0, 17, 504, 1007, 987654321]
    length = 288
    refs = torch.stack([torch.tensor(generate_prng_seq(length, c), dtype=torch.int64) for c in c_inits])
    for dev in _devices_to_test(cuda_available):
        batch = gold_sequence_batch(length=length, c_init=c_inits, device=dev)
        assert batch.shape == (len(c_inits), length)
        assert torch.equal(batch.cpu(), refs)


def test_pss_sss_and_dmrs_properties(compute_device: str) -> None:
    for nid2 in (0, 1, 2):
        pss = pss_sequence(nid2=nid2, device=compute_device)
        assert pss.shape == (127,)
        assert torch.allclose(pss.abs(), torch.ones(127, device=compute_device), atol=1e-6)
        assert torch.allclose(pss.imag, torch.zeros(127, device=compute_device), atol=1e-6)

    sss0 = sss_sequence(pci=0, device=compute_device)
    sss1 = sss_sequence(pci=1, device=compute_device)
    assert sss0.shape == (127,)
    assert torch.allclose(sss0.abs(), torch.ones(127, device=compute_device), atol=1e-6)
    # Cross-correlation should be much smaller than autocorrelation (127)
    assert torch.abs(torch.vdot(sss0, sss1)).item() < 30.0

    # DM-RS unit power and l_max=4 half-frame dependence
    dmrs_hf0 = pbch_dmrs_sequence(pci=100, ssb_index=2, l_max=4, n_hf=0, device=compute_device)
    dmrs_hf1 = pbch_dmrs_sequence(pci=100, ssb_index=2, l_max=4, n_hf=1, device=compute_device)
    assert dmrs_hf0.shape == (144,)
    assert torch.allclose(dmrs_hf0.abs(), torch.ones(144, device=compute_device), atol=1e-5)
    assert not torch.allclose(dmrs_hf0, dmrs_hf1)
    assert pbch_dmrs_c_init(pci=100, ssb_index=2, l_max=4, n_hf=0) != pbch_dmrs_c_init(
        pci=100, ssb_index=2, l_max=4, n_hf=1
    )


def test_crc24c_polynomial_ts38212(compute_device: str) -> None:
    """Verify Sionna CRCEncoder('CRC24C', k=32) against TS 38.212 Sec. 5.1 poly 0x1B2B117."""
    poly = 0x1B2B117
    crc_enc = CRCEncoder("CRC24C", k=32, device=compute_device)
    bits = torch.randint(0, 2, (4, 32), device=compute_device, dtype=torch.float32)
    out = crc_enc(bits).to(torch.int64).cpu()

    for row in out:
        reg = 0
        for b in row[:32].tolist():
            msb = (reg >> 23) & 1
            reg = ((reg << 1) | int(b)) & 0xFFFFFF
            if msb:
                reg ^= poly & 0xFFFFFF
        for _ in range(24):
            msb = (reg >> 23) & 1
            reg = (reg << 1) & 0xFFFFFF
            if msb:
                reg ^= poly & 0xFFFFFF
        expected_crc = [(reg >> (23 - i)) & 1 for i in range(24)]
        assert row[32:].tolist() == expected_crc


@pytest.mark.parametrize("l_max", [4, 8, 64])
def test_bch_payload_interleave_and_scramble_roundtrip(l_max: int, compute_device: str) -> None:
    mib = torch.randint(0, 2, (6, 24), device=compute_device, dtype=torch.int64)
    payload = bch_payload_generate(
        mib, sfn=1023, n_hf=1, ssb_index=min(3, l_max - 1), l_max=l_max, k_ssb_msb=1
    )
    assert payload.shape == (6, 32)

    a_bar = bch_payload_interleave(payload, l_max=l_max)
    assert torch.equal(bch_payload_deinterleave(a_bar, l_max=l_max), payload)

    a_scr = bch_payload_scramble(a_bar, pci=257, l_max=l_max)
    a_descr = bch_payload_scramble(a_scr, pci=257, l_max=l_max, nu=None)
    assert torch.equal(a_descr, a_bar)


@pytest.mark.parametrize("l_max", [4, 8, 64])
def test_pbch_single_and_batch_roundtrip(l_max: int, cuda_available: bool) -> None:
    for dev in _devices_to_test(cuda_available):
        pci = 333
        ssb_idx = 2 if l_max == 4 else (5 if l_max == 8 else 45)

        # Single-sample round-trip
        payload1 = torch.randint(0, 2, (32,), device=dev, dtype=torch.int64)
        e1 = bch_encode(payload1, pci=pci, l_max=l_max, device=dev)
        assert e1.shape == (864,)
        syms1 = pbch_encode(payload1, pci=pci, ssb_index=ssb_idx, l_max=l_max, device=dev)
        assert syms1.shape == (432,)
        res1 = pbch_decode(syms1, pci=pci, ssb_index=ssb_idx, l_max=l_max, noise_var=1e-2, device=dev)
        assert isinstance(res1, BCHDecodeResult)
        assert res1.crc_ok is True
        assert torch.equal(res1.payload_bits, payload1)

        # Batched round-trip with AWGN (SNR = 10 dB -> noise_var = 0.1)
        payload_b = torch.randint(0, 2, (16, 32), device=dev, dtype=torch.int64)
        e_b = bch_encode_batch(payload_b, pci=pci, l_max=l_max, device=dev)
        assert e_b.shape == (16, 864)
        syms_b = pbch_encode_batch(payload_b, pci=pci, ssb_index=ssb_idx, l_max=l_max, device=dev)
        assert syms_b.shape == (16, 432)

        noise_var = 0.1
        noise = (
            torch.randn(syms_b.shape, device=dev, dtype=torch.float32)
            + 1j * torch.randn(syms_b.shape, device=dev, dtype=torch.float32)
        ) * ((noise_var / 2.0) ** 0.5)
        decoded, crc_ok = pbch_decode_batch(
            syms_b + noise, pci=pci, ssb_index=ssb_idx, l_max=l_max, noise_var=noise_var, device=dev
        )
        assert torch.all(crc_ok)
        assert torch.equal(decoded, payload_b)


def test_pbch_wrong_pci_fails_crc(compute_device: str) -> None:
    payload = torch.randint(0, 2, (4, 32), device=compute_device, dtype=torch.int64)
    syms = pbch_encode_batch(payload, pci=10, ssb_index=0, l_max=8, device=compute_device)
    _, crc_ok = pbch_decode_batch(syms, pci=11, ssb_index=0, l_max=8, noise_var=1e-2, device=compute_device)
    assert not torch.any(crc_ok)


def test_generate_ssb_tx_grid_batch_end_to_end(compute_device: str) -> None:
    pci = 421
    ssb_idx = 3
    payload = torch.randint(0, 2, (4, 32), device=compute_device, dtype=torch.int64)
    tx_grid = generate_ssb_tx_grid_batch(payload, pci=pci, ssb_index=ssb_idx, l_max=8, device=compute_device)
    assert tx_grid.shape == (4, 240, 4)

    masks = ssb_re_masks(pci=pci, device=compute_device)
    assert torch.allclose(tx_grid[:, masks["zero"]], torch.zeros((4, 130), device=compute_device, dtype=torch.complex64))

    idx = ssb_re_indices(pci=pci, device=compute_device)
    k_pbch, l_pbch = idx["pbch"]
    extracted_pbch = tx_grid[:, k_pbch, l_pbch]
    decoded, crc_ok = pbch_decode_batch(extracted_pbch, pci=pci, ssb_index=ssb_idx, l_max=8, device=compute_device)
    assert torch.all(crc_ok)
    assert torch.equal(decoded, payload)

    # Single-sample map_ssb_grid consistency
    single_grid = map_ssb_grid(pci=pci, pbch_symbols=extracted_pbch[0], ssb_index=ssb_idx, l_max=8)
    assert torch.allclose(single_grid, tx_grid[0])
