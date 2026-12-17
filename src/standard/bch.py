"""3GPP TS 38.212 Sec. 7.1 BCH and TS 38.211 Sec. 7.3.3 PBCH processing with Sionna 2.2.1 GPU blocks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from sionna.phy.fec.crc import CRCEncoder
from sionna.phy.fec.polar import PolarEncoder, PolarSCLDecoder, generate_5g_ranking
from sionna.phy.mapping import Demapper, Mapper

from src.standard.sequences import (
    NUM_PBCH_DATA_RES,
    _validate_pci,
    gold_sequence_batch,
    map_ssb_grid_batch,
)
from src.utils.device import resolve_device

BCH_PAYLOAD_BITS = 32
BCH_MIB_BITS = 24
BCH_CRC_BITS = 24
BCH_K = BCH_PAYLOAD_BITS + BCH_CRC_BITS  # 56
BCH_N = 512
BCH_E = 864  # 432 QPSK symbols * 2 bits/symbol

# 3GPP TS 38.212 Table 7.1.1-1
_G_TABLE = (
    16, 23, 18, 17, 8, 30, 10, 6, 24, 7, 0, 5, 3, 2, 1, 4,
    9, 11, 12, 13, 14, 15, 19, 20, 21, 22, 25, 26, 27, 28, 29, 31,
)

# 3GPP TS 38.212 Table 5.3.1.1-1 (K_IL^max = 164)
_P_IL_MAX_TABLE = (
    0, 2, 4, 7, 9, 14, 19, 20, 24, 25, 26, 28, 31, 34,
    42, 45, 49, 50, 51, 53, 54, 56, 58, 59, 61, 62, 65, 66, 67, 69,
    70, 71, 72, 76, 77, 81, 82, 83, 87, 88, 89, 91, 93, 95, 98, 101,
    104, 106, 108, 110, 111, 113, 115, 118, 119, 120, 122, 123, 126,
    127, 129, 132, 134, 138, 139, 140, 1, 3, 5, 8, 10, 15, 21, 27, 29,
    32, 35, 43, 46, 52, 55, 57, 60, 63, 68, 73, 78, 84, 90, 92, 94, 96,
    99, 102, 105, 107, 109, 112, 114, 116, 121, 124, 128, 130, 133,
    135, 141, 6, 11, 16, 22, 30, 33, 36, 44, 47, 64, 74, 79, 85, 97,
    100, 103, 117, 125, 131, 136, 142, 12, 17, 23, 37, 48, 75, 80, 86,
    137, 143, 13, 18, 38, 144, 39, 145, 40, 146, 41, 147, 148, 149,
    150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163,
)
_K_IL_MAX = 164

# 3GPP TS 38.212 Table 5.4.1.1.1-1
_SUBBLOCK_PERM = np.array(
    [
        0, 1, 2, 4, 3, 5, 6, 7, 8, 16, 9, 17, 10, 18, 11, 19,
        12, 20, 13, 21, 14, 22, 15, 23, 24, 25, 26, 28, 27, 29, 30, 31,
    ],
    dtype=np.int64,
)

# Precomputed 5G Polar ranking & interleaver tables for PBCH (K=56, N=512)
_BCH_FROZEN_POS, _BCH_INFO_POS = generate_5g_ranking(BCH_K, BCH_N)
_BCH_IND_IIL = np.array(
    [p - (_K_IL_MAX - BCH_K) for p in _P_IL_MAX_TABLE if p >= (_K_IL_MAX - BCH_K)],
    dtype=np.int64,
)
_BCH_IND_IIL_INV = np.argsort(_BCH_IND_IIL).astype(np.int64)

_N_IDX = np.arange(BCH_N, dtype=np.int64)
_BCH_IND_SB = (
    _SUBBLOCK_PERM[(32 * _N_IDX) // BCH_N] * (BCH_N // 32) + (_N_IDX % (BCH_N // 32))
).astype(np.int64)
_BCH_IND_SB_INV = np.argsort(_BCH_IND_SB).astype(np.int64)


def _compute_payload_interleave_perm() -> np.ndarray:
    """Compute TS 38.212 Sec. 7.1.1 payload interleaver index mapping ``perm[dst] = src``."""
    # Map a[i] -> a_bar[G[j]]
    dst_for_src = np.empty(BCH_PAYLOAD_BITS, dtype=np.int64)
    j_sfn = 0
    j_hrf = 10
    j_ssb = 11
    j_other = 14
    for i in range(BCH_PAYLOAD_BITS):
        if 1 <= i <= 6 or 24 <= i <= 27:
            dst_for_src[i] = _G_TABLE[j_sfn]
            j_sfn += 1
        elif i == 28:
            dst_for_src[i] = _G_TABLE[j_hrf]
        elif 29 <= i <= 31:
            dst_for_src[i] = _G_TABLE[j_ssb]
            j_ssb += 1
        else:
            dst_for_src[i] = _G_TABLE[j_other]
            j_other += 1
    # a_bar[dst] = a[src] -> inv[dst] = src
    return np.argsort(dst_for_src).astype(np.int64)


_BCH_PAYLOAD_IL_SRC_FOR_DST = _compute_payload_interleave_perm()
_BCH_PAYLOAD_DEIL_DST_FOR_SRC = np.argsort(_BCH_PAYLOAD_IL_SRC_FOR_DST).astype(np.int64)


@dataclass
class BCHDecodeResult:
    """Decoded single-sample BCH/PBCH result."""

    payload_bits: torch.Tensor
    crc_ok: bool
    sfn_lsb_2bit: int


@lru_cache(maxsize=16)
def _get_device_tables(device: str) -> Dict[str, torch.Tensor]:
    """Cache static 3GPP BCH/Polar index tables on ``device`` to avoid repeated H2D copies."""
    unscrambled_4_8 = {_G_TABLE[7], _G_TABLE[8], _G_TABLE[10]}
    unscrambled_64 = unscrambled_4_8 | {_G_TABLE[11], _G_TABLE[12], _G_TABLE[13]}
    scr_pos_4_8 = [i for i in range(BCH_PAYLOAD_BITS) if i not in unscrambled_4_8]
    scr_pos_64 = [i for i in range(BCH_PAYLOAD_BITS) if i not in unscrambled_64]
    return {
        "payload_il": torch.tensor(_BCH_PAYLOAD_IL_SRC_FOR_DST, device=device, dtype=torch.int64),
        "payload_deil": torch.tensor(_BCH_PAYLOAD_DEIL_DST_FOR_SRC, device=device, dtype=torch.int64),
        "ind_iil": torch.tensor(_BCH_IND_IIL, device=device, dtype=torch.int64),
        "ind_iil_inv": torch.tensor(_BCH_IND_IIL_INV, device=device, dtype=torch.int64),
        "ind_sb": torch.tensor(_BCH_IND_SB, device=device, dtype=torch.int64),
        "ind_sb_inv": torch.tensor(_BCH_IND_SB_INV, device=device, dtype=torch.int64),
        "rep_idx": torch.arange(BCH_E, device=device, dtype=torch.int64) % BCH_N,
        "scr_pos_4_8": torch.tensor(scr_pos_4_8, device=device, dtype=torch.int64),
        "scr_pos_64": torch.tensor(scr_pos_64, device=device, dtype=torch.int64),
    }


@lru_cache(maxsize=16)
def _get_tx_blocks(device: str) -> Tuple[CRCEncoder, PolarEncoder, Mapper]:
    crc_enc = CRCEncoder("CRC24C", k=BCH_PAYLOAD_BITS, device=device)
    polar_enc = PolarEncoder(_BCH_FROZEN_POS, BCH_N, device=device)
    mapper = Mapper("qam", 2, device=device)
    return crc_enc, polar_enc, mapper


@lru_cache(maxsize=32)
def _get_rx_blocks(device: str, list_size: int) -> Tuple[Demapper, PolarSCLDecoder]:
    demapper = Demapper("app", "qam", 2, device=device)
    polar_dec = PolarSCLDecoder(
        _BCH_FROZEN_POS,
        BCH_N,
        list_size=list_size,
        crc_degree="CRC24C",
        ind_iil_inv=_BCH_IND_IIL_INV,
        return_crc_status=True,
        device=device,
    )
    return demapper, polar_dec


def bch_payload_generate(
    mib_bits: torch.Tensor,
    sfn: Union[int, torch.Tensor, Sequence[int]] = 0,
    n_hf: Union[int, torch.Tensor, Sequence[int]] = 0,
    ssb_index: Union[int, torch.Tensor, Sequence[int]] = 0,
    l_max: int = 8,
    k_ssb_msb: Union[int, torch.Tensor, Sequence[int]] = 0,
) -> torch.Tensor:
    """Assemble 32-bit BCH payload ``[a_0..a_31]`` per 3GPP TS 38.212 Sec. 7.1.1."""
    if l_max not in (4, 8, 64):
        raise ValueError(f"l_max must be in {{4, 8, 64}}, got {l_max}.")

    single = mib_bits.ndim == 1
    mib = mib_bits.unsqueeze(0) if single else mib_bits
    if mib.ndim != 2 or mib.shape[1] != BCH_MIB_BITS:
        raise ValueError(f"mib_bits must have shape [24] or [B, 24], got {tuple(mib_bits.shape)}.")

    dev = mib.device
    batch_size = mib.shape[0]

    def _to_col(val: Union[int, torch.Tensor, Sequence[int]]) -> torch.Tensor:
        if isinstance(val, int):
            return torch.full((batch_size,), val, device=dev, dtype=torch.int64)
        if isinstance(val, torch.Tensor):
            t = val.to(device=dev, dtype=torch.int64).reshape(-1)
        else:
            t = torch.tensor(list(val), device=dev, dtype=torch.int64).reshape(-1)
        return t.expand(batch_size) if t.shape[0] == 1 else t

    sfn_t = _to_col(sfn)
    nhf_t = _to_col(n_hf)
    ssb_t = _to_col(ssb_index)
    kssb_t = _to_col(k_ssb_msb)

    extra = torch.zeros((batch_size, 8), device=dev, dtype=torch.int64)
    # a_24..a_27: 4 LSBs of SFN (MSB-first: bit 3, 2, 1, 0)
    extra[:, 0] = (sfn_t >> 3) & 1
    extra[:, 1] = (sfn_t >> 2) & 1
    extra[:, 2] = (sfn_t >> 1) & 1
    extra[:, 3] = sfn_t & 1
    # a_28: half-frame bit
    extra[:, 4] = nhf_t & 1
    if l_max == 64:
        # a_29..a_31: 3 MSBs of 6-bit SSB index
        extra[:, 5] = (ssb_t >> 5) & 1
        extra[:, 6] = (ssb_t >> 4) & 1
        extra[:, 7] = (ssb_t >> 3) & 1
    else:
        extra[:, 5] = kssb_t & 1

    payload = torch.cat([mib.to(dtype=torch.int64), extra], dim=1)
    return payload[0] if single else payload


def bch_payload_interleave(a: torch.Tensor, l_max: int = 8) -> torch.Tensor:
    """Interleave 32-bit BCH payload per 3GPP TS 38.212 Sec. 7.1.1 Table 7.1.1-1."""
    if l_max not in (4, 8, 64):
        raise ValueError(f"l_max must be in {{4, 8, 64}}, got {l_max}.")
    single = a.ndim == 1
    a_b = a.unsqueeze(0) if single else a
    if a_b.ndim != 2 or a_b.shape[1] != BCH_PAYLOAD_BITS:
        raise ValueError(f"Expected shape [32] or [B, 32], got {tuple(a.shape)}.")
    idx = _get_device_tables(resolve_device(a_b.device))["payload_il"]
    out = a_b[:, idx]
    return out[0] if single else out


def bch_payload_deinterleave(a_bar: torch.Tensor, l_max: int = 8) -> torch.Tensor:
    """Inverse of ``bch_payload_interleave``."""
    if l_max not in (4, 8, 64):
        raise ValueError(f"l_max must be in {{4, 8, 64}}, got {l_max}.")
    single = a_bar.ndim == 1
    ab_b = a_bar.unsqueeze(0) if single else a_bar
    if ab_b.ndim != 2 or ab_b.shape[1] != BCH_PAYLOAD_BITS:
        raise ValueError(f"Expected shape [32] or [B, 32], got {tuple(a_bar.shape)}.")
    idx = _get_device_tables(resolve_device(ab_b.device))["payload_deil"]
    out = ab_b[:, idx]
    return out[0] if single else out


def bch_payload_scramble(
    a_bar: torch.Tensor,
    pci: int,
    l_max: int = 8,
    nu: Optional[Union[int, torch.Tensor]] = None,
) -> torch.Tensor:
    """Scramble (or descramble) interleaved BCH payload per 3GPP TS 38.212 Sec. 7.1.2."""
    pci_int = _validate_pci(pci)
    if l_max not in (4, 8, 64):
        raise ValueError(f"l_max must be in {{4, 8, 64}}, got {l_max}.")

    single = a_bar.ndim == 1
    ab_b = a_bar.unsqueeze(0) if single else a_bar
    if ab_b.ndim != 2 or ab_b.shape[1] != BCH_PAYLOAD_BITS:
        raise ValueError(f"Expected shape [32] or [B, 32], got {tuple(a_bar.shape)}.")

    dev = ab_b.device
    batch_size = ab_b.shape[0]

    # Unscrambled positions in a_bar:
    # a_25 -> G[7] = 6, a_26 -> G[8] = 24, a_28 (HRF) -> G[10] = 0
    # and for l_max == 64: a_29..a_31 -> G[11..13] = 5, 3, 2
    tables = _get_device_tables(resolve_device(dev))
    pos_t = tables["scr_pos_64"] if l_max == 64 else tables["scr_pos_4_8"]
    m_len = int(pos_t.numel())  # 29 for l_max in {4, 8}, 26 for l_max == 64

    if nu is None:
        nu_t = 2 * ab_b[:, _G_TABLE[7]].to(torch.int64) + ab_b[:, _G_TABLE[8]].to(torch.int64)
    elif isinstance(nu, int):
        nu_t = torch.full((batch_size,), int(nu) & 0x3, device=dev, dtype=torch.int64)
    else:
        nu_t = (nu.to(device=dev, dtype=torch.int64).reshape(-1) & 0x3).expand(batch_size)

    c_full = gold_sequence_batch(4 * m_len, c_init=[pci_int], device=dev, dtype=torch.int64)[0]
    offsets = nu_t.unsqueeze(1) * m_len + torch.arange(m_len, device=dev, dtype=torch.int64).unsqueeze(0)
    s_bits = c_full[offsets]

    out = ab_b.to(dtype=torch.int64).clone()
    out[:, pos_t] = out[:, pos_t] ^ s_bits
    return out[0] if single else out


def _pbch_bit_scrambling_seq(
    batch_size: int,
    pci: int,
    ssb_index: Union[int, torch.Tensor, Sequence[int]],
    l_max: int,
    device: str,
) -> torch.Tensor:
    """Generate TS 38.211 Sec. 7.3.3.1 PBCH bit scrambling sequence ``[B, 864]``."""
    pci_int = _validate_pci(pci)
    if l_max not in (4, 8, 64):
        raise ValueError(f"l_max must be in {{4, 8, 64}}, got {l_max}.")

    num_hyp = 4 if l_max == 4 else 8
    c_full = gold_sequence_batch(num_hyp * BCH_E, c_init=[pci_int], device=device, dtype=torch.int64)[0]

    if isinstance(ssb_index, int):
        nu_ssb = torch.full((batch_size,), ssb_index % num_hyp, device=device, dtype=torch.int64)
    elif isinstance(ssb_index, torch.Tensor):
        nu_ssb = (ssb_index.to(device=device, dtype=torch.int64).reshape(-1) % num_hyp).expand(batch_size)
    else:
        nu_ssb = (torch.tensor(list(ssb_index), device=device, dtype=torch.int64).reshape(-1) % num_hyp).expand(
            batch_size
        )

    idx = nu_ssb.unsqueeze(1) * BCH_E + torch.arange(BCH_E, device=device, dtype=torch.int64).unsqueeze(0)
    return c_full[idx]


def bch_encode_batch(
    payload_bits: torch.Tensor,
    pci: int,
    l_max: int = 8,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Encode batched 32-bit BCH payloads ``[B, 32]`` to 864-bit rate-matched codewords ``[B, 864]``."""
    if payload_bits.ndim != 2 or payload_bits.shape[1] != BCH_PAYLOAD_BITS:
        raise ValueError(f"payload_bits must have shape [B, 32], got {tuple(payload_bits.shape)}.")
    dev = resolve_device(device if device is not None else payload_bits.device)
    crc_enc, polar_enc, _ = _get_tx_blocks(dev)

    a_bar = bch_payload_interleave(payload_bits.to(device=dev, dtype=torch.int64), l_max=l_max)
    a_scr = bch_payload_scramble(a_bar, pci=pci, l_max=l_max)
    u_crc = crc_enc(a_scr.to(dtype=torch.float32))

    tables = _get_device_tables(dev)
    u_il = u_crc[:, tables["ind_iil"]]
    d = polar_enc(u_il)

    y = d[:, tables["ind_sb"]]
    return y[:, tables["rep_idx"]].to(dtype=torch.int64)


def bch_encode(
    payload_bits: torch.Tensor,
    pci: int,
    l_max: int = 8,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Single-sample convenience wrapper for ``bch_encode_batch`` (``[32] -> [864]``)."""
    if payload_bits.ndim != 1 or payload_bits.shape[0] != BCH_PAYLOAD_BITS:
        raise ValueError(f"payload_bits must have shape [32], got {tuple(payload_bits.shape)}.")
    return bch_encode_batch(payload_bits.unsqueeze(0), pci=pci, l_max=l_max, device=device)[0]


def pbch_encode_batch(
    payload_bits: torch.Tensor,
    pci: int,
    ssb_index: Union[int, torch.Tensor, Sequence[int]] = 0,
    l_max: int = 8,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Encode batched 32-bit BCH payloads ``[B, 32]`` into 432 QPSK PBCH symbols ``[B, 432]``."""
    dev = resolve_device(device if device is not None else payload_bits.device)
    _, _, mapper = _get_tx_blocks(dev)
    e_bits = bch_encode_batch(payload_bits, pci=pci, l_max=l_max, device=dev)
    scr = _pbch_bit_scrambling_seq(
        batch_size=e_bits.shape[0],
        pci=pci,
        ssb_index=ssb_index,
        l_max=l_max,
        device=dev,
    )
    b_scr = (e_bits ^ scr).to(dtype=torch.float32)
    return mapper(b_scr).to(dtype=torch.complex64)


def pbch_encode(
    payload_bits: torch.Tensor,
    pci: int,
    ssb_index: int = 0,
    l_max: int = 8,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Single-sample convenience wrapper for ``pbch_encode_batch`` (``[32] -> [432]``)."""
    if payload_bits.ndim != 1 or payload_bits.shape[0] != BCH_PAYLOAD_BITS:
        raise ValueError(f"payload_bits must have shape [32], got {tuple(payload_bits.shape)}.")
    return pbch_encode_batch(payload_bits.unsqueeze(0), pci=pci, ssb_index=ssb_index, l_max=l_max, device=device)[0]


def pbch_decode_batch(
    pbch_symbols: torch.Tensor,
    pci: int,
    ssb_index: Union[int, torch.Tensor, Sequence[int]] = 0,
    l_max: int = 8,
    noise_var: Union[float, torch.Tensor] = 1e-2,
    list_size: int = 8,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode batched equalized PBCH QPSK symbols ``[B, 432]`` to ``(payload_bits [B, 32], crc_ok [B])``."""
    if pbch_symbols.ndim != 2 or pbch_symbols.shape[1] != NUM_PBCH_DATA_RES:
        raise ValueError(
            f"pbch_symbols must have shape [B, {NUM_PBCH_DATA_RES}], got {tuple(pbch_symbols.shape)}."
        )
    dev = resolve_device(device if device is not None else pbch_symbols.device)
    demapper, polar_dec = _get_rx_blocks(dev, int(list_size))

    syms = pbch_symbols.to(device=dev, dtype=torch.complex64)
    if isinstance(noise_var, torch.Tensor):
        no = noise_var.to(device=dev, dtype=torch.float32)
    else:
        no = torch.tensor(float(noise_var), device=dev, dtype=torch.float32)

    llr_scr = demapper(syms, no)

    # Descramble LLRs: where c == 1, flip LLR sign
    scr = _pbch_bit_scrambling_seq(
        batch_size=syms.shape[0],
        pci=pci,
        ssb_index=ssb_index,
        l_max=l_max,
        device=dev,
    )
    sign = 1.0 - 2.0 * scr.to(dtype=llr_scr.dtype)
    llr_e = llr_scr * sign

    # Circular buffer soft LLR combining (864 -> 512)
    tables = _get_device_tables(dev)
    llr_y = torch.zeros((syms.shape[0], BCH_N), device=dev, dtype=llr_e.dtype)
    llr_y.index_add_(1, tables["rep_idx"], llr_e)

    # Sub-block de-interleaving
    llr_d = llr_y[:, tables["ind_sb_inv"]]

    # Polar SCL decoding (returns interleaved 56-bit codeword + CRC status)
    u_il_hat, crc_ok = polar_dec(llr_d)
    a_scr_hat = u_il_hat[:, tables["ind_iil_inv"]][:, :BCH_PAYLOAD_BITS].to(dtype=torch.int64)

    # Blind payload descrambling (reads nu from unscrambled G[7], G[8]) & deinterleaving
    a_bar_hat = bch_payload_scramble(a_scr_hat, pci=pci, l_max=l_max, nu=None)
    payload_hat = bch_payload_deinterleave(a_bar_hat, l_max=l_max)
    return payload_hat, crc_ok.to(dtype=torch.bool)


def pbch_decode(
    pbch_symbols: torch.Tensor,
    pci: int,
    ssb_index: int = 0,
    l_max: int = 8,
    noise_var: Union[float, torch.Tensor] = 1e-2,
    list_size: int = 8,
    device: Optional[Union[str, torch.device]] = None,
) -> BCHDecodeResult:
    """Single-sample convenience wrapper for ``pbch_decode_batch`` (``[432] -> BCHDecodeResult``)."""
    if pbch_symbols.ndim != 1 or pbch_symbols.shape[0] != NUM_PBCH_DATA_RES:
        raise ValueError(
            f"pbch_symbols must have shape [{NUM_PBCH_DATA_RES}], got {tuple(pbch_symbols.shape)}."
        )
    payload_hat, crc_ok = pbch_decode_batch(
        pbch_symbols.unsqueeze(0),
        pci=pci,
        ssb_index=ssb_index,
        l_max=l_max,
        noise_var=noise_var,
        list_size=list_size,
        device=device,
    )
    bits = payload_hat[0]
    sfn_lsb_2bit = int((int(bits[25].item()) << 1) | int(bits[26].item()))
    return BCHDecodeResult(
        payload_bits=bits,
        crc_ok=bool(crc_ok[0].item()),
        sfn_lsb_2bit=sfn_lsb_2bit,
    )


def generate_ssb_tx_grid_batch(
    payload_bits: torch.Tensor,
    pci: int,
    ssb_index: Union[int, torch.Tensor, Sequence[int]] = 0,
    l_max: int = 8,
    n_hf: Union[int, torch.Tensor, Sequence[int]] = 0,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """End-to-end batched SSB TX generator: BCH/PBCH encode + SSB RE mapping ``[B, 240, 4]``."""
    pbch_syms = pbch_encode_batch(
        payload_bits=payload_bits,
        pci=pci,
        ssb_index=ssb_index,
        l_max=l_max,
        device=device,
    )
    return map_ssb_grid_batch(
        pci=pci,
        pbch_symbols=pbch_syms,
        ssb_index=ssb_index,
        l_max=l_max,
        n_hf=n_hf,
    )


__all__ = [
    "BCHDecodeResult",
    "BCH_CRC_BITS",
    "BCH_E",
    "BCH_K",
    "BCH_MIB_BITS",
    "BCH_N",
    "BCH_PAYLOAD_BITS",
    "bch_encode",
    "bch_encode_batch",
    "bch_payload_deinterleave",
    "bch_payload_generate",
    "bch_payload_interleave",
    "bch_payload_scramble",
    "generate_ssb_tx_grid_batch",
    "pbch_decode",
    "pbch_decode_batch",
    "pbch_encode",
    "pbch_encode_batch",
]
