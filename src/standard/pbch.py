"""3GPP TS 38.212 §7.1 BCH / TS 38.211 §7.3.3 PBCH Polar chain, SISO equalization, and NRdump normalization."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Sequence, Union

import numpy as np
import torch
from sionna.phy.fec.crc import CRCEncoder
from sionna.phy.fec.polar import PolarEncoder, PolarSCLDecoder, generate_5g_ranking
from sionna.phy.mapping import Demapper, Mapper

from src.standard.ssb import SSBGridSpec, vec_grid

BCH_PAYLOAD_BITS = 32
BCH_MIB_BITS = 24
BCH_CRC_BITS = 24
BCH_K = BCH_PAYLOAD_BITS + BCH_CRC_BITS  # 56
BCH_N = 512
BCH_E = 864  # 432 QPSK symbols * 2 bits/symbol
NUM_PBCH_DATA_RES = 432
_GOLD_NC = 1600
_INV_SQRT2 = 1.0 / math.sqrt(2.0)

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
    """Compute TS 38.212 §7.1.1 payload interleaver index mapping ``perm[dst] = src``."""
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
    return np.argsort(dst_for_src).astype(np.int64)


_BCH_PAYLOAD_IL_SRC_FOR_DST = _compute_payload_interleave_perm()
_BCH_PAYLOAD_DEIL_DST_FOR_SRC = np.argsort(_BCH_PAYLOAD_IL_SRC_FOR_DST).astype(np.int64)


def _device_str(device: str | torch.device | None) -> str:
    if device is None:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type == "cuda":
        idx = 0 if dev.index is None else dev.index
        return f"cuda:{idx}"
    return "cpu"


def _normalize_batch_int(
    val: Union[int, Sequence[int], torch.Tensor],
    batch_size: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if isinstance(val, int):
        return torch.full((batch_size,), val, device=device, dtype=torch.int64)
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=torch.int64).reshape(-1)
    else:
        t = torch.tensor(list(val), device=device, dtype=torch.int64).reshape(-1)
    if t.shape[0] == 1 and batch_size > 1:
        return t.expand(batch_size).contiguous()
    if t.shape[0] != batch_size:
        raise ValueError(f"{name} length ({t.shape[0]}) must match batch_size ({batch_size}).")
    return t


@lru_cache(maxsize=16)
def _get_device_tables(dev_str: str) -> dict[str, torch.Tensor]:
    """Cache static 3GPP BCH/Polar index tables on ``dev_str``."""
    unscrambled_4_8 = {_G_TABLE[7], _G_TABLE[8], _G_TABLE[10]}
    unscrambled_64 = unscrambled_4_8 | {_G_TABLE[11], _G_TABLE[12], _G_TABLE[13]}
    scr_pos_4_8 = [i for i in range(BCH_PAYLOAD_BITS) if i not in unscrambled_4_8]
    scr_pos_64 = [i for i in range(BCH_PAYLOAD_BITS) if i not in unscrambled_64]
    return {
        "payload_il": torch.tensor(_BCH_PAYLOAD_IL_SRC_FOR_DST, device=dev_str, dtype=torch.int64),
        "payload_deil": torch.tensor(_BCH_PAYLOAD_DEIL_DST_FOR_SRC, device=dev_str, dtype=torch.int64),
        "ind_iil": torch.tensor(_BCH_IND_IIL, device=dev_str, dtype=torch.int64),
        "ind_iil_inv": torch.tensor(_BCH_IND_IIL_INV, device=dev_str, dtype=torch.int64),
        "ind_sb": torch.tensor(_BCH_IND_SB, device=dev_str, dtype=torch.int64),
        "ind_sb_inv": torch.tensor(_BCH_IND_SB_INV, device=dev_str, dtype=torch.int64),
        "rep_idx": torch.arange(BCH_E, device=dev_str, dtype=torch.int64) % BCH_N,
        "scr_pos_4_8": torch.tensor(scr_pos_4_8, device=dev_str, dtype=torch.int64),
        "scr_pos_64": torch.tensor(scr_pos_64, device=dev_str, dtype=torch.int64),
    }


@lru_cache(maxsize=16)
def _get_tx_blocks(dev_str: str) -> tuple[CRCEncoder, PolarEncoder, Mapper]:
    crc_enc = CRCEncoder("CRC24C", k=BCH_PAYLOAD_BITS, device=dev_str)
    polar_enc = PolarEncoder(_BCH_FROZEN_POS, BCH_N, device=dev_str)
    mapper = Mapper("qam", 2, device=dev_str)
    return crc_enc, polar_enc, mapper


@lru_cache(maxsize=32)
def _get_rx_blocks(dev_str: str, list_size: int) -> tuple[Demapper, PolarSCLDecoder]:
    demapper = Demapper("app", "qam", 2, device=dev_str)
    polar_dec = PolarSCLDecoder(
        _BCH_FROZEN_POS,
        BCH_N,
        list_size=list_size,
        crc_degree="CRC24C",
        ind_iil_inv=_BCH_IND_IIL_INV,
        return_crc_status=True,
        device=dev_str,
    )
    return demapper, polar_dec


def gold_sequence_batch(
    length: int,
    c_init: Union[torch.Tensor, Sequence[int]],
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """Generate batched 3GPP TS 38.211 §5.2.1 Gold sequences ``[B, length]`` on CPU/GPU."""
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}.")
    dev_str = _device_str(device)
    dev = torch.device(dev_str)

    if isinstance(c_init, torch.Tensor):
        c_init_t = c_init.to(device=dev, dtype=torch.int64).reshape(-1)
    else:
        c_init_t = torch.tensor(list(c_init), device=dev, dtype=torch.int64).reshape(-1)

    batch_size = int(c_init_t.shape[0])
    if length == 0:
        return torch.empty((batch_size, 0), device=dev, dtype=dtype)

    total_len = _GOLD_NC + length
    buf_len = max(total_len, 31)

    x1 = torch.zeros(buf_len, device=dev, dtype=torch.uint8)
    x1[0] = 1
    for t in range(31, total_len, 28):
        end = min(t + 28, total_len)
        span = end - t
        x1[t:end] = x1[t - 28 : t - 28 + span] ^ x1[t - 31 : t - 31 + span]

    x2 = torch.zeros((batch_size, buf_len), device=dev, dtype=torch.uint8)
    shifts = torch.arange(31, device=dev, dtype=torch.int64)
    x2[:, :31] = ((c_init_t.unsqueeze(1) >> shifts.unsqueeze(0)) & 1).to(torch.uint8)

    for t in range(31, total_len, 28):
        end = min(t + 28, total_len)
        span = end - t
        x2[:, t:end] = (
            x2[:, t - 28 : t - 28 + span]
            ^ x2[:, t - 29 : t - 29 + span]
            ^ x2[:, t - 30 : t - 30 + span]
            ^ x2[:, t - 31 : t - 31 + span]
        )

    c = x1[_GOLD_NC:total_len].unsqueeze(0) ^ x2[:, _GOLD_NC:total_len]
    return c.to(dtype=dtype)


def bch_payload_generate(
    mib_bits: torch.Tensor,
    sfn: Union[int, torch.Tensor, Sequence[int]] = 0,
    n_hf: Union[int, torch.Tensor, Sequence[int]] = 0,
    ssb_index: Union[int, torch.Tensor, Sequence[int]] = 0,
    l_max: int = 8,
    k_ssb_msb: Union[int, torch.Tensor, Sequence[int]] = 0,
) -> torch.Tensor:
    """Assemble 32-bit BCH payload ``[a_0..a_31]`` per 3GPP TS 38.212 §7.1.1."""
    if l_max not in (4, 8, 64):
        raise ValueError(f"l_max must be in {{4, 8, 64}}, got {l_max}.")

    single = mib_bits.ndim == 1
    mib = mib_bits.unsqueeze(0) if single else mib_bits
    if mib.ndim != 2 or mib.shape[1] != BCH_MIB_BITS:
        raise ValueError(f"mib_bits must have shape [24] or [B, 24], got {tuple(mib_bits.shape)}.")

    dev = mib.device
    batch_size = mib.shape[0]
    sfn_t = _normalize_batch_int(sfn, batch_size, dev, "sfn")
    nhf_t = _normalize_batch_int(n_hf, batch_size, dev, "n_hf")
    ssb_t = _normalize_batch_int(ssb_index, batch_size, dev, "ssb_index")
    kssb_t = _normalize_batch_int(k_ssb_msb, batch_size, dev, "k_ssb_msb")

    extra = torch.zeros((batch_size, 8), device=dev, dtype=torch.int64)
    extra[:, 0] = (sfn_t >> 3) & 1
    extra[:, 1] = (sfn_t >> 2) & 1
    extra[:, 2] = (sfn_t >> 1) & 1
    extra[:, 3] = sfn_t & 1
    extra[:, 4] = nhf_t & 1
    if l_max == 64:
        extra[:, 5] = (ssb_t >> 5) & 1
        extra[:, 6] = (ssb_t >> 4) & 1
        extra[:, 7] = (ssb_t >> 3) & 1
    else:
        extra[:, 5] = kssb_t & 1

    payload = torch.cat([mib.to(dtype=torch.int64), extra], dim=1)
    return payload[0] if single else payload


def pbch_encode_multi_pci(
    payload_bits: torch.Tensor,
    pci: Union[int, Sequence[int], torch.Tensor],
    ssb_index: Union[int, Sequence[int], torch.Tensor] = 0,
    l_max: int = 8,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Vectorized 3GPP TS 38.212/38.211 PBCH encoder supporting mixed-PCI batches ``[B, 32] -> [B, 432]``."""
    if payload_bits.ndim != 2 or payload_bits.shape[1] != BCH_PAYLOAD_BITS:
        raise ValueError(f"payload_bits must have shape [B, 32], got {tuple(payload_bits.shape)}.")
    if l_max not in (4, 8, 64):
        raise ValueError(f"l_max must be in {{4, 8, 64}}, got {l_max}.")

    dev_str = _device_str(payload_bits.device if device is None else device)
    dev = torch.device(dev_str)
    batch_size = payload_bits.shape[0]
    tables = _get_device_tables(dev_str)
    crc_enc, polar_enc, mapper = _get_tx_blocks(dev_str)

    pci_t = _normalize_batch_int(pci, batch_size, dev, "pci")
    if bool(torch.any((pci_t < 0) | (pci_t > 1007))):
        raise ValueError("All PCI values must be in [0, 1007].")
    ssb_t = _normalize_batch_int(ssb_index, batch_size, dev, "ssb_index")

    pos_t = tables["scr_pos_64"] if l_max == 64 else tables["scr_pos_4_8"]
    m_len = int(pos_t.numel())
    num_hyp = 4 if l_max == 4 else 8
    gold_len = max(4 * m_len, num_hyp * BCH_E)

    # Single batched Gold generation for both BCH & PBCH scrambling (c_init = pci)
    c_pci = gold_sequence_batch(gold_len, c_init=pci_t, device=dev_str, dtype=torch.int64)

    # 1. Payload interleaving + BCH payload scrambling
    a_bar = payload_bits.to(device=dev, dtype=torch.int64)[:, tables["payload_il"]]
    nu_bch = 2 * a_bar[:, _G_TABLE[7]] + a_bar[:, _G_TABLE[8]]
    bch_offsets = nu_bch.unsqueeze(1) * m_len + torch.arange(m_len, device=dev, dtype=torch.int64).unsqueeze(0)
    s_bch = torch.gather(c_pci, 1, bch_offsets)
    a_scr = a_bar.clone()
    a_scr[:, pos_t] = a_scr[:, pos_t] ^ s_bch

    # 2. CRC-24C + Input interleaving + Polar encoding + Sub-block interleaving + Repetition (512 -> 864)
    u_crc = crc_enc(a_scr.to(dtype=torch.float32))
    u_il = u_crc[:, tables["ind_iil"]]
    d = polar_enc(u_il)
    y = d[:, tables["ind_sb"]]
    e_bits = y[:, tables["rep_idx"]].to(dtype=torch.int64)

    # 3. PBCH bit scrambling + QPSK mapping (864 bits -> 432 QPSK symbols)
    nu_ssb = ssb_t % num_hyp
    pbch_offsets = nu_ssb.unsqueeze(1) * BCH_E + torch.arange(BCH_E, device=dev, dtype=torch.int64).unsqueeze(0)
    scr_pbch = torch.gather(c_pci, 1, pbch_offsets)
    b_scr = (e_bits ^ scr_pbch).to(dtype=torch.float32)
    return mapper(b_scr).to(dtype=torch.complex64)


def pbch_evm_percent(eq_symbols: torch.Tensor) -> torch.Tensor:
    """Compute QPSK EVM (%) per sample against hard-sliced ``(±1 ± j) / sqrt(2)``."""
    if eq_symbols.ndim not in (1, 2) or eq_symbols.shape[-1] != NUM_PBCH_DATA_RES:
        raise ValueError(
            f"eq_symbols must have shape [{NUM_PBCH_DATA_RES}] or [B, {NUM_PBCH_DATA_RES}], "
            f"got {tuple(eq_symbols.shape)}."
        )
    single = eq_symbols.ndim == 1
    syms = eq_symbols.unsqueeze(0) if single else eq_symbols
    ref_re = torch.where(syms.real >= 0.0, 1.0, -1.0) * _INV_SQRT2
    ref_im = torch.where(syms.imag >= 0.0, 1.0, -1.0) * _INV_SQRT2
    ref = torch.complex(ref_re, ref_im).to(dtype=syms.dtype)
    err = syms - ref
    err_pow = (err.real.square() + err.imag.square()).mean(dim=-1).to(dtype=torch.float32)
    ref_pow = (ref.real.square() + ref.imag.square()).mean(dim=-1).to(dtype=torch.float32).clamp(min=1e-12)
    evm_pct = 100.0 * torch.sqrt(err_pow / ref_pow)
    return evm_pct[0] if single else evm_pct


def extract_pbch_re_multi_pci(
    grid_or_vec: torch.Tensor,
    pci: Union[int, Sequence[int], torch.Tensor],
    grid_mode: str = "pbch_symbols",
) -> torch.Tensor:
    """Extract the 432 PBCH data REs per sample according to ``v = pci % 4``."""
    if grid_or_vec.ndim == 3:
        h_vec = vec_grid(grid_or_vec)
    elif grid_or_vec.ndim == 2:
        h_vec = grid_or_vec
    else:
        raise ValueError(f"Expected 2D (B, NM) or 3D (B, N, M) tensor, got {tuple(grid_or_vec.shape)}.")

    dev = h_vec.device
    batch_size = h_vec.shape[0]
    pci_v = _normalize_batch_int(pci, batch_size, dev, "pci") % 4
    out = torch.empty((batch_size, NUM_PBCH_DATA_RES), device=dev, dtype=h_vec.dtype)
    for v in range(4):
        mask = pci_v == v
        if bool(torch.any(mask)):
            spec = SSBGridSpec(pci=v, grid_mode=grid_mode, device=str(dev))
            out[mask] = h_vec[mask][:, spec.pbch_flat_indices]
    return out


def equalize_pbch_siso(
    y_d: torch.Tensor,
    h_est_d: torch.Tensor,
    sigma2: Union[float, torch.Tensor],
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1T1R unbiased MMSE/MRC equalization returning ``(eq_syms [B, 432], no_eff [B, 432])``.

    For 1T1R, ``eq_syms = h_est^* y_d / |h_est|^2`` and ``no_eff = sigma2 / |h_est|^2``
    produce the exact ML/unbiased-MMSE QPSK LLRs in Sionna's ``Demapper("app", "qam", 2)``.
    """
    if y_d.shape != h_est_d.shape:
        raise ValueError(f"Shape mismatch: y_d {tuple(y_d.shape)} vs h_est_d {tuple(h_est_d.shape)}.")
    dev = y_d.device
    y_c = y_d.to(dtype=torch.complex64)
    h_c = h_est_d.to(device=dev, dtype=torch.complex64)
    h_pow = (h_c.real.square() + h_c.imag.square()).clamp(min=float(eps))

    if isinstance(sigma2, torch.Tensor):
        no = sigma2.to(device=dev, dtype=torch.float32)
        if no.ndim == 1 and y_c.ndim == 2:
            no = no.unsqueeze(-1)
    else:
        no = torch.tensor(float(sigma2), device=dev, dtype=torch.float32)

    eq_syms = (h_c.conj() * y_c) / h_pow
    no_eff = (no / h_pow).clamp(min=float(eps))
    return eq_syms, no_eff


def pbch_decode_multi_pci(
    eq_syms: torch.Tensor,
    no_eff: Union[float, torch.Tensor],
    pci: Union[int, Sequence[int], torch.Tensor],
    ssb_index: Union[int, Sequence[int], torch.Tensor] = 0,
    l_max: int = 8,
    list_size: int = 8,
    batch_size: int = 512,
) -> dict[str, torch.Tensor]:
    """Decode equalized PBCH QPSK symbols ``[B, 432]`` across mixed PCIs via Polar SCL + CRC-24C."""
    if eq_syms.ndim != 2 or eq_syms.shape[1] != NUM_PBCH_DATA_RES:
        raise ValueError(f"eq_syms must have shape [B, {NUM_PBCH_DATA_RES}], got {tuple(eq_syms.shape)}.")
    if l_max not in (4, 8, 64):
        raise ValueError(f"l_max must be in {{4, 8, 64}}, got {l_max}.")

    dev_str = _device_str(eq_syms.device)
    dev = torch.device(dev_str)
    n_total = eq_syms.shape[0]
    pci_t = _normalize_batch_int(pci, n_total, dev, "pci")
    ssb_t = _normalize_batch_int(ssb_index, n_total, dev, "ssb_index")

    demapper, polar_dec = _get_rx_blocks(dev_str, int(list_size))
    tables = _get_device_tables(dev_str)
    pos_t = tables["scr_pos_64"] if l_max == 64 else tables["scr_pos_4_8"]
    m_len = int(pos_t.numel())
    num_hyp = 4 if l_max == 4 else 8
    gold_len = max(4 * m_len, num_hyp * BCH_E)

    if isinstance(no_eff, torch.Tensor):
        no_all = no_eff.to(device=dev, dtype=torch.float32)
    else:
        no_all = torch.full((n_total, NUM_PBCH_DATA_RES), float(no_eff), device=dev, dtype=torch.float32)

    crc_chunks: list[torch.Tensor] = []
    payload_chunks: list[torch.Tensor] = []
    evm_chunks: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            syms_b = eq_syms[start:end].to(device=dev, dtype=torch.complex64)
            no_b = no_all[start:end] if no_all.ndim >= 1 and no_all.shape[0] == n_total else no_all
            pci_b = pci_t[start:end]
            ssb_b = ssb_t[start:end]
            b_len = end - start

            evm_chunks.append(pbch_evm_percent(syms_b))

            c_pci = gold_sequence_batch(gold_len, c_init=pci_b, device=dev_str, dtype=torch.int64)
            nu_ssb = ssb_b % num_hyp
            pbch_offsets = nu_ssb.unsqueeze(1) * BCH_E + torch.arange(BCH_E, device=dev, dtype=torch.int64).unsqueeze(0)
            scr_pbch = torch.gather(c_pci, 1, pbch_offsets)

            llr_scr = demapper(syms_b, no_b)
            llr_e = llr_scr * (1.0 - 2.0 * scr_pbch.to(dtype=llr_scr.dtype))

            llr_y = torch.zeros((b_len, BCH_N), device=dev, dtype=llr_e.dtype)
            llr_y.index_add_(1, tables["rep_idx"], llr_e)
            llr_d = llr_y[:, tables["ind_sb_inv"]]

            u_il_hat, crc_ok_raw = polar_dec(llr_d)
            a_scr_hat = u_il_hat[:, tables["ind_iil_inv"]][:, :BCH_PAYLOAD_BITS].to(dtype=torch.int64)

            nu_bch = 2 * a_scr_hat[:, _G_TABLE[7]] + a_scr_hat[:, _G_TABLE[8]]
            bch_offsets = nu_bch.unsqueeze(1) * m_len + torch.arange(m_len, device=dev, dtype=torch.int64).unsqueeze(0)
            s_bch = torch.gather(c_pci, 1, bch_offsets)
            a_bar_hat = a_scr_hat.clone()
            a_bar_hat[:, pos_t] = a_bar_hat[:, pos_t] ^ s_bch

            payload_b = a_bar_hat[:, tables["payload_deil"]]
            payload_chunks.append(payload_b)
            crc_chunks.append(crc_ok_raw.to(dtype=torch.bool))

    crc_ok = torch.cat(crc_chunks, dim=0)
    payload_out = torch.cat(payload_chunks, dim=0)
    evm_pct = torch.cat(evm_chunks, dim=0)
    return {
        "crc_ok": crc_ok,
        "block_error": ~crc_ok,
        "payload_bits": payload_out,
        "mib": payload_out[:, :BCH_MIB_BITS],
        "evm_percent": evm_pct,
    }


def normalize_nrdump_scalar(
    r_p: torch.Tensor,
    y_d: torch.Tensor,
    sigma2: Union[float, torch.Tensor, None] = None,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Apply NRdump post-processing single-scalar power normalization (AGENTS.md spec).

    Computes ``P_est = mean(|r_p|^2)`` over all ``L=144`` de-rotated DM-RS pilots per frame
    and scales both ``r_p`` and ``y_d`` by ``1 / sqrt(P_est)`` simultaneously (and ``sigma2``
    by ``1 / P_est`` when provided). Per-symbol or per-subcarrier normalization is forbidden.
    """
    p_est = (r_p.real.square() + r_p.imag.square()).mean(dim=-1, keepdim=True).clamp(min=float(eps))
    scale = torch.sqrt(p_est)
    r_p_norm = r_p / scale.to(dtype=r_p.real.dtype)
    y_d_norm = y_d / scale.to(dtype=y_d.real.dtype)

    sigma2_norm: Union[torch.Tensor, None] = None
    if sigma2 is not None:
        if isinstance(sigma2, torch.Tensor):
            s2 = sigma2.to(device=r_p.device, dtype=p_est.dtype)
            if s2.ndim < p_est.ndim:
                s2 = s2.unsqueeze(-1)
        else:
            s2 = torch.tensor(float(sigma2), device=r_p.device, dtype=p_est.dtype)
        sigma2_norm = s2 / p_est

    return {
        "r_p": r_p_norm,
        "y_d": y_d_norm,
        "sigma2": sigma2_norm,
        "p_est": p_est.squeeze(-1),
    }


__all__ = [
    "BCH_CRC_BITS",
    "BCH_E",
    "BCH_K",
    "BCH_MIB_BITS",
    "BCH_N",
    "BCH_PAYLOAD_BITS",
    "NUM_PBCH_DATA_RES",
    "bch_payload_generate",
    "equalize_pbch_siso",
    "extract_pbch_re_multi_pci",
    "gold_sequence_batch",
    "normalize_nrdump_scalar",
    "pbch_decode_multi_pci",
    "pbch_encode_multi_pci",
    "pbch_evm_percent",
]
