"""3GPP TS 38.212 Sec. 7.1 BCH & TS 38.211 Sec. 7.3.3 PBCH processing.

Implements exact 3GPP NR specifications without simplification:
- PBCH payload generation & interleaving (TS 38.212 Sec. 7.1.1, Table 7.1.1-1)
- PBCH payload scrambling (TS 38.212 Sec. 7.1.2)
- CRC24C attachment & check (TS 38.212 Sec. 7.1.3 & Sec. 5.1)
- Downlink Polar encoding (N=512, K=56, I_IL=1) & rate matching (E=864, I_BIL=0)
  (TS 38.212 Sec. 7.1.4, 7.1.5, 5.3.1, 5.4.1)
- PBCH bit scrambling (TS 38.211 Sec. 7.3.3.1) & QPSK modulation (TS 38.211 Sec. 7.3.3.2)
- Matching receiver chain: QPSK soft demapping (standard 3GPP LLR = log(P(b=0)/P(b=1))),
  descrambling, repetition de-rate-matching, Polar SCL decoding (via Sionna PolarSCLDecoder),
  CRC24C verification, and blind payload descrambling/deinterleaving.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from sionna.phy.fec.polar import PolarEncoder, PolarSCLDecoder, generate_5g_ranking

from src.standard.sequences import _validate_pci, gold_sequence

MIB_LENGTH: int = 24
BCH_PAYLOAD_LENGTH: int = 32
BCH_CRC_LENGTH: int = 24
BCH_K: int = BCH_PAYLOAD_LENGTH + BCH_CRC_LENGTH  # 56
BCH_POLAR_N: int = 512
BCH_E: int = 864
PBCH_NUM_SYMBOLS: int = 432

# TS 38.212 Sec. 5.1: g_CRC24C(D) = D^24 + D^23 + D^21 + D^20 + D^17 + D^15
#                                  + D^13 + D^12 + D^8 + D^4 + D^2 + D + 1
CRC24C_POLY: int = 0x1B2B117

# TS 38.212 Table 7.1.1-1: Interleaving pattern G(j) for PBCH payload (32 bits)
_PBCH_G_TABLE: np.ndarray = np.array(
    [
        16, 23, 18, 17, 8, 30, 10, 6,
        24, 7, 0, 5, 3, 2, 1, 4,
        9, 11, 12, 13, 14, 15, 19, 20,
        21, 22, 25, 26, 27, 28, 29, 31,
    ],
    dtype=np.int64,
)

# TS 38.212 Table 5.3.1.1-1: Interleaving pattern Pi_IL^max (K_IL_max = 164)
_PI_IL_MAX: np.ndarray = np.array(
    [
        0, 2, 4, 7, 9, 14, 19, 20, 24, 25, 26, 28, 31, 34, 42, 45, 49, 50, 51, 53,
        54, 56, 58, 59, 61, 62, 65, 66, 67, 69, 70, 71, 72, 76, 77, 81, 82, 83, 87, 88,
        89, 91, 93, 95, 98, 101, 104, 106, 108, 110, 111, 113, 115, 118, 119, 120, 122, 123, 126, 127,
        129, 132, 134, 138, 139, 140, 1, 3, 5, 8, 10, 15, 21, 27, 29, 32, 35, 43, 46, 52,
        55, 57, 60, 63, 68, 73, 78, 84, 90, 92, 94, 96, 99, 102, 105, 107, 109, 112, 114, 116,
        121, 124, 128, 130, 133, 135, 141, 6, 11, 16, 22, 30, 33, 36, 44, 47, 64, 74, 79, 85,
        97, 100, 103, 117, 125, 131, 136, 142, 12, 17, 23, 37, 48, 75, 80, 86, 137, 143, 13, 18,
        38, 144, 39, 145, 40, 146, 41, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159,
        160, 161, 162, 163,
    ],
    dtype=np.int64,
)

# TS 38.212 Table 5.4.1.1-1: Sub-block interleaver pattern P(i) (32 sub-blocks)
_SUBBLOCK_P: np.ndarray = np.array(
    [
        0, 1, 2, 4, 3, 5, 6, 7,
        8, 16, 9, 17, 10, 18, 11, 19,
        12, 20, 13, 21, 14, 22, 15, 23,
        24, 25, 26, 28, 27, 29, 30, 31,
    ],
    dtype=np.int64,
)

_INV_SQRT2: float = 1.0 / np.sqrt(2.0)


@dataclass(frozen=True)
class BCHDecodeResult:
    """Decoded BCH transport block and timing metadata."""

    mib: np.ndarray
    sfn_lsb: int
    hrf: int
    idx_bits: np.ndarray
    payload_bits: np.ndarray
    crc_ok: bool


def _as_binary_1d(bits: np.ndarray, expected_len: int, name: str) -> np.ndarray:
    arr = np.asarray(bits)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(f"{name} must be a 1-D array of length {expected_len}, got shape {arr.shape}")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    return arr.astype(np.uint8, copy=False)


def _validate_l_max(l_max: int) -> int:
    if isinstance(l_max, bool) or not isinstance(l_max, (int, np.integer)):
        raise TypeError(f"l_max must be an integer, got {type(l_max).__name__}")
    val = int(l_max)
    if val not in (4, 8, 64):
        raise ValueError(f"l_max must be in {{4, 8, 64}}, got {val}")
    return val


def _validate_pbch_v(v: int) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise TypeError(f"v must be an integer, got {type(v).__name__}")
    val = int(v)
    if not (0 <= val <= 7):
        raise ValueError(f"PBCH scrambling phase v must be in [0, 7], got {val}")
    return val


def _build_pbch_payload_interleaver_map() -> tuple[np.ndarray, np.ndarray]:
    """Build forward and inverse index maps for TS 38.212 Sec. 7.1.1 payload interleaving.

    Returns ``(dst_for_src, src_for_dst)`` such that:
    ``a_prime[dst_for_src[i]] = a_bar[i]`` and ``a_bar[src_for_dst[k]] = a_prime[k]``.
    """
    # In RRC BCCH-BCH-Message (a_bar[0..23]):
    # - a_bar[1..6] are the 6 MSBs of SFN
    # - a_bar[24..27] are the 4 LSBs of SFN
    # - a_bar[28] is HRF
    # - a_bar[29..31] are k_SSB/SSB-index bits
    # - a_bar[0] and a_bar[7..23] are the other 18 MIB bits
    sfn_positions = {1, 2, 3, 4, 5, 6, 24, 25, 26, 27}
    hrf_pos = 28
    ssb_positions = {29, 30, 31}

    j_sfn = 0
    j_hrf = 10
    j_ssb = 11
    j_other = 14

    dst_for_src = np.empty(BCH_PAYLOAD_LENGTH, dtype=np.int64)
    for i in range(BCH_PAYLOAD_LENGTH):
        if i in sfn_positions:
            dst_for_src[i] = _PBCH_G_TABLE[j_sfn]
            j_sfn += 1
        elif i == hrf_pos:
            dst_for_src[i] = _PBCH_G_TABLE[j_hrf]
        elif i in ssb_positions:
            dst_for_src[i] = _PBCH_G_TABLE[j_ssb]
            j_ssb += 1
        else:
            dst_for_src[i] = _PBCH_G_TABLE[j_other]
            j_other += 1

    src_for_dst = np.argsort(dst_for_src)
    return dst_for_src, src_for_dst


_PBCH_DST_FOR_SRC, _PBCH_SRC_FOR_DST = _build_pbch_payload_interleaver_map()

# Positions in a_prime that are NOT scrambled in TS 38.212 Sec. 7.1.2:
# - a_bar[25] (3rd LSB of SFN) -> _PBCH_DST_FOR_SRC[25] == G[7] == 6
# - a_bar[26] (2nd LSB of SFN) -> _PBCH_DST_FOR_SRC[26] == G[8] == 24
# - a_bar[28] (HRF)            -> _PBCH_DST_FOR_SRC[28] == G[10] == 0
# - For L_max == 64 only: a_bar[29..31] -> G[11]=5, G[12]=3, G[13]=2
_UNSCRAMBLED_POS_4_8: frozenset[int] = frozenset(
    int(_PBCH_DST_FOR_SRC[i]) for i in (25, 26, 28)
)
_UNSCRAMBLED_POS_64: frozenset[int] = frozenset(
    int(_PBCH_DST_FOR_SRC[i]) for i in (25, 26, 28, 29, 30, 31)
)
_V_MSB_POS: int = int(_PBCH_DST_FOR_SRC[25])  # G[7] = 6
_V_LSB_POS: int = int(_PBCH_DST_FOR_SRC[26])  # G[8] = 24


def _polar_input_interleaver_indices(k: int) -> np.ndarray:
    """Compute TS 38.212 Sec. 5.3.1.1 input bit interleaver Pi_IL(k) for length ``k``."""
    k_il_max = len(_PI_IL_MAX)
    offset = k_il_max - k
    pi_il = np.empty(k, dtype=np.int64)
    idx = 0
    for val in _PI_IL_MAX:
        if val >= offset:
            pi_il[idx] = val - offset
            idx += 1
    return pi_il


def _polar_subblock_interleaver_indices(n: int) -> np.ndarray:
    """Compute TS 38.212 Sec. 5.4.1.1 sub-block interleaver J(n) for mother code length ``n``."""
    block_size = n // 32
    j = np.arange(n, dtype=np.int64)
    return _SUBBLOCK_P[j // block_size] * block_size + (j % block_size)


_BCH_IND_IIL: np.ndarray = _polar_input_interleaver_indices(BCH_K)
_BCH_IND_IIL_INV: np.ndarray = np.argsort(_BCH_IND_IIL)
_BCH_IND_SUB: np.ndarray = _polar_subblock_interleaver_indices(BCH_POLAR_N)
_BCH_FROZEN_POS, _BCH_INFO_POS = generate_5g_ranking(BCH_K, BCH_POLAR_N, sort=True)


@lru_cache(maxsize=1)
def _get_polar_encoder() -> PolarEncoder:
    return PolarEncoder(_BCH_FROZEN_POS, BCH_POLAR_N, device="cpu")


@lru_cache(maxsize=8)
def _get_polar_scl_decoder(list_size: int) -> PolarSCLDecoder:
    return PolarSCLDecoder(
        _BCH_FROZEN_POS,
        BCH_POLAR_N,
        list_size=list_size,
        crc_degree="CRC24C",
        ind_iil_inv=_BCH_IND_IIL_INV,
        return_crc_status=True,
        device="cpu",
    )


def crc24c_encode(bits: np.ndarray) -> np.ndarray:
    """Attach 24-bit CRC24C parity bits per 3GPP TS 38.212 Sec. 5.1.

    Parameters
    ----------
    bits : np.ndarray
        1-D binary array of length ``A``.

    Returns
    -------
    np.ndarray
        1-D uint8 array of length ``A + 24`` (input bits followed by MSB-first parity bits).
    """
    arr = np.asarray(bits)
    if arr.ndim != 1:
        raise ValueError(f"bits must be 1-D, got shape {arr.shape}")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("bits must contain only binary values 0 and 1")
    data = arr.astype(np.uint8, copy=False)

    reg = 0
    for bit in data:
        reg = (reg << 1) | int(bit)
        if reg & (1 << 24):
            reg ^= CRC24C_POLY
    for _ in range(24):
        reg <<= 1
        if reg & (1 << 24):
            reg ^= CRC24C_POLY

    parity = np.array([(reg >> (23 - i)) & 1 for i in range(24)], dtype=np.uint8)
    return np.concatenate([data, parity])


def crc24c_check(bits_with_crc: np.ndarray) -> bool:
    """Verify CRC24C parity bits on a binary vector of length ``>= 24``."""
    arr = np.asarray(bits_with_crc)
    if arr.ndim != 1 or arr.shape[0] < 24:
        raise ValueError(f"bits_with_crc must be 1-D with length >= 24, got shape {arr.shape}")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("bits_with_crc must contain only binary values 0 and 1")
    recomputed = crc24c_encode(arr[:-24])
    return bool(np.array_equal(recomputed[-24:], arr[-24:].astype(np.uint8)))


def bch_payload_generate(
    mib: np.ndarray,
    sfn: int,
    hrf: int,
    l_max: int = 8,
    idx_offset: int = 0,
) -> np.ndarray:
    """Construct the 32-bit PBCH payload ``a_bar`` per 3GPP TS 38.212 Sec. 7.1.1.

    Parameters
    ----------
    mib : np.ndarray
        24-bit BCH transport block (MIB) binary array.
    sfn : int
        System Frame Number in ``[0, 1023]``. Only the 4 LSBs are appended to ``a_bar[24..27]``.
    hrf : int
        Half-frame index bit in ``{0, 1}``.
    l_max : int, optional
        Maximum candidate SS/PBCH blocks per half-frame in ``{4, 8, 64}``. Default is ``8``.
    idx_offset : int, optional
        Subcarrier offset ``k_SSB`` (for ``l_max in {4, 8}``, MSB ``(idx_offset >> 4) & 1`` is placed in
        ``a_bar[29]``) or SS/PBCH block index ``i_SSB`` in ``[0, 63]`` (for ``l_max == 64``, its 3 MSBs
        are placed in ``a_bar[29..31]``). Matches MATLAB ``nrBCH`` ``idxOffset`` convention.

    Returns
    -------
    np.ndarray
        32-bit uint8 payload ``a_bar``.
    """
    mib_bits = _as_binary_1d(mib, MIB_LENGTH, "mib")
    l_max_int = _validate_l_max(l_max)

    if isinstance(sfn, bool) or not isinstance(sfn, (int, np.integer)) or not (0 <= int(sfn) <= 1023):
        raise ValueError(f"sfn must be an integer in [0, 1023], got {sfn}")
    if isinstance(hrf, bool) or not isinstance(hrf, (int, np.integer)) or int(hrf) not in (0, 1):
        raise ValueError(f"hrf must be 0 or 1, got {hrf}")
    if isinstance(idx_offset, bool) or not isinstance(idx_offset, (int, np.integer)) or int(idx_offset) < 0:
        raise ValueError(f"idx_offset must be a non-negative integer, got {idx_offset}")

    sfn_int = int(sfn)
    hrf_int = int(hrf)
    offset_int = int(idx_offset)

    a_bar = np.zeros(BCH_PAYLOAD_LENGTH, dtype=np.uint8)
    a_bar[:24] = mib_bits
    a_bar[24] = (sfn_int >> 3) & 1
    a_bar[25] = (sfn_int >> 2) & 1
    a_bar[26] = (sfn_int >> 1) & 1
    a_bar[27] = sfn_int & 1
    a_bar[28] = hrf_int

    if l_max_int == 64:
        if offset_int > 63:
            raise ValueError(f"For l_max=64, idx_offset (i_SSB) must be in [0, 63], got {offset_int}")
        a_bar[29] = (offset_int >> 5) & 1
        a_bar[30] = (offset_int >> 4) & 1
        a_bar[31] = (offset_int >> 3) & 1
    else:
        if offset_int > 31:
            raise ValueError(f"For l_max={l_max_int}, idx_offset (k_SSB) must be in [0, 31], got {offset_int}")
        a_bar[29] = (offset_int >> 4) & 1
        a_bar[30] = 0
        a_bar[31] = 0

    return a_bar


def bch_payload_interleave(a_bar: np.ndarray) -> np.ndarray:
    """Interleave 32-bit PBCH payload ``a_bar -> a_prime`` per TS 38.212 Sec. 7.1.1 Table 7.1.1-1."""
    bits = _as_binary_1d(a_bar, BCH_PAYLOAD_LENGTH, "a_bar")
    a_prime = np.empty(BCH_PAYLOAD_LENGTH, dtype=np.uint8)
    a_prime[_PBCH_DST_FOR_SRC] = bits
    return a_prime


def bch_payload_deinterleave(a_prime: np.ndarray) -> np.ndarray:
    """Deinterleave 32-bit PBCH payload ``a_prime -> a_bar`` (inverse of TS 38.212 Table 7.1.1-1)."""
    bits = _as_binary_1d(a_prime, BCH_PAYLOAD_LENGTH, "a_prime")
    return bits[_PBCH_DST_FOR_SRC].copy()


def bch_payload_scramble(a_prime: np.ndarray, pci: int, l_max: int = 8) -> np.ndarray:
    """Scramble (or identically descramble) 32-bit interleaved PBCH payload per TS 38.212 Sec. 7.1.2.

    Because the 2 SFN bits determining the scrambling phase ``v`` are left unscrambled in ``a_prime``,
    this operation is self-inverse (applying it twice recovers ``a_prime`` without prior knowledge of SFN).
    """
    bits = _as_binary_1d(a_prime, BCH_PAYLOAD_LENGTH, "a_prime")
    pci_int = _validate_pci(pci)
    l_max_int = _validate_l_max(l_max)

    unscrambled = _UNSCRAMBLED_POS_64 if l_max_int == 64 else _UNSCRAMBLED_POS_4_8
    m_len = BCH_PAYLOAD_LENGTH - len(unscrambled)  # 26 for L_max=64, 29 for L_max in {4, 8}

    v = (int(bits[_V_MSB_POS]) << 1) | int(bits[_V_LSB_POS])
    c = gold_sequence(pci_int, (v + 1) * m_len)

    s = np.zeros(BCH_PAYLOAD_LENGTH, dtype=np.uint8)
    j = 0
    for i in range(BCH_PAYLOAD_LENGTH):
        if i not in unscrambled:
            s[i] = c[j + v * m_len]
            j += 1

    return (bits ^ s).astype(np.uint8)


def bch_polar_encode(a_bits: np.ndarray) -> np.ndarray:
    """Encode 32-bit scrambled PBCH payload ``a`` into 864-bit BCH codeword.

    Implements TS 38.212 Sec. 7.1.3 (CRC24C), Sec. 7.1.4 (Polar encoding with N=512, I_IL=1),
    and Sec. 7.1.5 (sub-block interleaving + circular buffer repetition to E=864, I_BIL=0).
    """
    a = _as_binary_1d(a_bits, BCH_PAYLOAD_LENGTH, "a_bits")
    c_crc = crc24c_encode(a)  # length 56
    u_int = c_crc[_BCH_IND_IIL]  # input bit interleaver (I_IL = 1)

    pol_enc = _get_polar_encoder()
    with torch.no_grad():
        u_tensor = torch.from_numpy(u_int.astype(np.float32)).unsqueeze(0)
        d = pol_enc(u_tensor)[0].numpy().astype(np.uint8)  # length 512

    y = d[_BCH_IND_SUB]  # sub-block interleaver
    idx_rm = np.arange(BCH_E, dtype=np.int64) % BCH_POLAR_N  # repetition
    return y[idx_rm].astype(np.uint8)


def bch_encode(
    mib: np.ndarray,
    sfn: int,
    hrf: int,
    l_max: int,
    idx_offset: int,
    pci: int,
) -> np.ndarray:
    """Full 3GPP TS 38.212 Sec. 7.1 BCH transport block encoding (24-bit MIB -> 864-bit codeword).

    Matches MATLAB 5G Toolbox ``nrBCH(mib, sfn, hrf, l_max, idx_offset, pci)`` bit-for-bit.
    """
    a_bar = bch_payload_generate(mib=mib, sfn=sfn, hrf=hrf, l_max=l_max, idx_offset=idx_offset)
    a_prime = bch_payload_interleave(a_bar)
    a = bch_payload_scramble(a_prime, pci=pci, l_max=l_max)
    return bch_polar_encode(a)


def pbch_scramble(bits: np.ndarray, pci: int, v: int) -> np.ndarray:
    """Scramble 864-bit BCH codeword per 3GPP TS 38.211 Sec. 7.3.3.1.

    Parameters
    ----------
    bits : np.ndarray
        864-bit binary BCH codeword.
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    v : int
        Scrambling sequence phase in ``[0, 7]`` (2 LSBs of ``i_SSB`` for ``L_max=4``,
        3 LSBs of ``i_SSB`` for ``L_max in {8, 64}``).
    """
    b = _as_binary_1d(bits, BCH_E, "bits")
    pci_int = _validate_pci(pci)
    v_int = _validate_pbch_v(v)

    c = gold_sequence(pci_int, (v_int + 1) * BCH_E)
    c_seg = c[v_int * BCH_E : (v_int + 1) * BCH_E]
    return (b ^ c_seg).astype(np.uint8)


def pbch_modulate(bits: np.ndarray) -> np.ndarray:
    """QPSK modulate 864 scrambled PBCH bits into 432 symbols per TS 38.211 Sec. 7.3.3.2 & 5.1.3."""
    b = _as_binary_1d(bits, BCH_E, "bits")
    real = 1.0 - 2.0 * b[0::2].astype(np.float64)
    imag = 1.0 - 2.0 * b[1::2].astype(np.float64)
    return _INV_SQRT2 * (real + 1j * imag)


def pbch_encode(bch_cw: np.ndarray, pci: int, v: int) -> np.ndarray:
    """Scramble and QPSK modulate an 864-bit BCH codeword into 432 PBCH symbols.

    Matches MATLAB 5G Toolbox ``nrPBCH(bch_cw, pci, v)`` bit-for-bit.
    """
    scrambled = pbch_scramble(bch_cw, pci=pci, v=v)
    return pbch_modulate(scrambled)


def pbch_soft_demap(symbols: np.ndarray, noise_var: float | np.ndarray = 1.0) -> np.ndarray:
    """Soft QPSK demapper for 432 equalized PBCH symbols.

    Uses standard 3GPP LLR convention: ``LLR = log(P(b=0 | y) / P(b=1 | y))``
    (positive LLR favors bit 0; negative LLR favors bit 1).

    For ``y = d + w`` with complex AWGN variance ``N0 = E[|w|^2] = noise_var``:
    ``LLR(b_{2i}) = (2 * sqrt(2) / N0) * Re(y_i)``,
    ``LLR(b_{2i+1}) = (2 * sqrt(2) / N0) * Im(y_i)``.
    """
    sym = np.asarray(symbols, dtype=np.complex128)
    if sym.shape != (PBCH_NUM_SYMBOLS,):
        raise ValueError(f"symbols must have shape ({PBCH_NUM_SYMBOLS},), got {sym.shape}")

    n0 = np.asarray(noise_var, dtype=np.float64)
    if n0.ndim == 0:
        if float(n0) <= 0.0:
            raise ValueError(f"noise_var must be positive, got {float(n0)}")
        scale = (2.0 * np.sqrt(2.0)) / float(n0)
    elif n0.shape == (PBCH_NUM_SYMBOLS,):
        if np.any(n0 <= 0.0):
            raise ValueError("All elements of noise_var must be positive")
        scale = (2.0 * np.sqrt(2.0)) / n0
    else:
        raise ValueError(f"noise_var must be scalar or shape ({PBCH_NUM_SYMBOLS},), got {n0.shape}")

    llr = np.empty(BCH_E, dtype=np.float64)
    llr[0::2] = scale * sym.real
    llr[1::2] = scale * sym.imag
    return llr


def pbch_descramble_llr(llr: np.ndarray, pci: int, v: int) -> np.ndarray:
    """Descramble 864 PBCH soft LLRs per TS 38.211 Sec. 7.3.3.1."""
    llr_arr = np.asarray(llr, dtype=np.float64)
    if llr_arr.shape != (BCH_E,):
        raise ValueError(f"llr must have shape ({BCH_E},), got {llr_arr.shape}")
    pci_int = _validate_pci(pci)
    v_int = _validate_pbch_v(v)

    c = gold_sequence(pci_int, (v_int + 1) * BCH_E)
    c_seg = c[v_int * BCH_E : (v_int + 1) * BCH_E]
    sign = 1.0 - 2.0 * c_seg.astype(np.float64)
    return llr_arr * sign


def _validate_list_size(list_size: int) -> int:
    if isinstance(list_size, bool) or not isinstance(list_size, (int, np.integer)):
        raise TypeError(f"list_size must be an integer, got {type(list_size).__name__}")
    ls = int(list_size)
    if ls < 1 or (ls & (ls - 1)) != 0:
        raise ValueError(f"list_size must be a positive power of 2, got {ls}")
    return ls


def bch_polar_derate_match(llr_864: np.ndarray) -> np.ndarray:
    """De-rate-match 864 BCH LLRs to 512 mother-code Polar LLRs (TS 38.212 Sec. 5.4.1)."""
    llr_arr = np.asarray(llr_864, dtype=np.float64)
    if llr_arr.shape != (BCH_E,):
        raise ValueError(f"llr_864 must have shape ({BCH_E},), got {llr_arr.shape}")

    y_llr = np.zeros(BCH_POLAR_N, dtype=np.float64)
    idx_rm = np.arange(BCH_E, dtype=np.int64) % BCH_POLAR_N
    np.add.at(y_llr, idx_rm, llr_arr)

    d_llr = np.empty(BCH_POLAR_N, dtype=np.float64)
    d_llr[_BCH_IND_SUB] = y_llr
    return d_llr


def bch_polar_derate_match_batch(llr_864_batch: np.ndarray) -> np.ndarray:
    """Vectorized de-rate-matching for a batch of ``[B, 864]`` BCH LLRs to ``[B, 512]``."""
    arr = np.asarray(llr_864_batch, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != BCH_E:
        raise ValueError(f"llr_864_batch must have shape (B, {BCH_E}), got {arr.shape}")

    b_total = arr.shape[0]
    y_llr = np.empty((b_total, BCH_POLAR_N), dtype=np.float64)
    # 864 = 512 + 352 repetition under TS 38.212 Sec. 5.4.1.2
    y_llr[:, :352] = arr[:, :352] + arr[:, 512:]
    y_llr[:, 352:] = arr[:, 352:512]

    d_llr = np.empty((b_total, BCH_POLAR_N), dtype=np.float64)
    d_llr[:, _BCH_IND_SUB] = y_llr
    return d_llr


def bch_polar_decode(llr_864: np.ndarray, list_size: int = 8) -> tuple[np.ndarray, bool]:
    """Decode 864 BCH LLRs (3GPP convention ``log(P(b=0)/P(b=1))``) using Polar SCL + CRC24C.

    Returns
    -------
    tuple[np.ndarray, bool]
        ``(a_hat, crc_ok)`` where ``a_hat`` is the 32-bit recovered scrambled payload
        and ``crc_ok`` indicates whether CRC24C passed.
    """
    ls = _validate_list_size(list_size)

    d_llr = bch_polar_derate_match(llr_864)
    # Sionna PolarSCLDecoder expects logits = log(P(b=1)/P(b=0)) = -d_llr
    llr_sionna = torch.from_numpy((-d_llr).astype(np.float32)).unsqueeze(0)

    dec = _get_polar_scl_decoder(ls)
    with torch.no_grad():
        b_hat, crc_status = dec(llr_sionna)

    b_deint = b_hat[0].numpy().astype(np.uint8)[_BCH_IND_IIL_INV]
    a_hat = b_deint[:BCH_PAYLOAD_LENGTH].copy()
    crc_ok = bool(crc_status.item()) and crc24c_check(b_deint)
    return a_hat, crc_ok


def bch_polar_decode_batch(
    llr_864_batch: np.ndarray,
    list_size: int = 8,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched Polar SCL + CRC24C decoding for ``[B, 864]`` BCH LLRs.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(a_hats, crc_oks)`` with shapes ``(B, 32)`` (uint8) and ``(B,)`` (bool).
    """
    ls = _validate_list_size(list_size)
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
        raise TypeError(f"batch_size must be an integer, got {type(batch_size).__name__}")
    bs = int(batch_size)
    if bs < 1:
        raise ValueError(f"batch_size must be >= 1, got {bs}")

    d_llr = bch_polar_derate_match_batch(llr_864_batch)
    b_total = d_llr.shape[0]
    if b_total == 0:
        return np.empty((0, BCH_PAYLOAD_LENGTH), dtype=np.uint8), np.empty((0,), dtype=bool)

    dec = _get_polar_scl_decoder(ls)
    a_hats = np.empty((b_total, BCH_PAYLOAD_LENGTH), dtype=np.uint8)
    crc_oks = np.zeros(b_total, dtype=bool)

    for s in range(0, b_total, bs):
        e = min(s + bs, b_total)
        # Sionna PolarSCLDecoder expects logits = log(P(b=1)/P(b=0)) = -d_llr
        llr_sionna = torch.from_numpy((-d_llr[s:e]).astype(np.float32))
        with torch.no_grad():
            b_hat, crc_status = dec(llr_sionna)

        b_deint = b_hat.numpy().astype(np.uint8)[:, _BCH_IND_IIL_INV]
        a_hats[s:e] = b_deint[:, :BCH_PAYLOAD_LENGTH]
        for i in range(e - s):
            if bool(crc_status[i].item()) and crc24c_check(b_deint[i]):
                crc_oks[s + i] = True

    return a_hats, crc_oks


def bch_decode(
    llr_864: np.ndarray,
    pci: int,
    l_max: int = 8,
    list_size: int = 8,
) -> BCHDecodeResult:
    """Decode 864 descrambled BCH LLRs into MIB and timing bits with CRC24C verification."""
    a_hat, crc_ok = bch_polar_decode(llr_864, list_size=list_size)
    a_prime = bch_payload_scramble(a_hat, pci=pci, l_max=l_max)
    a_bar = bch_payload_deinterleave(a_prime)

    sfn_lsb = (
        (int(a_bar[24]) << 3)
        | (int(a_bar[25]) << 2)
        | (int(a_bar[26]) << 1)
        | int(a_bar[27])
    )
    return BCHDecodeResult(
        mib=a_bar[:24].copy(),
        sfn_lsb=sfn_lsb,
        hrf=int(a_bar[28]),
        idx_bits=a_bar[29:32].copy(),
        payload_bits=a_bar,
        crc_ok=crc_ok,
    )


def pbch_decode(
    rx_symbols: np.ndarray,
    pci: int,
    v: int,
    l_max: int = 8,
    noise_var: float | np.ndarray = 1.0,
    list_size: int = 8,
) -> BCHDecodeResult:
    """Full PBCH receiver: QPSK soft demapping -> descrambling -> Polar SCL + CRC24C -> MIB."""
    llr = pbch_soft_demap(rx_symbols, noise_var=noise_var)
    llr_descr = pbch_descramble_llr(llr, pci=pci, v=v)
    return bch_decode(llr_descr, pci=pci, l_max=l_max, list_size=list_size)
