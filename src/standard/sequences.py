"""3GPP TS 38.211 / TS 38.213 SSB, PBCH, and DM-RS sequences and grid mapping on PyTorch."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import torch

from src.utils.device import resolve_device

# SSB dimensions per 3GPP TS 38.211 Sec. 7.4.3.1
NUM_SSB_SUBCARRIERS = 240
NUM_SSB_SYMBOLS = 4
NUM_PSS_RES = 127
NUM_SSS_RES = 127
NUM_ZERO_RES = 130
NUM_PBCH_DMRS_RES = 144
NUM_PBCH_DATA_RES = 432

_GOLD_NC = 1600


def _validate_pci(pci: int) -> int:
    pci_int = int(pci)
    if not (0 <= pci_int <= 1007):
        raise ValueError(f"Physical Cell ID (pci) must be in [0, 1007], got {pci}.")
    return pci_int


def _validate_ssb_params(ssb_index: int, l_max: int, n_hf: int) -> Tuple[int, int, int]:
    l_max_int = int(l_max)
    if l_max_int not in (4, 8, 64):
        raise ValueError(f"l_max must be one of {{4, 8, 64}}, got {l_max}.")
    ssb_idx_int = int(ssb_index)
    if not (0 <= ssb_idx_int < l_max_int):
        raise ValueError(f"ssb_index must be in [0, {l_max_int - 1}] for l_max={l_max_int}, got {ssb_index}.")
    n_hf_int = int(n_hf)
    if n_hf_int not in (0, 1):
        raise ValueError(f"n_hf must be 0 or 1, got {n_hf}.")
    return ssb_idx_int, l_max_int, n_hf_int


def compute_i_ssb_bar(ssb_index: int, l_max: int = 8, n_hf: int = 0) -> int:
    """Compute $\\bar{i}_{SSB}$ per 3GPP TS 38.211 Sec. 7.4.1.4.1."""
    ssb_idx_int, l_max_int, n_hf_int = _validate_ssb_params(ssb_index, l_max, n_hf)
    if l_max_int == 4:
        return (ssb_idx_int & 0x3) + 4 * n_hf_int
    return ssb_idx_int & 0x7


def gold_sequence_batch(
    length: int,
    c_init: Union[torch.Tensor, Sequence[int]],
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """Generate batched 3GPP TS 38.211 Sec. 5.2.1 Gold sequences ``c(n)``.

    Parameters
    ----------
    length:
        Number of output bits per sequence.
    c_init:
        1D sequence or tensor of 31-bit initialization integers, shape ``[B]``.
    device:
        Target PyTorch/Sionna device (``None`` or ``"auto"`` uses ``resolve_device``).
    dtype:
        Output tensor dtype (default ``torch.int64``).

    Returns
    -------
    torch.Tensor
        Binary tensor of shape ``[B, length]``.
    """
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}.")
    dev = resolve_device(device)

    if isinstance(c_init, torch.Tensor):
        c_init_t = c_init.to(device=dev, dtype=torch.int64).reshape(-1)
    else:
        c_init_t = torch.tensor(list(c_init), device=dev, dtype=torch.int64).reshape(-1)

    batch_size = int(c_init_t.shape[0])
    if length == 0:
        return torch.empty((batch_size, 0), device=dev, dtype=dtype)

    total_len = _GOLD_NC + length
    buf_len = max(total_len, 31)

    # x1 is independent of c_init: x1(0)=1, x1(1..30)=0
    x1 = torch.zeros(buf_len, device=dev, dtype=torch.uint8)
    x1[0] = 1
    for t in range(31, total_len, 28):
        end = min(t + 28, total_len)
        span = end - t
        x1[t:end] = x1[t - 28 : t - 28 + span] ^ x1[t - 31 : t - 31 + span]

    # x2 initialized from bits 0..30 of c_init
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


def gold_sequence(
    length: int,
    c_init: int,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """Generate a single 3GPP TS 38.211 Sec. 5.2.1 Gold sequence of shape ``[length]``."""
    return gold_sequence_batch(length=length, c_init=[int(c_init)], device=device, dtype=dtype)[0]


def pss_sequence(
    nid2: int,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Generate 3GPP TS 38.211 Sec. 7.4.2.2 PSS sequence of length 127.

    Parameters
    ----------
    nid2:
        Sector ID ``N_ID^(2) in {0, 1, 2}``.
    """
    nid2_int = int(nid2)
    if nid2_int not in (0, 1, 2):
        raise ValueError(f"nid2 must be in {{0, 1, 2}}, got {nid2}.")
    dev = resolve_device(device)

    # x(i+7) = (x(i+4) + x(i)) mod 2, [x(6)..x(0)] = [1, 1, 1, 0, 1, 1, 0]
    x = [0, 1, 1, 0, 1, 1, 1] + [0] * 120
    for i in range(120):
        x[i + 7] = (x[i + 4] + x[i]) & 1

    x_t = torch.tensor(x, device=dev, dtype=torch.float32)
    n = torch.arange(NUM_PSS_RES, device=dev, dtype=torch.int64)
    m = (n + 43 * nid2_int) % 127
    d_pss = 1.0 - 2.0 * x_t[m]
    return d_pss.to(dtype=dtype)


def sss_sequence(
    pci: int,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Generate 3GPP TS 38.211 Sec. 7.4.2.3 SSS sequence of length 127."""
    pci_int = _validate_pci(pci)
    nid1 = pci_int // 3
    nid2 = pci_int % 3
    dev = resolve_device(device)

    x0 = [1, 0, 0, 0, 0, 0, 0] + [0] * 120
    x1 = [1, 0, 0, 0, 0, 0, 0] + [0] * 120
    for i in range(120):
        x0[i + 7] = (x0[i + 4] + x0[i]) & 1
        x1[i + 7] = (x1[i + 1] + x1[i]) & 1

    x0_t = torch.tensor(x0, device=dev, dtype=torch.float32)
    x1_t = torch.tensor(x1, device=dev, dtype=torch.float32)

    m0 = 15 * (nid1 // 112) + 5 * nid2
    m1 = nid1 % 112
    n = torch.arange(NUM_SSS_RES, device=dev, dtype=torch.int64)

    d_sss = (1.0 - 2.0 * x0_t[(n + m0) % 127]) * (1.0 - 2.0 * x1_t[(n + m1) % 127])
    return d_sss.to(dtype=dtype)


def pbch_dmrs_c_init(pci: int, ssb_index: int = 0, l_max: int = 8, n_hf: int = 0) -> int:
    """Compute PBCH DM-RS PRNG initialization ``c_init`` per TS 38.211 Sec. 7.4.1.4.1."""
    pci_int = _validate_pci(pci)
    i_ssb_bar = compute_i_ssb_bar(ssb_index, l_max=l_max, n_hf=n_hf)
    return (
        (1 << 11) * (i_ssb_bar + 1) * ((pci_int // 4) + 1)
        + (1 << 6) * (i_ssb_bar + 1)
        + (pci_int % 4)
    )


def pbch_dmrs_sequence(
    pci: int,
    ssb_index: int = 0,
    l_max: int = 8,
    n_hf: int = 0,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Generate 3GPP TS 38.211 Sec. 7.4.1.4.1 PBCH DM-RS sequence of length 144."""
    c_init = pbch_dmrs_c_init(pci=pci, ssb_index=ssb_index, l_max=l_max, n_hf=n_hf)
    c = gold_sequence(2 * NUM_PBCH_DMRS_RES, c_init=c_init, device=device, dtype=torch.float32)
    real = (1.0 - 2.0 * c[0::2]) / math.sqrt(2.0)
    imag = (1.0 - 2.0 * c[1::2]) / math.sqrt(2.0)
    return torch.complex(real, imag).to(dtype=dtype)


def pbch_dmrs_sequence_batch(
    pci: Union[int, torch.Tensor, Sequence[int]],
    ssb_index: Union[int, torch.Tensor, Sequence[int]] = 0,
    l_max: int = 8,
    n_hf: Union[int, torch.Tensor, Sequence[int]] = 0,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Generate batched PBCH DM-RS sequences of shape ``[B, 144]``."""
    dev = resolve_device(device)
    if isinstance(pci, int) and isinstance(ssb_index, int) and isinstance(n_hf, int):
        return pbch_dmrs_sequence(pci, ssb_index, l_max=l_max, n_hf=n_hf, device=dev, dtype=dtype).unsqueeze(0)

    pci_list = [pci] if isinstance(pci, int) else (pci.tolist() if isinstance(pci, torch.Tensor) else list(pci))
    ssb_list = (
        [ssb_index]
        if isinstance(ssb_index, int)
        else (ssb_index.tolist() if isinstance(ssb_index, torch.Tensor) else list(ssb_index))
    )
    nhf_list = [n_hf] if isinstance(n_hf, int) else (n_hf.tolist() if isinstance(n_hf, torch.Tensor) else list(n_hf))

    batch_size = max(len(pci_list), len(ssb_list), len(nhf_list))
    if len(pci_list) == 1:
        pci_list = pci_list * batch_size
    if len(ssb_list) == 1:
        ssb_list = ssb_list * batch_size
    if len(nhf_list) == 1:
        nhf_list = nhf_list * batch_size

    c_inits = [
        pbch_dmrs_c_init(int(p), int(s), l_max=l_max, n_hf=int(h))
        for p, s, h in zip(pci_list, ssb_list, nhf_list)
    ]
    c = gold_sequence_batch(2 * NUM_PBCH_DMRS_RES, c_init=c_inits, device=dev, dtype=torch.float32)
    real = (1.0 - 2.0 * c[:, 0::2]) / math.sqrt(2.0)
    imag = (1.0 - 2.0 * c[:, 1::2]) / math.sqrt(2.0)
    return torch.complex(real, imag).to(dtype=dtype)


def ssb_re_masks(
    pci: int,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, torch.Tensor]:
    """Return disjoint boolean RE masks of shape ``[240, 4]`` per TS 38.211 Table 7.4.3.1-1.

    Keys: ``"pss"`` (127), ``"sss"`` (127), ``"zero"`` (130), ``"dmrs"`` (144), ``"pbch"`` (432).
    """
    pci_int = _validate_pci(pci)
    v = pci_int % 4
    dev = resolve_device(device)

    pss_mask = torch.zeros((NUM_SSB_SUBCARRIERS, NUM_SSB_SYMBOLS), device=dev, dtype=torch.bool)
    sss_mask = torch.zeros_like(pss_mask)
    zero_mask = torch.zeros_like(pss_mask)
    dmrs_mask = torch.zeros_like(pss_mask)
    pbch_mask = torch.zeros_like(pss_mask)

    # Symbol 0: PSS [56..182], Zero [0..55, 183..239]
    pss_mask[56:183, 0] = True
    zero_mask[0:56, 0] = True
    zero_mask[183:240, 0] = True

    # Symbol 2: SSS [56..182], Zero [48..55, 183..191]
    sss_mask[56:183, 2] = True
    zero_mask[48:56, 2] = True
    zero_mask[183:192, 2] = True

    # PBCH + DM-RS region:
    # l=1: k in [0..239], l=2: k in [0..47, 192..239], l=3: k in [0..239]
    pbch_dmrs_region = torch.zeros_like(pss_mask)
    pbch_dmrs_region[:, 1] = True
    pbch_dmrs_region[0:48, 2] = True
    pbch_dmrs_region[192:240, 2] = True
    pbch_dmrs_region[:, 3] = True

    k_idx = torch.arange(NUM_SSB_SUBCARRIERS, device=dev).unsqueeze(1)
    is_dmrs_sc = (k_idx % 4) == v
    dmrs_mask = pbch_dmrs_region & is_dmrs_sc
    pbch_mask = pbch_dmrs_region & (~is_dmrs_sc)

    return {
        "pss": pss_mask,
        "sss": sss_mask,
        "zero": zero_mask,
        "dmrs": dmrs_mask,
        "pbch": pbch_mask,
    }


def ssb_re_indices(
    pci: int,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Return ``(k_indices, l_indices)`` in frequency-first (``l`` outer, ``k`` inner) order."""
    masks = ssb_re_masks(pci=pci, device=device)
    indices: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for name, mask in masks.items():
        # Transpose to [4, 240] so nonzero() enumerates l=0..3 outer, k=0..239 inner
        l_idx, k_idx = torch.nonzero(mask.T, as_tuple=True)
        indices[name] = (k_idx, l_idx)
    return indices


def map_ssb_grid_batch(
    pci: int,
    pbch_symbols: torch.Tensor,
    ssb_index: Union[int, torch.Tensor, Sequence[int]] = 0,
    l_max: int = 8,
    n_hf: Union[int, torch.Tensor, Sequence[int]] = 0,
    beta_pss: float = 1.0,
    beta_sss: float = 1.0,
    beta_dmrs: float = 1.0,
    beta_pbch: float = 1.0,
) -> torch.Tensor:
    """Map PSS, SSS, PBCH DM-RS, and PBCH QPSK symbols into batched SSB grids ``[B, 240, 4]``."""
    pci_int = _validate_pci(pci)
    if pbch_symbols.ndim != 2 or pbch_symbols.shape[1] != NUM_PBCH_DATA_RES:
        raise ValueError(
            f"pbch_symbols must have shape [B, {NUM_PBCH_DATA_RES}], got {tuple(pbch_symbols.shape)}."
        )

    dev = pbch_symbols.device
    batch_size = pbch_symbols.shape[0]
    grid = torch.zeros(
        (batch_size, NUM_SSB_SUBCARRIERS, NUM_SSB_SYMBOLS),
        device=dev,
        dtype=torch.complex64,
    )

    idx = ssb_re_indices(pci=pci_int, device=dev)
    pss = pss_sequence(nid2=pci_int % 3, device=dev, dtype=torch.complex64) * beta_pss
    sss = sss_sequence(pci=pci_int, device=dev, dtype=torch.complex64) * beta_sss
    dmrs = (
        pbch_dmrs_sequence_batch(
            pci=pci_int,
            ssb_index=ssb_index,
            l_max=l_max,
            n_hf=n_hf,
            device=dev,
            dtype=torch.complex64,
        )
        * beta_dmrs
    )
    if dmrs.shape[0] == 1 and batch_size > 1:
        dmrs = dmrs.expand(batch_size, -1)

    k_pss, l_pss = idx["pss"]
    k_sss, l_sss = idx["sss"]
    k_dmrs, l_dmrs = idx["dmrs"]
    k_pbch, l_pbch = idx["pbch"]

    grid[:, k_pss, l_pss] = pss.unsqueeze(0)
    grid[:, k_sss, l_sss] = sss.unsqueeze(0)
    grid[:, k_dmrs, l_dmrs] = dmrs
    grid[:, k_pbch, l_pbch] = pbch_symbols.to(dtype=torch.complex64) * beta_pbch
    return grid


def map_ssb_grid(
    pci: int,
    pbch_symbols: torch.Tensor,
    ssb_index: int = 0,
    l_max: int = 8,
    n_hf: int = 0,
    beta_pss: float = 1.0,
    beta_sss: float = 1.0,
    beta_dmrs: float = 1.0,
    beta_pbch: float = 1.0,
) -> torch.Tensor:
    """Map a single SSB into a ``[240, 4]`` complex64 resource grid."""
    if pbch_symbols.ndim != 1 or pbch_symbols.shape[0] != NUM_PBCH_DATA_RES:
        raise ValueError(
            f"pbch_symbols must have shape [{NUM_PBCH_DATA_RES}], got {tuple(pbch_symbols.shape)}."
        )
    return map_ssb_grid_batch(
        pci=pci,
        pbch_symbols=pbch_symbols.unsqueeze(0),
        ssb_index=ssb_index,
        l_max=l_max,
        n_hf=n_hf,
        beta_pss=beta_pss,
        beta_sss=beta_sss,
        beta_dmrs=beta_dmrs,
        beta_pbch=beta_pbch,
    )[0]


__all__ = [
    "NUM_PBCH_DATA_RES",
    "NUM_PBCH_DMRS_RES",
    "NUM_PSS_RES",
    "NUM_SSB_SUBCARRIERS",
    "NUM_SSB_SYMBOLS",
    "NUM_SSS_RES",
    "NUM_ZERO_RES",
    "compute_i_ssb_bar",
    "gold_sequence",
    "gold_sequence_batch",
    "map_ssb_grid",
    "map_ssb_grid_batch",
    "pbch_dmrs_c_init",
    "pbch_dmrs_sequence",
    "pbch_dmrs_sequence_batch",
    "pss_sequence",
    "ssb_re_indices",
    "ssb_re_masks",
    "sss_sequence",
]
