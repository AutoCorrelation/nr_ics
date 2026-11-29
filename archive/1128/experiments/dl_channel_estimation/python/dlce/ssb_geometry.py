"""Exact SSB / PBCH DM-RS geometry (30 kHz Case C, 240 subcarriers x 4 symbols).

Grid layout is [subcarrier, symbol] (0-based). PBCH DM-RS sits on SSB symbols 2,
3, 4 (columns 1, 2, 3) at subcarriers 4*m + v with v = PCI mod 4. The middle
symbol has the SSS gap (m = 12..47 absent), so the pilot lattice is 60 x 3 with
36 empty slots.
"""
from functools import lru_cache

import numpy as np
import torch

NSC, NSYM, NM, NT = 240, 4, 60, 3


def lattice_mask() -> np.ndarray:
    mask = np.ones((NM, NT), dtype=bool)
    mask[12:48, 1] = False
    return mask


def pilot_order() -> np.ndarray:
    """(m, t) pairs in MATLAB linear-index order (column-major over the grid)."""
    mask = lattice_mask()
    return np.array([(m, t) for t in range(NT) for m in range(NM) if mask[m, t]], dtype=np.int64)


def pilot_subcarriers(v: int) -> np.ndarray:
    return 4 * pilot_order()[:, 0] + v


def pilot_columns() -> np.ndarray:
    return pilot_order()[:, 1] + 1


def pilot_linear_indices(pci: int) -> np.ndarray:
    """0-based column-major linear indices matching nrPBCHDMRSIndices(pci) - 1."""
    return pilot_columns() * NSC + pilot_subcarriers(pci % 4)


def pbch_mask() -> np.ndarray:
    """Boolean [240, 4] mask of the 432 PBCH data REs."""
    mask = np.zeros((NSC, NSYM), dtype=bool)
    mask[:, 1] = True
    mask[:, 3] = True
    mask[:48, 2] = True
    mask[192:, 2] = True
    return mask


def pbch_data_mask(pci: int) -> np.ndarray:
    mask = pbch_mask()
    idx = pilot_linear_indices(pci)
    flat = mask.reshape(-1, order="F")
    flat[idx] = False
    return flat.reshape((NSC, NSYM), order="F")


def _gold(c_init: int, length: int) -> np.ndarray:
    nc = 1600
    total = nc + length + 31
    x1 = np.zeros(total, dtype=np.uint8)
    x2 = np.zeros(total, dtype=np.uint8)
    x1[0] = 1
    for i in range(31):
        x2[i] = (c_init >> i) & 1
    for i in range(total - 31):
        x1[i + 31] = (x1[i + 3] + x1[i]) & 1
        x2[i + 31] = (x2[i + 3] + x2[i + 2] + x2[i + 1] + x2[i]) & 1
    return (x1[nc:nc + length] + x2[nc:nc + length]) & 1


@lru_cache(maxsize=None)
def dmrs_reference(pci: int, ibar: int) -> np.ndarray:
    """PBCH DM-RS sequence (144 QPSK symbols), TS 38.211 7.4.1.4.1 with Lmax = 8."""
    c_init = (1 << 11) * (ibar + 1) * (pci // 4 + 1) + (1 << 6) * (ibar + 1) + (pci % 4)
    c = _gold(c_init, 288).astype(np.float64)
    return ((1 - 2 * c[0::2]) + 1j * (1 - 2 * c[1::2])) / np.sqrt(2.0)


def dmrs_reference_batch(pci: np.ndarray, ibar: np.ndarray) -> np.ndarray:
    return np.stack([dmrs_reference(int(p), int(i)) for p, i in zip(pci, ibar)])


@lru_cache(maxsize=None)
def _interp_tables():
    """Index/weight tables [v, t, k] for linear frequency interpolation with edge hold."""
    mask = lattice_mask()
    lo = np.zeros((4, NT, NSC), dtype=np.int64)
    hi = np.zeros_like(lo)
    w = np.zeros((4, NT, NSC), dtype=np.float32)
    k = np.arange(NSC)
    for v in range(4):
        for t in range(NT):
            m = np.nonzero(mask[:, t])[0]
            pos = 4 * m + v
            kk = np.clip(k, pos[0], pos[-1])
            j = np.clip(np.searchsorted(pos, kk, side="right") - 1, 0, len(pos) - 2)
            frac = (kk - pos[j]) / (pos[j + 1] - pos[j])
            lo[v, t] = m[j]
            hi[v, t] = m[j + 1]
            w[v, t] = frac
    return lo, hi, w


def ls_linear_interp_2d(lattice: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Linear frequency interpolation + 2H2 - H3 time extrapolation.

    Mirrors nrssb.estimate_ls_interpolation. lattice: complex [B, 60, 3];
    v: long [B]. Returns complex [B, 240, 4].
    """
    dev = lattice.device
    lo, hi, w = (torch.as_tensor(a, device=dev) for a in _interp_tables())
    bt = lattice.permute(0, 2, 1)  # [B, 3, 60]
    lo_b, hi_b, w_b = lo[v], hi[v], w[v]  # [B, 3, 240]
    a = torch.gather(bt, 2, lo_b)
    b = torch.gather(bt, 2, hi_b)
    freq = a + w_b * (b - a)  # [B, 3, 240]
    first = 2 * freq[:, 0] - freq[:, 1]
    cols = torch.stack([first, freq[:, 0], freq[:, 1], freq[:, 2]], dim=2)  # [B, 240, 4]
    return cols


def slice_equivariant(up: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Crop a [B, C, 243, T] upsampled map to [B, C, 240, T] so pilot m sits at 4m + v."""
    b = up.shape[0]
    idx = (3 - v)[:, None] + torch.arange(NSC, device=up.device)[None, :]  # [B, 240]
    out = up.permute(0, 2, 1, 3)[torch.arange(b, device=up.device)[:, None], idx]
    return out.permute(0, 2, 1, 3)

