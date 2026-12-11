"""3GPP TS 38.211 / TS 38.213 SSB synchronization, PBCH DM-RS sequences, and RE mappings.

Implements exact 3GPP NR specifications without simplification:
- Gold pseudo-random sequence generator (TS 38.211 Sec. 5.2.1)
- Primary Synchronization Signal (PSS) m-sequence (TS 38.211 Sec. 7.4.2.2)
- Secondary Synchronization Signal (SSS) m-sequence (TS 38.211 Sec. 7.4.2.3)
- PBCH DM-RS QPSK Gold sequence (TS 38.211 Sec. 7.4.1.4.1)
- SS/PBCH block 240x4 RE index mapping (TS 38.211 Table 7.4.3.1-1)
- Case C (30 kHz SCS) SS/PBCH block start symbol lookup (TS 38.213 Sec. 4.1)
"""

from __future__ import annotations

import numpy as np

SSB_NUM_SUBCARRIERS: int = 240
SSB_NUM_SYMBOLS: int = 4
PSS_LENGTH: int = 127
SSS_LENGTH: int = 127
PBCH_DMRS_LENGTH: int = 144
PBCH_NUM_RE: int = 432
SSB_GUARD_NUM_RE: int = 130

_GOLD_NC: int = 1600
_INV_SQRT2: float = 1.0 / np.sqrt(2.0)


def _validate_pci(pci: int) -> int:
    if isinstance(pci, bool) or not isinstance(pci, (int, np.integer)):
        raise TypeError(f"pci must be an integer, got {type(pci).__name__}")
    pci_int = int(pci)
    if not (0 <= pci_int <= 1007):
        raise ValueError(f"pci must be in [0, 1007], got {pci_int}")
    return pci_int


def _validate_nid2(nid2: int) -> int:
    if isinstance(nid2, bool) or not isinstance(nid2, (int, np.integer)):
        raise TypeError(f"nid2 must be an integer, got {type(nid2).__name__}")
    nid2_int = int(nid2)
    if nid2_int not in (0, 1, 2):
        raise ValueError(f"nid2 must be in {{0, 1, 2}}, got {nid2_int}")
    return nid2_int


def _validate_i_bar_ssb(i_bar_ssb: int) -> int:
    if isinstance(i_bar_ssb, bool) or not isinstance(i_bar_ssb, (int, np.integer)):
        raise TypeError(f"i_bar_ssb must be an integer, got {type(i_bar_ssb).__name__}")
    val = int(i_bar_ssb)
    if not (0 <= val <= 7):
        raise ValueError(f"i_bar_ssb must be in [0, 7], got {val}")
    return val


def gold_sequence(c_init: int, length: int) -> np.ndarray:
    """Generate 3GPP NR length-31 Gold pseudo-random bit sequence.

    Reference: 3GPP TS 38.211 Section 5.2.1.

    Parameters
    ----------
    c_init : int
        31-bit initialization value (0 <= c_init < 2**31).
    length : int
        Number of output bits to generate (>= 0).

    Returns
    -------
    np.ndarray
        1-D uint8 array of shape ``(length,)`` with values in ``{0, 1}``.
    """
    if isinstance(c_init, bool) or not isinstance(c_init, (int, np.integer)):
        raise TypeError(f"c_init must be an integer, got {type(c_init).__name__}")
    if isinstance(length, bool) or not isinstance(length, (int, np.integer)):
        raise TypeError(f"length must be an integer, got {type(length).__name__}")
    c_init_int = int(c_init)
    length_int = int(length)
    if not (0 <= c_init_int < (1 << 31)):
        raise ValueError(f"c_init must be in [0, 2^31 - 1], got {c_init_int}")
    if length_int < 0:
        raise ValueError(f"length must be non-negative, got {length_int}")
    if length_int == 0:
        return np.empty(0, dtype=np.uint8)

    total = _GOLD_NC + length_int
    x1 = np.zeros(total + 31, dtype=np.uint8)
    x2 = np.zeros(total + 31, dtype=np.uint8)

    x1[0] = 1
    for i in range(31):
        x2[i] = (c_init_int >> i) & 1

    for n in range(total):
        x1[n + 31] = x1[n + 3] ^ x1[n]
        x2[n + 31] = x2[n + 3] ^ x2[n + 2] ^ x2[n + 1] ^ x2[n]

    c = (x1[_GOLD_NC : _GOLD_NC + length_int] ^ x2[_GOLD_NC : _GOLD_NC + length_int]).astype(
        np.uint8
    )
    return c


def pss_sequence(nid2: int) -> np.ndarray:
    """Generate 3GPP NR Primary Synchronization Signal (PSS) sequence.

    Reference: 3GPP TS 38.211 Section 7.4.2.2.1.

    Parameters
    ----------
    nid2 : int
        Physical-layer cell identity group sector index in ``{0, 1, 2}``.

    Returns
    -------
    np.ndarray
        Real BPSK sequence of shape ``(127,)``, dtype ``float64``, values in ``{-1.0, +1.0}``.
    """
    nid2_int = _validate_nid2(nid2)

    x = np.zeros(PSS_LENGTH, dtype=np.uint8)
    # [x(6), x(5), x(4), x(3), x(2), x(1), x(0)] = [1, 1, 1, 0, 1, 1, 0]
    x[:7] = np.array([0, 1, 1, 0, 1, 1, 1], dtype=np.uint8)
    for i in range(PSS_LENGTH - 7):
        x[i + 7] = x[i + 4] ^ x[i]

    n = np.arange(PSS_LENGTH, dtype=np.int64)
    m = (n + 43 * nid2_int) % PSS_LENGTH
    return (1.0 - 2.0 * x[m].astype(np.float64))


def sss_sequence(pci: int) -> np.ndarray:
    """Generate 3GPP NR Secondary Synchronization Signal (SSS) sequence.

    Reference: 3GPP TS 38.211 Section 7.4.2.3.1.

    Parameters
    ----------
    pci : int
        Physical-layer cell identity ``N_ID^cell`` in ``[0, 1007]``.

    Returns
    -------
    np.ndarray
        Real BPSK sequence of shape ``(127,)``, dtype ``float64``, values in ``{-1.0, +1.0}``.
    """
    pci_int = _validate_pci(pci)
    nid1 = pci_int // 3
    nid2 = pci_int % 3

    m0 = 15 * (nid1 // 112) + 5 * nid2
    m1 = nid1 % 112

    x0 = np.zeros(SSS_LENGTH, dtype=np.uint8)
    x1 = np.zeros(SSS_LENGTH, dtype=np.uint8)
    # [x0(6)..x0(0)] = [0, 0, 0, 0, 0, 0, 1]
    # [x1(6)..x1(0)] = [0, 0, 0, 0, 0, 0, 1]
    x0[0] = 1
    x1[0] = 1
    for i in range(SSS_LENGTH - 7):
        x0[i + 7] = x0[i + 4] ^ x0[i]
        x1[i + 7] = x1[i + 1] ^ x1[i]

    n = np.arange(SSS_LENGTH, dtype=np.int64)
    d0 = 1.0 - 2.0 * x0[(n + m0) % SSS_LENGTH].astype(np.float64)
    d1 = 1.0 - 2.0 * x1[(n + m1) % SSS_LENGTH].astype(np.float64)
    return d0 * d1


def pbch_dmrs_sequence(pci: int, i_bar_ssb: int) -> np.ndarray:
    """Generate 3GPP NR PBCH DM-RS QPSK reference sequence.

    Reference: 3GPP TS 38.211 Section 7.4.1.4.1.

    Parameters
    ----------
    pci : int
        Physical-layer cell identity ``N_ID^cell`` in ``[0, 1007]``.
    i_bar_ssb : int
        PBCH DM-RS time index ``i_bar_SSB`` in ``[0, 7]``:
        for ``L_max = 4``, ``i_bar_ssb = i_ssb + 4 * n_hf``;
        for ``L_max = 8`` or ``64``, ``i_bar_ssb = i_ssb mod 8``.

    Returns
    -------
    np.ndarray
        Complex QPSK sequence of shape ``(144,)``, dtype ``complex128``, unit magnitude per RE.
    """
    pci_int = _validate_pci(pci)
    ibar = _validate_i_bar_ssb(i_bar_ssb)

    c_init = (1 << 11) * (ibar + 1) * ((pci_int // 4) + 1) + (1 << 6) * (ibar + 1) + (pci_int % 4)
    c = gold_sequence(c_init, 2 * PBCH_DMRS_LENGTH)
    real = 1.0 - 2.0 * c[0::2].astype(np.float64)
    imag = 1.0 - 2.0 * c[1::2].astype(np.float64)
    return _INV_SQRT2 * (real + 1j * imag)


def pss_indices() -> tuple[np.ndarray, np.ndarray]:
    """Return 0-based ``(k, l)`` subcarrier and OFDM symbol indices for PSS in the 240x4 SSB.

    Reference: 3GPP TS 38.211 Table 7.4.3.1-1 (l = 0, k = 56..182, 127 REs).
    """
    k = np.arange(56, 183, dtype=np.int64)
    l = np.zeros(PSS_LENGTH, dtype=np.int64)
    return k, l


def sss_indices() -> tuple[np.ndarray, np.ndarray]:
    """Return 0-based ``(k, l)`` subcarrier and OFDM symbol indices for SSS in the 240x4 SSB.

    Reference: 3GPP TS 38.211 Table 7.4.3.1-1 (l = 2, k = 56..182, 127 REs).
    """
    k = np.arange(56, 183, dtype=np.int64)
    l = np.full(SSS_LENGTH, 2, dtype=np.int64)
    return k, l


def pbch_dmrs_indices(pci: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 0-based ``(k, l)`` indices for PBCH DM-RS in the 240x4 SSB.

    Reference: 3GPP TS 38.211 Table 7.4.3.1-1 and Section 7.4.1.4.2.
    Ordered by increasing ``k`` first, then increasing ``l`` (144 REs, shifted by ``v = pci % 4``).
    """
    pci_int = _validate_pci(pci)
    v = pci_int % 4

    k_l1 = np.arange(v, 240, 4, dtype=np.int64)
    k_l2_low = np.arange(v, 48, 4, dtype=np.int64)
    k_l2_high = np.arange(192 + v, 240, 4, dtype=np.int64)
    k_l2 = np.concatenate([k_l2_low, k_l2_high])
    k_l3 = np.arange(v, 240, 4, dtype=np.int64)

    k = np.concatenate([k_l1, k_l2, k_l3])
    l = np.concatenate(
        [
            np.full(k_l1.size, 1, dtype=np.int64),
            np.full(k_l2.size, 2, dtype=np.int64),
            np.full(k_l3.size, 3, dtype=np.int64),
        ]
    )
    return k, l


def pbch_indices(pci: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 0-based ``(k, l)`` indices for PBCH data REs in the 240x4 SSB.

    Reference: 3GPP TS 38.211 Table 7.4.3.1-1 and Section 7.3.3.3.
    Ordered by increasing ``k`` first, then increasing ``l`` (432 REs, excluding DM-RS at ``k % 4 == pci % 4``).
    """
    pci_int = _validate_pci(pci)
    v = pci_int % 4

    all_l1 = np.arange(0, 240, dtype=np.int64)
    all_l2 = np.concatenate([np.arange(0, 48, dtype=np.int64), np.arange(192, 240, dtype=np.int64)])
    all_l3 = np.arange(0, 240, dtype=np.int64)

    k_l1 = all_l1[all_l1 % 4 != v]
    k_l2 = all_l2[all_l2 % 4 != v]
    k_l3 = all_l3[all_l3 % 4 != v]

    k = np.concatenate([k_l1, k_l2, k_l3])
    l = np.concatenate(
        [
            np.full(k_l1.size, 1, dtype=np.int64),
            np.full(k_l2.size, 2, dtype=np.int64),
            np.full(k_l3.size, 3, dtype=np.int64),
        ]
    )
    return k, l


def guard_indices() -> tuple[np.ndarray, np.ndarray]:
    """Return 0-based ``(k, l)`` indices for zero-padded guard/unused REs in the 240x4 SSB.

    Reference: 3GPP TS 38.211 Table 7.4.3.1-1:
    - l = 0: k in 0..55, 183..239 (113 REs)
    - l = 2: k in 48..55, 183..191 (17 REs)
    Total = 130 REs.
    """
    k_l0 = np.concatenate([np.arange(0, 56, dtype=np.int64), np.arange(183, 240, dtype=np.int64)])
    k_l2 = np.concatenate([np.arange(48, 56, dtype=np.int64), np.arange(183, 192, dtype=np.int64)])
    k = np.concatenate([k_l0, k_l2])
    l = np.concatenate(
        [
            np.zeros(k_l0.size, dtype=np.int64),
            np.full(k_l2.size, 2, dtype=np.int64),
        ]
    )
    return k, l


def ssb_indices_linear(k: np.ndarray, l: np.ndarray, one_based: bool = False) -> np.ndarray:
    """Convert ``(k, l)`` SSB indices into column-major linear indices on the 240x4 grid.

    Matches MATLAB's column-major indexing (``l * 240 + k + 1`` when ``one_based=True``).
    """
    lin = np.asarray(l, dtype=np.int64) * SSB_NUM_SUBCARRIERS + np.asarray(k, dtype=np.int64)
    return lin + 1 if one_based else lin


def ssb_resource_grid_masks(pci: int) -> dict[str, np.ndarray]:
    """Return boolean masks of shape ``(240, 4)`` partitioning the SSB resource grid.

    Keys: ``'pss'``, ``'sss'``, ``'dmrs'``, ``'pbch'``, ``'guard'``.
    """
    _validate_pci(pci)
    masks: dict[str, np.ndarray] = {}
    for name, (k, l) in (
        ("pss", pss_indices()),
        ("sss", sss_indices()),
        ("dmrs", pbch_dmrs_indices(pci)),
        ("pbch", pbch_indices(pci)),
        ("guard", guard_indices()),
    ):
        mask = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=bool)
        mask[k, l] = True
        masks[name] = mask
    return masks


def build_ssb_grid(
    pci: int,
    i_bar_ssb: int,
    pbch_symbols: np.ndarray | None = None,
) -> np.ndarray:
    """Build a 240x4 complex128 SS/PBCH block resource grid.

    Parameters
    ----------
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    i_bar_ssb : int
        PBCH DM-RS time index in ``[0, 7]``.
    pbch_symbols : np.ndarray | None, optional
        432 complex PBCH modulation symbols. If ``None``, PBCH data REs remain zero.

    Returns
    -------
    np.ndarray
        Complex resource grid of shape ``(240, 4)``, dtype ``complex128``.
    """
    pci_int = _validate_pci(pci)
    ibar = _validate_i_bar_ssb(i_bar_ssb)

    grid = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)

    k_pss, l_pss = pss_indices()
    grid[k_pss, l_pss] = pss_sequence(pci_int % 3)

    k_sss, l_sss = sss_indices()
    grid[k_sss, l_sss] = sss_sequence(pci_int)

    k_dmrs, l_dmrs = pbch_dmrs_indices(pci_int)
    grid[k_dmrs, l_dmrs] = pbch_dmrs_sequence(pci_int, ibar)

    if pbch_symbols is not None:
        pbch_arr = np.asarray(pbch_symbols, dtype=np.complex128)
        if pbch_arr.shape != (PBCH_NUM_RE,):
            raise ValueError(
                f"pbch_symbols must have shape ({PBCH_NUM_RE},), got {pbch_arr.shape}"
            )
        k_pbch, l_pbch = pbch_indices(pci_int)
        grid[k_pbch, l_pbch] = pbch_arr

    return grid


def ssb_case_c_start_symbols(l_max: int = 8) -> tuple[int, ...]:
    """Return candidate SS/PBCH block start OFDM symbol indices for Case C (30 kHz SCS).

    Reference: 3GPP TS 38.213 Section 4.1.
    Candidate start symbols are ``{2, 8} + 14 * n``:
    - ``l_max = 4`` (n = 0, 1): ``(2, 8, 16, 22)``
    - ``l_max = 8`` (n = 0, 1, 2, 3): ``(2, 8, 16, 22, 30, 36, 44, 50)``
    """
    if l_max == 4:
        n_values = range(2)
    elif l_max == 8:
        n_values = range(4)
    else:
        raise ValueError(f"Case C supports l_max in {{4, 8}}, got {l_max}")
    return tuple(offset + 14 * n for n in n_values for offset in (2, 8))


def ssb_case_c_start_symbol(ssb_index: int, l_max: int = 8) -> int:
    """Return the first OFDM symbol index within a half-frame for Case C SSB ``ssb_index``."""
    starts = ssb_case_c_start_symbols(l_max=l_max)
    if isinstance(ssb_index, bool) or not isinstance(ssb_index, (int, np.integer)):
        raise TypeError(f"ssb_index must be an integer, got {type(ssb_index).__name__}")
    idx = int(ssb_index)
    if not (0 <= idx < len(starts)):
        raise ValueError(f"ssb_index must be in [0, {len(starts) - 1}], got {idx}")
    return starts[idx]
