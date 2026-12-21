"""3GPP TS 38.211 SSB grid, PSS/SSS, and PBCH DM-RS generation & pilot helpers."""

from __future__ import annotations

import math

import numpy as np
import torch


def vec_grid(H: torch.Tensor) -> torch.Tensor:
    """Vectorize a 2D resource grid ``(..., N, M) -> (..., N*M)`` in column-major order.

    Index mapping satisfies ``idx = k + N * m_rel``, matching ``vec(H) in C^{NM}``.
    """
    n_subcarriers, n_symbols = H.shape[-2], H.shape[-1]
    return H.transpose(-1, -2).contiguous().reshape(*H.shape[:-2], n_subcarriers * n_symbols)


def unvec_grid(
    h: torch.Tensor,
    n_subcarriers: int,
    n_symbols: int,
) -> torch.Tensor:
    """Inverse of :func:`vec_grid`: ``(..., N*M) -> (..., N, M)``."""
    return (
        h.reshape(*h.shape[:-1], n_symbols, n_subcarriers)
        .transpose(-1, -2)
        .contiguous()
    )


def generate_gold_sequence(c_init: int, length: int) -> np.ndarray:
    """Generate a length-``length`` binary Gold sequence per 3GPP TS 38.211 §5.2.1."""
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    n_c = 1600
    total = n_c + length

    x1 = np.zeros(max(total, 31), dtype=np.uint8)
    x2 = np.zeros(max(total, 31), dtype=np.uint8)
    x1[0] = 1
    for n in range(31):
        x2[n] = (c_init >> n) & 1

    for n in range(total - 31):
        x1[n + 31] = x1[n + 3] ^ x1[n]
        x2[n + 31] = x2[n + 3] ^ x2[n + 2] ^ x2[n + 1] ^ x2[n]

    c = (x1[n_c : n_c + length] ^ x2[n_c : n_c + length]).astype(np.uint8)
    return c


def generate_pss(n_id_2: int) -> torch.Tensor:
    """Generate the 127-element BPSK PSS sequence per 3GPP TS 38.211 §7.4.2.2."""
    if n_id_2 not in (0, 1, 2):
        raise ValueError(f"n_id_2 must be in {{0, 1, 2}}, got {n_id_2}")

    x = np.zeros(127, dtype=np.int64)
    x[:7] = [0, 1, 1, 0, 1, 1, 1]
    for i in range(120):
        x[i + 7] = (x[i + 4] + x[i]) % 2

    n = np.arange(127, dtype=np.int64)
    m = (n + 43 * n_id_2) % 127
    d_pss = (1 - 2 * x[m]).astype(np.float32)
    return torch.from_numpy(d_pss).to(torch.complex64)


def generate_sss(pci: int) -> torch.Tensor:
    """Generate the 127-element BPSK SSS sequence per 3GPP TS 38.211 §7.4.2.3."""
    if not (0 <= pci <= 1007):
        raise ValueError(f"pci must be in [0, 1007], got {pci}")

    n_id_2 = pci % 3
    n_id_1 = pci // 3
    m0 = 15 * (n_id_1 // 112) + 5 * n_id_2
    m1 = n_id_1 % 112

    x0 = np.zeros(127, dtype=np.int64)
    x1 = np.zeros(127, dtype=np.int64)
    x0[0] = 1
    x1[0] = 1
    for i in range(120):
        x0[i + 7] = (x0[i + 4] + x0[i]) % 2
        x1[i + 7] = (x1[i + 1] + x1[i]) % 2

    n = np.arange(127, dtype=np.int64)
    d_sss = (
        (1 - 2 * x0[(n + m0) % 127]) * (1 - 2 * x1[(n + m1) % 127])
    ).astype(np.float32)
    return torch.from_numpy(d_sss).to(torch.complex64)


def generate_pbch_dmrs(
    pci: int,
    i_ssb: int = 0,
    n_hf: int = 0,
) -> torch.Tensor:
    """Generate the 144-element unit-modulus QPSK PBCH DM-RS sequence per §7.4.1.4.1."""
    if not (0 <= pci <= 1007):
        raise ValueError(f"pci must be in [0, 1007], got {pci}")
    if not (0 <= i_ssb <= 7):
        raise ValueError(f"i_ssb must be in [0, 7], got {i_ssb}")
    if n_hf not in (0, 1):
        raise ValueError(f"n_hf must be 0 or 1, got {n_hf}")

    i_bar_ssb = i_ssb + 4 * n_hf
    c_init = (
        (2**11) * (i_bar_ssb + 1) * (pci // 4 + 1)
        + (2**6) * (i_bar_ssb + 1)
        + (pci % 4)
    )
    c = generate_gold_sequence(c_init, 2 * 144).astype(np.float32)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    real = inv_sqrt2 * (1.0 - 2.0 * c[0::2])
    imag = inv_sqrt2 * (1.0 - 2.0 * c[1::2])
    return torch.complex(torch.from_numpy(real), torch.from_numpy(imag)).to(torch.complex64)


class SSBGridSpec:
    """3GPP TS 38.211 §7.4.3.1 SSB resource grid specification and pilot utilities."""

    VALID_GRID_MODES = ("pbch_symbols", "full_ssb")
    N_SUBCARRIERS = 240
    NUM_PILOTS = 144
    NUM_PBCH = 432

    def __init__(
        self,
        pci: int = 0,
        grid_mode: str = "pbch_symbols",
        i_ssb: int = 0,
        n_hf: int = 0,
        device: str = "cpu",
    ) -> None:
        if not (0 <= pci <= 1007):
            raise ValueError(f"pci must be in [0, 1007], got {pci}")
        if grid_mode not in self.VALID_GRID_MODES:
            raise ValueError(
                f"grid_mode must be one of {self.VALID_GRID_MODES}, got {grid_mode!r}"
            )

        self.pci = pci
        self.grid_mode = grid_mode
        self.i_ssb = i_ssb
        self.n_hf = n_hf
        self.device = torch.device(device)

        self.v = pci % 4
        self.n_subcarriers = self.N_SUBCARRIERS
        self.symbol_indices = [1, 2, 3] if grid_mode == "pbch_symbols" else [0, 1, 2, 3]
        self.n_symbols = len(self.symbol_indices)
        self.nm = self.n_subcarriers * self.n_symbols
        self.num_pilots = self.NUM_PILOTS
        self.num_pbch = self.NUM_PBCH

        pilot_sc_by_ssb_sym: dict[int, list[int]] = {
            0: [],
            1: [4 * n + self.v for n in range(60)],
            2: (
                [4 * n + self.v for n in range(12)]
                + [192 + 4 * n + self.v for n in range(12)]
            ),
            3: [4 * n + self.v for n in range(60)],
        }

        pbch_sc_by_ssb_sym: dict[int, list[int]] = {
            0: [],
            1: [k for k in range(240) if k % 4 != self.v],
            2: (
                [k for k in range(48) if k % 4 != self.v]
                + [k for k in range(192, 240) if k % 4 != self.v]
            ),
            3: [k for k in range(240) if k % 4 != self.v],
        }

        self.pilot_subcarriers_per_symbol: list[torch.Tensor] = []
        pilot_flat: list[int] = []
        pbch_flat: list[int] = []

        for m_rel, ssb_sym in enumerate(self.symbol_indices):
            sc_pilots = pilot_sc_by_ssb_sym[ssb_sym]
            sc_pbch = pbch_sc_by_ssb_sym[ssb_sym]
            self.pilot_subcarriers_per_symbol.append(
                torch.tensor(sc_pilots, dtype=torch.long, device=self.device)
            )
            offset = self.n_subcarriers * m_rel
            pilot_flat.extend(k + offset for k in sc_pilots)
            pbch_flat.extend(k + offset for k in sc_pbch)

        self.pilot_flat_indices = torch.tensor(
            pilot_flat, dtype=torch.long, device=self.device
        )
        self.pbch_flat_indices = torch.tensor(
            pbch_flat, dtype=torch.long, device=self.device
        )
        self.dmrs_symbols = generate_pbch_dmrs(
            pci=pci, i_ssb=i_ssb, n_hf=n_hf
        ).to(self.device)

    def extract_pilots(self, Y_grid: torch.Tensor) -> torch.Tensor:
        """Extract the 144 DM-RS REs from ``(..., N, M)`` or ``(..., N*M)``."""
        idx = self.pilot_flat_indices.to(Y_grid.device)
        if Y_grid.ndim >= 2 and Y_grid.shape[-2:] == (
            self.n_subcarriers,
            self.n_symbols,
        ):
            return vec_grid(Y_grid)[..., idx]
        if Y_grid.ndim >= 1 and Y_grid.shape[-1] == self.nm:
            return Y_grid[..., idx]
        raise ValueError(
            f"Expected Y_grid trailing shape ({self.n_subcarriers}, {self.n_symbols}) "
            f"or ({self.nm},), got {tuple(Y_grid.shape)}"
        )

    def derotate_pilots(self, y_p: torch.Tensor) -> torch.Tensor:
        """Apply QPSK pilot de-rotation ``r_p = D_p^H y_p``."""
        dmrs = self.dmrs_symbols.to(device=y_p.device, dtype=y_p.dtype)
        return y_p * dmrs.conj()

    def transmit_pilots(
        self,
        H_grid: torch.Tensor,
        snr_db: float,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Simulate noisy pilot observation and de-rotation at ``snr_db``."""
        sigma2 = 10.0 ** (-snr_db / 10.0)
        h_p = self.extract_pilots(H_grid)
        x_p = self.dmrs_symbols.to(device=h_p.device, dtype=h_p.dtype)

        std = math.sqrt(sigma2 / 2.0)
        real_dtype = torch.float64 if h_p.dtype == torch.complex128 else torch.float32
        z_real = (
            torch.randn(h_p.shape, device=h_p.device, dtype=real_dtype, generator=generator)
            * std
        )
        z_imag = (
            torch.randn(h_p.shape, device=h_p.device, dtype=real_dtype, generator=generator)
            * std
        )
        z_p = torch.complex(z_real, z_imag)

        y_p = h_p * x_p + z_p
        r_p = self.derotate_pilots(y_p)
        return y_p, r_p, sigma2
