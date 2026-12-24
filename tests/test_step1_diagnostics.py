"""Unit tests for Step 1 assumption diagnostic primitives."""

from __future__ import annotations

import math

import torch

from scripts.run_step1_assumption_diagnostics import (
    apply_sto_cfo_conditional_lmmse,
    compute_pilot_phase_factors,
    extract_phase_invariant_features,
)
from src.data.scenarios import apply_sto_cfo_impairments
from src.standard.ssb import SSBGridSpec, unvec_grid, vec_grid


def test_derotate_wbase_rerotate_equivalence() -> None:
    """Verify de-rotate -> W_base -> re-rotate equals explicit D_h W_base D_p^H r_p."""
    torch.manual_seed(0)
    B = 8
    N, M = 240, 3
    v = 2
    pci = torch.full((B,), v, dtype=torch.long)
    sto = torch.linspace(-4.0, 4.0, B)
    cfo = torch.linspace(-4.2, 4.2, B)

    W_base = torch.complex(torch.randn(N * M, 144), torch.randn(N * M, 144)) * 0.05
    r_p = torch.complex(torch.randn(B, 144), torch.randn(B, 144))

    h_fast = apply_sto_cfo_conditional_lmmse({v: W_base}, r_p, pci, sto, cfo)

    # Explicit matrix form per sample: D_h @ W_base @ D_p^H @ r_p
    D_p = compute_pilot_phase_factors(sto, cfo, v=v, n_fft=512)  # (B, 144)
    ones_grid = torch.ones((B, N, M), dtype=torch.complex64)
    D_h = vec_grid(
        apply_sto_cfo_impairments(ones_grid, sto, cfo, symbol_indices=(1, 2, 3), n_fft=512)
    )  # (B, 720)

    h_explicit = torch.empty_like(h_fast)
    for b in range(B):
        W_cond = D_h[b][:, None] * W_base * D_p[b].conj()[None, :]
        h_explicit[b] = W_cond @ r_p[b]

    assert torch.allclose(h_fast, h_explicit, atol=1e-4, rtol=1e-4)


def test_global_phase_invariance_set1_and_set2() -> None:
    """Verify s(e^{j phi} r_p) == s(r_p) for both Set 1 and Set 2 features."""
    torch.manual_seed(1)
    B = 16
    pci = torch.arange(B, dtype=torch.long) % 4
    r_p = torch.complex(torch.randn(B, 144), torch.randn(B, 144))
    phi = torch.rand(B, 1) * (2.0 * math.pi)
    rot = torch.complex(torch.cos(phi), torch.sin(phi))
    r_p_rot = r_p * rot

    f1, f2 = extract_phase_invariant_features(r_p, pci)
    f1_rot, f2_rot = extract_phase_invariant_features(r_p_rot, pci)

    assert torch.allclose(f1, f1_rot, atol=1e-5, rtol=1e-5)
    assert torch.allclose(f2, f2_rot, atol=1e-5, rtol=1e-5)
