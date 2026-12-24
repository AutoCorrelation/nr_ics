"""Unit tests for axis-redesign components (ComplexTokenMLP, Coarse STO/CFO, 12x3 models)."""

from __future__ import annotations

import torch

from scripts.run_axis_redesign_ablation import (
    ComplexTokenMLP,
    DirectPatchMixer12x3,
    derotate_pilots,
    estimate_coarse_sto_cfo,
    rerotate_grid_vec,
)
from src.data.scenarios import apply_sto_cfo_impairments
from src.standard.ssb import SSBGridSpec, vec_grid


def test_coarse_sto_cfo_exact_recovery_noiseless() -> None:
    """On a flat channel with pure STO/CFO phase ramps, coarse estimator must recover exact (sto, cfo)."""
    B = 8
    sto_true = torch.linspace(-8.0, 8.0, B)
    cfo_true = torch.linspace(-8.4, 8.4, B)
    H_flat = torch.ones((B, 240, 3), dtype=torch.complex64)
    H_eff = apply_sto_cfo_impairments(H_flat, sto_true, cfo_true, symbol_indices=(1, 2, 3), n_fft=512)

    pci = torch.arange(B, dtype=torch.long) % 4
    r_p = torch.empty((B, 144), dtype=torch.complex64)
    h_vec = vec_grid(H_eff)
    for b in range(B):
        spec = SSBGridSpec(pci=int(pci[b].item()), grid_mode="pbch_symbols", device="cpu")
        r_p[b] = h_vec[b, spec.pilot_flat_indices]

    sto_hat, cfo_hat = estimate_coarse_sto_cfo(r_p, n_fft=512)
    assert torch.allclose(sto_hat, sto_true, atol=1e-3)
    assert torch.allclose(cfo_hat, cfo_true, atol=1e-3)

    # Derotate pilots -> should recover exact constant 1+0j
    r_p_d = derotate_pilots(r_p, pci, sto_hat, cfo_hat, n_fft=512)
    assert torch.allclose(r_p_d, torch.ones_like(r_p_d), atol=1e-4)

    # Rerotate flat grid -> should match H_eff
    h_rot = rerotate_grid_vec(torch.ones((B, 720), dtype=torch.complex64), sto_hat, cfo_hat, n_fft=512)
    assert torch.allclose(h_rot, h_vec, atol=1e-4)


def test_complex_token_mlp_matches_complex_matmul() -> None:
    """Verify ComplexTokenMLP performs exact complex multiplication on (Re, Im) pairs."""
    torch.manual_seed(0)
    mlp = ComplexTokenMLP(num_tokens=20, d_token_mix=16)
    x = torch.randn(4, 20, 32)
    y = mlp(x)
    assert y.shape == x.shape

    # Check manually on first sample
    xt = x.transpose(1, 2)  # (4, 32, 20)
    xr, xi = torch.chunk(xt, 2, dim=1)
    hr = torch.nn.functional.gelu(mlp.fc1_r(xr) - mlp.fc1_i(xi))
    hi = torch.nn.functional.gelu(mlp.fc1_i(xr) + mlp.fc1_r(xi))
    yr = mlp.fc2_r(hr) - mlp.fc2_i(hi)
    yi = mlp.fc2_i(hr) + mlp.fc2_r(hi)
    y_ref = torch.cat([yr, yi], dim=1).transpose(1, 2)
    assert torch.allclose(y, y_ref, atol=1e-6)


def test_direct_12x3_variants_forward_backward() -> None:
    """Check all 12x3 model variants run forward and backward cleanly."""
    h_init = torch.complex(torch.randn(4, 720), torch.randn(4, 720))
    for kwargs in [
        dict(use_sss_mask=False, use_rb_pos_emb=False),
        dict(use_sss_mask=True, use_rb_pos_emb=True),
        dict(d_model=64, d_token_mix=32, d_channel_mix=128, complex_token_mix=True, use_freq_dwconv=True),
        dict(d_model=64, d_token_mix=32, d_channel_mix=128, complex_token_mix=True, overlap_embed=True),
    ]:
        m = DirectPatchMixer12x3(**kwargs)
        out = m(h_init)
        assert out.shape == (4, 720)
        assert out.is_complex()
        loss = out.abs().pow(2).mean()
        loss.backward()
