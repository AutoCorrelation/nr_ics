"""Unit tests for 2D OFDM Mixing Architectures & Input Builders (src/models/mixers.py)."""

from __future__ import annotations

import math

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore[assignment]
import torch

from src.models.mixers import (
    PerSamplePatchMixerNet,
    SSBInputBuilder,
    build_phase_rotator,
    estimate_coarse_sto_cfo_with_confidence,
)


def test_coarse_sto_cfo_phase_recovery() -> None:
    """Verify exact recovery of linear frequency (STO) and time (CFO) phase slopes."""
    B = 4
    true_wf = torch.tensor([0.05, -0.08, 0.12, -0.03], dtype=torch.float32)
    true_wt = torch.tensor([0.15, -0.20, 0.08, -0.10], dtype=torch.float32)

    # Construct noiseless pilot grid with pure linear phase
    rot = build_phase_rotator(true_wf, true_wt, sign=+1.0, n_sc=240, n_sym=3)  # (B, 240, 3)
    builder = SSBInputBuilder(device=torch.device("cpu"))
    pci = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    # Extract 144 pilots per sample
    from src.standard.ssb import vec_grid

    flat = vec_grid(rot)
    r_p = torch.gather(flat, 1, builder.pilot_flat_idx[pci % 4])

    wf_est, wt_est, cf, ct = estimate_coarse_sto_cfo_with_confidence(r_p)
    assert torch.allclose(wf_est, true_wf, atol=1e-4)
    assert torch.allclose(wt_est, true_wt, atol=1e-4)
    assert torch.all(cf > 0.999)
    assert torch.all(ct > 0.999)


def test_input_builder_masks_and_shapes() -> None:
    builder = SSBInputBuilder(device=torch.device("cpu"))
    B = 4
    pci = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    h_init = torch.randn((B, 720), dtype=torch.complex64)
    r_p = torch.randn((B, 144), dtype=torch.complex64)

    x_ls2d, b_ls2d = builder.build("ls2d", h_init, r_p, pci)
    assert x_ls2d.shape == (B, 2, 240, 3)
    assert b_ls2d.shape == (B, 240, 3)

    x_mask, _ = builder.build("ls2d_mask", h_init, r_p, pci)
    assert x_mask.shape == (B, 4, 240, 3)
    # Each PCI shift has exactly 144 pilots and 144 SSS-hole REs
    assert torch.all(x_mask[:, 2].sum(dim=(1, 2)) == 144.0)
    assert torch.all(x_mask[:, 3].sum(dim=(1, 2)) == 144.0)

    x_sp, _ = builder.build("sparse_mask", h_init, r_p, pci)
    assert x_sp.shape == (B, 4, 240, 3)


ALL_ARCHS = [
    "patch_12x1",
    "patch_12x3_pos",
    "axial_3way",
    "complex_12x3",
    "overlap_complex_12x3",
    "spectral_delay_12x3",
    "phase_equiv_hybrid",
]


def _check_arch(arch: str) -> None:
    B = 2
    model = PerSamplePatchMixerNet(
        arch=arch,  # type: ignore[arg-type]
        in_ch=2,
        d_model=32,
        d_token_mix=16,
        d_channel_mix=64,
        num_layers=2,
    )
    x_in = torch.randn((B, 2, 240, 3), dtype=torch.float32)
    base = torch.randn((B, 240, 3), dtype=torch.complex64)
    r_p = torch.randn((B, 144), dtype=torch.complex64)

    out = model(x_in, base, r_p=r_p)
    assert out.shape == (B, 720)
    assert torch.is_complex(out)
    assert torch.isfinite(out.real).all() and torch.isfinite(out.imag).all()

    loss = out.abs().square().mean()
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad


def test_all_mixer_architectures_forward_and_backward() -> None:
    for arch in ALL_ARCHS:
        _check_arch(arch)


def test_leaky_relu_and_rms_scale_equivariance() -> None:
    """Verify LeakyReLU(0.2) and exact positive scale-equivariance across 1x..4096x OAI gain."""
    torch.manual_seed(42)
    for arch in ["spectral_delay_12x3", "phase_equiv_hybrid"]:
        model = PerSamplePatchMixerNet(
            arch=arch,  # type: ignore[arg-type]
            in_ch=2,
            d_model=32,
            d_token_mix=16,
            d_channel_mix=64,
            num_layers=2,
            act="leaky_relu",
            negative_slope=0.2,
            rms_scale_equivariant=True,
        )
        model.eval()
        r_p = torch.randn((2, 144), dtype=torch.complex64)
        base = torch.randn((2, 240, 3), dtype=torch.complex64)
        x_in = torch.stack([base.real, base.imag], dim=1)

        with torch.no_grad():
            y1 = model(x_in, base, r_p=r_p)
            gain = 4096.0
            yg = model(x_in * gain, base * gain, r_p=r_p * gain)
        max_err = (yg / gain - y1).abs().max().item()
        assert max_err < 1e-4, f"{arch} scale equivariance err={max_err}"


if __name__ == "__main__":
    test_coarse_sto_cfo_phase_recovery()
    test_input_builder_masks_and_shapes()
    test_all_mixer_architectures_forward_and_backward()
    test_leaky_relu_and_rms_scale_equivariance()
    print(f"ALL {3 + len(ALL_ARCHS)} UNIT TESTS PASSED!")
