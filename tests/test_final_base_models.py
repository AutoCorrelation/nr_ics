"""Unit tests for dmrs_sss (271 RE), MLPMixer, ViT/CE-ViT (12x1), and 576-RE mask."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.baselines.lmmse import (
    compute_empirical_covariance,
    estimate_lmmse_empirical_oracle,
)
from src.baselines.ls import estimate_ls_interp, extract_pilot_ls
from src.eval.metrics import nmse_pbch_dmrs_576
from src.features.pilots import (
    DMRS_SSS_NUM_PILOTS,
    build_pilot_grid_tensor,
    compute_ls_grid,
    get_pilot_indices,
    interpolate_ls_grid,
    num_pilots_for_mode,
)
from src.models.factory import build_model, count_parameters
from src.models.kd_loss import build_pbch_dmrs_576_mask, masked_pbch_mse_loss
from src.models.mlp_mixer import MLPMixer


def test_dmrs_sss_271_re_pilots_and_baselines() -> None:
    """Verify dmrs_sss has exact 271 REs (0 on l=0) and pilots.py matches ls.py."""
    assert DMRS_SSS_NUM_PILOTS == 271
    assert num_pilots_for_mode("dmrs_sss") == 271

    rng = np.random.default_rng(123)
    rx_grid = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(
        np.complex128
    )
    for pci in (0, 17, 503, 1007):
        k_p, l_p = get_pilot_indices(pci, pilot_mode="dmrs_sss")
        assert k_p.shape == (271,)
        assert l_p.shape == (271,)
        assert int(np.sum(l_p == 0)) == 0  # PSS excluded

        k_ls, l_ls, _ = extract_pilot_ls(rx_grid, pci=pci, ssb_index=3, pilot_mode="dmrs_sss")
        assert np.array_equal(k_p, k_ls)
        assert np.array_equal(l_p, l_ls)

        h_ls_grid, mask = compute_ls_grid(rx_grid, pci=pci, ssb_index=3, pilot_mode="dmrs_sss")
        assert int(np.sum(mask)) == 271
        assert np.all(mask[:, 0] == 0.0)

        h_interp_pilots = interpolate_ls_grid(h_ls_grid, pci=pci, pilot_mode="dmrs_sss")
        h_interp_mask = interpolate_ls_grid(h_ls_grid, mask=mask)
        h_interp_ls = estimate_ls_interp(rx_grid, pci=pci, ssb_index=3, pilot_mode="dmrs_sss")
        assert np.allclose(h_interp_pilots, h_interp_ls, atol=1e-12, rtol=1e-12)
        assert np.allclose(h_interp_mask, h_interp_ls, atol=1e-12, rtol=1e-12)

        feat = build_pilot_grid_tensor(
            rx_grid, pci=pci, ssb_index=3, pilot_mode="dmrs_sss", input_repr="interp_mask_3ch"
        )
        assert feat.shape == (3, 240, 4)
        assert np.allclose(feat[0] + 1j * feat[1], h_interp_ls, atol=1e-6)
        assert np.allclose(feat[2], mask, atol=1e-6)

    # Empirical Oracle LMMSE on dmrs_sss
    h_bank = (rng.standard_normal((16, 240, 4)) + 1j * rng.standard_normal((16, 240, 4))).astype(
        np.complex64
    )
    cov = compute_empirical_covariance(h_bank)
    h_lmmse = estimate_lmmse_empirical_oracle(
        rx_grid, pci=17, ssb_index=3, cov_full=cov, noise_var=0.1, pilot_mode="dmrs_sss"
    )
    assert h_lmmse.shape == (240, 4)
    assert np.all(np.isfinite(h_lmmse))


def test_mlp_mixer_paper_faithful_params_and_io() -> None:
    """Verify MLPMixer has 166,152 params, no pos_embed/feature_proj, and valid I/O."""
    model = build_model(
        "mlp_mixer",
        in_channels=3,
        patch_size=(12, 1),
        d_model=64,
        num_layers=3,
        token_mlp_dim=128,
        channel_mlp_dim=256,
        dropout=0.0,
    )
    assert isinstance(model, MLPMixer)
    assert count_parameters(model) == 166_152
    assert not hasattr(model, "pos_embed")
    assert not hasattr(model, "feature_proj")
    assert hasattr(model, "pre_head_norm")

    x = torch.randn(2, 3, 240, 4)
    y = model(x)
    assert y.shape == (2, 2, 240, 4)
    assert torch.all(torch.isfinite(y))

    # Verify L=1 with dropout=0.1 (58,088 params, stochastic in train, deterministic in eval)
    model_l1 = build_model(
        "mlp_mixer",
        in_channels=3,
        patch_size=(12, 1),
        d_model=64,
        num_layers=1,
        token_mlp_dim=128,
        channel_mlp_dim=256,
        dropout=0.1,
    )
    assert count_parameters(model_l1) == 58_088
    model_l1.train()
    torch.manual_seed(0)
    y_tr1 = model_l1(x)
    y_tr2 = model_l1(x)
    assert not torch.allclose(y_tr1, y_tr2)
    model_l1.eval()
    assert torch.allclose(model_l1(x), model_l1(x))


def test_vit_and_cevit_12x1_params_and_token_sensitivity() -> None:
    """Verify Blind ViT (150,552) and Token CE-ViT (152,280) with patch_size=(12, 1)."""
    vit = build_model(
        "ce_vit",
        in_channels=3,
        patch_size=(12, 1),
        d_model=128,
        num_heads=4,
        num_layers=1,
        mlp_ratio=2.0,
        use_channel_tokens=False,
        output_mode="full",
        use_cls_token=False,
        num_registers=0,
    )
    cevit = build_model(
        "ce_vit",
        in_channels=3,
        patch_size=(12, 1),
        d_model=128,
        num_heads=4,
        num_layers=1,
        mlp_ratio=2.0,
        use_channel_tokens=True,
        output_mode="full",
        use_cls_token=False,
        num_registers=0,
    )
    assert count_parameters(vit) == 150_552
    assert count_parameters(cevit) == 152_280

    x = torch.randn(2, 3, 240, 4)
    p1 = torch.tensor([[0.0, 0.0, 0.0], [0.5, -0.5, 0.2]])
    p2 = torch.tensor([[2.0, 1.5, -1.0], [-1.5, 2.0, 0.8]])
    out_vit = vit(x)
    out_c1 = cevit(x, channel_params=p1)
    out_c2 = cevit(x, channel_params=p2)
    assert out_vit.shape == (2, 2, 240, 4)
    assert out_c1.shape == (2, 2, 240, 4)
    assert not torch.allclose(out_c1, out_c2)


def test_pbch_dmrs_576_mask_and_loss() -> None:
    """Verify 576-RE PBCH+DM-RS mask geometry, masked loss, and nmse_pbch_dmrs_576."""
    mask = build_pbch_dmrs_576_mask()
    assert mask.shape == (1, 1, 240, 4)
    assert float(mask.sum().item()) == 576.0
    assert float(mask[:, :, :, 0].sum().item()) == 0.0
    assert float(mask[:, :, 48:192, 2].sum().item()) == 0.0

    pred = torch.zeros((2, 2, 240, 4), dtype=torch.float32)
    target = torch.zeros((2, 2, 240, 4), dtype=torch.float32)
    # Perturb only symbol 0 (masked out) -> loss must be exactly 0
    pred[:, :, :, 0] = 5.0
    assert float(masked_pbch_mse_loss(pred, target, mask).item()) == 0.0

    # nmse_pbch_dmrs_576 ignores symbol 0 as well
    ht = np.ones((240, 4), dtype=np.complex128)
    he = np.ones((240, 4), dtype=np.complex128)
    he[:, 0] = 10.0
    lin, db = nmse_pbch_dmrs_576(he, ht)
    assert lin == pytest.approx(0.0, abs=1e-12)
    assert db <= -100.0
