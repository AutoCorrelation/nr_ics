"""Unit tests for CEViT v2 extensions (PBCH-576 output head, CLS/Registers, diagnostics) and masked_pbch_mse_loss."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.models.ce_vit import CEViT
from src.models.factory import count_parameters
from src.models.kd_loss import masked_pbch_mse_loss

RUN06_CKPT_PATH = Path("results/run_06_cdlc_ood/cdlc_ce_vit/best.pt")


def _pbch_dmrs_bool_mask() -> torch.Tensor:
    """Exact 3GPP TS 38.211 PBCH+DM-RS boolean mask of shape [240, 4] (576 True, 384 False)."""
    mask = torch.zeros(240, 4, dtype=torch.bool)
    mask[:, 1] = True
    mask[:, 3] = True
    mask[:48, 2] = True
    mask[192:, 2] = True
    assert int(mask.sum().item()) == 576
    return mask


def test_default_cevit_strict_backward_compatibility() -> None:
    """Default CEViT(in_channels=3) has 151,592 params and loads run_06 checkpoint strictly."""
    model = CEViT(in_channels=3)
    assert count_parameters(model) == 151_592
    assert "pbch_dmrs_mask" not in model.state_dict()
    assert not hasattr(model, "cls_token")
    assert not hasattr(model, "register_tokens")

    if not RUN06_CKPT_PATH.is_file():
        pytest.skip(f"Checkpoint not found at {RUN06_CKPT_PATH}")

    ckpt = torch.load(RUN06_CKPT_PATH, map_location="cpu", weights_only=False)
    state_dict = (
        ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        if isinstance(ckpt, dict)
        else ckpt
    )
    incompatible = model.load_state_dict(state_dict, strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []

    model.eval()
    torch.manual_seed(0)
    x = torch.randn(2, 3, 240, 4, dtype=torch.float32)
    with torch.no_grad():
        h_fwd = model(x)
        h_feat, tokens = model.forward_with_features(x)
        h_aux, cls_aux = model.forward_with_aux(x)
        diag = model.forward_with_diagnostics(x)

    assert h_fwd.shape == (2, 2, 240, 4)
    assert tokens.shape == (2, 48, 128)
    assert cls_aux is None
    assert torch.equal(h_fwd, h_feat)
    assert torch.equal(h_fwd, h_aux)
    assert torch.equal(h_fwd, diag["h_est"])


@pytest.mark.parametrize(
    "patch_size,expected_patches",
    [((12, 4), 20), ((8, 4), 30), ((10, 2), 48)],
)
def test_pbch_dmrs_576_output_masking(
    patch_size: tuple[int, int],
    expected_patches: int,
) -> None:
    """output_mode='pbch_dmrs_576' zeroes all 384 non-PBCH REs and activates all 576 PBCH REs."""
    torch.manual_seed(42)
    model = CEViT(in_channels=3, patch_size=patch_size, output_mode="pbch_dmrs_576")
    assert model.num_patches == expected_patches
    assert int(model.pbch_dmrs_mask.sum().item()) == 576

    x = torch.randn(3, 3, 240, 4, dtype=torch.float32)
    h_est, patch_tokens = model.forward_with_features(x)

    assert h_est.shape == (3, 2, 240, 4)
    assert patch_tokens.shape == (3, expected_patches, 128)
    assert torch.isfinite(h_est).all()

    pbch_mask = _pbch_dmrs_bool_mask()
    non_pbch_vals = h_est[:, :, ~pbch_mask]
    pbch_vals = h_est[:, :, pbch_mask]

    assert non_pbch_vals.shape == (3, 2, 384)
    assert pbch_vals.shape == (3, 2, 576)
    assert torch.all(non_pbch_vals == 0.0)
    assert torch.all(pbch_vals.abs().sum(dim=(0, 1)) > 0.0)


@pytest.mark.parametrize("num_layers", [1, 2, 4])
@pytest.mark.parametrize("num_registers", [2, 4])
def test_cls_and_registers_diagnostics_and_gradients(
    num_layers: int,
    num_registers: int,
) -> None:
    """Verify CLS+Register sequence order, attention/norm diagnostics, and gradient flow."""
    torch.manual_seed(7)
    batch_size = 2
    model = CEViT(
        in_channels=3,
        patch_size=(12, 4),
        num_layers=num_layers,
        output_mode="pbch_dmrs_576",
        use_cls_token=True,
        num_registers=num_registers,
        cls_aux_dim=5,
    )
    l_seq = 1 + 20 + num_registers
    x = torch.randn(batch_size, 3, 240, 4, dtype=torch.float32)

    h_aux, cls_aux = model.forward_with_aux(x)
    assert h_aux.shape == (batch_size, 2, 240, 4)
    assert cls_aux is not None and cls_aux.shape == (batch_size, 5)

    diag = model.forward_with_diagnostics(x)
    assert torch.allclose(diag["h_est"], h_aux)
    assert diag["cls_aux_pred"] is not None
    assert torch.allclose(diag["cls_aux_pred"], cls_aux)
    assert len(diag["attn_maps"]) == num_layers
    assert len(diag["layer_token_norms"]) == num_layers
    for attn, norms in zip(diag["attn_maps"], diag["layer_token_norms"]):
        assert attn.shape == (batch_size, 4, l_seq, l_seq)
        assert torch.isfinite(attn).all()
        assert norms.shape == (batch_size, l_seq)
        assert torch.isfinite(norms).all()
    assert torch.equal(diag["final_token_norms"], diag["layer_token_norms"][-1])
    assert diag["token_slices"] == {
        "cls": (0, 1),
        "patches": (1, 21),
        "registers": (21, l_seq),
    }

    if num_layers >= 2:
        # 1) Gradient flow WITH cls_aux_pred loss
        target = torch.randn(batch_size, 2, 240, 4, dtype=torch.float32)
        aux_target = torch.randn(batch_size, 5, dtype=torch.float32)
        model.zero_grad()
        h_out, aux_out = model.forward_with_aux(x)
        assert aux_out is not None
        loss = (
            masked_pbch_mse_loss(h_out, target, model.pbch_dmrs_mask)
            + 0.1 * torch.nn.functional.mse_loss(aux_out, aux_target)
        )
        loss.backward()
        assert model.cls_token.grad is not None and model.cls_token.grad.abs().sum().item() > 0.0
        assert (
            model.register_tokens.grad is not None
            and model.register_tokens.grad.abs().sum().item() > 0.0
        )

        # 2) Gradient flow WITHOUT cls_aux_pred loss (pure channel MSE)
        model.zero_grad()
        h_only, _ = model.forward_with_aux(x)
        loss_only = masked_pbch_mse_loss(h_only, target, model.pbch_dmrs_mask)
        loss_only.backward()
        assert model.cls_token.grad is not None and model.cls_token.grad.abs().sum().item() > 0.0
        assert (
            model.register_tokens.grad is not None
            and model.register_tokens.grad.abs().sum().item() > 0.0
        )


def test_masked_pbch_mse_loss_ignores_non_pbch_res() -> None:
    """Changing pred on non-PBCH REs must produce zero loss change and zero gradient there."""
    torch.manual_seed(11)
    pbch_mask_2d = _pbch_dmrs_bool_mask()
    pbch_mask = pbch_mask_2d.float().unsqueeze(0).unsqueeze(0)  # [1, 1, 240, 4]

    pred_a = torch.randn(2, 2, 240, 4, dtype=torch.float32, requires_grad=True)
    target = torch.randn(2, 2, 240, 4, dtype=torch.float32)

    loss_a = masked_pbch_mse_loss(pred_a, target, pbch_mask)
    loss_a.backward()
    assert pred_a.grad is not None
    assert torch.all(pred_a.grad[:, :, ~pbch_mask_2d] == 0.0)
    assert pred_a.grad[:, :, pbch_mask_2d].abs().sum().item() > 0.0

    # Perturb non-PBCH REs heavily and verify identical loss
    with torch.no_grad():
        pred_b = pred_a.detach().clone()
        pred_b[:, :, ~pbch_mask_2d] += 1000.0
    loss_b = masked_pbch_mse_loss(pred_b, target, pbch_mask)
    assert torch.isclose(loss_a.detach(), loss_b, atol=1e-7)

    with pytest.raises(ValueError, match="Expected pred shape"):
        masked_pbch_mse_loss(torch.zeros(2, 2, 120, 4), target, pbch_mask)
    with pytest.raises(ValueError, match="not broadcastable|must broadcast"):
        masked_pbch_mse_loss(pred_b, target, torch.ones(2, 2, 240, 4))


def test_cevit_v2_validation_errors() -> None:
    """Verify constructor validation for invalid output_mode, num_registers, and cls_aux_dim."""
    with pytest.raises(ValueError, match="output_mode"):
        CEViT(output_mode="invalid")
    with pytest.raises(ValueError, match="num_registers"):
        CEViT(num_registers=-1)
    with pytest.raises(ValueError, match="cls_aux_dim"):
        CEViT(cls_aux_dim=-1)
    with pytest.raises(ValueError, match="use_cls_token=True"):
        CEViT(use_cls_token=False, cls_aux_dim=5)
