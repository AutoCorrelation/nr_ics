"""Unit tests for paper-grounded DL channel estimation models (ReEsNet, YeDNN, CE-ViT)."""

from __future__ import annotations

import pytest
import torch

from src.models.factory import build_model, count_parameters, mse_channel_loss


@pytest.mark.parametrize("model_name", ["reesnet", "yednn", "ce_vit"])
@pytest.mark.parametrize("in_channels", [3, 6, 8])
def test_unified_early_fusion_io_and_backward(model_name: str, in_channels: int) -> None:
    """Verify shape, finiteness, MSE loss, and non-zero gradients across Early Fusion channels."""
    torch.manual_seed(42)
    batch_size = 4
    model = build_model(model_name, in_channels=in_channels)
    n_params = count_parameters(model)
    print(f"\n[{model_name}] in_channels={in_channels} -> params={n_params:,}")
    assert n_params > 0

    x = torch.randn(batch_size, in_channels, 240, 4, dtype=torch.float32)
    target = torch.randn(batch_size, 2, 240, 4, dtype=torch.float32)

    pred = model(x)
    assert pred.shape == (batch_size, 2, 240, 4)
    assert pred.dtype == torch.float32
    assert torch.isfinite(pred).all()

    loss = mse_channel_loss(pred, target)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0.0

    model.zero_grad()
    loss.backward()

    total_grad_norm = 0.0
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
            total_grad_norm += param.grad.abs().sum().item()
    assert total_grad_norm > 0.0


def test_reesnet_compact_input() -> None:
    """Verify ReEsNet with compact_input=True ([B, 2, 60, 3] -> [B, 2, 240, 4])."""
    torch.manual_seed(0)
    batch_size = 4
    model = build_model("reesnet", in_channels=2, compact_input=True)
    n_params = count_parameters(model)
    print(f"\n[reesnet compact_input=True] in_channels=2 -> params={n_params:,}")
    assert n_params > 0

    x = torch.randn(batch_size, 2, 60, 3, dtype=torch.float32)
    target = torch.randn(batch_size, 2, 240, 4, dtype=torch.float32)

    pred = model(x)
    assert pred.shape == (batch_size, 2, 240, 4)
    assert torch.isfinite(pred).all()

    loss = mse_channel_loss(pred, target)
    assert loss.ndim == 0 and loss.item() > 0.0

    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all()
    assert sum(p.grad.abs().sum().item() for p in model.parameters()) > 0.0


@pytest.mark.parametrize("in_features", [288, 796])
def test_yednn_flat_input_mode(in_features: int) -> None:
    """Verify YeDNN with input_mode='flat' ([B, 288] and [B, 796] -> [B, 2, 240, 4])."""
    torch.manual_seed(1)
    batch_size = 4
    model = build_model("yednn", input_mode="flat", in_features=in_features)
    n_params = count_parameters(model)
    print(f"\n[yednn input_mode='flat'] in_features={in_features} -> params={n_params:,}")
    assert n_params > 0

    x = torch.randn(batch_size, in_features, dtype=torch.float32)
    target = torch.randn(batch_size, 2, 240, 4, dtype=torch.float32)

    pred = model(x)
    assert pred.shape == (batch_size, 2, 240, 4)
    assert torch.isfinite(pred).all()

    loss = mse_channel_loss(pred, target)
    assert loss.ndim == 0 and loss.item() > 0.0

    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all()
    assert sum(p.grad.abs().sum().item() for p in model.parameters()) > 0.0


def test_ce_vit_with_channel_tokens_and_alt_patch_size() -> None:
    """Verify CE-ViT optional Token Module (SNR/Doppler/Delay) and (12, 1) patch size."""
    torch.manual_seed(2)
    batch_size = 4
    model = build_model(
        "ce_vit",
        in_channels=3,
        patch_size=(12, 1),
        use_channel_tokens=True,
    )
    n_params = count_parameters(model)
    print(f"\n[ce_vit tokens=True patch=(12,1)] in_channels=3 -> params={n_params:,}")

    x = torch.randn(batch_size, 3, 240, 4, dtype=torch.float32)
    channel_params = torch.tensor(
        [[15.0, 200.0, 100.0]] * batch_size, dtype=torch.float32
    )
    target = torch.randn(batch_size, 2, 240, 4, dtype=torch.float32)

    pred = model(x, channel_params=channel_params)
    assert pred.shape == (batch_size, 2, 240, 4)
    assert torch.isfinite(pred).all()

    loss = mse_channel_loss(pred, target)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all()


def test_factory_and_loss_validation() -> None:
    """Verify error handling for invalid model names and mismatched shapes."""
    with pytest.raises(ValueError, match="Unknown model name"):
        build_model("unknown_net")

    pred = torch.zeros(2, 2, 240, 4)
    target = torch.ones(2, 2, 240, 4)
    assert torch.isclose(mse_channel_loss(pred, target), torch.tensor(1.0))

    with pytest.raises(ValueError, match="Shape mismatch"):
        mse_channel_loss(pred, torch.zeros(2, 2, 120, 4))
