"""Unit tests for the GPU-native 5G NR SSB MLP-Mixer channel estimator."""

from __future__ import annotations

import json

import pytest
import torch

from src.models import (
    MODEL_REGISTRY,
    VALID_ACTIVATIONS,
    MLPBlock,
    MLPMixerSSBEstimator,
    MixerBlock,
    build_model,
    count_parameters,
)


def test_registry_and_build_model_variants() -> None:
    assert "mlp_mixer" in MODEL_REGISTRY
    assert MODEL_REGISTRY["mlp_mixer"] is MLPMixerSSBEstimator
    assert VALID_ACTIVATIONS == ("gelu", "leaky_relu")

    for act in VALID_ACTIVATIONS:
        model = build_model("mlp_mixer", activation=act, negative_slope=0.125)
        assert isinstance(model, MLPMixerSSBEstimator)
        cfg = model.config_dict()
        assert cfg["activation"] == act
        assert cfg["negative_slope"] == 0.125
        assert json.loads(json.dumps(cfg)) == cfg


def test_parameter_count_parity_and_no_positional_embeddings() -> None:
    model_gelu = MLPMixerSSBEstimator(activation="gelu")
    model_lrelu = MLPMixerSSBEstimator(activation="leaky_relu", negative_slope=0.125)

    n_gelu = count_parameters(model_gelu, trainable_only=True)
    n_lrelu = count_parameters(model_lrelu, trainable_only=True)

    assert n_gelu == n_lrelu
    assert n_gelu == count_parameters(model_gelu, trainable_only=False)
    # Default ultra-light spec: L=4, C=64, D_S=64, D_C=256, patch=(12,1), in_ch=3, out_ch=2 -> ~179k params
    assert 170_000 <= n_gelu <= 190_000

    param_names = [name for name, _ in model_gelu.named_parameters()]
    buffer_names = [name for name, _ in model_gelu.named_buffers()]
    for name in param_names + buffer_names:
        assert "pos" not in name.lower()


def test_bit_exact_initial_weights_across_activations() -> None:
    torch.manual_seed(42)
    model_gelu = MLPMixerSSBEstimator(activation="gelu")

    torch.manual_seed(42)
    model_lrelu = MLPMixerSSBEstimator(activation="leaky_relu", negative_slope=0.125)

    sd_gelu = model_gelu.state_dict()
    sd_lrelu = model_lrelu.state_dict()
    assert list(sd_gelu.keys()) == list(sd_lrelu.keys())
    for key in sd_gelu:
        assert torch.equal(sd_gelu[key], sd_lrelu[key]), f"Mismatch in {key}"


@pytest.mark.parametrize("activation", ["gelu", "leaky_relu"])
@pytest.mark.parametrize(
    "lead_shape",
    [
        (),
        (4,),
        (2, 4),
        (2, 3, 4),
    ],
)
def test_forward_shapes_and_predict_complex(
    activation: str,
    lead_shape: tuple[int, ...],
    compute_device: str,
) -> None:
    devices = ["cpu"]
    if compute_device.startswith("cuda"):
        devices.append(compute_device)

    for dev in devices:
        model = build_model("mlp_mixer", activation=activation, negative_slope=0.125).to(dev)
        x = torch.randn(*lead_shape, 3, 240, 4, device=dev, dtype=torch.float32)
        out = model(x)
        assert out.shape == (*lead_shape, 2, 240, 4)
        assert out.device == x.device
        assert out.dtype == torch.float32

        scale = torch.full((*lead_shape, 1, 1), 2.5, device=dev, dtype=torch.float32)
        h_c_unscaled = model.predict_complex(x, scale=None)
        h_c_scaled = model.predict_complex(x, scale=scale)
        assert h_c_unscaled.shape == (*lead_shape, 240, 4)
        assert h_c_unscaled.dtype == torch.complex64
        assert torch.allclose(h_c_scaled, h_c_unscaled * 2.5, atol=1e-5, rtol=1e-5)


def test_exact_patchify_unpatchify_coordinate_mapping() -> None:
    """Verify (12, 1) patches map back to their exact (k, l) coordinates."""
    model = MLPMixerSSBEstimator(
        in_channels=2,
        out_channels=2,
        grid_shape=(240, 4),
        patch_size=(12, 1),
        num_layers=1,
        hidden_dim=24,
        tokens_mlp_dim=16,
        channels_mlp_dim=32,
        global_residual=False,
    )

    # Zero out mixer block weights/biases so blocks act as exact identity (x + 0)
    with torch.no_grad():
        for p in model.blocks.parameters():
            p.zero_()

        # Build input where every (2, 12, 1) patch is a distinct permutation of the same 24 values
        # so every patch has identical mean (0) and variance across the 24 hidden channels.
        base_vals = torch.linspace(-1.0, 1.0, 24, dtype=torch.float32)
        base_vals = base_vals - base_vals.mean()
        patch_std = torch.sqrt(base_vals.var(unbiased=False) + model.norm_out.eps)

        x = torch.zeros(1, 2, 240, 4, dtype=torch.float32)
        gen = torch.Generator().manual_seed(42)
        for pf in range(model.num_patches_f):
            for pt in range(model.num_patches_t):
                perm = torch.randperm(24, generator=gen)
                patch = base_vals[perm].view(2, 12, 1)
                x[0, :, pf * 12 : (pf + 1) * 12, pt : pt + 1] = patch

        # Identity patch_embed: [24, 2, 12, 1] -> flattens (c, pf, pt) in row-major order
        model.patch_embed.weight.zero_()
        model.patch_embed.bias.zero_()
        for idx in range(24):
            c = idx // 12
            k_off = idx % 12
            model.patch_embed.weight[idx, c, k_off, 0] = 1.0

        # Compensate LayerNorm scaling uniformly across all patches
        model.norm_out.weight.fill_(1.0)
        model.norm_out.bias.zero_()
        model.head.weight.zero_()
        model.head.bias.zero_()
        model.head.weight[:24, :24] = torch.eye(24) * patch_std

    out = model(x)
    assert torch.allclose(out, x, atol=1e-5, rtol=1e-5)


def test_global_residual_behavior_when_head_zeroed() -> None:
    x = torch.randn(2, 3, 240, 4, dtype=torch.float32)

    model_res = MLPMixerSSBEstimator(global_residual=True)
    with torch.no_grad():
        model_res.head.weight.zero_()
        model_res.head.bias.zero_()
    out_res = model_res(x)
    assert torch.allclose(out_res, x[:, :2, :, :], atol=1e-6, rtol=1e-6)

    model_nores = MLPMixerSSBEstimator(global_residual=False)
    with torch.no_grad():
        model_nores.head.weight.zero_()
        model_nores.head.bias.zero_()
    out_nores = model_nores(x)
    assert torch.allclose(out_nores, torch.zeros_like(out_nores), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("activation", ["gelu", "leaky_relu"])
def test_backward_gradient_flow(activation: str, compute_device: str) -> None:
    dev = compute_device if compute_device.startswith("cuda") else "cpu"
    model = MLPMixerSSBEstimator(activation=activation, negative_slope=0.125).to(dev)
    x = torch.randn(3, 3, 240, 4, device=dev, dtype=torch.float32)
    target = torch.randn(3, 2, 240, 4, device=dev, dtype=torch.float32)

    pred = model(x)
    loss = torch.nn.functional.mse_loss(pred, target)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def test_invalid_arguments_raise_value_error() -> None:
    with pytest.raises(ValueError, match="divisible"):
        MLPMixerSSBEstimator(patch_size=(13, 1))

    with pytest.raises(ValueError, match="divisible"):
        MLPMixerSSBEstimator(patch_size=(12, 3))

    with pytest.raises(ValueError, match="activation"):
        MLPMixerSSBEstimator(activation="relu")

    with pytest.raises(ValueError, match="global_residual"):
        MLPMixerSSBEstimator(in_channels=1, out_channels=2, global_residual=True)

    model = MLPMixerSSBEstimator()
    with pytest.raises(ValueError, match="trailing shape"):
        model(torch.randn(2, 3, 240, 5))

    with pytest.raises(ValueError, match="trailing shape"):
        model(torch.randn(240, 4))


def test_building_blocks_direct_shapes() -> None:
    mlp = MLPBlock(in_dim=16, hidden_dim=32, activation="leaky_relu", negative_slope=0.125, dropout=0.1)
    y_mlp = mlp(torch.randn(5, 10, 16))
    assert y_mlp.shape == (5, 10, 16)

    block = MixerBlock(
        num_tokens=80,
        hidden_dim=64,
        tokens_mlp_dim=64,
        channels_mlp_dim=256,
        activation="gelu",
    )
    y_block = block(torch.randn(5, 80, 64))
    assert y_block.shape == (5, 80, 64)
