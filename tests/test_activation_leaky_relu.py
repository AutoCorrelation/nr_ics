"""Unit tests for configurable hidden activation (relu vs leaky_relu) in SimpleOneLayerEstimator and YeDNN."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from src.models.factory import build_model
from src.models.simple_one_layer_mlp import SimpleOneLayerEstimator
from src.models.yednn import YeDNN


def test_build_model_defaults_and_leaky_relu_simple_one_layer_mlp() -> None:
    """Verify default relu and leaky_relu (default & custom slope) for simple_one_layer_mlp."""
    m_default = build_model("simple_one_layer_mlp", in_features=16, hidden_dim=8)
    assert isinstance(m_default, SimpleOneLayerEstimator)
    assert m_default.activation == "relu"
    assert m_default.negative_slope == pytest.approx(0.01)
    assert isinstance(m_default.net[1], nn.ReLU)
    assert isinstance(m_default.net[-1], nn.Linear)

    m_leaky_default = build_model(
        "simple_one_layer_mlp",
        in_features=16,
        hidden_dim=8,
        activation="leaky_relu",
    )
    assert m_leaky_default.activation == "leaky_relu"
    assert m_leaky_default.negative_slope == pytest.approx(0.01)
    assert isinstance(m_leaky_default.net[1], nn.LeakyReLU)
    assert m_leaky_default.net[1].negative_slope == pytest.approx(0.01)
    assert isinstance(m_leaky_default.net[-1], nn.Linear)

    m_leaky_custom = build_model(
        "simple_one_layer_mlp",
        in_features=16,
        hidden_dim=8,
        activation="leaky_relu",
        negative_slope=0.2,
    )
    assert m_leaky_custom.activation == "leaky_relu"
    assert m_leaky_custom.negative_slope == pytest.approx(0.2)
    assert isinstance(m_leaky_custom.net[1], nn.LeakyReLU)
    assert m_leaky_custom.net[1].negative_slope == pytest.approx(0.2)

    m_linear = build_model(
        "simple_one_layer_mlp",
        in_features=16,
        arch_mode="linear",
        activation="leaky_relu",
        negative_slope=0.1,
    )
    assert len(m_linear.net) == 1
    assert isinstance(m_linear.net[0], nn.Linear)


def test_build_model_defaults_and_leaky_relu_yednn() -> None:
    """Verify default relu and leaky_relu (default & custom slope) for yednn."""
    m_default = build_model("yednn", input_mode="flat", in_features=16, hidden_dims=(12, 8))
    assert isinstance(m_default, YeDNN)
    assert m_default.activation == "relu"
    assert m_default.negative_slope == pytest.approx(0.01)
    relus = [m for m in m_default.mlp if isinstance(m, nn.ReLU)]
    assert len(relus) == 2
    assert isinstance(m_default.mlp[-1], nn.Linear)

    m_leaky = build_model(
        "yednn",
        input_mode="flat",
        in_features=16,
        hidden_dims=(12, 8),
        activation="leaky_relu",
    )
    assert m_leaky.activation == "leaky_relu"
    assert m_leaky.negative_slope == pytest.approx(0.01)
    lrelus = [m for m in m_leaky.mlp if isinstance(m, nn.LeakyReLU)]
    assert len(lrelus) == 2
    assert all(lr.negative_slope == pytest.approx(0.01) for lr in lrelus)
    assert isinstance(m_leaky.mlp[-1], nn.Linear)

    m_leaky_custom = build_model(
        "yednn",
        input_mode="grid",
        in_channels=3,
        hidden_dims=(12, 8),
        activation="leaky_relu",
        negative_slope=0.15,
    )
    assert m_leaky_custom.activation == "leaky_relu"
    assert m_leaky_custom.negative_slope == pytest.approx(0.15)
    lrelus_custom = [m for m in m_leaky_custom.mlp if isinstance(m, nn.LeakyReLU)]
    assert len(lrelus_custom) == 2
    assert all(lr.negative_slope == pytest.approx(0.15) for lr in lrelus_custom)
    assert isinstance(m_leaky_custom.mlp[-1], nn.Linear)


@pytest.mark.parametrize("model_name", ["simple_one_layer_mlp", "yednn"])
@pytest.mark.parametrize("bad_activation", ["gelu", "sigmoid", "tanh", "", "ReLU"])
def test_rejects_invalid_activation(model_name: str, bad_activation: str) -> None:
    """Reject unsupported activation strings."""
    extra = (
        {"in_features": 16}
        if model_name == "simple_one_layer_mlp"
        else {"input_mode": "flat", "in_features": 16}
    )
    with pytest.raises(ValueError, match="activation"):
        build_model(model_name, activation=bad_activation, **extra)


@pytest.mark.parametrize("model_name", ["simple_one_layer_mlp", "yednn"])
@pytest.mark.parametrize("bad_slope", [-0.01, -1.0, math.nan, math.inf, -math.inf, True])
def test_rejects_invalid_negative_slope(model_name: str, bad_slope: float | bool) -> None:
    """Reject negative, non-finite, or boolean negative_slope values."""
    extra = (
        {"in_features": 16}
        if model_name == "simple_one_layer_mlp"
        else {"input_mode": "flat", "in_features": 16}
    )
    with pytest.raises(ValueError, match="negative_slope"):
        build_model(
            model_name,
            activation="leaky_relu",
            negative_slope=bad_slope,
            **extra,
        )


def test_negative_preactivations_yield_nonzero_gradients_with_leaky_relu_simple_mlp() -> None:
    """Negative hidden pre-activations give zero gradient for ReLU and nonzero for LeakyReLU."""
    for act in ("relu", "leaky_relu"):
        model = SimpleOneLayerEstimator(
            in_features=4,
            arch_mode="mlp1",
            out_mode="out_576",
            hidden_dim=4,
            dropout=0.0,
            activation=act,
            negative_slope=0.1,
        )
        with torch.no_grad():
            # Force strictly negative hidden pre-activations for positive/negative inputs
            model.net[0].weight.fill_(1.0)
            model.net[0].bias.fill_(-10.0)
            model.net[3].weight.fill_(1.0)
            model.net[3].bias.zero_()

        x = torch.full((2, 4), -1.0, requires_grad=True)
        # Capture hidden activation right after the activation layer
        hidden_acts: list[torch.Tensor] = []
        hook = model.net[1].register_forward_hook(
            lambda _mod, _inp, out: hidden_acts.append(out.detach().clone())
        )
        out = model(x)
        hook.remove()
        out.sum().backward()

        assert x.grad is not None
        if act == "relu":
            assert torch.all(hidden_acts[0] == 0.0)
            assert torch.all(x.grad == 0.0)
        else:
            assert torch.all(hidden_acts[0] < 0.0)
            assert torch.all(x.grad.abs() > 0.0)


def test_negative_preactivations_yield_nonzero_gradients_with_leaky_relu_yednn() -> None:
    """YeDNN with leaky_relu propagates nonzero activations/gradients on negative pre-activations."""
    for act in ("relu", "leaky_relu"):
        model = YeDNN(
            input_mode="flat",
            in_features=4,
            hidden_dims=(4, 4),
            grid_freq=2,
            grid_time=2,
            dropout=0.0,
            activation=act,
            negative_slope=0.1,
        )
        with torch.no_grad():
            for mod in model.mlp:
                if isinstance(mod, nn.Linear):
                    mod.weight.fill_(1.0)
                    mod.bias.fill_(-100.0)
            model.mlp[-1].bias.zero_()

        x = torch.full((2, 4), -1.0, requires_grad=True)
        first_act_outs: list[torch.Tensor] = []
        hook = model.mlp[1].register_forward_hook(
            lambda _mod, _inp, out: first_act_outs.append(out.detach().clone())
        )
        out = model(x)
        hook.remove()
        out.sum().backward()

        assert x.grad is not None
        if act == "relu":
            assert torch.all(first_act_outs[0] == 0.0)
            assert torch.all(x.grad == 0.0)
        else:
            assert torch.all(first_act_outs[0] < 0.0)
            assert torch.all(x.grad.abs() > 0.0)


@pytest.mark.parametrize("activation", ["relu", "leaky_relu"])
def test_final_output_layer_is_strictly_linear_unbounded(activation: str) -> None:
    """Verify both models can produce both positive and negative unbounded outputs."""
    torch.manual_seed(42)

    mlp = SimpleOneLayerEstimator(
        in_features=8,
        arch_mode="mlp1",
        out_mode="out_576",
        hidden_dim=16,
        dropout=0.0,
        activation=activation,
        negative_slope=0.05,
    )
    with torch.no_grad():
        # Set output layer weights with both +1 and -1 entries so output spans > 0 and < 0
        mlp.net[-1].weight[:576].fill_(5.0)
        mlp.net[-1].weight[576:].fill_(-5.0)
        mlp.net[-1].bias[:576].fill_(2.0)
        mlp.net[-1].bias[576:].fill_(-2.0)
    x_mlp = torch.ones(2, 8)
    with torch.no_grad():
        y_mlp = mlp(x_mlp)
    assert bool((y_mlp > 0.0).any())
    assert bool((y_mlp < 0.0).any())
    assert float(y_mlp.max()) > 1.0
    assert float(y_mlp.min()) < -1.0

    yednn = YeDNN(
        input_mode="flat",
        in_features=8,
        hidden_dims=(16, 8),
        grid_freq=4,
        grid_time=4,
        dropout=0.0,
        activation=activation,
        negative_slope=0.05,
    )
    with torch.no_grad():
        n_half = yednn.out_features // 2
        yednn.mlp[-1].weight[:n_half].fill_(5.0)
        yednn.mlp[-1].weight[n_half:].fill_(-5.0)
        yednn.mlp[-1].bias[:n_half].fill_(2.0)
        yednn.mlp[-1].bias[n_half:].fill_(-2.0)
    x_ye = torch.ones(2, 8)
    with torch.no_grad():
        y_ye = yednn(x_ye)
    assert bool((y_ye > 0.0).any())
    assert bool((y_ye < 0.0).any())
    assert float(y_ye.max()) > 1.0
    assert float(y_ye.min()) < -1.0


def test_mlp_mixer_and_ce_vit_keep_gelu() -> None:
    """Verify mlp_mixer and ce_vit still instantiate cleanly with GELU."""
    mixer = build_model("mlp_mixer", in_channels=3)
    ce_vit = build_model("ce_vit", in_channels=3)

    assert any(isinstance(m, nn.GELU) for m in mixer.modules())
    assert any(isinstance(m, nn.GELU) for m in ce_vit.modules())

    x = torch.randn(1, 3, 240, 4)
    assert mixer(x).shape == (1, 2, 240, 4)
    assert ce_vit(x).shape == (1, 2, 240, 4)
