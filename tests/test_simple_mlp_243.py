"""Unit tests for the explicit 243->240x4 PCI-cropped MLP channel estimator."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.eval.metrics import profile_model_complexity
from src.features.pilots import extract_pbch_576_from_grid
from src.models.factory import build_model, count_parameters
from src.models.simple_mlp_243 import ExplicitCropMLP, extract_pbch_576_torch


def test_explicit_crop_mlp_architecture_and_complexity() -> None:
    model = build_model("simple_mlp_243")
    assert isinstance(model, ExplicitCropMLP)
    assert count_parameters(model) == 535_094

    prof = profile_model_complexity(
        model,
        input_shape=(1, 288),
        device="cpu",
        warmup=1,
        runs=2,
        forward_kwargs={"pci": torch.tensor([0], dtype=torch.long)},
    )
    assert prof["params"] == 535_094
    assert prof["flops"] == 1_064_560


def test_pci_mod_4_crop_alignment_and_gradients() -> None:
    torch.manual_seed(42)
    model = ExplicitCropMLP()
    x = torch.randn(4, 288, requires_grad=True)
    pcis = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    out_243 = model.forward_243(x)
    out_240 = model(x, pci=pcis)
    assert out_243.shape == (4, 2, 243, 4)
    assert out_240.shape == (4, 2, 240, 4)

    for idx, pci_val in enumerate(pcis.tolist()):
        start = 3 - (pci_val % 4)
        expected = out_243[idx, :, start : start + 240, :]
        assert torch.allclose(out_240[idx], expected, atol=1e-7)

    loss = out_240.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_extract_pbch_576_torch_matches_numpy_canonical_order() -> None:
    rng = np.random.default_rng(42)
    grid_np = rng.standard_normal((3, 2, 240, 4)).astype(np.float32)
    out_torch = extract_pbch_576_torch(torch.from_numpy(grid_np)).numpy()

    ref_re = extract_pbch_576_from_grid(grid_np[:, 0])
    ref_im = extract_pbch_576_from_grid(grid_np[:, 1])
    ref = np.stack([ref_re, ref_im], axis=1)[..., None]

    np.testing.assert_allclose(out_torch, ref, rtol=0.0, atol=0.0)


def test_explicit_crop_mlp_validation_errors() -> None:
    model = ExplicitCropMLP()
    x = torch.zeros(2, 288)

    with pytest.raises(ValueError, match="pci must be provided"):
        model(x)
    with pytest.raises(ValueError, match="integer dtype"):
        model(x, pci=torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="in \\[0, 1007\\]"):
        model(x, pci=torch.tensor([0, 1008], dtype=torch.long))
    with pytest.raises(ValueError, match="Expected input shape"):
        model(torch.zeros(2, 287), pci=0)
    with pytest.raises(ValueError, match="dropout must be in"):
        ExplicitCropMLP(dropout=-0.1)
    with pytest.raises(ValueError, match="dropout must be in"):
        ExplicitCropMLP(dropout=1.0)


def test_explicit_crop_mlp_dropout_train_vs_eval() -> None:
    torch.manual_seed(42)
    model = build_model("simple_mlp_243", dropout=0.1)
    assert count_parameters(model) == 535_094
    x = torch.randn(4, 288)
    pci = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    model.train()
    out_t1 = model(x, pci=pci)
    out_t2 = model(x, pci=pci)
    assert not torch.allclose(out_t1, out_t2)

    model.eval()
    out_e1 = model(x, pci=pci)
    out_e2 = model(x, pci=pci)
    assert torch.allclose(out_e1, out_e2, atol=0.0)
