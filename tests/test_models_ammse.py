"""Unit and integration tests for A-MMSE, RA-A-MMSE, and complex losses."""

from __future__ import annotations

import pytest
import torch

from src.models import (
    AMMSEModel,
    RAModule,
    TokenWiseResidualFC,
    TransformerEncoderBlock,
    build_loss,
    complex_huber_loss,
    complex_mse_loss,
)


def _rand_complex(*shape: int, seed: int = 42) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    real = torch.randn(*shape, generator=gen, dtype=torch.float32)
    imag = torch.randn(*shape, generator=gen, dtype=torch.float32)
    return torch.complex(real, imag)


def test_losses_mse_and_huber() -> None:
    h_true = _rand_complex(8, 12, seed=1)
    h_pred = h_true + 0.1 * _rand_complex(8, 12, seed=2)

    mse = complex_mse_loss(h_pred, h_true)
    expected_mse = torch.mean(torch.abs(h_pred - h_true) ** 2)
    assert torch.isclose(mse, expected_mse, atol=1e-6)

    # Small residual regime (<= delta): Huber behaves quadratically (~ 0.5 * MSE)
    small_pred = h_true + 0.01 * _rand_complex(8, 12, seed=3)
    huber_small = complex_huber_loss(small_pred, h_true, delta=1.0)
    mse_small = complex_mse_loss(small_pred, h_true)
    assert torch.isclose(huber_small, 0.5 * mse_small, atol=1e-6)

    # Large residual regime (> delta): Huber < 0.5 * MSE
    large_pred = h_true + 10.0 * _rand_complex(8, 12, seed=4)
    huber_large = complex_huber_loss(large_pred, h_true, delta=1.0)
    mse_large = complex_mse_loss(large_pred, h_true)
    assert huber_large < 0.5 * mse_large

    # Factory checks
    mse_fn = build_loss("mse")
    huber_fn = build_loss("huber", huber_delta=0.5)
    assert torch.isclose(mse_fn(h_pred, h_true), mse)
    assert torch.isclose(huber_fn(h_pred, h_true), complex_huber_loss(h_pred, h_true, delta=0.5))

    with pytest.raises(ValueError):
        build_loss("unknown")
    with pytest.raises(ValueError):
        complex_huber_loss(h_pred, h_true, delta=0.0)


def test_transformer_block_head_divisibility() -> None:
    with pytest.raises(ValueError):
        TransformerEncoderBlock(d_model=240, num_heads=7, d_ffn=576)


def test_token_wise_residual_fc_shape() -> None:
    dec = TokenWiseResidualFC(num_pilots=144, d_model=720, d_model_out=720)
    x = torch.randn(2, 288, 720)
    y = dec(x)
    assert y.shape == (2, 2, 144, 720)


@pytest.mark.parametrize(
    ("n_symbols", "expected_nm"),
    [
        (3, 720),  # pbch_symbols: 240 x 3
        (4, 960),  # full_ssb: 240 x 4
    ],
)
def test_ammse_linear_equivalence_and_rank(n_symbols: int, expected_nm: int) -> None:
    torch.manual_seed(42)
    model = AMMSEModel(
        num_pilots=144,
        n_subcarriers=240,
        n_symbols=n_symbols,
        num_heads_1=60,
        num_heads_2=n_symbols,
        filter_mode="global_token",
    )
    model.eval()

    W = model.export_linear_filter()
    assert W.shape == (expected_nm, 144)
    assert W.dtype == torch.complex64

    # Symmetry breaking must yield high-rank filter, not rank-1
    rank = int(torch.linalg.matrix_rank(W).item())
    assert rank > 10, f"Expected high-rank W_ammse (> 10), got rank={rank}"

    r_p = _rand_complex(6, 144, seed=42)
    with torch.no_grad():
        h_model = model(r_p)
    h_linear = AMMSEModel.apply_linear_filter(W, r_p)

    assert h_model.shape == (6, expected_nm)
    assert h_model.dtype == torch.complex64
    max_abs_diff = float(torch.max(torch.abs(h_model - h_linear)).item())
    assert max_abs_diff < 1e-5, f"max_abs_diff={max_abs_diff}"

    # Also check (B, 2, L) real input equivalence
    r_p_ri = torch.stack([r_p.real, r_p.imag], dim=1)
    with torch.no_grad():
        h_from_ri = model(r_p_ri)
    assert torch.max(torch.abs(h_from_ri - h_linear)).item() < 1e-5


@pytest.mark.parametrize("filter_mode", ["trainable_shared", "per_sample", "hybrid"])
def test_ammse_other_filter_modes(filter_mode: str) -> None:
    torch.manual_seed(42)
    model = AMMSEModel(
        num_pilots=144,
        n_subcarriers=240,
        n_symbols=3,
        num_heads_1=60,
        filter_mode=filter_mode,
    )
    model.eval()
    r_p = _rand_complex(4, 144, seed=7)

    W_gen = model.generate_filter(r_p)
    expected_batch = 1 if filter_mode == "trainable_shared" else 4
    assert W_gen.shape == (expected_batch, 720, 144)
    assert W_gen.dtype == torch.complex64

    h_pred = model(r_p)
    assert h_pred.shape == (4, 720)
    assert h_pred.dtype == torch.complex64

    if filter_mode == "trainable_shared":
        W_exp = model.export_linear_filter()
    else:
        W_exp = model.export_linear_filter(dataloader=[(r_p,)])
    assert W_exp.shape == (720, 144)
    assert W_exp.dtype == torch.complex64


def test_ra_ammse_cascade_gradients_and_svd() -> None:
    torch.manual_seed(42)
    W_ammse = _rand_complex(720, 144, seed=99)
    ra = RAModule(W_ammse=W_ammse, ranks=[72, 36, 14])

    # W_ammse must be frozen buffer
    assert not ra.W_ammse.requires_grad
    W_before = ra.W_ammse.clone()

    r_p = _rand_complex(8, 144, seed=10)
    h_target = _rand_complex(8, 720, seed=11)

    opt = torch.optim.Adam(ra.parameters(), lr=1e-2)
    opt.zero_grad()
    h_pred = ra(r_p)
    assert h_pred.shape == (8, 720)
    assert h_pred.dtype == torch.complex64

    loss = complex_mse_loss(h_pred, h_target)
    loss.backward()

    for u, v in zip(ra.U_list, ra.V_list):
        assert u.grad is not None and torch.any(u.grad != 0)
        assert v.grad is not None and torch.any(v.grad != 0)
    opt.step()

    assert torch.equal(ra.W_ammse, W_before)

    # Compose and factorize via complex128 SVD
    W_ra = ra.compose_filter()
    assert W_ra.shape == (720, 144)
    assert int(torch.linalg.matrix_rank(W_ra).item()) <= 14

    A, B, rel_err = ra.export_low_rank_factors(tol=1e-4)
    assert A.shape == (720, 14)
    assert B.shape == (144, 14)
    assert A.dtype == torch.complex64
    assert B.dtype == torch.complex64
    assert rel_err < 1e-5, f"SVD relative error too high: {rel_err}"

    ra.eval()
    with torch.no_grad():
        h_ra = ra(r_p)
    h_factored = RAModule.apply_ra_filter(A, B, r_p)
    max_diff = float(torch.max(torch.abs(h_ra - h_factored)).item())
    assert max_diff < 1e-4, f"RA factored output diff={max_diff}"


def test_ra_ammse_rank_validation() -> None:
    W = _rand_complex(720, 144, seed=1)
    with pytest.raises(ValueError):
        RAModule(W, ranks=[])
    with pytest.raises(ValueError):
        RAModule(W, ranks=[145])
    with pytest.raises(ValueError):
        RAModule(W, ranks=[36, 72])
    with pytest.raises(ValueError):
        RAModule(W, ranks=[72, 0])
