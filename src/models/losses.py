"""Loss functions for complex-valued OFDM channel estimation."""

from __future__ import annotations

from typing import Callable

import torch


def complex_mse_loss(h_pred: torch.Tensor, h_true: torch.Tensor) -> torch.Tensor:
    """Compute mean squared error on complex channel tensors.

    Args:
        h_pred: Predicted complex channel tensor of arbitrary shape.
        h_true: Ground-truth complex channel tensor with the same shape.

    Returns:
        Scalar real-valued MSE loss.
    """
    return torch.mean((h_pred.real - h_true.real) ** 2 + (h_pred.imag - h_true.imag) ** 2)


def complex_huber_loss(
    h_pred: torch.Tensor, h_true: torch.Tensor, delta: float = 1.0
) -> torch.Tensor:
    """Compute complex-magnitude Huber loss (Asilomar 2025 Eq. (9)).

    Args:
        h_pred: Predicted complex channel tensor.
        h_true: Ground-truth complex channel tensor.
        delta: Threshold separating quadratic and linear regimes.

    Returns:
        Scalar real-valued Huber loss.
    """
    if delta <= 0:
        raise ValueError(f"huber delta must be positive, got {delta}")
    a = torch.sqrt((h_true.real - h_pred.real) ** 2 + (h_true.imag - h_pred.imag) ** 2 + 1e-12)
    return torch.where(a <= delta, 0.5 * a**2, delta * (a - 0.5 * delta)).mean()


def build_loss(loss_type: str = "mse", huber_delta: float = 1.0) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build a complex channel estimation loss function from configuration.

    Args:
        loss_type: Either ``"mse"`` or ``"huber"``.
        huber_delta: Delta parameter used when ``loss_type == "huber"``.

    Returns:
        Callable taking ``(h_pred, h_true)`` and returning a scalar loss tensor.
    """
    kind = loss_type.lower()
    if kind == "mse":
        return complex_mse_loss
    if kind == "huber":
        return lambda h_pred, h_true: complex_huber_loss(h_pred, h_true, delta=huber_delta)
    raise ValueError(f"Unsupported loss_type: {loss_type!r}. Expected 'mse' or 'huber'.")
