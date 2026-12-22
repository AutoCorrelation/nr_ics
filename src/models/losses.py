"""Loss functions for complex-valued OFDM channel estimation."""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import torch

from src.standard.ssb import SSBGridSpec


@lru_cache(maxsize=16)
def _pbch_index_table(grid_mode: str, device_str: str) -> torch.Tensor:
    """Return cached ``(4, 432)`` PBCH flat RE index table for ``v in {0, 1, 2, 3}``."""
    rows = [
        SSBGridSpec(pci=v, grid_mode=grid_mode, device=device_str).pbch_flat_indices
        for v in range(4)
    ]
    return torch.stack(rows, dim=0)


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


def pbch_masked_nmse_loss(
    h_pred: torch.Tensor,
    h_true: torch.Tensor,
    pci: torch.Tensor,
    grid_mode: str = "pbch_symbols",
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute per-sample normalized MSE strictly on each sample's 432 PBCH data REs.

    Excludes DM-RS and symbol-2 SSS/guard REs from the loss so gradients focus solely on
    the 432 PBCH REs corresponding to each sample's ``v = pci % 4``.
    """
    if h_pred.shape != h_true.shape or h_pred.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors with matching shape (B, NM), got {tuple(h_pred.shape)} and {tuple(h_true.shape)}"
        )
    dev_str = str(h_pred.device)
    idx_table = _pbch_index_table(grid_mode, dev_str)
    pci_v = (pci.to(device=h_pred.device, dtype=torch.long).reshape(-1)) % 4
    pbch_idx = idx_table[pci_v]  # (B, 432)

    pred_pbch = torch.gather(h_pred, dim=1, index=pbch_idx)
    true_pbch = torch.gather(h_true, dim=1, index=pbch_idx)

    diff = pred_pbch - true_pbch
    num = (diff.real.square() + diff.imag.square()).sum(dim=-1)
    den = (true_pbch.real.square() + true_pbch.imag.square()).sum(dim=-1).clamp(min=float(eps))
    return torch.mean(num / den)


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
