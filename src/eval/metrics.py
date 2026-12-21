"""NMSE and prediction evaluation metrics (IEEE TWC 2026 Eq. 3)."""

from __future__ import annotations

import math
import torch


def compute_nmse(h_pred: torch.Tensor, h_true: torch.Tensor) -> float:
    """Compute Normalized Mean Squared Error: sum(||h - h_hat||_2^2) / sum(||h||_2^2)."""
    if h_pred.shape != h_true.shape:
        raise ValueError(f"Shape mismatch: h_pred {h_pred.shape} vs h_true {h_true.shape}")
    diff = h_true - h_pred
    if diff.is_complex() or h_true.is_complex():
        diff_c = diff.to(torch.complex128)
        true_c = h_true.to(torch.complex128)
        num = (diff_c.real ** 2 + diff_c.imag ** 2).sum()
        den = (true_c.real ** 2 + true_c.imag ** 2).sum()
    else:
        diff_r = diff.to(torch.float64)
        true_r = h_true.to(torch.float64)
        num = (diff_r ** 2).sum()
        den = (true_r ** 2).sum()
    den_clamped = torch.clamp(den, min=1e-30)
    return float((num / den_clamped).item())


def compute_nmse_db(h_pred: torch.Tensor, h_true: torch.Tensor) -> float:
    """Compute NMSE in decibels: 10 * log10(NMSE)."""
    nmse = compute_nmse(h_pred, h_true)
    return float(10.0 * math.log10(max(nmse, 1e-30)))


def evaluate_predictions(
    h_pred: torch.Tensor,
    h_true: torch.Tensor,
    pbch_flat_indices: torch.Tensor,
) -> dict[str, float]:
    """Evaluate full-grid and PBCH-RE NMSE (linear and dB) for vectorized predictions."""
    if h_pred.shape != h_true.shape:
        raise ValueError(f"Shape mismatch: h_pred {h_pred.shape} vs h_true {h_true.shape}")
    idx = pbch_flat_indices.to(device=h_pred.device, dtype=torch.long)
    h_pred_pbch = h_pred.index_select(dim=-1, index=idx)
    h_true_pbch = h_true.index_select(dim=-1, index=idx)

    nmse_full = compute_nmse(h_pred, h_true)
    nmse_pbch = compute_nmse(h_pred_pbch, h_true_pbch)
    return {
        "nmse_full": nmse_full,
        "nmse_full_db": float(10.0 * math.log10(max(nmse_full, 1e-30))),
        "nmse_pbch": nmse_pbch,
        "nmse_pbch_db": float(10.0 * math.log10(max(nmse_pbch, 1e-30))),
    }
