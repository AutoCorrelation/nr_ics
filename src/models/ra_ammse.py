"""Rank-Adaptive A-MMSE (RA-A-MMSE) module and low-rank SVD factorization."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from src.models.ammse import _to_complex_pilots


class RAModule(nn.Module):
    """Rank-Adaptive (RA) cascade module appended to a frozen A-MMSE filter.

    Learns S cascaded real matrix pairs (U_s, V_s) in R^{L x r_s} such that
    W_ra = W_ammse @ U_1 V_1^T ... U_S V_S^T has rank at most r_S.
    """

    def __init__(self, W_ammse: torch.Tensor, ranks: Sequence[int]) -> None:
        super().__init__()
        if W_ammse.ndim != 2:
            raise ValueError(f"W_ammse must be 2D (NM, L), got shape {tuple(W_ammse.shape)}")
        if len(ranks) == 0:
            raise ValueError("ranks must be a non-empty sequence of integers")

        nm, L = W_ammse.shape
        ranks_list = [int(r) for r in ranks]
        if ranks_list[0] > L or ranks_list[-1] < 1:
            raise ValueError(
                f"ranks must satisfy L ({L}) >= r_1 >= ... >= r_S >= 1, got {ranks_list}"
            )
        for idx in range(len(ranks_list) - 1):
            if ranks_list[idx] < ranks_list[idx + 1]:
                raise ValueError(
                    f"ranks must be non-increasing (L >= r_1 >= ... >= r_S >= 1), got {ranks_list}"
                )

        self.nm = nm
        self.num_pilots = L
        self.ranks = tuple(ranks_list)
        self.target_rank = ranks_list[-1]

        self.register_buffer("W_ammse", W_ammse.detach().to(torch.complex64))

        scale = 1.0 / math.sqrt(L)
        self.U_list = nn.ParameterList(
            [nn.Parameter(torch.randn(L, r) * scale) for r in ranks_list]
        )
        self.V_list = nn.ParameterList(
            [nn.Parameter(torch.randn(L, r) * scale) for r in ranks_list]
        )

    def forward(self, r_p: torch.Tensor) -> torch.Tensor:
        """Apply W_ammse @ U_1 V_1^T ... U_S V_S^T @ r_p^T returning (B, NM) complex64."""
        x = _to_complex_pilots(r_p)
        for U_s, V_s in reversed(list(zip(self.U_list, self.V_list))):
            x = (x @ V_s.to(x.dtype)) @ U_s.to(x.dtype).T
        return x @ self.W_ammse.T

    @torch.no_grad()
    def compose_filter(self) -> torch.Tensor:
        """Compose the full rank-reduced filter W_ra in C^{NM x L} (complex64)."""
        W = self.W_ammse
        for U_s, V_s in zip(self.U_list, self.V_list):
            W = (W @ U_s.to(W.dtype)) @ V_s.to(W.dtype).T
        return W

    @torch.no_grad()
    def export_low_rank_factors(
        self, tol: float = 1e-4
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Factorize W_ra into A (NM, r) and B (L, r) via complex128 SVD.

        Returns:
            Tuple ``(A, B, rel_err)`` where ``A`` and ``B`` are complex64 tensors
            satisfying ``A @ B.T ≈ W_ra`` and ``rel_err < tol``.
        """
        W_128 = self.W_ammse.to(torch.complex128)
        for U_s, V_s in zip(self.U_list, self.V_list):
            W_128 = (W_128 @ U_s.to(torch.complex128)) @ V_s.to(torch.complex128).T

        U, S, Vh = torch.linalg.svd(W_128, full_matrices=False)
        r = self.target_rank
        U_r = U[:, :r]
        S_r = S[:r]
        Vh_r = Vh[:r, :]

        sqrt_s = torch.sqrt(S_r).to(torch.complex128)
        A = (U_r * sqrt_s.unsqueeze(0)).to(torch.complex64)
        B = (Vh_r.T * sqrt_s.unsqueeze(0)).to(torch.complex64)

        W_ra = W_128.to(torch.complex64)
        denom = torch.linalg.norm(W_ra).item()
        rel_err = float(torch.linalg.norm(A @ B.T - W_ra).item() / (denom + 1e-12))
        if rel_err >= tol:
            raise RuntimeError(
                f"SVD factorization relative error {rel_err:.3e} exceeds tol={tol:.3e}"
            )
        return A, B, rel_err

    @staticmethod
    def apply_ra_filter(A: torch.Tensor, B: torch.Tensor, r_p: torch.Tensor) -> torch.Tensor:
        """Apply factorized rank-r filter via 2-step linear product (r_p @ B) @ A.T."""
        r_p_c = _to_complex_pilots(r_p)
        return (r_p_c @ B) @ A.T
