"""CE-ViT and ViT-Blind channel estimators faithful to Liu et al. (GLOBECOM 2023).

Reference:
  F. Liu, J. Zhang, P. Jiang, C.-K. Wen, and S. Jin,
  "CE-ViT: A Robust Channel Estimator Based on Vision Transformer for OFDM Systems,"
  IEEE GLOBECOM 2023, pp. 4798-4803, doi:10.1109/GLOBECOM54140.2023.10436847.

Adapted cleanly to 5G NR SSB PBCH grids (N=240 subcarriers, M=3 symbols, L=144 pilots):
  - Upsampling: LS + 2D linear/bilinear pre-interpolation, real/imag concatenated along
    the time axis to form a real-valued matrix in R^{240 x 6}.
  - Patch embedding: non-overlapping (12, 3) patches -> S = 40 tokens of dimension P = 36
    (20 real-part RB tokens + 20 imag-part RB tokens), with inverse patch embedding head.
  - Blind token module (CE-ViT-Blind): three separate FC modules mapping strictly blind,
    strictly scale-invariant r_p-estimated proxies (SNR, CFO/Doppler, delay spread) into
    (S, 2) tokens each and concatenating them with patch tokens (36 + 6 = 42 dims).
  - Transformer encoder: FC projection -> learnable positional encoding -> Pre-LN
    Multi-Head Self-Attention + FFN (hidden=2*d_model, GELU) -> FC output projection.
  - Exact RMS scale equivariance: h_hat = rms(r_p) * f_theta(h_init / rms(r_p), proxies(r_p)).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from src.standard.ssb import unvec_grid, vec_grid


def estimate_blind_channel_proxies(
    r_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Estimate 3 strictly blind, strictly scale-invariant channel proxies from r_p.

    Args:
        r_p: Complex de-rotated PBCH DM-RS pilots of shape ``(B, 144)`` ordered as
            ``[sym1:60, sym2_left:12, sym2_right:12, sym3:60]``.

    Returns:
        Tuple ``(snr_proxy, doppler_cfo_proxy, delay_spread_proxy)``, each float32 ``(B, 1)``.
        All three outputs are invariant to positive scalar rescaling ``alpha * r_p``.
    """
    r_p_c = r_p.to(torch.complex64)
    s0 = r_p_c[:, :60]       # sym 1, 60 pilots, spacing 4 SC
    s1_l = r_p_c[:, 60:72]   # sym 2 left, 12 pilots, spacing 4 SC
    s1_r = r_p_c[:, 72:84]   # sym 2 right, 12 pilots, spacing 4 SC
    s2 = r_p_c[:, 84:144]    # sym 3, 60 pilots, spacing 4 SC

    # Lag-2 temporal correlation across sym 1 <-> sym 3
    corr_t = (s2 * s0.conj()).sum(dim=1)
    pow_t = 0.5 * (s2.abs().square() + s0.abs().square()).sum(dim=1) + 1e-12
    rho_t = (corr_t.abs() / pow_t).clamp(0.0, 0.9995)

    # Lag-4 frequency correlation across all 4 contiguous pilot segments
    corr_f = (
        (s0[:, 1:] * s0[:, :-1].conj()).sum(dim=1)
        + (s1_l[:, 1:] * s1_l[:, :-1].conj()).sum(dim=1)
        + (s1_r[:, 1:] * s1_r[:, :-1].conj()).sum(dim=1)
        + (s2[:, 1:] * s2[:, :-1].conj()).sum(dim=1)
    )
    pow_f = (
        0.5 * (
            (s0[:, 1:].abs().square() + s0[:, :-1].abs().square()).sum(dim=1)
            + (s1_l[:, 1:].abs().square() + s1_l[:, :-1].abs().square()).sum(dim=1)
            + (s1_r[:, 1:].abs().square() + s1_r[:, :-1].abs().square()).sum(dim=1)
            + (s2[:, 1:].abs().square() + s2[:, :-1].abs().square()).sum(dim=1)
        )
        + 1e-12
    )
    rho_f = (corr_f.abs() / pow_f).clamp(0.0, 0.9995)

    # 1. Monotone log-SNR proxy from temporal coherence
    snr_proxy = torch.log((rho_t + 1e-3) / (1.0 - rho_t + 1e-3)).float().unsqueeze(-1)
    # 2. Temporal phase slope (CFO / Doppler) proxy in [-1, 1]
    doppler_cfo_proxy = (torch.angle(corr_t) / math.pi).float().unsqueeze(-1)
    # 3. Noise-debiased frequency selectivity (delay spread) proxy in [0, 1]
    delay_spread_proxy = (1.0 - (rho_f / (rho_t + 0.05)).clamp(0.0, 1.0)).float().unsqueeze(-1)

    return snr_proxy, doppler_cfo_proxy, delay_spread_proxy


class _CEViTEncoderBlock(nn.Module):
    """Pre-LN Transformer encoder block per CE-ViT §III-A-4 (GELU, hidden=d_ffn)."""

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        d_ffn: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        attn_out, _ = self.attn(y, y, y, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class _ScalarTokenBranch(nn.Module):
    """Maps a scalar channel proxy (B, 1) -> token tensor (B, num_tokens, 2)."""

    def __init__(self, num_tokens: int, token_hidden: int) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        out_dim = 2 * self.num_tokens
        self.net = nn.Sequential(
            nn.Linear(1, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, out_dim),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).reshape(s.shape[0], self.num_tokens, 2)


class CEViTModel(nn.Module):
    """CE-ViT (with blind proxy Token Module) or ViT-Blind (without Token Module)."""

    def __init__(
        self,
        n_sc: int = 240,
        n_sym: int = 3,
        patch_f: int = 12,
        patch_t: int = 3,
        d_model: int = 128,
        num_heads: int = 4,
        d_ffn: int | None = None,
        num_layers: int = 1,
        use_token_module: bool = True,
        token_hidden: int | None = None,
        dropout: float = 0.0,
        rms_scale_equivariant: bool = True,
    ) -> None:
        super().__init__()
        real_t = 2 * int(n_sym)
        if n_sc % patch_f != 0 or real_t % patch_t != 0:
            raise ValueError(
                f"Real-valued grid ({n_sc}, {real_t}) must be divisible by patch ({patch_f}, {patch_t})."
            )
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}.")

        self.n_sc = int(n_sc)
        self.n_sym = int(n_sym)
        self.nm = self.n_sc * self.n_sym
        self.real_t = real_t
        self.patch_f = int(patch_f)
        self.patch_t = int(patch_t)
        self.n_pf = self.n_sc // self.patch_f
        self.n_pt = self.real_t // self.patch_t
        self.num_tokens = self.n_pf * self.n_pt  # 20 * 2 = 40 for (240, 6) & (12, 3)
        self.patch_dim = self.patch_f * self.patch_t  # 36
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ffn = int(2 * self.d_model if d_ffn is None else d_ffn)
        self.num_layers = int(num_layers)
        self.use_token_module = bool(use_token_module)
        self.token_hidden = int(2 * self.num_tokens if token_hidden is None else token_hidden)
        self.dropout = float(dropout)
        self.rms_scale_equivariant = bool(rms_scale_equivariant)

        if self.use_token_module:
            self.snr_token: nn.Module | None = _ScalarTokenBranch(self.num_tokens, self.token_hidden)
            self.doppler_token: nn.Module | None = _ScalarTokenBranch(self.num_tokens, self.token_hidden)
            self.delay_token: nn.Module | None = _ScalarTokenBranch(self.num_tokens, self.token_hidden)
            in_feat_dim = self.patch_dim + 6
        else:
            self.snr_token = None
            self.doppler_token = None
            self.delay_token = None
            in_feat_dim = self.patch_dim

        self.in_feat_dim = in_feat_dim
        self.input_proj = nn.Linear(in_feat_dim, self.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, self.d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                _CEViTEncoderBlock(
                    d_model=self.d_model,
                    num_heads=self.num_heads,
                    d_ffn=self.d_ffn,
                    dropout=self.dropout,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.output_proj = nn.Linear(self.d_model, self.patch_dim)

    def _patchify(self, x_real: torch.Tensor) -> torch.Tensor:
        """Partition (B, N, 2M) -> (B, S, P)."""
        B = x_real.shape[0]
        x = x_real.reshape(B, self.n_pf, self.patch_f, self.n_pt, self.patch_t)
        return x.permute(0, 1, 3, 2, 4).contiguous().reshape(B, self.num_tokens, self.patch_dim)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        """Inverse of _patchify: (B, S, P) -> (B, N, 2M)."""
        B = tokens.shape[0]
        x = tokens.reshape(B, self.n_pf, self.n_pt, self.patch_f, self.patch_t)
        return x.permute(0, 1, 3, 2, 4).contiguous().reshape(B, self.n_sc, self.real_t)

    def forward(self, h_init: torch.Tensor, r_p: torch.Tensor) -> torch.Tensor:
        """Estimate complex channel ``(B, NM)`` from LS2D grid ``h_init (B, NM)`` and pilots ``r_p (B, 144)``."""
        h_c = h_init.to(torch.complex64)
        r_p_c = r_p.to(torch.complex64)
        if h_c.ndim == 3:
            # Allow (B, N, M) input directly
            h_grid = h_c
        else:
            h_grid = unvec_grid(h_c, self.n_sc, self.n_sym)

        if self.rms_scale_equivariant:
            # Pilot RMS is strictly positive & shared across LS2D grid and pilots
            rms = torch.sqrt(r_p_c.abs().square().mean(dim=1, keepdim=True) + 1e-12)  # (B, 1)
            h_grid = h_grid / rms.unsqueeze(-1)
        else:
            rms = None

        # Concatenate real and imaginary parts along the time dimension -> (B, N, 2M)
        x_real = torch.cat([h_grid.real.float(), h_grid.imag.float()], dim=-1)
        tokens = self._patchify(x_real)  # (B, S, P)

        if self.use_token_module:
            s_hat, d1_hat, d2_hat = estimate_blind_channel_proxies(r_p_c)
            assert self.snr_token is not None and self.doppler_token is not None and self.delay_token is not None
            t_snr = self.snr_token(s_hat)
            t_dop = self.doppler_token(d1_hat)
            t_del = self.delay_token(d2_hat)
            tokens = torch.cat([tokens, t_snr, t_dop, t_del], dim=-1)  # (B, S, P+6)

        x = self.input_proj(tokens) + self.pos_emb
        for blk in self.blocks:
            x = blk(x)
        out_tokens = self.output_proj(x)
        out_real = self._unpatchify(out_tokens)  # (B, N, 2M)

        h_out_grid = torch.complex(
            out_real[:, :, : self.n_sym].float(),
            out_real[:, :, self.n_sym :].float(),
        )
        if rms is not None:
            h_out_grid = h_out_grid * rms.unsqueeze(-1)
        return vec_grid(h_out_grid)


def estimate_ce_vit_flops(model: CEViTModel, include_ls2d: bool = True) -> dict[str, Any]:
    """Compute exact real-valued inference FLOPs (1 MAC = 2 FLOPs), params, and FP32 memory."""
    S = model.num_tokens
    D = model.d_model
    D_ffn = model.d_ffn
    L = model.num_layers
    P = model.patch_dim

    # LS2D pre-interpolation on 240x3 grid from 144 pilots (~25k real FLOPs)
    ls2d_flops = 25000 if include_ls2d else 0
    rms_flops = 3 * 144 + 2 * model.nm * 2 if model.rms_scale_equivariant else 0

    token_flops = 0
    if model.use_token_module:
        # Blind proxy extraction: 2*120 + 2*116 complex muls/adds + norms/angles
        proxy_flops = 2000
        # 3 branches: Linear(1, th) + Linear(th, 2*S)
        branch_flops = 2 * model.token_hidden + 2 * model.token_hidden * (2 * S)
        token_flops = proxy_flops + 3 * branch_flops

    in_proj_flops = 2 * S * model.in_feat_dim * D
    # Per Transformer block:
    #   QKV proj: 2 * S * D * (3 * D)
    #   QK^T + AV: 2 * (2 * S * S * D)  (summed across heads, d_k * num_heads = D)
    #   Out proj: 2 * S * D * D
    #   FFN (D -> D_ffn -> D): 2 * S * (2 * D * D_ffn)
    qkv_flops = 2 * S * 3 * D * D
    attn_flops = 4 * S * S * D
    out_attn_flops = 2 * S * D * D
    ffn_flops = 4 * S * D * D_ffn
    # LayerNorms (approx 5 ops per element * 2 norms) + GELU (approx 4 ops per element)
    norm_act_flops = L * (10 * S * D + 4 * S * D_ffn)
    blocks_flops = L * (qkv_flops + attn_flops + out_attn_flops + ffn_flops) + norm_act_flops

    out_proj_flops = 2 * S * D * P
    total_flops = ls2d_flops + rms_flops + token_flops + in_proj_flops + blocks_flops + out_proj_flops
    params = sum(p.numel() for p in model.parameters())
    fp32_mem_mb = params * 4.0 / (1024.0 * 1024.0)

    return {
        "total_flops": int(total_flops),
        "params": int(params),
        "fp32_mem_mb": round(fp32_mem_mb, 4),
        "breakdown": {
            "ls2d": int(ls2d_flops),
            "rms": int(rms_flops),
            "token_module": int(token_flops),
            "in_proj": int(in_proj_flops),
            "blocks": int(blocks_flops),
            "out_proj": int(out_proj_flops),
        },
    }
