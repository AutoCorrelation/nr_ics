"""Attention-aided MMSE (A-MMSE) linear filter generator for 5G NR SSB."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_complex_pilots(r_p: torch.Tensor) -> torch.Tensor:
    """Convert pilot tensor from complex (B, L) or real (B, 2, L) to complex64 (B, L)."""
    if torch.is_complex(r_p):
        if r_p.ndim != 2:
            raise ValueError(f"Expected 2D complex pilot tensor (B, L), got shape {tuple(r_p.shape)}")
        return r_p.to(torch.complex64)
    if r_p.ndim == 3 and r_p.shape[1] == 2:
        return torch.complex(r_p[:, 0].float(), r_p[:, 1].float())
    raise ValueError(
        f"Expected pilot tensor of shape (B, L) complex or (B, 2, L) real, got {tuple(r_p.shape)}"
    )


def _to_token_input(r_p: torch.Tensor) -> torch.Tensor:
    """Convert pilot tensor to (B, 2, L, 1) float32 token representation."""
    if torch.is_complex(r_p):
        if r_p.ndim != 2:
            raise ValueError(f"Expected 2D complex pilot tensor (B, L), got shape {tuple(r_p.shape)}")
        return torch.stack([r_p.real.float(), r_p.imag.float()], dim=1).unsqueeze(-1)
    if r_p.ndim == 3 and r_p.shape[1] == 2:
        return r_p.float().unsqueeze(-1)
    raise ValueError(
        f"Expected pilot tensor of shape (B, L) complex or (B, 2, L) real, got {tuple(r_p.shape)}"
    )


class TransformerEncoderBlock(nn.Module):
    """Single Transformer encoder block with MHA, residual connections, LayerNorm, and FFN."""

    def __init__(self, d_model: int, num_heads: int, d_ffn: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout=0.0, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.ReLU(),
            nn.Linear(d_ffn, d_model),
        )
        self.drop2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.mha(x, x, x, need_weights=False)
        x = self.norm1(x + self.drop1(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.drop2(ffn_out))
        return x


class TokenWiseResidualFC(nn.Module):
    """Memory-efficient token-wise Residual FC decoder for large SSB grids."""

    def __init__(self, num_pilots: int, d_model: int, d_model_out: int) -> None:
        super().__init__()
        self.num_pilots = num_pilots
        self.d_model = d_model
        self.d_model_out = d_model_out

        self.fcs = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        self.norms = nn.ModuleList()

        for k in range(3):
            in_dim = d_model if k == 0 else d_model_out
            self.fcs.append(nn.Linear(in_dim, d_model_out))
            self.shortcuts.append(nn.Linear(in_dim, d_model_out))
            self.norms.append(nn.LayerNorm(d_model_out, eps=1e-6))

        self.fc4 = nn.Linear(d_model_out, d_model_out)
        nn.init.normal_(self.fc4.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc4.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for fc, shortcut, norm in zip(self.fcs, self.shortcuts, self.norms):
            h = norm(F.gelu(fc(h)) + shortcut(h))
        y = self.fc4(h)
        real = y[:, : self.num_pilots, :]
        imag = y[:, self.num_pilots :, :]
        return torch.stack([real, imag], dim=1)


class AMMSEModel(nn.Module):
    """Two-Stage Attention-aided MMSE linear filter generator.

    Produces a complex linear filter matrix W in C^{NM x L} and performs
    channel estimation strictly via linear matrix-vector multiplication W @ r_p.
    """

    VALID_FILTER_MODES = {"global_token", "trainable_shared", "per_sample", "hybrid"}

    def __init__(
        self,
        num_pilots: int = 144,
        n_subcarriers: int = 240,
        n_symbols: int = 3,
        num_heads_1: int = 60,
        num_heads_2: int | None = None,
        d_ffn_mult: int = 4,
        num_layers_1: int = 1,
        num_layers_2: int = 1,
        dropout: float = 0.1,
        filter_mode: str = "global_token",
    ) -> None:
        super().__init__()
        if filter_mode not in self.VALID_FILTER_MODES:
            raise ValueError(
                f"Invalid filter_mode {filter_mode!r}. Expected one of {sorted(self.VALID_FILTER_MODES)}"
            )

        self.num_pilots = num_pilots
        self.n_subcarriers = n_subcarriers
        self.n_symbols = n_symbols
        self.nm = n_subcarriers * n_symbols
        self.num_heads_1 = num_heads_1
        self.num_heads_2 = n_symbols if num_heads_2 is None else num_heads_2
        self.d_ffn = num_pilots * d_ffn_mult
        self.filter_mode = filter_mode

        # Embedding and positional symmetry breaking for token-wise decoder
        self.embedding = nn.Linear(1, n_subcarriers, bias=False)
        self.pilot_pos_emb = nn.Parameter(torch.randn(1, 2 * num_pilots, n_subcarriers))

        # Disable dropout in global_token mode (B=1) to prevent injecting noise into W
        effective_dropout = 0.0 if filter_mode == "global_token" else dropout

        # Stage 1: Frequency Encoder
        self.freq_encoder = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=n_subcarriers,
                    num_heads=self.num_heads_1,
                    d_ffn=self.d_ffn,
                    dropout=effective_dropout,
                )
                for _ in range(num_layers_1)
            ]
        )

        # Stage 2: Temporal Encoder
        self.proj = nn.Linear(n_subcarriers, self.nm)
        self.temp_encoder = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=self.nm,
                    num_heads=self.num_heads_2,
                    d_ffn=self.d_ffn,
                    dropout=effective_dropout,
                )
                for _ in range(num_layers_2)
            ]
        )

        # Token-wise Residual FC decoder
        self.decoder = TokenWiseResidualFC(
            num_pilots=num_pilots,
            d_model=self.nm,
            d_model_out=self.nm,
        )

        # Mode-specific parameters
        self.global_token = nn.Parameter(torch.randn(1, 2, num_pilots, 1) * 0.02)
        if filter_mode in {"trainable_shared", "hybrid"}:
            self.shared_filter = nn.Parameter(torch.randn(2, self.nm, num_pilots) * 0.02)
        if filter_mode == "hybrid":
            self.raw_alpha = nn.Parameter(torch.zeros(()))

    def process_tokens(self, tokens_2l: torch.Tensor) -> torch.Tensor:
        """Encode (B, 2, L, 1) pilot tokens into complex filter (B, NM, L)."""
        if tokens_2l.ndim == 3:
            tokens_2l = tokens_2l.unsqueeze(-1)
        tokens = torch.cat([tokens_2l[:, 0], tokens_2l[:, 1]], dim=1)  # (B, 2*L, 1)

        x = self.embedding(tokens) + self.pilot_pos_emb
        for layer in self.freq_encoder:
            x = layer(x)

        x = self.proj(x)
        for layer in self.temp_encoder:
            x = layer(x)

        w_ri = self.decoder(x)  # (B, 2, L, NM)
        w_real = w_ri[:, 0].transpose(-1, -2)  # (B, NM, L)
        w_imag = w_ri[:, 1].transpose(-1, -2)  # (B, NM, L)
        return torch.complex(w_real.float(), w_imag.float())

    def generate_filter(self, r_p: torch.Tensor) -> torch.Tensor:
        """Generate complex linear filter(s) of shape (1, NM, L) or (B, NM, L)."""
        if self.filter_mode == "global_token":
            return self.process_tokens(self.global_token)
        if self.filter_mode == "trainable_shared":
            return torch.complex(self.shared_filter[0], self.shared_filter[1]).unsqueeze(0)

        tokens = _to_token_input(r_p)
        if self.filter_mode == "per_sample":
            return self.process_tokens(tokens)

        # hybrid
        w_shared = torch.complex(self.shared_filter[0], self.shared_filter[1]).unsqueeze(0)
        w_sample = self.process_tokens(tokens)
        alpha = torch.sigmoid(self.raw_alpha)
        return alpha * w_shared + (1.0 - alpha) * w_sample

    def forward(self, r_p: torch.Tensor) -> torch.Tensor:
        """Estimate channel via linear filtering W @ r_p, returning (B, NM) complex64."""
        r_p_c = _to_complex_pilots(r_p)
        W = self.generate_filter(r_p)
        if W.shape[0] == 1:
            return r_p_c @ W[0].T
        return torch.bmm(W, r_p_c.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def export_linear_filter(self, dataloader: Iterable | None = None) -> torch.Tensor:
        """Export a fixed complex64 linear filter W_ammse of shape (NM, L)."""
        was_training = self.training
        self.eval()
        try:
            if self.filter_mode == "global_token":
                return self.process_tokens(self.global_token).squeeze(0).detach()
            if self.filter_mode == "trainable_shared":
                return torch.complex(self.shared_filter[0], self.shared_filter[1]).detach()

            if dataloader is None:
                raise ValueError(
                    f"dataloader is required to export a fixed filter in {self.filter_mode!r} mode"
                )
            device = next(self.parameters()).device
            w_sum: torch.Tensor | None = None
            count = 0
            for batch in dataloader:
                r_p = batch[0] if isinstance(batch, (tuple, list)) else batch
                r_p = r_p.to(device)
                W_b = self.generate_filter(r_p)
                batch_sum = W_b.sum(dim=0)
                w_sum = batch_sum if w_sum is None else (w_sum + batch_sum)
                count += r_p.shape[0]
            if w_sum is None or count == 0:
                raise ValueError("dataloader yielded no batches")
            return (w_sum / count).detach()
        finally:
            if was_training:
                self.train()

    @staticmethod
    def apply_linear_filter(W: torch.Tensor, r_p: torch.Tensor) -> torch.Tensor:
        """Apply fixed linear filter W (NM, L) to pilots r_p (B, L) via single matmul."""
        r_p_c = _to_complex_pilots(r_p)
        return r_p_c @ W.T
