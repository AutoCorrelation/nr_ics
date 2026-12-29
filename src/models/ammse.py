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


class MixerEncoderBlock(nn.Module):
    """MLP-Mixer encoder block (Tolstikhin et al., NeurIPS 2021) replacing Self-Attention.

    Replaces O(S^2 * C) MultiheadAttention with an O(S * D_S * C) Token-Mixing MLP
    followed by a Channel-Mixing MLP, preserving the exact (B, S, C) interface.
    """

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        d_token_mix: int = 128,
        d_channel_mix: int = 576,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, d_token_mix),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token_mix, num_tokens),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, d_channel_mix),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_channel_mix, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Token-Mixing MLP along sequence dimension S = 2*L
        y = self.norm1(x).transpose(1, 2)
        y = self.token_mlp(y).transpose(1, 2)
        x = x + y
        # Channel-Mixing MLP along feature dimension C = d_model
        x = x + self.channel_mlp(self.norm2(x))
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
    VALID_ENCODER_TYPES = {"transformer", "mlp_mixer"}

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
        encoder_type: str = "transformer",
        d_token_mix: int = 128,
    ) -> None:
        super().__init__()
        if filter_mode not in self.VALID_FILTER_MODES:
            raise ValueError(
                f"Invalid filter_mode {filter_mode!r}. Expected one of {sorted(self.VALID_FILTER_MODES)}"
            )
        if encoder_type not in self.VALID_ENCODER_TYPES:
            raise ValueError(
                f"Invalid encoder_type {encoder_type!r}. Expected one of {sorted(self.VALID_ENCODER_TYPES)}"
            )

        self.num_pilots = num_pilots
        self.n_subcarriers = n_subcarriers
        self.n_symbols = n_symbols
        self.nm = n_subcarriers * n_symbols
        self.num_heads_1 = num_heads_1
        self.num_heads_2 = n_symbols if num_heads_2 is None else num_heads_2
        self.d_ffn = num_pilots * d_ffn_mult
        self.filter_mode = filter_mode
        self.encoder_type = encoder_type
        self.d_token_mix = int(d_token_mix)

        # Embedding and positional symmetry breaking for token-wise decoder
        self.embedding = nn.Linear(1, n_subcarriers, bias=False)
        self.pilot_pos_emb = nn.Parameter(torch.randn(1, 2 * num_pilots, n_subcarriers))

        # Disable dropout in global_token mode (B=1) to prevent injecting noise into W
        effective_dropout = 0.0 if filter_mode == "global_token" else dropout
        num_tokens = 2 * num_pilots

        def _make_block(d_model: int, num_heads: int) -> nn.Module:
            if encoder_type == "mlp_mixer":
                return MixerEncoderBlock(
                    num_tokens=num_tokens,
                    d_model=d_model,
                    d_token_mix=self.d_token_mix,
                    d_channel_mix=self.d_ffn,
                    dropout=effective_dropout,
                )
            return TransformerEncoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ffn=self.d_ffn,
                dropout=effective_dropout,
            )

        # Stage 1: Frequency Encoder
        self.freq_encoder = nn.ModuleList(
            [_make_block(d_model=n_subcarriers, num_heads=self.num_heads_1) for _ in range(num_layers_1)]
        )

        # Stage 2: Temporal Encoder
        self.proj = nn.Linear(n_subcarriers, self.nm)
        self.temp_encoder = nn.ModuleList(
            [_make_block(d_model=self.nm, num_heads=self.num_heads_2) for _ in range(num_layers_2)]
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


class PatchMixerAMMSE(nn.Module):
    """Patch-encoded MLP-Mixer A-MMSE linear filter generator (no positional encoding).

    Converts a 2D interpolated grid ``(B_enc, 2, N=240, M=3)`` into non-overlapping patches
    of size ``(patch_f, patch_t)`` (e.g., ``(12, 3)`` -> 20 tokens, ``(12, 1)`` -> 60 tokens),
    processes them with ``MixerEncoderBlock`` layers without positional encoding, and
    projects each patch token to its corresponding columns of ``W in C^{NM x NM}``.
    """

    VALID_FILTER_MODES = {"global_token", "per_sample"}

    def __init__(
        self,
        n_subcarriers: int = 240,
        n_symbols: int = 3,
        patch_size: tuple[int, int] = (12, 3),
        d_model: int = 128,
        d_token_mix: int = 64,
        d_channel_mix: int = 256,
        num_layers: int = 2,
        dropout: float = 0.0,
        filter_mode: str = "global_token",
    ) -> None:
        super().__init__()
        if filter_mode not in self.VALID_FILTER_MODES:
            raise ValueError(
                f"Invalid filter_mode {filter_mode!r}. Expected one of {sorted(self.VALID_FILTER_MODES)}"
            )
        pf, pt = int(patch_size[0]), int(patch_size[1])
        if n_subcarriers % pf != 0 or n_symbols % pt != 0:
            raise ValueError(
                f"Grid ({n_subcarriers}, {n_symbols}) must be divisible by patch_size ({pf}, {pt})."
            )

        self.n_subcarriers = n_subcarriers
        self.n_symbols = n_symbols
        self.nm = n_subcarriers * n_symbols
        self.patch_size = (pf, pt)
        self.n_patches_f = n_subcarriers // pf
        self.n_patches_t = n_symbols // pt
        self.num_tokens = self.n_patches_f * self.n_patches_t
        self.patch_re = pf * pt
        self.d_model = int(d_model)
        self.filter_mode = filter_mode

        # Patch embedding without positional encoding (Conv2d stride == kernel_size)
        self.patch_embed = nn.Conv2d(2, self.d_model, kernel_size=(pf, pt), stride=(pf, pt))

        effective_dropout = 0.0 if filter_mode == "global_token" else dropout
        self.blocks = nn.ModuleList(
            [
                MixerEncoderBlock(
                    num_tokens=self.num_tokens,
                    d_model=self.d_model,
                    d_token_mix=int(d_token_mix),
                    d_channel_mix=int(d_channel_mix),
                    dropout=effective_dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(self.d_model, eps=1e-6)

        # Map each patch token -> (2, patch_re, NM) columns of W
        self.head = nn.Linear(self.d_model, 2 * self.patch_re * self.nm)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head.bias)

        self.global_token = nn.Parameter(torch.randn(1, 2, n_subcarriers, n_symbols) * 0.02)

    def _vec_to_2d_grid(self, h_init: torch.Tensor) -> torch.Tensor:
        """Convert complex (B, NM) column-major vector to real (B, 2, N, M) grid."""
        h_c = _to_complex_pilots(h_init)
        B = h_c.shape[0]
        grid = h_c.reshape(B, self.n_symbols, self.n_subcarriers).transpose(1, 2).contiguous()
        return torch.stack([grid.real.float(), grid.imag.float()], dim=1)

    def _tokens_to_filter(self, grid_2d: torch.Tensor) -> torch.Tensor:
        """Encode (B_enc, 2, N, M) -> complex filter W of shape (B_enc, NM, NM)."""
        B_enc = grid_2d.shape[0]
        # (B_enc, d_model, n_pf, n_pt) -> (B_enc, S, d_model)
        x = self.patch_embed(grid_2d)
        x = x.permute(0, 2, 3, 1).reshape(B_enc, self.num_tokens, self.d_model)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        # (B_enc, n_pf, n_pt, 2, pf, pt, NM) -> (B_enc, 2, N, M, NM) -> column-major (B_enc, NM, NM)
        pf, pt = self.patch_size
        y = self.head(x).reshape(B_enc, self.n_patches_f, self.n_patches_t, 2, pf, pt, self.nm)
        # Reorder to (B_enc, 2, n_pt, pt, n_pf, pf, NM) so (M, N) flattens to column-major NM
        y = y.permute(0, 3, 2, 5, 1, 4, 6).reshape(B_enc, 2, self.nm, self.nm)
        w_real = y[:, 0].transpose(-1, -2)  # (B_enc, NM_out, NM_in)
        w_imag = y[:, 1].transpose(-1, -2)
        return torch.complex(w_real.float(), w_imag.float())

    def generate_filter(self, h_init: torch.Tensor) -> torch.Tensor:
        if self.filter_mode == "global_token":
            return self._tokens_to_filter(self.global_token)
        return self._tokens_to_filter(self._vec_to_2d_grid(h_init))

    def forward(self, h_init: torch.Tensor) -> torch.Tensor:
        h_c = _to_complex_pilots(h_init)
        W = self.generate_filter(h_init)
        if W.shape[0] == 1:
            return h_c @ W[0].T
        return torch.bmm(W, h_c.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def export_linear_filter(self) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            if self.filter_mode != "global_token":
                raise ValueError("export_linear_filter() is only supported in 'global_token' mode.")
            return self._tokens_to_filter(self.global_token).squeeze(0).detach()
        finally:
            if was_training:
                self.train()

    @staticmethod
    def apply_linear_filter(W: torch.Tensor, h_init: torch.Tensor) -> torch.Tensor:
        return AMMSEModel.apply_linear_filter(W, h_init)


def slice_canonical_243(
    h_canon: torch.Tensor,
    pci: torch.Tensor,
    n_sc_out: int = 240,
    n_sc_canon: int = 243,
    n_sym: int = 3,
) -> torch.Tensor:
    """Slice ``(B, n_sc_canon * n_sym)`` canonical v=0-aligned grid back to ``(B, n_sc_out * n_sym)``.

    Canonical coordinate mapping: ``u = k + (3 - v)`` where ``v = pci % 4``, so PBCH DM-RS
    pilot index ``n`` (``k = 4*n + v``) always sits at canonical subcarrier ``u = 4*n + 3``.
    """
    B = h_canon.shape[0]
    dev = h_canon.device
    v = (pci.to(device=dev, dtype=torch.long) % 4)
    start = 3 - v  # (B,) in {0, 1, 2, 3}
    # Column-major vec_grid: idx = u + n_sc_canon * m
    grid = h_canon.reshape(B, n_sym, n_sc_canon).transpose(1, 2)  # (B, 243, 3)
    idx_u = start[:, None] + torch.arange(n_sc_out, device=dev, dtype=torch.long)[None, :]  # (B, 240)
    idx_u = idx_u.unsqueeze(-1).expand(B, n_sc_out, n_sym)
    sliced = torch.gather(grid, 1, idx_u)  # (B, 240, 3)
    return sliced.transpose(1, 2).contiguous().reshape(B, n_sc_out * n_sym)


def build_canonical_243_ls2d_matrix(
    n_sc_canon: int = 243,
    n_sym: int = 3,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build exact real LS+2D linear matrix ``M_ls2d in R^{(243*3) x 144}`` on canonical grid.

    Pilot placement matches ``u = 4*n + 3``:
      - sym 1 (m=0): cols 0..59 at u = 3, 7, ..., 239
      - sym 2 (m=1): left cols 60..71 at u = 3..47, right cols 72..83 at u = 195..239
      - sym 3 (m=2): cols 84..143 at u = 3, 7, ..., 239
    SSS hole union (u = 48..194) on sym 2 is filled with 0.5 * (sym1[u] + sym3[u]).
    """
    if n_sym != 3:
        raise ValueError(f"Expected n_sym=3 for PBCH symbols, got {n_sym}")
    W = torch.zeros((n_sc_canon * n_sym, 144), dtype=torch.float32, device=device)

    def _fill_1d_hold(row_offset: int, u_start: int, u_end: int, p_u: list[int], p_cols: list[int]) -> None:
        n_seg = len(p_u)
        for u in range(u_start, u_end):
            row = row_offset + u
            if u <= p_u[0]:
                W[row, p_cols[0]] = 1.0
            elif u >= p_u[-1]:
                W[row, p_cols[-1]] = 1.0
            else:
                for i in range(n_seg - 1):
                    u0, u1 = p_u[i], p_u[i + 1]
                    if u0 <= u <= u1:
                        alpha = float(u - u0) / float(u1 - u0)
                        W[row, p_cols[i]] = 1.0 - alpha
                        W[row, p_cols[i + 1]] = alpha
                        break

    p_full = [4 * n + 3 for n in range(60)]
    p_left = [4 * n + 3 for n in range(12)]
    p_right = [4 * n + 3 for n in range(48, 60)]

    # sym 1 (m=0)
    _fill_1d_hold(0, 0, n_sc_canon, p_full, list(range(0, 60)))
    # sym 3 (m=2)
    _fill_1d_hold(2 * n_sc_canon, 0, n_sc_canon, p_full, list(range(84, 144)))
    # sym 2 (m=1) left and right segments + temporal average across central gap u=48..194
    _fill_1d_hold(n_sc_canon, 0, 48, p_left, list(range(60, 72)))
    _fill_1d_hold(n_sc_canon, 195, n_sc_canon, p_right, list(range(72, 84)))
    for u in range(48, 195):
        W[n_sc_canon + u] = 0.5 * (W[u] + W[2 * n_sc_canon + u])

    return W


class Canonical243AMMSEWrapper(nn.Module):
    """Wraps AMMSEModel or PatchMixerAMMSE with canonical v=0 shift + 243x3 output slicing.

    Unifies all 4 PCI shifts (``v = PCI % 4``) into a single canonical pilot geometry
    ``u = 4*n + 3`` so fixed linear filters ``W in C^{729 x 144}`` operate identically
    across multi-PCI deployments without covariance splitting.
    """

    def __init__(
        self,
        core: AMMSEModel | PatchMixerAMMSE,
        rms_scale_equivariant: bool = False,
        n_sc_out: int = 240,
    ) -> None:
        super().__init__()
        if core.n_subcarriers != 243 or core.n_symbols != 3:
            raise ValueError(
                f"Expected core grid (243, 3), got ({core.n_subcarriers}, {core.n_symbols})"
            )
        self.core = core
        self.is_patch_mixer = isinstance(core, PatchMixerAMMSE)
        self.rms_scale_equivariant = bool(rms_scale_equivariant)
        self.n_sc_out = int(n_sc_out)
        self.n_sc_canon = core.n_subcarriers
        self.n_sym = core.n_symbols
        if self.is_patch_mixer:
            self.register_buffer("M_ls2d", build_canonical_243_ls2d_matrix(self.n_sc_canon, self.n_sym))
        else:
            self.register_buffer("M_ls2d", None)

    def _run_canonical(self, r_p: torch.Tensor) -> torch.Tensor:
        r_p_c = _to_complex_pilots(r_p)
        if self.is_patch_mixer:
            assert self.M_ls2d is not None
            h_init_243 = r_p_c @ self.M_ls2d.to(device=r_p_c.device, dtype=torch.complex64).T
            return self.core(h_init_243)
        return self.core(r_p_c)

    def forward(self, r_p: torch.Tensor, pci: torch.Tensor) -> torch.Tensor:
        r_p_c = _to_complex_pilots(r_p)
        if self.rms_scale_equivariant:
            rms = torch.sqrt(r_p_c.abs().square().mean(dim=1, keepdim=True) + 1e-12)
            r_p_in = r_p_c / rms
            h_canon = self._run_canonical(r_p_in) * rms
        else:
            h_canon = self._run_canonical(r_p_c)
        return slice_canonical_243(h_canon, pci, self.n_sc_out, self.n_sc_canon, self.n_sym)

    @torch.no_grad()
    def export_effective_filter(self) -> torch.Tensor:
        """Export single fixed complex64 linear filter ``W_eff in C^{729 x 144}``."""
        if self.core.filter_mode != "global_token":
            raise ValueError(
                f"export_effective_filter() requires filter_mode='global_token', got {self.core.filter_mode!r}"
            )
        if self.is_patch_mixer:
            assert isinstance(self.core, PatchMixerAMMSE) and self.M_ls2d is not None
            W_patch = self.core.export_linear_filter().to(torch.complex64)  # (729, 729)
            M_c = self.M_ls2d.to(device=W_patch.device, dtype=torch.complex64)  # (729, 144)
            return (W_patch @ M_c).detach()
        assert isinstance(self.core, AMMSEModel)
        return self.core.export_linear_filter().to(torch.complex64).detach()

    @staticmethod
    def apply_effective_filter(
        W_eff: torch.Tensor,
        r_p: torch.Tensor,
        pci: torch.Tensor,
        n_sc_out: int = 240,
        n_sc_canon: int = 243,
        n_sym: int = 3,
    ) -> torch.Tensor:
        """Apply exported ``W_eff in C^{729 x 144}`` and slice to ``(B, 720)``."""
        r_p_c = _to_complex_pilots(r_p)
        h_canon = r_p_c @ W_eff.to(device=r_p_c.device, dtype=torch.complex64).T
        return slice_canonical_243(h_canon, pci, n_sc_out, n_sc_canon, n_sym)


def estimate_ammse_flops(wrapper: Canonical243AMMSEWrapper) -> dict[str, int | float]:
    """Estimate exact real-valued inference FLOPs, params, and FP32 memory for A-MMSE wrappers."""
    if wrapper.core.filter_mode == "global_token":
        # Slicing rows of W_eff per PCI computes 720 complex outputs from 144 complex inputs
        n_out = wrapper.n_sc_out * wrapper.n_sym
        n_in = 144
        flops = 8 * n_out * n_in  # 829,440 FLOPs
        stored_floats = 2 * wrapper.n_sc_canon * wrapper.n_sym * n_in  # 209,952 real floats
        return {
            "total_flops": int(flops),
            "params": int(stored_floats),
            "fp32_mem_mb": round(stored_floats * 4.0 / (1024.0 * 1024.0), 4),
            "train_encoder_params": int(sum(p.numel() for p in wrapper.core.parameters())),
        }

    # Per-sample AMMSEModel: include encoder + decoder + bmm(W, r_p)
    assert isinstance(wrapper.core, AMMSEModel)
    core = wrapper.core
    S = 2 * core.num_pilots  # 288
    d1 = core.n_subcarriers  # 243
    d2 = core.nm             # 729
    d_ffn = core.d_ffn       # 576
    L1 = len(core.freq_encoder)
    L2 = len(core.temp_encoder)

    def _tr_block_flops(d: int) -> int:
        return (2 * S * 3 * d * d) + (4 * S * S * d) + (2 * S * d * d) + (4 * S * d * d_ffn)

    emb_flops = 2 * S * d1
    enc1_flops = L1 * _tr_block_flops(d1)
    proj_flops = 2 * S * d1 * d2
    enc2_flops = L2 * _tr_block_flops(d2)
    # TokenWiseResidualFC: 3 residual FC layers (d2 -> d2) per token + shortcut
    dec_flops = S * (2 * d2 * d2 * 3 + 2 * d2 * d2)
    matmul_flops = 8 * d2 * core.num_pilots
    total_flops = emb_flops + enc1_flops + proj_flops + enc2_flops + dec_flops + matmul_flops
    params = sum(p.numel() for p in core.parameters())
    return {
        "total_flops": int(total_flops),
        "params": int(params),
        "fp32_mem_mb": round(params * 4.0 / (1024.0 * 1024.0), 4),
        "train_encoder_params": int(params),
    }
