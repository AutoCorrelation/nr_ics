"""CE-ViT: Channel Estimator Based on Vision Transformer for OFDM Systems.

Paper Reference:
    Fangyu Liu, Jing Zhang, Peiwen Jiang, Chao-Kai Wen, and Shi Jin,
    "CE-ViT: A Robust Channel Estimator Based on Vision Transformer for
    OFDM Systems,"
    Proc. IEEE Global Communications Conference (GLOBECOM), pp. 4798-4803,
    Dec. 2023. DOI: 10.1109/GLOBECOM54140.2023.10436847.

Architecture & Hyperparameters Extracted from the Original PDF:
    - Section III-A (pp. 4799-4801), Section IV (p. 4801), Fig. 1 & Fig. 3
      (p. 4800), and Table I (p. 4803):
      1. Upsampling Module (Section III-A-1): Pre-upsamples LS pilot estimates
         via bilinear interpolation to full grid before Transformer encoder.
         In the paper (N_f=120, N_t=14), Re & Im are concatenated along time
         into R^{120 x 28}.
      2. Patch Embedding Module (Section III-A-2, Fig. 3): Partitions 2D
         time-frequency grid into non-overlapping patches so each patch
         captures both frequency and time variations. Paper patch size is
         10x4 on (120 x 28) -> (N_f*N_t/20) = 84 patches, each flattened to
         40 elements.
      3. Optional Token Module (Section III-A-3, Fig. 1): Three separate FC
         layers map scalar SNR (S), max Doppler shift (D_1), and delay spread
         (D_2) to R^{2 * num_patches}, reshaped to [num_patches, 2] each and
         concatenated along the feature dim (+6 dims). Section IV evaluates
         both token-conditioned CE-ViT (0.23M params) and token-free ViT
         (0.14M params, Table I).
      4. Transformer Encoder Module (Section III-A-4, Section IV, Table I):
         - Input FC projection: patch_dim (+ 6 if tokens) -> d_model = 128.
         - Learnable Positional Encoding: parameter of shape [1, num_patches, 128].
         - Pre-LN Transformer Encoder Block (depth = 1 in Fig. 1 & Table I,
           matching 0.14M params for ViT):
           * Sub-block 1: LayerNorm -> Multi-Head Self-Attention (N_head = 4,
             d_k = d_model / N_head = 32, internal QKV Linear 128->384,
             scaled dot-product attention Eq. 6) -> Residual add.
           * Sub-block 2: LayerNorm -> Feed-Forward Network (2 linear layers:
             128 -> 2*d_model=256 -> GELU -> 256 -> 128) -> Residual add.
         - Output FC projection: d_model=128 -> patch_out_dim (40 in paper).
         - Inverse Patch Embedding (Fig. 3): unflattens patches and splices
           back into the full [2, N_f, N_t] channel matrix.
      5. Training (Section III-B Eq. 8 & Section IV): MSE loss, Adam
         (lr=1e-3, 10x decay every 500 epochs), 1000 epochs, batch size 512,
         3GPP TDL-A (3.5 GHz, 15 kHz SCS, delay spread 25..300 ns, Doppler
         50..1000 Hz, SNR 0..25 dB).

Adaptation for 5G NR SSB Grid `[B, in_channels, 240, 4]` & Early Fusion:
    - Default `patch_size=(10, 2)` divides (240, 4) cleanly into 24 x 2 = 48
      patches. Each patch spans 10 subcarriers x 2 OFDM symbols, preserving
      the paper's core design that every patch captures joint time-frequency
      correlation, and producing an output patch dimension of 10 * 2 * 2 = 40
      (matching the paper's exact 40-dim output projection).
    - Dynamic `in_channels` (3, 6, 8) is absorbed cleanly by the input patch
      projection layer (`10 * 2 * in_channels -> d_model=128`), keeping the
      Transformer encoder capacity identical across single_ssb and multi_burst.
    - `use_channel_tokens=False` by default (blind inference without oracle
      SNR/Doppler/DelaySpread, matching the paper's ViT variant); setting
      `use_channel_tokens=True` enables the 3-FC Token Module via optional
      `channel_params` tensor `[B, 3]`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention (CE-ViT Section III-A-4, Eq. 6)."""

    def __init__(self, d_model: int = 128, num_heads: int = 4) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Internal FC mapping d_model -> 3 * d_model (Q, K, V)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, N, d_k]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)  # [B, H, N, d_k]
        out = out.transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.proj(out)


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer encoder block (CE-ViT Section III-A-4, Fig. 1).

    LayerNorm before every block, residual connection after every block,
    FFN hidden width = 2 * d_model with GELU activation.
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        hidden_dim = int(round(d_model * mlp_ratio))
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class CEViT(nn.Module):
    """Channel Estimator Vision Transformer (CE-ViT) from Liu et al. (GLOBECOM 2023).

    Args:
        in_channels: Input feature channels (default: 3; 6 or 8 for multi-burst).
        grid_freq: Subcarrier dimension (5G NR SSB = 240).
        grid_time: OFDM symbol dimension (5G NR SSB = 4).
        patch_size: `(patch_f, patch_t)` dividing `(grid_freq, grid_time)`.
            Default `(10, 2)` gives 48 patches with joint time-frequency
            context and exact paper output patch dim of `10 * 2 * 2 = 40`.
        d_model: Transformer embedding dimension (paper default: 128).
        num_heads: Number of attention heads (paper default: 4).
        num_layers: Number of Transformer encoder blocks (paper default: 1).
        mlp_ratio: FFN hidden expansion ratio (paper default: 2.0 -> 256).
        use_channel_tokens: If True, enables the 3-FC Token Module for
            [SNR, Doppler, DelaySpread] conditioning (Section III-A-3).
    """

    def __init__(
        self,
        in_channels: int = 3,
        grid_freq: int = 240,
        grid_time: int = 4,
        patch_size: tuple[int, int] = (10, 2),
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 1,
        mlp_ratio: float = 2.0,
        use_channel_tokens: bool = False,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        patch_f, patch_t = patch_size
        if grid_freq % patch_f != 0 or grid_time % patch_t != 0:
            raise ValueError(
                f"patch_size {patch_size} must divide grid ({grid_freq}, {grid_time})"
            )
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        self.in_channels = in_channels
        self.grid_freq = grid_freq
        self.grid_time = grid_time
        self.patch_f = patch_f
        self.patch_t = patch_t
        self.num_patches_f = grid_freq // patch_f
        self.num_patches_t = grid_time // patch_t
        self.num_patches = self.num_patches_f * self.num_patches_t
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.mlp_ratio = mlp_ratio
        self.use_channel_tokens = use_channel_tokens

        patch_in_dim = in_channels * patch_f * patch_t
        patch_out_dim = 2 * patch_f * patch_t

        # Optional Token Module (Section III-A-3: 3 FCs mapping scalar -> 2 * num_patches)
        token_dim = 0
        if use_channel_tokens:
            self.snr_fc = nn.Linear(1, 2 * self.num_patches)
            self.doppler_fc = nn.Linear(1, 2 * self.num_patches)
            self.delay_fc = nn.Linear(1, 2 * self.num_patches)
            token_dim = 6

        # Input FC projection to d_model (Section III-A-4)
        self.input_proj = nn.Linear(patch_in_dim + token_dim, d_model)

        # Learnable positional encoding (Section III-A-4)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, d_model)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Transformer Encoder stack
        self.encoder = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=d_model, num_heads=num_heads, mlp_ratio=mlp_ratio
                )
                for _ in range(num_layers)
            ]
        )

        # Output FC projection back to patch space (Section III-A-4)
        self.output_proj = nn.Linear(d_model, patch_out_dim)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Partition [B, C, F, T] -> [B, N_patches, C * patch_f * patch_t]."""
        bsz, ch, _, _ = x.shape
        x = x.reshape(
            bsz, ch, self.num_patches_f, self.patch_f, self.num_patches_t, self.patch_t
        )
        # [B, N_f_p, N_t_p, C, p_f, p_t]
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.reshape(bsz, self.num_patches, ch * self.patch_f * self.patch_t)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        """Inverse patch embedding: [B, N_patches, 2*p_f*p_t] -> [B, 2, F, T]."""
        bsz = tokens.shape[0]
        x = tokens.reshape(
            bsz, self.num_patches_f, self.num_patches_t, 2, self.patch_f, self.patch_t
        )
        # [B, 2, N_f_p, p_f, N_t_p, p_t]
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.reshape(bsz, 2, self.grid_freq, self.grid_time)

    def forward_with_features(
        self,
        x: torch.Tensor,
        channel_params: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run CE-ViT forward pass and return both channel estimate and encoder tokens.

        Used as a non-invasive feature hook for Feature-Based Knowledge Distillation
        (FitNets, Romero et al. 2015; Gou et al., IJCV 2021 Sec. 2.2 Eq. 4).

        Returns:
            Tuple ``(h_est, tokens)`` where ``h_est`` has shape
            ``[B, 2, grid_freq, grid_time]`` and ``tokens`` is the final
            Transformer encoder output of shape ``[B, num_patches, d_model]``
            (``[B, 48, 128]`` for default SSB configuration).
        """
        if (
            x.ndim != 4
            or x.shape[1] != self.in_channels
            or x.shape[2] != self.grid_freq
            or x.shape[3] != self.grid_time
        ):
            raise ValueError(
                f"Expected [B, {self.in_channels}, {self.grid_freq}, {self.grid_time}], "
                f"got {tuple(x.shape)}"
            )

        patches = self._patchify(x)  # [B, N_patches, C * p_f * p_t]

        if self.use_channel_tokens:
            if channel_params is None:
                channel_params = torch.zeros(
                    x.shape[0], 3, dtype=x.dtype, device=x.device
                )
            elif channel_params.ndim != 2 or channel_params.shape != (x.shape[0], 3):
                raise ValueError(
                    f"channel_params must have shape [B, 3], got {tuple(channel_params.shape)}"
                )
            bsz = x.shape[0]
            t_snr = self.snr_fc(channel_params[:, 0:1]).reshape(bsz, self.num_patches, 2)
            t_dop = self.doppler_fc(channel_params[:, 1:2]).reshape(bsz, self.num_patches, 2)
            t_del = self.delay_fc(channel_params[:, 2:3]).reshape(bsz, self.num_patches, 2)
            patches = torch.cat([patches, t_snr, t_dop, t_del], dim=-1)

        tokens = self.input_proj(patches) + self.pos_embed
        for block in self.encoder:
            tokens = block(tokens)

        out_patches = self.output_proj(tokens)
        h_est = self._unpatchify(out_patches)
        return h_est, tokens

    def forward(
        self,
        x: torch.Tensor,
        channel_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_est, _ = self.forward_with_features(x, channel_params=channel_params)
        return h_est
