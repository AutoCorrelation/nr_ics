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
from typing import Any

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

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, N, d_k]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)  # [B, H, N, d_k]
        out = out.transpose(1, 2).reshape(bsz, seq_len, dim)
        proj_out = self.proj(out)
        if return_attn:
            return proj_out, attn
        return proj_out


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

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attn:
            attn_out, attn = self.attn(self.norm1(x), return_attn=True)
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
            return x, attn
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
        output_mode: ``"full"`` (predict all 960 REs) or ``"pbch_dmrs_576"``
            (mask output to the 576 3GPP TS 38.211 PBCH+DM-RS REs; when
            ``patch_size[1] == 4``, ``output_proj`` predicts only symbols 1..3).
        use_cls_token: If True, prepend a learnable ``[CLS]`` token without
            spatial positional embedding (Darcet et al., ICLR 2024 Sec. 2.2).
        num_registers: Number of learnable register tokens appended after
            patch tokens without spatial positional embedding.
        cls_aux_dim: If > 0 (requires ``use_cls_token=True``), adds an
            auxiliary linear head on the Layer-1 ``[CLS]`` representation.
        out_grid_freq: Optional output frequency dimension (defaults to ``grid_freq``;
            must be positive and divisible by ``grid_freq // patch_size[0]``).
        out_grid_time: Optional output time dimension (defaults to ``grid_time``;
            must be positive and divisible by ``grid_time // patch_size[1]``).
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
        output_mode: str = "full",
        use_cls_token: bool = False,
        num_registers: int = 0,
        cls_aux_dim: int = 0,
        out_grid_freq: int | None = None,
        out_grid_time: int | None = None,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        patch_f, patch_t = int(patch_size[0]), int(patch_size[1])
        if grid_freq <= 0 or grid_time <= 0 or patch_f <= 0 or patch_t <= 0:
            raise ValueError(
                f"grid ({grid_freq}, {grid_time}) and patch_size {patch_size} must be positive"
            )
        if grid_freq % patch_f != 0 or grid_time % patch_t != 0:
            raise ValueError(
                f"patch_size {patch_size} must divide grid ({grid_freq}, {grid_time})"
            )
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if output_mode not in ("full", "pbch_dmrs_576"):
            raise ValueError(
                f"output_mode must be 'full' or 'pbch_dmrs_576', got {output_mode!r}"
            )
        if num_registers < 0:
            raise ValueError(f"num_registers must be >= 0, got {num_registers}")
        if cls_aux_dim < 0:
            raise ValueError(f"cls_aux_dim must be >= 0, got {cls_aux_dim}")
        if cls_aux_dim > 0 and not use_cls_token:
            raise ValueError("cls_aux_dim > 0 requires use_cls_token=True")

        self.in_channels = in_channels
        self.grid_freq = grid_freq
        self.grid_time = grid_time
        self.patch_f = patch_f
        self.patch_t = patch_t
        self.num_patches_f = grid_freq // patch_f
        self.num_patches_t = grid_time // patch_t
        self.num_patches = self.num_patches_f * self.num_patches_t

        self.out_grid_freq = grid_freq if out_grid_freq is None else int(out_grid_freq)
        self.out_grid_time = grid_time if out_grid_time is None else int(out_grid_time)
        if self.out_grid_freq <= 0 or self.out_grid_time <= 0:
            raise ValueError(
                f"out_grid_freq and out_grid_time must be positive, "
                f"got ({self.out_grid_freq}, {self.out_grid_time})"
            )
        if (
            self.out_grid_freq % self.num_patches_f != 0
            or self.out_grid_time % self.num_patches_t != 0
        ):
            raise ValueError(
                f"(out_grid_freq, out_grid_time) ({self.out_grid_freq}, {self.out_grid_time}) "
                f"must be divisible by num_patches ({self.num_patches_f}, {self.num_patches_t})"
            )
        if output_mode == "pbch_dmrs_576" and (
            self.out_grid_freq != 240 or self.out_grid_time != 4
        ):
            raise ValueError(
                "output_mode='pbch_dmrs_576' requires out_grid (240, 4), "
                f"got ({self.out_grid_freq}, {self.out_grid_time})"
            )
        self.out_patch_f = self.out_grid_freq // self.num_patches_f
        self.out_patch_t = self.out_grid_time // self.num_patches_t

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.mlp_ratio = mlp_ratio
        self.use_channel_tokens = use_channel_tokens
        self.output_mode = output_mode
        self.use_cls_token = use_cls_token
        self.num_registers = num_registers
        self.cls_aux_dim = cls_aux_dim

        patch_in_dim = in_channels * patch_f * patch_t
        if output_mode == "pbch_dmrs_576" and self.out_patch_t == 4:
            patch_out_dim = 2 * self.out_patch_f * 3
        else:
            patch_out_dim = 2 * self.out_patch_f * self.out_patch_t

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

        # Optional [CLS] token and Layer-1 auxiliary head
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            if cls_aux_dim > 0:
                self.cls_aux_head = nn.Linear(d_model, cls_aux_dim)

        # Optional Register tokens (Darcet et al., ICLR 2024)
        if num_registers > 0:
            self.register_tokens = nn.Parameter(
                torch.zeros(1, num_registers, d_model)
            )
            nn.init.trunc_normal_(self.register_tokens, std=0.02)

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

        # Exact 3GPP TS 38.211 PBCH+DM-RS mask (576 active REs out of 960)
        if output_mode == "pbch_dmrs_576":
            pbch_mask = torch.zeros(1, 1, 240, 4, dtype=torch.float32)
            pbch_mask[:, :, :, 1] = 1.0
            pbch_mask[:, :, :, 3] = 1.0
            pbch_mask[:, :, :48, 2] = 1.0
            pbch_mask[:, :, 192:, 2] = 1.0
            if int(pbch_mask.sum().item()) != 576:
                raise RuntimeError("PBCH+DM-RS mask must contain exactly 576 active REs")
            self.register_buffer("pbch_dmrs_mask", pbch_mask)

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
        """Inverse patch embedding: [B, N_patches, out_dim] -> [B, 2, out_F, out_T]."""
        bsz = tokens.shape[0]
        if self.output_mode == "pbch_dmrs_576" and self.out_patch_t == 4:
            x = tokens.reshape(
                bsz, self.num_patches_f, self.num_patches_t, 2, self.out_patch_f, 3
            )
            x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
            h_123 = x.reshape(bsz, 2, self.out_grid_freq, 3)
            zeros_sym0 = torch.zeros(
                bsz, 2, self.out_grid_freq, 1, dtype=h_123.dtype, device=h_123.device
            )
            return torch.cat([zeros_sym0, h_123], dim=-1)

        x = tokens.reshape(
            bsz,
            self.num_patches_f,
            self.num_patches_t,
            2,
            self.out_patch_f,
            self.out_patch_t,
        )
        # [B, 2, N_f_p, out_p_f, N_t_p, out_p_t]
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.reshape(bsz, 2, self.out_grid_freq, self.out_grid_time)

    def _forward_impl(
        self,
        x: torch.Tensor,
        channel_params: torch.Tensor | None = None,
        collect_diagnostics: bool = False,
        compute_aux: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        list[torch.Tensor],
        list[torch.Tensor],
        dict[str, tuple[int, int] | None],
    ]:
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

        bsz = x.shape[0]
        patches = self._patchify(x)  # [B, N_patches, C * p_f * p_t]

        if self.use_channel_tokens:
            if channel_params is None:
                channel_params = torch.zeros(
                    bsz, 3, dtype=x.dtype, device=x.device
                )
            elif channel_params.ndim != 2 or channel_params.shape != (bsz, 3):
                raise ValueError(
                    f"channel_params must have shape [B, 3], got {tuple(channel_params.shape)}"
                )
            t_snr = self.snr_fc(channel_params[:, 0:1]).reshape(bsz, self.num_patches, 2)
            t_dop = self.doppler_fc(channel_params[:, 1:2]).reshape(bsz, self.num_patches, 2)
            t_del = self.delay_fc(channel_params[:, 2:3]).reshape(bsz, self.num_patches, 2)
            patches = torch.cat([patches, t_snr, t_dop, t_del], dim=-1)

        tokens = self.input_proj(patches) + self.pos_embed

        # Sequence order: [CLS (optional), patch_tokens + pos_embed, register_tokens (optional)]
        seq_parts = []
        if self.use_cls_token:
            seq_parts.append(self.cls_token.expand(bsz, -1, -1))
        seq_parts.append(tokens)
        if self.num_registers > 0:
            seq_parts.append(self.register_tokens.expand(bsz, -1, -1))
        if len(seq_parts) > 1:
            tokens = torch.cat(seq_parts, dim=1)

        cls_aux_pred: torch.Tensor | None = None
        attn_maps: list[torch.Tensor] = []
        layer_token_norms: list[torch.Tensor] = []

        for layer_idx, block in enumerate(self.encoder):
            if collect_diagnostics:
                tokens, attn = block(tokens, return_attn=True)
                attn_maps.append(attn)
                layer_token_norms.append(torch.linalg.vector_norm(tokens, ord=2, dim=-1))
            else:
                tokens = block(tokens)

            if compute_aux and layer_idx == 0 and self.use_cls_token and self.cls_aux_dim > 0:
                cls_aux_pred = self.cls_aux_head(tokens[:, 0, :])

        offset = 1 if self.use_cls_token else 0
        patch_tokens = tokens[:, offset : offset + self.num_patches, :]

        out_patches = self.output_proj(patch_tokens)
        h_est = self._unpatchify(out_patches)
        if self.output_mode == "pbch_dmrs_576":
            h_est = h_est * self.pbch_dmrs_mask.to(dtype=h_est.dtype)

        seq_len = tokens.shape[1]
        token_slices: dict[str, tuple[int, int] | None] = {
            "cls": (0, 1) if self.use_cls_token else None,
            "patches": (offset, offset + self.num_patches),
            "registers": (
                (offset + self.num_patches, seq_len)
                if self.num_registers > 0
                else None
            ),
        }
        return h_est, patch_tokens, cls_aux_pred, attn_maps, layer_token_norms, token_slices

    def forward_with_features(
        self,
        x: torch.Tensor,
        channel_params: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run CE-ViT forward pass and return both channel estimate and encoder tokens.

        Used as a non-invasive feature hook for Feature-Based Knowledge Distillation
        (FitNets, Romero et al. 2015; Gou et al., IJCV 2021 Sec. 2.2 Eq. 4).

        Returns:
            Tuple ``(h_est, patch_tokens)`` where ``h_est`` has shape
            ``[B, 2, out_grid_freq, out_grid_time]`` and ``patch_tokens`` is the final
            Transformer encoder patch output of shape ``[B, num_patches, d_model]``.
        """
        h_est, patch_tokens, _, _, _, _ = self._forward_impl(
            x, channel_params=channel_params, collect_diagnostics=False
        )
        return h_est, patch_tokens

    def forward_with_aux(
        self,
        x: torch.Tensor,
        channel_params: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run CE-ViT forward pass and return ``(h_est, cls_aux_pred)``."""
        h_est, _, cls_aux_pred, _, _, _ = self._forward_impl(
            x, channel_params=channel_params, collect_diagnostics=False, compute_aux=True
        )
        return h_est, cls_aux_pred

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
        channel_params: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run CE-ViT forward pass and return channel estimate plus attention/norm diagnostics."""
        (
            h_est,
            _,
            cls_aux_pred,
            attn_maps,
            layer_token_norms,
            token_slices,
        ) = self._forward_impl(
            x, channel_params=channel_params, collect_diagnostics=True, compute_aux=True
        )
        return {
            "h_est": h_est,
            "cls_aux_pred": cls_aux_pred,
            "attn_maps": attn_maps,
            "layer_token_norms": layer_token_norms,
            "final_token_norms": layer_token_norms[-1],
            "token_slices": token_slices,
        }

    def forward(
        self,
        x: torch.Tensor,
        channel_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_est, _, _, _, _, _ = self._forward_impl(
            x, channel_params=channel_params, collect_diagnostics=False
        )
        return h_est
