"""Paper-faithful MLP-Mixer for 5G NR SSB Channel Estimation.

Paper Reference:
    Ilya Tolstikhin, Neil Houlsby, Alexander Kolesnikov, Lucas Beyer,
    Xiaohua Zhai, Thomas Unterthiner, Jessica Yung, Andreas Steiner,
    Daniel Keysers, Jakob Uszkoreit, Mario Lucic, and Alexey Dosovitskiy,
    "MLP-Mixer: An all-MLP Architecture for Vision,"
    Advances in Neural Information Processing Systems (NeurIPS), 2021
    (Sec. 2 Eq. (1), Fig. 1, p. 3, and Table 1).

Architecture Details (faithful to Tolstikhin et al., NeurIPS 2021):
    - Non-overlapping per-patch linear projection (no positional embeddings,
      since token-mixing MLPs are inherently sensitive to token order, p. 3).
    - N isotropic Mixer blocks with Pre-LN, GELU, residual skip connections,
      token-mixing MLP across the patch axis (S -> D_S -> S, shared across C),
      and channel-mixing MLP across the hidden axis (C -> D_C -> C, shared
      across S).
    - Pre-head LayerNorm(C) followed by per-patch linear output projection and
      unpatchify to ``[B, 2, grid_freq, grid_time]``.
    - Default SSB configuration: ``patch_size=(12, 1)`` (S = 80 PRB-symbol
      tokens), ``num_layers=3``, ``d_model=64``, ``token_mlp_dim=128`` (> S),
      ``channel_mlp_dim=256`` (= 4 * C), ``dropout=0.0`` (166,152 params for
      ``in_channels=3``).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MixerBlock(nn.Module):
    """Pre-LN MLP-Mixer block (Tolstikhin et al., NeurIPS 2021 Sec. 2 Eq. 1)."""

    def __init__(
        self,
        num_patches: int,
        d_model: int,
        token_mlp_dim: int,
        channel_mlp_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_patches <= 0 or d_model <= 0 or token_mlp_dim <= 0 or channel_mlp_dim <= 0:
            raise ValueError("All MixerBlock dimensions must be positive.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.norm1 = nn.LayerNorm(d_model)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_patches, token_mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_mlp_dim, num_patches),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, channel_mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channel_mlp_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.token_mlp(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        x = x + y
        x = x + self.channel_mlp(self.norm2(x))
        return x


class MLPMixer(nn.Module):
    """Paper-faithful MLP-Mixer channel estimator for ``[B, in_channels, 240, 4]``."""

    def __init__(
        self,
        in_channels: int = 3,
        grid_freq: int = 240,
        grid_time: int = 4,
        patch_size: tuple[int, int] = (12, 1),
        d_model: int = 64,
        num_layers: int = 3,
        token_mlp_dim: int = 128,
        channel_mlp_dim: int = 256,
        dropout: float = 0.0,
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

        self.in_channels = int(in_channels)
        self.grid_freq = int(grid_freq)
        self.grid_time = int(grid_time)
        self.patch_f = patch_f
        self.patch_t = patch_t
        self.num_patches_f = self.grid_freq // patch_f
        self.num_patches_t = self.grid_time // patch_t
        self.num_patches = self.num_patches_f * self.num_patches_t
        self.out_grid_freq = self.grid_freq if out_grid_freq is None else int(out_grid_freq)
        self.out_grid_time = self.grid_time if out_grid_time is None else int(out_grid_time)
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
        self.out_patch_f = self.out_grid_freq // self.num_patches_f
        self.out_patch_t = self.out_grid_time // self.num_patches_t
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.token_mlp_dim = int(token_mlp_dim)
        self.channel_mlp_dim = int(channel_mlp_dim)
        self.dropout = float(dropout)

        patch_in_dim = self.in_channels * patch_f * patch_t
        patch_out_dim = 2 * self.out_patch_f * self.out_patch_t

        self.input_proj = nn.Linear(patch_in_dim, self.d_model)
        self.mixer_blocks = nn.ModuleList(
            [
                MixerBlock(
                    num_patches=self.num_patches,
                    d_model=self.d_model,
                    token_mlp_dim=self.token_mlp_dim,
                    channel_mlp_dim=self.channel_mlp_dim,
                    dropout=self.dropout,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.pre_head_norm = nn.LayerNorm(self.d_model)
        self.output_proj = nn.Linear(self.d_model, patch_out_dim)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Partition ``[B, C, F, T]`` -> ``[B, num_patches, C * p_f * p_t]``."""
        bsz, ch, _, _ = x.shape
        x = x.reshape(
            bsz, ch, self.num_patches_f, self.patch_f, self.num_patches_t, self.patch_t
        )
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.reshape(bsz, self.num_patches, ch * self.patch_f * self.patch_t)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        """Restore ``[B, num_patches, 2 * out_p_f * out_p_t]`` -> ``[B, 2, out_F, out_T]``."""
        bsz = tokens.shape[0]
        x = tokens.reshape(
            bsz,
            self.num_patches_f,
            self.num_patches_t,
            2,
            self.out_patch_f,
            self.out_patch_t,
        )
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.reshape(bsz, 2, self.out_grid_freq, self.out_grid_time)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        tokens = self.input_proj(self._patchify(x))
        for block in self.mixer_blocks:
            tokens = block(tokens)
        tokens = self.pre_head_norm(tokens)
        return self._unpatchify(self.output_proj(tokens))


__all__ = ["MLPMixer", "MixerBlock"]
