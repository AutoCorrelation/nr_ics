"""GPU-native 5G NR SSB MLP-Mixer channel estimator.

Implements the isotropic all-MLP architecture strictly following:
Tolstikhin et al., "MLP-Mixer: An all-MLP Architecture for Vision", NeurIPS 2021,
Section 2, Figure 1, and Eq. (1).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from src.models.base import BaseSSBChannelEstimator, register_model

VALID_ACTIVATIONS: Tuple[str, ...] = ("gelu", "leaky_relu")


def _build_activation(activation: str, negative_slope: float = 0.125) -> nn.Module:
    """Build element-wise nonlinearity for MLP blocks."""
    if activation == "gelu":
        return nn.GELU()
    if activation == "leaky_relu":
        return nn.LeakyReLU(negative_slope=float(negative_slope))
    raise ValueError(
        f"activation must be one of {VALID_ACTIVATIONS}, got {activation!r}."
    )


class MLPBlock(nn.Module):
    """Two-layer MLP block from Tolstikhin et al. (NeurIPS 2021), Fig. 1 & Eq. (1)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        activation: str = "gelu",
        negative_slope: float = 0.125,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(int(in_dim), int(hidden_dim))
        self.act = _build_activation(activation, negative_slope=negative_slope)
        self.drop1 = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(hidden_dim), int(in_dim))
        self.drop2 = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ``fc1 -> act -> drop1 -> fc2 -> drop2`` along the last dimension."""
        x = self.drop1(self.act(self.fc1(x)))
        x = self.drop2(self.fc2(x))
        return x


class MixerBlock(nn.Module):
    """Single MLP-Mixer layer implementing Eq. (1) with Pre-LayerNorm and skip connections."""

    def __init__(
        self,
        num_tokens: int,
        hidden_dim: int,
        tokens_mlp_dim: int,
        channels_mlp_dim: int,
        activation: str = "gelu",
        negative_slope: float = 0.125,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(int(hidden_dim))
        self.token_mlp = MLPBlock(
            int(num_tokens),
            int(tokens_mlp_dim),
            activation=activation,
            negative_slope=negative_slope,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(int(hidden_dim))
        self.channel_mlp = MLPBlock(
            int(hidden_dim),
            int(channels_mlp_dim),
            activation=activation,
            negative_slope=negative_slope,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix across tokens (``S``) then across channels (``C``) for ``x`` of shape ``[N, S, C]``."""
        u = x + self.token_mlp(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        y = u + self.channel_mlp(self.norm2(u))
        return y


@register_model("mlp_mixer")
class MLPMixerSSBEstimator(BaseSSBChannelEstimator):
    """Ultra-lightweight MLP-Mixer channel estimator for 5G NR SSB grids ``[..., C, 240, 4]``."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 2,
        grid_shape: Tuple[int, int] = (240, 4),
        patch_size: Tuple[int, int] = (12, 1),
        num_layers: int = 4,
        hidden_dim: int = 64,
        tokens_mlp_dim: int = 64,
        channels_mlp_dim: int = 256,
        activation: str = "gelu",
        negative_slope: float = 0.125,
        dropout: float = 0.0,
        global_residual: bool = True,
    ) -> None:
        super().__init__(in_channels=in_channels, out_channels=out_channels)

        if len(grid_shape) != 2:
            raise ValueError(f"grid_shape must have length 2, got {grid_shape!r}.")
        if len(patch_size) != 2:
            raise ValueError(f"patch_size must have length 2, got {patch_size!r}.")

        grid_h, grid_w = int(grid_shape[0]), int(grid_shape[1])
        patch_f, patch_t = int(patch_size[0]), int(patch_size[1])

        if self.in_channels < 1 or self.out_channels < 1:
            raise ValueError(
                f"in_channels and out_channels must be >= 1, got {self.in_channels}, {self.out_channels}."
            )
        if grid_h < 1 or grid_w < 1:
            raise ValueError(f"grid_shape entries must be >= 1, got {(grid_h, grid_w)}.")
        if patch_f < 1 or patch_t < 1:
            raise ValueError(f"patch_size entries must be >= 1, got {(patch_f, patch_t)}.")
        if grid_h % patch_f != 0 or grid_w % patch_t != 0:
            raise ValueError(
                f"grid_shape {(grid_h, grid_w)} must be divisible by patch_size {(patch_f, patch_t)}."
            )
        if int(num_layers) < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        if int(hidden_dim) < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}.")
        if int(tokens_mlp_dim) < 1:
            raise ValueError(f"tokens_mlp_dim must be >= 1, got {tokens_mlp_dim}.")
        if int(channels_mlp_dim) < 1:
            raise ValueError(f"channels_mlp_dim must be >= 1, got {channels_mlp_dim}.")
        if activation not in VALID_ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {VALID_ACTIVATIONS}, got {activation!r}."
            )
        if bool(global_residual) and self.in_channels < self.out_channels:
            raise ValueError(
                f"global_residual=True requires in_channels >= out_channels, "
                f"got {self.in_channels} < {self.out_channels}."
            )

        self.grid_h = grid_h
        self.grid_w = grid_w
        self.grid_shape: Tuple[int, int] = (grid_h, grid_w)
        self.patch_f = patch_f
        self.patch_t = patch_t
        self.patch_size: Tuple[int, int] = (patch_f, patch_t)
        self.num_patches_f = grid_h // patch_f
        self.num_patches_t = grid_w // patch_t
        self.num_tokens = self.num_patches_f * self.num_patches_t

        self.num_layers = int(num_layers)
        self.hidden_dim = int(hidden_dim)
        self.tokens_mlp_dim = int(tokens_mlp_dim)
        self.channels_mlp_dim = int(channels_mlp_dim)
        self.activation = str(activation)
        self.negative_slope = float(negative_slope)
        self.dropout = float(dropout)
        self.global_residual = bool(global_residual)

        # No positional embeddings: token-mixing MLPs are inherently sensitive to token order
        # (Tolstikhin et al., NeurIPS 2021, Section 2, p. 3).
        self.patch_embed = nn.Conv2d(
            self.in_channels,
            self.hidden_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.blocks = nn.ModuleList(
            [
                MixerBlock(
                    num_tokens=self.num_tokens,
                    hidden_dim=self.hidden_dim,
                    tokens_mlp_dim=self.tokens_mlp_dim,
                    channels_mlp_dim=self.channels_mlp_dim,
                    activation=self.activation,
                    negative_slope=self.negative_slope,
                    dropout=self.dropout,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(self.hidden_dim)
        self.head = nn.Linear(
            self.hidden_dim,
            self.out_channels * self.patch_f * self.patch_t,
        )

    def forward(self, x: torch.Tensor, **meta: Any) -> torch.Tensor:
        """Estimate channel ``[..., out_channels, 240, 4]`` from ``[..., in_channels, 240, 4]``."""
        if x.ndim < 3 or tuple(x.shape[-3:]) != (self.in_channels, self.grid_h, self.grid_w):
            raise ValueError(
                f"Expected input with >= 3 dims and trailing shape "
                f"{(self.in_channels, self.grid_h, self.grid_w)}, got {tuple(x.shape)}."
            )

        lead_shape = x.shape[:-3]
        x_4d = x.reshape(-1, self.in_channels, self.grid_h, self.grid_w)
        n = x_4d.shape[0]

        tokens = self.patch_embed(x_4d).flatten(2).transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm_out(tokens)
        patches = self.head(tokens)

        delta = (
            patches.view(
                n,
                self.num_patches_f,
                self.num_patches_t,
                self.out_channels,
                self.patch_f,
                self.patch_t,
            )
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(n, self.out_channels, self.grid_h, self.grid_w)
        )

        if self.global_residual:
            out = x_4d[:, : self.out_channels, :, :] + delta
        else:
            out = delta

        return out.reshape(*lead_shape, self.out_channels, self.grid_h, self.grid_w)

    def config_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary of constructor hyperparameters."""
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "grid_shape": [self.grid_h, self.grid_w],
            "patch_size": [self.patch_f, self.patch_t],
            "num_layers": self.num_layers,
            "hidden_dim": self.hidden_dim,
            "tokens_mlp_dim": self.tokens_mlp_dim,
            "channels_mlp_dim": self.channels_mlp_dim,
            "activation": self.activation,
            "negative_slope": self.negative_slope,
            "dropout": self.dropout,
            "global_residual": self.global_residual,
        }


__all__ = [
    "MLPMixerSSBEstimator",
    "MixerBlock",
    "MLPBlock",
    "VALID_ACTIVATIONS",
]
