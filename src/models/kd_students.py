"""Lightweight Pure-DNN Student Models for Knowledge Distillation (KD).

Paper Grounding:
    - Jianping Gou, Baosheng Yu, Stephen J. Maybank, and Dacheng Tao,
      "Knowledge Distillation: A Survey," International Journal of Computer
      Vision (IJCV), 2021 (arXiv:2006.05525v7, local PDF:
      ``docs/Knowledge Distillation A Survey.pdf``):
      * Sec. 2.1 Eq. (1): Response-Based KD for regression.
      * Sec. 2.2 Eq. (4) & Table 1: Feature-Based KD (FitNets, Romero et al.
        2015) using a linear regressor ``Phi_s`` projecting student hidden
        representations to teacher feature space.
      * Sec. 3.1 Fig. 8: Offline Distillation (frozen pre-trained CE-ViT
        Teacher -> train lightweight DNN Student).
      * Sec. 5.3 Table 4 & Fig. 12: Cross-Modal / Privileged-Information KD
        (398 RE Teacher -> 144 RE Student).
    - Hao Ye, Geoffrey Ye Li, and Biing-Hwang Juang, "Power of Deep Learning
      for Channel Estimation and Signal Detection in OFDM Systems," IEEE WCL,
      vol. 7, no. 1, pp. 114-117, Feb. 2018 (baseline inspiration for
      ``CompactYeDNNStudent``).
    - Ilya Tolstikhin, Neil Houlsby, Alexander Kolesnikov, Lucas Beyer,
      Xiaohua Zhai, Thomas Unterthiner, Jessica Yung, Andreas Steiner,
      Daniel Keysers, Jakob Uszkoreit, Mario Lucic, and Alexey Dosovitskiy,
      "MLP-Mixer: An all-MLP Architecture for Vision," NeurIPS 2021, Sec. 2
      Eq. (1) & p. 3 (token-mixing and channel-mixing architecture and optional
      omission of explicit positional embeddings in ``PatchMixerDNNStudent``).

All Student models share the unified Early Fusion I/O contract:
    Input:  ``[B, in_channels, 240, 4]`` (default ``in_channels=3``:
            ch0=Re, ch1=Im, ch2=binary pilot mask).
    Output: ``[B, 2, 240, 4]`` (ch0=Re(H_est), ch1=Im(H_est)).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class _ResMLPBlock(nn.Module):
    """Pre-LN Residual MLP block: LayerNorm -> Linear -> GELU -> Linear + residual."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class FlatResMLPStudent(nn.Module):
    """Pilot-only Residual MLP Student model for 5G NR SSB channel estimation.

    Extracts ONLY the ``num_pilots`` pilot ``(Re, Im)`` values where the binary
    pilot mask ``x[:, 2] > 0.5`` (yielding ``2 * num_pilots`` features: 796 for
    398 RE or 288 for 144 RE), concatenated with a 4-dim one-hot ``v_shift =
    PCI mod 4`` indicator automatically inferred from ``x[:, 2, :4, 1]`` (since
    3GPP TS 38.211 PBCH DM-RS on SSB symbol 1 always starts at subcarrier
    ``v in {0, 1, 2, 3}``).

    Also accepts direct flat 2D inputs ``[B, 2 * num_pilots]`` by padding 4
    zeros for ``v_shift``.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_pilots: int = 398,
        hidden_dim: int = 256,
        bottleneck_dim: int = 128,
        num_res_blocks: int = 2,
        grid_freq: int = 240,
        grid_time: int = 4,
    ) -> None:
        super().__init__()
        if in_channels < 3:
            raise ValueError(
                f"FlatResMLPStudent requires in_channels >= 3 (Re, Im, Mask), got {in_channels}"
            )
        if num_pilots <= 0:
            raise ValueError(f"num_pilots must be positive, got {num_pilots}")
        if hidden_dim <= 0 or bottleneck_dim <= 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) and bottleneck_dim ({bottleneck_dim}) must be positive"
            )
        if num_res_blocks < 0:
            raise ValueError(f"num_res_blocks must be >= 0, got {num_res_blocks}")

        self.in_channels = in_channels
        self.num_pilots = num_pilots
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.num_res_blocks = num_res_blocks
        self.grid_freq = grid_freq
        self.grid_time = grid_time

        in_dim = 2 * num_pilots + 4
        out_dim = 2 * grid_freq * grid_time

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.input_act = nn.GELU()
        self.res_blocks = nn.ModuleList(
            [_ResMLPBlock(hidden_dim) for _ in range(num_res_blocks)]
        )
        self.bottleneck_proj = nn.Linear(hidden_dim, bottleneck_dim)
        self.bottleneck_act = nn.GELU()
        self.output_proj = nn.Linear(bottleneck_dim, out_dim)

    def _extract_pilot_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract ``[B, 2 * num_pilots + 4]`` from 4D grid or 2D flat tensor."""
        if x.ndim == 2:
            expected_flat = 2 * self.num_pilots
            if x.shape[1] != expected_flat:
                raise ValueError(
                    f"Expected 2D flat input [B, {expected_flat}], got {tuple(x.shape)}"
                )
            v_shift = torch.zeros(x.shape[0], 4, dtype=x.dtype, device=x.device)
            return torch.cat([x, v_shift], dim=1)

        if (
            x.ndim != 4
            or x.shape[1] != self.in_channels
            or x.shape[2] != self.grid_freq
            or x.shape[3] != self.grid_time
        ):
            raise ValueError(
                f"Expected [B, {self.in_channels}, {self.grid_freq}, {self.grid_time}] "
                f"or [B, {2 * self.num_pilots}], got {tuple(x.shape)}"
            )

        bsz = x.shape[0]
        mask = x[:, 2] > 0.5  # [B, F, T]
        counts = mask.sum(dim=(1, 2))
        if not torch.all(counts == self.num_pilots):
            raise ValueError(
                f"Expected exactly {self.num_pilots} active pilot REs per sample "
                f"in channel 2 mask, got counts={counts.tolist()}"
            )

        re_pilots = x[:, 0][mask].reshape(bsz, self.num_pilots)
        im_pilots = x[:, 1][mask].reshape(bsz, self.num_pilots)
        # 3GPP TS 38.211: PBCH DM-RS on SSB symbol l=1 starts at k = v = PCI mod 4
        v_shift = (x[:, 2, :4, 1] > 0.5).to(dtype=x.dtype)
        return torch.cat([re_pilots, im_pilots, v_shift], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self._extract_pilot_features(x)
        h = self.input_act(self.input_proj(feat))
        for block in self.res_blocks:
            h = block(h)
        h = self.bottleneck_act(self.bottleneck_proj(h))
        out = self.output_proj(h)
        return out.reshape(x.shape[0], 2, self.grid_freq, self.grid_time)


class _MixerBlock(nn.Module):
    """Pure-Linear MLP-Mixer block (token-mixing MLP + channel-mixing MLP, no attention)."""

    def __init__(
        self,
        num_patches: int,
        d_model: int,
        token_mlp_dim: int,
        channel_mlp_dim: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_patches, token_mlp_dim),
            nn.GELU(),
            nn.Linear(token_mlp_dim, num_patches),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, channel_mlp_dim),
            nn.GELU(),
            nn.Linear(channel_mlp_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Token mixing across the patch axis (dim 1)
        y = self.norm1(x).transpose(1, 2)  # [B, d_model, N_patches]
        y = self.token_mlp(y).transpose(1, 2)  # [B, N_patches, d_model]
        x = x + y
        # Channel mixing across the feature axis (dim 2)
        x = x + self.channel_mlp(self.norm2(x))
        return x


class PatchMixerDNNStudent(nn.Module):
    """Pure-Linear MLP-Mixer DNN Student aligned 1:1 with CE-ViT's 48 patches.

    Based on Ilya Tolstikhin et al., "MLP-Mixer: An all-MLP Architecture for
    Vision," NeurIPS 2021, Sec. 2 Eq. (1). Contains NO self-attention layers.
    Includes a FitNets feature projection head ``self.feature_proj:
    Linear(d_model, teacher_dim)`` mapping student patch tokens ``[B, 48, 64]``
    to CE-ViT teacher token space ``[B, 48, 128]`` for Feature-Based KD
    (Gou et al., IJCV 2021 Sec. 2.2 Eq. 4 & Table 1).

    Args:
        use_pos_embed: When ``True`` (default), adds a learnable positional
            embedding ``[1, num_patches, d_model]`` (``60,968`` params for
            default SSB settings), preserving exact ``state_dict`` compatibility
            with ``run_03`` and ``run_04_ep300`` checkpoints. When ``False``
            (faithful to Tolstikhin et al., NeurIPS 2021 Sec. 2 p. 3, since
            token-mixing MLPs are inherently sensitive to patch order), sets
            ``self.pos_embed = None`` (``57,896`` params).
    """

    def __init__(
        self,
        in_channels: int = 3,
        grid_freq: int = 240,
        grid_time: int = 4,
        patch_size: tuple[int, int] = (10, 2),
        d_model: int = 64,
        num_layers: int = 2,
        token_mlp_dim: int = 48,
        channel_mlp_dim: int = 128,
        teacher_dim: int = 128,
        use_pos_embed: bool = True,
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
        self.num_layers = num_layers
        self.token_mlp_dim = token_mlp_dim
        self.channel_mlp_dim = channel_mlp_dim
        self.teacher_dim = teacher_dim
        self.use_pos_embed = bool(use_pos_embed)

        patch_in_dim = in_channels * patch_f * patch_t
        patch_out_dim = 2 * patch_f * patch_t

        self.input_proj = nn.Linear(patch_in_dim, d_model)
        if self.use_pos_embed:
            self.pos_embed: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, self.num_patches, d_model)
            )
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.register_parameter("pos_embed", None)

        self.mixer_blocks = nn.ModuleList(
            [
                _MixerBlock(
                    num_patches=self.num_patches,
                    d_model=d_model,
                    token_mlp_dim=token_mlp_dim,
                    channel_mlp_dim=channel_mlp_dim,
                )
                for _ in range(num_layers)
            ]
        )

        self.output_proj = nn.Linear(d_model, patch_out_dim)
        # FitNets regressor Phi_s mapping student tokens [B, 48, d_model] -> [B, 48, teacher_dim]
        self.feature_proj = nn.Linear(d_model, teacher_dim)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Partition [B, C, F, T] -> [B, N_patches, C * p_f * p_t] (1:1 with CEViT)."""
        bsz, ch, _, _ = x.shape
        x = x.reshape(
            bsz, ch, self.num_patches_f, self.patch_f, self.num_patches_t, self.patch_t
        )
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.reshape(bsz, self.num_patches, ch * self.patch_f * self.patch_t)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        """Inverse patch embedding: [B, N_patches, 2*p_f*p_t] -> [B, 2, F, T]."""
        bsz = tokens.shape[0]
        x = tokens.reshape(
            bsz, self.num_patches_f, self.num_patches_t, 2, self.patch_f, self.patch_t
        )
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.reshape(bsz, 2, self.grid_freq, self.grid_time)

    def _encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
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
        patches = self._patchify(x)
        tokens = self.input_proj(patches)
        if self.pos_embed is not None:
            tokens = tokens + self.pos_embed
        for block in self.mixer_blocks:
            tokens = block(tokens)
        return tokens

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(h_est, projected_tokens)`` for Response + Feature KD.

        Returns:
            ``h_est`` of shape ``[B, 2, grid_freq, grid_time]`` and
            ``self.feature_proj(tokens)`` of shape ``[B, num_patches, teacher_dim]``.
        """
        tokens = self._encode_tokens(x)
        h_est = self._unpatchify(self.output_proj(tokens))
        proj_features = self.feature_proj(tokens)
        return h_est, proj_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self._encode_tokens(x)
        return self._unpatchify(self.output_proj(tokens))


class CompactYeDNNStudent(nn.Module):
    """Compact grid-flatten MLP Student inspired by Ye et al. (IEEE WCL 2018).

    Flattens ``[B, in_channels, 240, 4]`` (2880 features for ``in_channels=3``)
    through ``Linear(2880, 256) -> ReLU -> Linear(256, 128) -> ReLU ->
    Linear(128, 1920)`` and reshapes to ``[B, 2, 240, 4]``.
    """

    def __init__(
        self,
        in_channels: int = 3,
        hidden_dims: Sequence[int] = (256, 128),
        grid_freq: int = 240,
        grid_time: int = 4,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if len(hidden_dims) == 0 or any(h <= 0 for h in hidden_dims):
            raise ValueError(
                f"hidden_dims must be non-empty positive ints, got {hidden_dims}"
            )

        self.in_channels = in_channels
        self.hidden_dims = tuple(hidden_dims)
        self.grid_freq = grid_freq
        self.grid_time = grid_time
        self.in_features = in_channels * grid_freq * grid_time
        self.out_features = 2 * grid_freq * grid_time

        layers: list[nn.Module] = []
        prev_dim = self.in_features
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU(inplace=True))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, self.out_features))
        self.mlp = nn.Sequential(*layers)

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
        flat = x.reshape(x.shape[0], -1)
        out = self.mlp(flat)
        return out.reshape(x.shape[0], 2, self.grid_freq, self.grid_time)
