"""Stage B Lightweight Separable Gap-Aware Conv-Mixer (ConvSepSSBNet / SPSepMixer).

Implements the Stage B refinement network specified in
``docs/LIGHTWEIGHT_SP_DL_CE_DESIGN_KO.md`` (Sections 5 & 6) for 5G NR SSB
144-RE PBCH DM-RS channel estimation on the canonical 48-RB / 576-RE layout.

Architecture highlights:
    - Non-overlapping RB patch stem (``12 x 1``) mapping ``[B, C_in, 576, 1]``
      to 48 active PBCH RB tokens ``[B, 48, d_model]`` plus learnable
      positional embedding ``pos_embed``.
    - Optional Blind SP-FiLM modulator ``sp_mlp`` mapping 4-dim standardized
      Blind SP features ``z_sp`` to per-layer ``(gamma_l, beta_l)`` with
      zero-initialized final linear layer for exact identity initialization.
    - ``L`` ``ConvSepSSBBlock`` layers:
        1. Scatter 48 active RB tokens to the physical ``[B, d, 20, 3]`` RB
           grid (preserving the 12-RB central SSS/guard gap at ``[4:16, 1]``),
           apply ``(5, 3)`` depthwise conv + GELU + ``gap_mask`` (in
           ``"zero_gap"`` mode) + ``(5, 1)`` dilated ``(3, 1)`` depthwise conv,
           then gather back to 48 active tokens + residual skip.
        2. Pre-LN Squeeze-and-Excitation (48-token GAP -> bottleneck -> sigmoid),
           optional FiLM modulation ``u * (1 + gamma) + beta``, and 2x
           inverted-bottleneck channel MLP + residual skip.
    - Optional v2 upgrades (default disabled for 100% v1 checkpoint compatibility):
      ``global_token_rank > 0`` adds a low-rank 48-RB global token-MLP branch
      in parallel with local separable 2D spatial mixing, and
      ``use_shrink_gate=True`` adds a per-RB real scalar Blind-SNR shrinkage
      gate on ``H_DFT`` from the shared ``sp_mlp`` hidden trunk.
    - Uses ONLY ``nn.Conv2d`` and ``nn.Linear`` (zero ``nn.Conv1d``) so
      ``src.eval.metrics.profile_model_complexity()`` captures 100% of NN MACs.
"""

from __future__ import annotations

import torch
import torch.nn as nn

PBCH_NUM_RE = 576
NUM_ACTIVE_RBS = 48
RB_SUBCARRIERS = 12
SSB_NUM_RBS = 20
PBCH_NUM_SYMBOLS = 3
GAP_RB_START = 4
GAP_RB_END = 16


class ConvSepSSBBlock(nn.Module):
    """Separable 2D RB-grid spatial mixer + SE + optional FiLM + Channel-MLP block."""

    def __init__(
        self,
        d_model: int,
        mlp_ratio: float = 2.0,
        se_reduction: int = 4,
        gap_mode: str = "zero_gap",
        se_bias: bool = True,
        global_token_rank: int = 0,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if se_reduction <= 0:
            raise ValueError(f"se_reduction must be positive, got {se_reduction}")
        if mlp_ratio <= 0.0:
            raise ValueError(f"mlp_ratio must be positive, got {mlp_ratio}")
        if gap_mode not in ("zero_gap", "bridge_gap"):
            raise ValueError(
                f"gap_mode must be 'zero_gap' or 'bridge_gap', got {gap_mode!r}"
            )
        if global_token_rank < 0:
            raise ValueError(
                f"global_token_rank must be non-negative, got {global_token_rank}"
            )

        self.d_model = int(d_model)
        self.mlp_ratio = float(mlp_ratio)
        self.se_reduction = int(se_reduction)
        self.gap_mode = gap_mode
        self.se_bias = bool(se_bias)
        self.global_token_rank = int(global_token_rank)

        gap_mask = torch.ones(1, 1, SSB_NUM_RBS, PBCH_NUM_SYMBOLS, dtype=torch.float32)
        gap_mask[:, :, GAP_RB_START:GAP_RB_END, 1] = 0.0
        self.register_buffer("gap_mask", gap_mask)

        # Sub-block 1: Separable 2D time-frequency + dilated frequency spatial mixing
        self.norm1 = nn.LayerNorm(self.d_model)
        self.dwconv_tf = nn.Conv2d(
            self.d_model,
            self.d_model,
            kernel_size=(5, 3),
            padding=(2, 1),
            groups=self.d_model,
            bias=True,
        )
        self.act_spatial = nn.GELU()
        self.dwconv_dil = nn.Conv2d(
            self.d_model,
            self.d_model,
            kernel_size=(5, 1),
            dilation=(3, 1),
            padding=(6, 0),
            groups=self.d_model,
            bias=True,
        )
        if self.global_token_rank > 0:
            self.global_token_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(NUM_ACTIVE_RBS, self.global_token_rank, bias=True),
                nn.GELU(),
                nn.Linear(self.global_token_rank, NUM_ACTIVE_RBS, bias=True),
            )
        else:
            self.global_token_mlp = None

        # Sub-block 2: SE + optional FiLM + Channel-MLP
        self.norm2 = nn.LayerNorm(self.d_model)
        d_se = max(1, self.d_model // self.se_reduction)
        self.se = nn.Sequential(
            nn.Linear(self.d_model, d_se, bias=self.se_bias),
            nn.GELU(),
            nn.Linear(d_se, self.d_model, bias=self.se_bias),
            nn.Sigmoid(),
        )
        hidden_dim = int(round(self.d_model * self.mlp_ratio))
        if hidden_dim <= 0:
            raise ValueError(f"channel_mlp hidden_dim must be positive, got {hidden_dim}")
        self.channel_mlp = nn.Sequential(
            nn.Linear(self.d_model, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, self.d_model, bias=True),
        )

    def _scatter_to_grid(self, tokens: torch.Tensor) -> torch.Tensor:
        """Map 48 active RB tokens ``[B, 48, d]`` onto ``[B, d, 20, 3]`` RB grid."""
        bsz = tokens.shape[0]
        tokens_t = tokens.transpose(1, 2)  # [B, d, 48]
        col0 = tokens_t[:, :, 0:20]
        col2 = tokens_t[:, :, 28:48]
        if self.gap_mode == "bridge_gap":
            mid = 0.5 * (
                col0[:, :, GAP_RB_START:GAP_RB_END] + col2[:, :, GAP_RB_START:GAP_RB_END]
            )
        else:
            mid = tokens_t.new_zeros(bsz, self.d_model, GAP_RB_END - GAP_RB_START)
        col1 = torch.cat([tokens_t[:, :, 20:24], mid, tokens_t[:, :, 24:28]], dim=2)
        return torch.stack([col0, col1, col2], dim=-1)

    @staticmethod
    def _gather_from_grid(grid: torch.Tensor) -> torch.Tensor:
        """Gather 48 active RB tokens ``[B, 48, d]`` from ``[B, d, 20, 3]`` RB grid."""
        gathered = torch.cat(
            [
                grid[:, :, 0:20, 0],
                grid[:, :, 0:4, 1],
                grid[:, :, 16:20, 1],
                grid[:, :, 0:20, 2],
            ],
            dim=2,
        )
        return gathered.transpose(1, 2).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply separable 2D RB spatial mix and SE/FiLM/Channel-MLP refinement."""
        if (gamma is None) != (beta is None):
            raise ValueError("gamma and beta must both be provided or both be None")

        # Sub-block 1: Spatial mixing on [B, d, 20, 3] (+ optional low-rank global 48-RB MLP)
        h_norm = self.norm1(x)
        g = self._scatter_to_grid(h_norm)
        g = self.act_spatial(self.dwconv_tf(g))
        if self.gap_mode == "zero_gap":
            g = g * self.gap_mask
        g = self.dwconv_dil(g)
        local_out = self._gather_from_grid(g)
        if self.global_token_mlp is not None:
            global_out = self.global_token_mlp(h_norm.transpose(1, 2)).transpose(1, 2)
            x = x + local_out + global_out
        else:
            x = x + local_out

        # Sub-block 2: SE + optional Blind SP-FiLM + Channel-MLP on [B, 48, d]
        u = self.norm2(x)
        u_bar = u.mean(dim=1)
        u = u * self.se(u_bar).unsqueeze(1)
        if gamma is not None and beta is not None:
            u = u * (1.0 + gamma) + beta
        x = x + self.channel_mlp(u)
        return x


class ConvSepSSBNet(nn.Module):
    """Ultra-lightweight Stage B ConvSepSSBNet / SPSepMixer channel estimator."""

    def __init__(
        self,
        in_channels: int = 5,
        d_model: int = 40,
        num_layers: int = 2,
        mlp_ratio: float = 2.0,
        se_reduction: int = 4,
        use_sp_film: bool = True,
        sp_dim: int = 4,
        sp_hidden: int = 16,
        gap_mode: str = "zero_gap",
        se_bias: bool = True,
        residual_skip: bool = True,
        global_token_rank: int = 0,
        use_shrink_gate: bool = False,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if sp_dim <= 0 or sp_hidden <= 0:
            raise ValueError("sp_dim and sp_hidden must be positive")
        if residual_skip and in_channels < 2:
            raise ValueError(
                f"residual_skip=True requires in_channels >= 2, got {in_channels}"
            )
        if global_token_rank < 0:
            raise ValueError(
                f"global_token_rank must be non-negative, got {global_token_rank}"
            )
        if use_shrink_gate and not use_sp_film:
            raise ValueError("use_shrink_gate=True requires use_sp_film=True")
        if use_shrink_gate and not residual_skip:
            raise ValueError("use_shrink_gate=True requires residual_skip=True")

        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.mlp_ratio = float(mlp_ratio)
        self.se_reduction = int(se_reduction)
        self.use_sp_film = bool(use_sp_film)
        self.sp_dim = int(sp_dim)
        self.sp_hidden = int(sp_hidden)
        self.gap_mode = gap_mode
        self.se_bias = bool(se_bias)
        self.residual_skip = bool(residual_skip)
        self.global_token_rank = int(global_token_rank)
        self.use_shrink_gate = bool(use_shrink_gate)

        self.input_proj = nn.Linear(RB_SUBCARRIERS * self.in_channels, self.d_model, bias=True)
        self.pos_embed = nn.Parameter(torch.zeros(1, NUM_ACTIVE_RBS, self.d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        if self.use_sp_film:
            self.sp_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(self.sp_dim, self.sp_hidden, bias=True),
                nn.GELU(),
                nn.Linear(self.sp_hidden, 2 * self.d_model * self.num_layers, bias=True),
            )
            # Zero-initialize final layer so FiLM starts at exact identity (1 + 0) * u + 0
            nn.init.zeros_(self.sp_mlp[-1].weight)
            nn.init.zeros_(self.sp_mlp[-1].bias)
        else:
            self.sp_mlp = None

        if self.use_shrink_gate:
            self.shrink_gate_head: nn.Linear | None = nn.Linear(
                self.sp_hidden, NUM_ACTIVE_RBS, bias=True
            )
            # Zero weight + bias +1.5 -> sigmoid(1.5) ~ 0.8176 initial open real shrinkage gate
            nn.init.zeros_(self.shrink_gate_head.weight)
            nn.init.constant_(self.shrink_gate_head.bias, 1.5)
        else:
            self.shrink_gate_head = None

        self.blocks = nn.ModuleList(
            [
                ConvSepSSBBlock(
                    d_model=self.d_model,
                    mlp_ratio=self.mlp_ratio,
                    se_reduction=self.se_reduction,
                    gap_mode=self.gap_mode,
                    se_bias=self.se_bias,
                    global_token_rank=self.global_token_rank,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.pre_head_norm = nn.LayerNorm(self.d_model)
        self.output_proj = nn.Linear(self.d_model, 2 * RB_SUBCARRIERS, bias=True)

    def _patchify(self, x_sp: torch.Tensor) -> torch.Tensor:
        """Patchify ``[B, C_in, 576, 1]`` into ``[B, 48, 12 * C_in]``."""
        bsz = x_sp.shape[0]
        x = x_sp.squeeze(-1).reshape(bsz, self.in_channels, NUM_ACTIVE_RBS, RB_SUBCARRIERS)
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.reshape(bsz, NUM_ACTIVE_RBS, RB_SUBCARRIERS * self.in_channels)

    @staticmethod
    def _unpatchify(tokens: torch.Tensor) -> torch.Tensor:
        """Unpatchify ``[B, 48, 24]`` back into ``[B, 2, 576, 1]``."""
        bsz = tokens.shape[0]
        x = tokens.reshape(bsz, NUM_ACTIVE_RBS, 2, RB_SUBCARRIERS)
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.reshape(bsz, 2, PBCH_NUM_RE, 1)

    def forward(
        self,
        x_sp: torch.Tensor,
        z_sp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict aligned 576-RE channel tensor ``[B, 2, 576, 1]``."""
        if x_sp.ndim != 4 or x_sp.shape[1:] != (self.in_channels, PBCH_NUM_RE, 1):
            raise ValueError(
                f"Expected x_sp shape [B, {self.in_channels}, {PBCH_NUM_RE}, 1], "
                f"got {tuple(x_sp.shape)}"
            )

        bsz = x_sp.shape[0]
        tokens = self.input_proj(self._patchify(x_sp)) + self.pos_embed

        film_params: torch.Tensor | None = None
        g_576: torch.Tensor | None = None
        if self.use_sp_film:
            if z_sp is None:
                raise ValueError("z_sp must be provided when use_sp_film=True")
            if z_sp.ndim != 2 or z_sp.shape != (bsz, self.sp_dim):
                raise ValueError(
                    f"Expected z_sp shape ({bsz}, {self.sp_dim}), got {tuple(z_sp.shape)}"
                )
            assert self.sp_mlp is not None
            if self.use_shrink_gate:
                assert self.shrink_gate_head is not None
                sp_h = self.sp_mlp[1](self.sp_mlp[0](z_sp))
                film_params = self.sp_mlp[2](sp_h).reshape(
                    bsz, self.num_layers, 2, self.d_model
                )
                g_rb = torch.sigmoid(self.shrink_gate_head(sp_h))
                g_576 = g_rb.unsqueeze(1).unsqueeze(-1).repeat_interleave(RB_SUBCARRIERS, dim=2)
            else:
                film_params = self.sp_mlp(z_sp).reshape(
                    bsz, self.num_layers, 2, self.d_model
                )

        for idx, block in enumerate(self.blocks):
            if film_params is not None:
                gamma = film_params[:, idx, 0, :].unsqueeze(1)
                beta = film_params[:, idx, 1, :].unsqueeze(1)
            else:
                gamma = None
                beta = None
            tokens = block(tokens, gamma=gamma, beta=beta)

        delta_h = self._unpatchify(self.output_proj(self.pre_head_norm(tokens)))
        if self.residual_skip:
            if g_576 is not None:
                return g_576 * x_sp[:, 0:2] + delta_h
            return x_sp[:, 0:2] + delta_h
        return delta_h


SPSepMixer = ConvSepSSBNet

__all__ = ["ConvSepSSBBlock", "ConvSepSSBNet", "SPSepMixer"]
