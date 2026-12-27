"""Reusable ultra-lightweight complex MLP-Mixer models for low-SNR 5G NR SSB channel estimation."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from src.models.mixers import (
    ComplexLinearTokens,
    apply_activation,
    build_phase_rotator,
    estimate_coarse_sto_cfo_with_confidence,
    make_activation,
)
from src.standard.ssb import vec_grid


class ComplexLiteMixerBlock(nn.Module):
    """Lightweight Complex Token-Mixing + optional freq 1D DWConv + Channel-Mixing block."""

    def __init__(
        self,
        num_tokens: int = 20,
        d_model: int = 64,
        d_token_mix: int = 32,
        d_channel_mix: int = 128,
        use_freq_dwconv: bool = True,
        act: Literal["gelu", "leaky_relu"] = "leaky_relu",
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for ComplexLiteMixerBlock, got {d_model}")
        self.d_half = d_model // 2
        self.act = act
        self.negative_slope = float(negative_slope)

        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.ctok1 = ComplexLinearTokens(num_tokens, d_token_mix)
        self.ctok2 = ComplexLinearTokens(d_token_mix, num_tokens)

        self.use_freq_dwconv = bool(use_freq_dwconv)
        if self.use_freq_dwconv:
            self.dwconv: nn.Module | None = nn.Conv1d(
                d_model, d_model, kernel_size=3, padding=1, groups=d_model
            )
        else:
            self.dwconv = None

        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, d_channel_mix),
            make_activation(act, negative_slope),
            nn.Linear(d_channel_mix, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, C)
        B, S, C = x.shape
        y = self.norm1(x).transpose(1, 2).reshape(B, self.d_half, 2, S)
        y = apply_activation(self.ctok1(y), self.act, self.negative_slope)
        y = self.ctok2(y).reshape(B, C, S).transpose(1, 2)
        x = x + y

        if self.dwconv is not None:
            x = x + self.dwconv(x.transpose(1, 2)).transpose(1, 2)

        x = x + self.channel_mlp(self.norm2(x))
        return x


class Complex12x3LiteGated(nn.Module):
    """Ultra-lightweight 12x3 Time-in-Channel Complex MLP-Mixer with confidence-gated SO(2) derotation.

    Designed for low-SNR (-6..-2 dB MIB waterfall) 5G NR SSB PBCH DM-RS estimation:
      - Exact RMS scale-equivariance: h_hat = rms * f_theta(base_grid / rms, r_p / rms)
      - Learnable confidence gate g = sigmoid(alpha * conf + beta) suppresses noisy STO/CFO
        derotation at very low SNR while retaining SO(2) equivariance at higher SNR / OOD sync errors
      - Binary symbol-2 SSS-hole mask (never scaled by RMS) + learnable RB positional embedding
      - Complex 2x2 block token-mixing + 1D frequency depthwise conv for RB-boundary continuity
    """

    def __init__(
        self,
        n_sc: int = 240,
        n_sym: int = 3,
        d_model: int = 64,
        d_token_mix: int = 32,
        d_channel_mix: int = 128,
        num_layers: int = 2,
        use_sss_mask: bool = True,
        use_rb_pos_emb: bool = True,
        use_freq_dwconv: bool = True,
        use_gated_phase_derot: bool = True,
        act: Literal["gelu", "leaky_relu"] = "leaky_relu",
        negative_slope: float = 0.2,
        rms_scale_equivariant: bool = True,
    ) -> None:
        super().__init__()
        if n_sc % 12 != 0:
            raise ValueError(f"n_sc must be divisible by 12, got {n_sc}")

        self.n_sc = int(n_sc)
        self.n_sym = int(n_sym)
        self.nm = self.n_sc * self.n_sym
        self.pf = 12
        self.pt = self.n_sym
        self.num_tokens = self.n_sc // self.pf
        self.patch_re = self.pf * self.pt
        self.d_model = int(d_model)
        self.d_token_mix = int(d_token_mix)
        self.d_channel_mix = int(d_channel_mix)
        self.num_layers = int(num_layers)
        self.use_sss_mask = bool(use_sss_mask)
        self.use_rb_pos_emb = bool(use_rb_pos_emb)
        self.use_freq_dwconv = bool(use_freq_dwconv)
        self.use_gated_phase_derot = bool(use_gated_phase_derot)
        self.act = act
        self.negative_slope = float(negative_slope)
        self.rms_scale_equivariant = bool(rms_scale_equivariant)

        if self.use_gated_phase_derot:
            # Conservative initialization so low-SNR correlation suppresses noisy derotation
            self.gate_alpha_f = nn.Parameter(torch.tensor(8.0))
            self.gate_beta_f = nn.Parameter(torch.tensor(-3.0))
            self.gate_alpha_t = nn.Parameter(torch.tensor(8.0))
            self.gate_beta_t = nn.Parameter(torch.tensor(-3.0))

        # Static SSB symbol-2 pilot availability mask: (1, 1, 240, 3)
        # Sym 1 & 3 have pilots across all 20 RBs; sym 2 has SSS hole on k in [48, 191]
        mask = torch.ones((1, 1, self.n_sc, self.n_sym), dtype=torch.float32)
        if self.n_sc == 240 and self.n_sym == 3:
            mask[:, :, 48:192, 1] = 0.0
        self.register_buffer("sss_mask", mask, persistent=False)

        in_ch = 3 if self.use_sss_mask else 2
        self.patch_embed = nn.Conv2d(
            in_ch, self.d_model, kernel_size=(self.pf, self.pt), stride=(self.pf, self.pt)
        )

        if self.use_rb_pos_emb:
            self.rb_pos_emb: nn.Parameter | None = nn.Parameter(
                torch.randn(1, self.num_tokens, self.d_model) * 0.02
            )
        else:
            self.rb_pos_emb = None

        self.blocks = nn.ModuleList(
            [
                ComplexLiteMixerBlock(
                    num_tokens=self.num_tokens,
                    d_model=self.d_model,
                    d_token_mix=self.d_token_mix,
                    d_channel_mix=self.d_channel_mix,
                    use_freq_dwconv=self.use_freq_dwconv,
                    act=self.act,
                    negative_slope=self.negative_slope,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norm = nn.LayerNorm(self.d_model, eps=1e-6)
        self.head = nn.Linear(self.d_model, 2 * self.patch_re)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def _compute_gates(
        self, r_p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wf, wt, cf, ct = estimate_coarse_sto_cfo_with_confidence(r_p.to(torch.complex64))
        gf = torch.sigmoid(self.gate_alpha_f * cf + self.gate_beta_f)
        gt = torch.sigmoid(self.gate_alpha_t * ct + self.gate_beta_t)
        return wf, wt, cf, ct, gf, gt

    @torch.no_grad()
    def compute_gate_stats(self, r_p: torch.Tensor) -> dict[str, float]:
        """Return mean confidence and gate activations for diagnostics."""
        if not self.use_gated_phase_derot:
            return {"mean_gf": 0.0, "mean_gt": 0.0, "mean_cf": 0.0, "mean_ct": 0.0}
        _, _, cf, ct, gf, gt = self._compute_gates(r_p)
        return {
            "mean_gf": float(gf.mean().item()),
            "mean_gt": float(gt.mean().item()),
            "mean_cf": float(cf.mean().item()),
            "mean_ct": float(ct.mean().item()),
        }

    def _run_backbone(self, grid_c: torch.Tensor) -> torch.Tensor:
        """Map complex (B, n_sc, n_sym) grid to residual delta (B, 2, n_sc, n_sym)."""
        B = grid_c.shape[0]
        ri = torch.stack([grid_c.real.float(), grid_c.imag.float()], dim=1)
        if self.use_sss_mask:
            x_in = torch.cat([ri, self.sss_mask.to(ri.dtype).expand(B, -1, -1, -1)], dim=1)
        else:
            x_in = ri

        x = self.patch_embed(x_in).squeeze(-1).transpose(1, 2)  # (B, 20, d_model)
        if self.rb_pos_emb is not None:
            x = x + self.rb_pos_emb
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        y = self.head(x).reshape(B, self.num_tokens, 2, self.pf, self.pt)
        return y.permute(0, 2, 1, 3, 4).reshape(B, 2, self.n_sc, self.n_sym)

    def forward(self, base_grid: torch.Tensor, r_p: torch.Tensor) -> torch.Tensor:
        """Predict vectorized complex channel (B, n_sc * n_sym) in column-major order."""
        grid_c = base_grid.to(torch.complex64)
        rp_c = r_p.to(torch.complex64)

        rms: torch.Tensor | None = None
        if self.rms_scale_equivariant:
            rms = torch.sqrt(rp_c.abs().square().mean(dim=1) + 1e-12).to(torch.float32)
            inv_rms = 1.0 / rms
            rp_c = rp_c * inv_rms[:, None]
            grid_c = grid_c * inv_rms[:, None, None]

        if self.use_gated_phase_derot:
            wf, wt, _, _, gf, gt = self._compute_gates(rp_c)
            wf_eff = gf * wf
            wt_eff = gt * wt
            rot_in = build_phase_rotator(
                wf_eff, wt_eff, sign=-1.0, n_sc=self.n_sc, n_sym=self.n_sym
            )
            base_d = grid_c * rot_in
            delta = self._run_backbone(base_d)
            h_d = base_d + torch.complex(delta[:, 0].float(), delta[:, 1].float())
            rot_out = build_phase_rotator(
                wf_eff, wt_eff, sign=+1.0, n_sc=self.n_sc, n_sym=self.n_sym
            )
            h_pred = h_d * rot_out
        else:
            delta = self._run_backbone(grid_c)
            h_pred = grid_c + torch.complex(delta[:, 0].float(), delta[:, 1].float())

        h_out = vec_grid(h_pred)
        if rms is not None:
            h_out = h_out * rms[:, None]
        return h_out


def estimate_lightweight_model_flops(model: Complex12x3LiteGated) -> int:
    """Estimate exact per-SSB real FLOPs (1 MAC = 2 FLOPs) for Complex12x3LiteGated.

    Consistent with ``scripts/run_axis_redesign_ablation.py::compute_12x3_flops``,
    adding 18,000 real FLOPs when confidence-gated SO(2) derotation/rerotation is enabled.
    """
    S = model.num_tokens
    D = model.d_model
    d_tok = model.d_token_mix
    d_ch = model.d_channel_mix
    L = model.num_layers
    in_ch = 3 if model.use_sss_mask else 2
    k_re = model.patch_re

    act_cost = 1 if model.act == "leaky_relu" else 8
    embed = S * (2 * (in_ch * k_re) * D)
    pos = (S * D) if model.use_rb_pos_emb else 0

    c_c = D // 2
    token_mlp = c_c * 4 * (2 * S * d_tok + 2 * d_tok * S)
    act_tok = act_cost * D * d_tok
    dwconv = (S * D * (2 * 3 + 1)) if model.use_freq_dwconv else 0
    channel_mlp = S * (2 * D * d_ch + 2 * d_ch * D)
    ln_res_act = 2 * (5 * S * D) + act_tok + (act_cost * S * d_ch) + 2 * (S * D)
    blocks = L * (token_mlp + dwconv + channel_mlp + ln_res_act)

    norm_head = 5 * S * D + S * (2 * D * (2 * k_re))
    res_out = 2 * model.nm
    derot_flops = 18_000 if model.use_gated_phase_derot else 0
    return int(embed + pos + blocks + norm_head + res_out + derot_flops)


__all__ = [
    "Complex12x3LiteGated",
    "ComplexLiteMixerBlock",
    "estimate_lightweight_model_flops",
]
