"""Mathematically principled 2D OFDM Mixing Architectures & Input Representations for 5G NR SSB.

Implements per-sample neural channel estimators operating on 5G NR SSB PBCH grids (240 SC x 3 sym):
- Input builders: LS2D, LS2D+Mask, Sparse+Mask, Confidence-Gated Phase-Derotated
- Mixing architectures:
  A. PatchMixer-12x1 (baseline)
  B. PatchMixer-12x3 + Pos/Mask (Time-in-Channel)
  C. Axial-3Way-Mixer (Freq / Pos-Gated Time / Channel)
  D. Complex-Token-Mixer-12x3 (SO(2) Complex Token-Mixing W_r + j W_i)
  E. Overlap-Complex-Mixer-12x3 (RB-boundary-aware overlapping stem/head + Complex Token-Mixing)
  F. Spectral-Delay-Mixer-12x3 (Delay-domain FFT complex dynamic gating + Time-in-Channel)
  G. PhaseEquivariant-Hybrid-Mixer (Confidence-gated STO/CFO derotation + Overlap + Complex/Delay Mixing)
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.standard.ssb import SSBGridSpec, unvec_grid, vec_grid


# ---------------------------------------------------------------------------
# Phase estimation & rotation helpers (SO(2) equivariance for STO / CFO)
# ---------------------------------------------------------------------------


def estimate_coarse_sto_cfo_with_confidence(
    r_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form ML-style coarse frequency/time phase slope + normalized correlation confidence.

    Args:
        r_p: Complex de-rotated PBCH DM-RS pilots of shape (B, 144).

    Returns:
        omega_f: (B,) rad/subcarrier
        omega_t: (B,) rad/symbol
        conf_f: (B,) in [0, 1], normalized lag-4 frequency correlation magnitude
        conf_t: (B,) in [0, 1], normalized lag-2 temporal correlation magnitude
    """
    s0 = r_p[:, :60]       # sym 1, 60 pilots, spacing 4 SC
    s1_l = r_p[:, 60:72]   # sym 2 left, 12 pilots
    s1_r = r_p[:, 72:84]   # sym 2 right, 12 pilots
    s2 = r_p[:, 84:144]    # sym 3, 60 pilots

    corr_f = (
        (s0[:, 1:] * s0[:, :-1].conj()).sum(dim=1)
        + (s1_l[:, 1:] * s1_l[:, :-1].conj()).sum(dim=1)
        + (s1_r[:, 1:] * s1_r[:, :-1].conj()).sum(dim=1)
        + (s2[:, 1:] * s2[:, :-1].conj()).sum(dim=1)
    )
    pow_f = (
        (s0[:, 1:].abs().square() + s0[:, :-1].abs().square()).sum(dim=1)
        + (s1_l[:, 1:].abs().square() + s1_l[:, :-1].abs().square()).sum(dim=1)
        + (s1_r[:, 1:].abs().square() + s1_r[:, :-1].abs().square()).sum(dim=1)
        + (s2[:, 1:].abs().square() + s2[:, :-1].abs().square()).sum(dim=1)
    ) * 0.5 + 1e-8
    omega_f = torch.angle(corr_f) / 4.0
    conf_f = (corr_f.abs() / pow_f).clamp(0.0, 1.0)

    corr_t2 = (s2 * s0.conj()).sum(dim=1)
    pow_t2 = (s2.abs().square() + s0.abs().square()).sum(dim=1) * 0.5 + 1e-8
    omega_t = torch.angle(corr_t2) / 2.0
    conf_t = (corr_t2.abs() / pow_t2).clamp(0.0, 1.0)
    return omega_f, omega_t, conf_f, conf_t


def build_phase_rotator(
    omega_f: torch.Tensor,
    omega_t: torch.Tensor,
    sign: float = -1.0,
    n_sc: int = 240,
    n_sym: int = 3,
) -> torch.Tensor:
    """Build complex rotator exp(j * sign * (omega_f*(k-k0) + omega_t*(l-l0))) of shape (B, N, M)."""
    dev = omega_f.device
    k = torch.arange(n_sc, device=dev, dtype=torch.float32) - (n_sc - 1) / 2.0
    l = torch.arange(n_sym, device=dev, dtype=torch.float32) - (n_sym - 1) / 2.0
    phase = sign * (omega_f[:, None, None] * k[None, :, None] + omega_t[:, None, None] * l[None, None, :])
    return torch.polar(torch.ones_like(phase), phase).to(torch.complex64)


# ---------------------------------------------------------------------------
# Input feature builder (LS2D, LS2D+Mask, Sparse+Mask)
# ---------------------------------------------------------------------------


class SSBInputBuilder:
    """Precomputes per-PCI pilot & SSS-hole masks and builds 2D input tensors (B, C_in, 240, 3)."""

    def __init__(self, device: torch.device, n_sc: int = 240, n_sym: int = 3) -> None:
        self.device = device
        self.n_sc = n_sc
        self.n_sym = n_sym

        # Precompute (4, N, M) pilot masks and flat indices for v = PCI % 4
        pilot_masks = torch.zeros((4, n_sc, n_sym), dtype=torch.float32, device=device)
        pilot_flat_idx = []
        for v in range(4):
            spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=device)
            p_idx = spec.pilot_flat_indices.to(device)
            pilot_flat_idx.append(p_idx)
            flat = torch.zeros(n_sc * n_sym, dtype=torch.float32, device=device)
            flat[p_idx] = 1.0
            pilot_masks[v] = unvec_grid(flat, n_sc, n_sym)

        self.pilot_masks = pilot_masks  # (4, 240, 3)
        self.pilot_flat_idx = torch.stack(pilot_flat_idx, dim=0)  # (4, 144)

        # SSS hole mask: symbol 2 (m_rel=1), k in [48, 191]
        sss_mask = torch.zeros((1, n_sc, n_sym), dtype=torch.float32, device=device)
        sss_mask[0, 48:192, 1] = 1.0
        self.sss_mask = sss_mask  # (1, 240, 3)

    def build_sparse_grid(self, r_p: torch.Tensor, pci: torch.Tensor) -> torch.Tensor:
        """Scatter raw pilots r_p (B, 144) into zero-filled complex grid (B, 240, 3)."""
        B = r_p.shape[0]
        v = (pci % 4).long()
        idx = self.pilot_flat_idx[v]  # (B, 144)
        flat = torch.zeros((B, self.n_sc * self.n_sym), dtype=torch.complex64, device=r_p.device)
        flat.scatter_(1, idx, r_p.to(torch.complex64))
        return unvec_grid(flat, self.n_sc, self.n_sym)

    def build(
        self,
        mode: Literal["ls2d", "ls2d_mask", "sparse_mask"],
        h_init_vec: torch.Tensor,
        r_p: torch.Tensor,
        pci: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x_in: (B, C_in, 240, 3) float32, base_grid: (B, 240, 3) complex64)."""
        B = h_init_vec.shape[0]
        h_init_2d = unvec_grid(h_init_vec.to(torch.complex64), self.n_sc, self.n_sym)
        if mode == "ls2d":
            x_in = torch.stack([h_init_2d.real, h_init_2d.imag], dim=1)
            return x_in, h_init_2d

        v = (pci % 4).long()
        m_p = self.pilot_masks[v].unsqueeze(1)  # (B, 1, 240, 3)
        m_s = self.sss_mask.unsqueeze(0).expand(B, -1, -1, -1)  # (B, 1, 240, 3)

        if mode == "ls2d_mask":
            x_in = torch.cat([h_init_2d.real.unsqueeze(1), h_init_2d.imag.unsqueeze(1), m_p, m_s], dim=1)
            return x_in, h_init_2d

        if mode == "sparse_mask":
            h_sp = self.build_sparse_grid(r_p, pci)
            x_in = torch.cat([h_sp.real.unsqueeze(1), h_sp.imag.unsqueeze(1), m_p, m_s], dim=1)
            return x_in, h_init_2d

        raise ValueError(f"Unknown input mode: {mode!r}")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Activation helper & RMS scale-equivariance helper
# ---------------------------------------------------------------------------


def make_activation(
    act: Literal["gelu", "leaky_relu"] = "gelu",
    negative_slope: float = 0.2,
) -> nn.Module:
    """Create activation module ('gelu' or 'leaky_relu' with configurable negative_slope)."""
    if act == "gelu":
        return nn.GELU()
    if act == "leaky_relu":
        return nn.LeakyReLU(negative_slope=float(negative_slope), inplace=False)
    raise ValueError(f"Unsupported activation {act!r}; expected 'gelu' or 'leaky_relu'")


def apply_activation(
    x: torch.Tensor,
    act: Literal["gelu", "leaky_relu"] = "gelu",
    negative_slope: float = 0.2,
) -> torch.Tensor:
    if act == "gelu":
        return F.gelu(x)
    if act == "leaky_relu":
        return F.leaky_relu(x, negative_slope=float(negative_slope))
    raise ValueError(f"Unsupported activation {act!r}; expected 'gelu' or 'leaky_relu'")


# ---------------------------------------------------------------------------
# Building blocks: Real Mixer, Complex Token-Mixer, Axial 3-Way, Spectral Delay
# ---------------------------------------------------------------------------


class RealMixerBlock(nn.Module):
    """Standard MLP-Mixer block: Real Token-Mixing + Channel-Mixing."""

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        d_token_mix: int,
        d_channel_mix: int,
        act: Literal["gelu", "leaky_relu"] = "gelu",
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, d_token_mix),
            make_activation(act, negative_slope),
            nn.Linear(d_token_mix, num_tokens),
        )
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, d_channel_mix),
            make_activation(act, negative_slope),
            nn.Linear(d_channel_mix, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.token_mlp(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.channel_mlp(self.norm2(x))
        return x


class ComplexLinearTokens(nn.Module):
    """Complex-valued linear mixing along the token axis S for paired (Re, Im) channels (C/2, 2).

    Computes:
      y_r = W_r x_r - W_i x_i
      y_i = W_i x_r + W_r x_i
    directly enabling SO(2) phase rotations (causal delay tau_p >= 0, STO, CFO) in 1 layer.
    """

    def __init__(self, in_tokens: int, out_tokens: int) -> None:
        super().__init__()
        self.w_r = nn.Linear(in_tokens, out_tokens, bias=True)
        self.w_i = nn.Linear(in_tokens, out_tokens, bias=True)
        nn.init.normal_(self.w_i.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_i.bias)

    def forward(self, x_ri: torch.Tensor) -> torch.Tensor:
        # x_ri: (B, C_half, 2, S_in)
        xr, xi = x_ri[:, :, 0, :], x_ri[:, :, 1, :]
        yr = self.w_r(xr) - self.w_i(xi)
        yi = self.w_i(xr) + self.w_r(xi)
        return torch.stack([yr, yi], dim=2)  # (B, C_half, 2, S_out)


class ComplexTokenMixerBlock(nn.Module):
    """Complex Token-Mixing (W_r + j W_i) + Real Channel-Mixing."""

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        d_token_mix: int,
        d_channel_mix: int,
        act: Literal["gelu", "leaky_relu"] = "gelu",
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for ComplexTokenMixerBlock, got {d_model}")
        self.d_half = d_model // 2
        self.act = act
        self.negative_slope = float(negative_slope)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.ctok1 = ComplexLinearTokens(num_tokens, d_token_mix)
        self.ctok2 = ComplexLinearTokens(d_token_mix, num_tokens)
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
        x = x + self.channel_mlp(self.norm2(x))
        return x


class Axial3WayBlock(nn.Module):
    """Axial 3-Way Mixer on (B, F=20, T=3, C): Freq-Mix -> Pos-Gated Time-Mix -> Channel-Mix."""

    def __init__(
        self,
        n_f: int,
        n_t: int,
        d_model: int,
        d_f_mix: int,
        d_channel_mix: int,
        act: Literal["gelu", "leaky_relu"] = "gelu",
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.norm_f = nn.LayerNorm(d_model, eps=1e-6)
        self.freq_mlp = nn.Sequential(
            nn.Linear(n_f, d_f_mix),
            make_activation(act, negative_slope),
            nn.Linear(d_f_mix, n_f),
        )
        # Position-aware Time-Mix: separate 3x3 mixing weights gated by RB position (handles SSS hole)
        self.norm_t = nn.LayerNorm(d_model, eps=1e-6)
        self.time_w_outer = nn.Linear(n_t, n_t)
        self.time_w_inner = nn.Linear(n_t, n_t)
        self.rb_gate = nn.Parameter(torch.zeros(1, n_f, 1, 1))

        self.norm_c = nn.LayerNorm(d_model, eps=1e-6)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, d_channel_mix),
            make_activation(act, negative_slope),
            nn.Linear(d_channel_mix, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, T, C)
        # 1. Freq-Mix along F
        yf = self.norm_f(x).permute(0, 2, 3, 1)  # (B, T, C, F)
        yf = self.freq_mlp(yf).permute(0, 3, 1, 2)
        x = x + yf
        # 2. Position-gated Time-Mix along T
        yt = self.norm_t(x).permute(0, 1, 3, 2)  # (B, F, C, T)
        g = torch.sigmoid(self.rb_gate)  # (1, F, 1, 1)
        yt_out = (1.0 - g) * self.time_w_outer(yt) + g * self.time_w_inner(yt)
        x = x + yt_out.permute(0, 1, 3, 2)
        # 3. Channel-Mix along C
        x = x + self.channel_mlp(self.norm_c(x))
        return x


class SpectralDelayMixerBlock(nn.Module):
    """Delay-Domain (1D Complex FFT) Dynamic Spectral Mixing + Real Channel-Mixing.

    Exploits the Hermitian Toeplitz structure of R_f: in the Delay (FFT) domain,
    stationary frequency filtering is diagonal, and input-dependent complex gating
    adapts per-frame to variable STO / delay profiles.
    """

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        d_channel_mix: int,
        act: Literal["gelu", "leaky_relu"] = "gelu",
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even, got {d_model}")
        self.d_half = d_model // 2
        self.num_tokens = num_tokens
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)

        # Static complex delay-domain filter weights: (num_tokens, d_half) complex
        self.delay_w_r = nn.Parameter(torch.ones(1, num_tokens, self.d_half) * 0.1)
        self.delay_w_i = nn.Parameter(torch.zeros(1, num_tokens, self.d_half))

        # Dynamic per-frame delay-profile gate: maps global delay power -> per-delay modulation
        self.dyn_gate = nn.Sequential(
            nn.Linear(num_tokens, num_tokens * 2),
            make_activation(act, negative_slope),
            nn.Linear(num_tokens * 2, num_tokens * 2),  # real & imag modulation
        )
        nn.init.zeros_(self.dyn_gate[-1].weight)
        nn.init.zeros_(self.dyn_gate[-1].bias)

        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, d_channel_mix),
            make_activation(act, negative_slope),
            nn.Linear(d_channel_mix, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, C)
        B, S, C = x.shape
        y = self.norm1(x).reshape(B, S, self.d_half, 2)
        yc = torch.complex(y[..., 0].float(), y[..., 1].float())  # (B, S, C/2)

        # Transform to Delay domain along frequency tokens S
        yd = torch.fft.fft(yc, dim=1, norm="ortho")  # (B, S, C/2)

        # Input-dependent dynamic delay gate from delay power profile
        delay_pow = yd.abs().mean(dim=2)  # (B, S)
        mod = self.dyn_gate(delay_pow).float().reshape(B, S, 2)
        mod_c = torch.complex(1.0 + mod[..., 0], mod[..., 1]).unsqueeze(-1)  # (B, S, 1)

        w_c = torch.complex(self.delay_w_r.float(), self.delay_w_i.float())  # (1, S, C/2)
        yd_filt = yd * (w_c * mod_c)

        # Inverse transform back to frequency domain
        yf = torch.fft.ifft(yd_filt, dim=1, norm="ortho")
        y_out = torch.stack([yf.real, yf.imag], dim=-1).reshape(B, S, C).to(x.dtype)

        x = x + y_out
        x = x + self.channel_mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Full Per-Sample Neural Channel Estimator Models
# ---------------------------------------------------------------------------


class PerSamplePatchMixerNet(nn.Module):
    """Unified per-sample PatchMixer supporting 12x1, 12x3+Pos, Axial-3Way, Complex-12x3,
    Overlap-Complex-12x3, Spectral-Delay-12x3, and PhaseEquivariant-Hybrid-12x3.
    """

    def __init__(
        self,
        arch: Literal[
            "patch_12x1",
            "patch_12x3_pos",
            "axial_3way",
            "complex_12x3",
            "overlap_complex_12x3",
            "spectral_delay_12x3",
            "phase_equiv_hybrid",
        ],
        in_ch: int = 4,
        d_model: int = 128,
        d_token_mix: int = 64,
        d_channel_mix: int = 256,
        num_layers: int = 3,
        n_sc: int = 240,
        n_sym: int = 3,
        act: Literal["gelu", "leaky_relu"] = "gelu",
        negative_slope: float = 0.2,
        rms_scale_equivariant: bool = False,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.in_ch = in_ch
        self.d_model = d_model
        self.d_token_mix = d_token_mix
        self.d_channel_mix = d_channel_mix
        self.num_layers = num_layers
        self.n_sc = n_sc
        self.n_sym = n_sym
        self.act = act
        self.negative_slope = float(negative_slope)
        self.rms_scale_equivariant = bool(rms_scale_equivariant)
        self.use_phase_derot = (arch == "phase_equiv_hybrid")

        if self.use_phase_derot:
            # Learnable confidence-gating parameters for soft STO/CFO derotation
            self.gate_alpha_f = nn.Parameter(torch.tensor(8.0))
            self.gate_beta_f = nn.Parameter(torch.tensor(-2.5))
            self.gate_alpha_t = nn.Parameter(torch.tensor(8.0))
            self.gate_beta_t = nn.Parameter(torch.tensor(-2.5))

        if arch == "patch_12x1":
            self.pf, self.pt = 12, 1
            self.num_tokens = (n_sc // 12) * n_sym  # 60
            self.stem = nn.Conv2d(in_ch, d_model, kernel_size=(12, 1), stride=(12, 1))
            self.pos_emb = None
            self.blocks = nn.ModuleList(
                [
                    RealMixerBlock(self.num_tokens, d_model, d_token_mix, d_channel_mix, act, negative_slope)
                    for _ in range(num_layers)
                ]
            )
            self.norm = nn.LayerNorm(d_model, eps=1e-6)
            self.head = nn.Linear(d_model, 2 * 12 * 1)

        elif arch == "patch_12x3_pos":
            self.pf, self.pt = 12, 3
            self.num_tokens = n_sc // 12  # 20
            self.stem = nn.Conv2d(in_ch, d_model, kernel_size=(12, 3), stride=(12, 3))
            self.pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
            self.blocks = nn.ModuleList(
                [
                    RealMixerBlock(self.num_tokens, d_model, d_token_mix, d_channel_mix, act, negative_slope)
                    for _ in range(num_layers)
                ]
            )
            self.norm = nn.LayerNorm(d_model, eps=1e-6)
            self.head = nn.Linear(d_model, 2 * 12 * 3)

        elif arch == "axial_3way":
            self.pf, self.pt = 12, 1
            self.n_f, self.n_t = n_sc // 12, n_sym  # 20, 3
            self.num_tokens = self.n_f * self.n_t
            self.stem = nn.Conv2d(in_ch, d_model, kernel_size=(12, 1), stride=(12, 1))
            self.pos_emb_f = nn.Parameter(torch.randn(1, self.n_f, 1, d_model) * 0.02)
            self.pos_emb_t = nn.Parameter(torch.randn(1, 1, self.n_t, d_model) * 0.02)
            self.blocks = nn.ModuleList(
                [
                    Axial3WayBlock(self.n_f, self.n_t, d_model, d_token_mix, d_channel_mix, act, negative_slope)
                    for _ in range(num_layers)
                ]
            )
            self.norm = nn.LayerNorm(d_model, eps=1e-6)
            self.head = nn.Linear(d_model, 2 * 12 * 1)

        elif arch == "complex_12x3":
            self.pf, self.pt = 12, 3
            self.num_tokens = n_sc // 12  # 20
            self.stem = nn.Conv2d(in_ch, d_model, kernel_size=(12, 3), stride=(12, 3))
            self.pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
            self.blocks = nn.ModuleList(
                [
                    ComplexTokenMixerBlock(self.num_tokens, d_model, d_token_mix, d_channel_mix, act, negative_slope)
                    for _ in range(num_layers)
                ]
            )
            self.norm = nn.LayerNorm(d_model, eps=1e-6)
            self.head = nn.Linear(d_model, 2 * 12 * 3)

        elif arch == "overlap_complex_12x3":
            self.pf, self.pt = 12, 3
            self.num_tokens = n_sc // 12  # 20
            # Overlapping stem: kernel 16x3, stride 12x3, pad (2, 0) sees 2 adjacent SCs across RB boundaries!
            self.stem = nn.Sequential(
                nn.Conv2d(in_ch, 32, kernel_size=(5, 3), stride=(1, 1), padding=(2, 1)),
                make_activation(act, negative_slope),
                nn.Conv2d(32, d_model, kernel_size=(16, 3), stride=(12, 3), padding=(2, 0)),
            )
            self.pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
            self.blocks = nn.ModuleList(
                [
                    ComplexTokenMixerBlock(self.num_tokens, d_model, d_token_mix, d_channel_mix, act, negative_slope)
                    for _ in range(num_layers)
                ]
            )
            self.norm = nn.LayerNorm(d_model, eps=1e-6)
            self.head_proj = nn.Linear(d_model, 16 * 12 * 3)
            # Boundary-smoothing 2D refinement conv across RB edges
            self.refine_conv = nn.Sequential(
                nn.Conv2d(16, 16, kernel_size=(5, 3), padding=(2, 1)),
                make_activation(act, negative_slope),
                nn.Conv2d(16, 2, kernel_size=(3, 3), padding=(1, 1)),
            )

        elif arch == "spectral_delay_12x3":
            self.pf, self.pt = 12, 3
            self.num_tokens = n_sc // 12  # 20
            self.stem = nn.Conv2d(in_ch, d_model, kernel_size=(12, 3), stride=(12, 3))
            self.pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
            self.blocks = nn.ModuleList(
                [
                    SpectralDelayMixerBlock(self.num_tokens, d_model, d_channel_mix, act, negative_slope)
                    for _ in range(num_layers)
                ]
            )
            self.norm = nn.LayerNorm(d_model, eps=1e-6)
            self.head = nn.Linear(d_model, 2 * 12 * 3)

        elif arch == "phase_equiv_hybrid":
            self.pf, self.pt = 12, 3
            self.num_tokens = n_sc // 12  # 20
            self.stem = nn.Sequential(
                nn.Conv2d(in_ch, 32, kernel_size=(5, 3), stride=(1, 1), padding=(2, 1)),
                make_activation(act, negative_slope),
                nn.Conv2d(32, d_model, kernel_size=(16, 3), stride=(12, 3), padding=(2, 0)),
            )
            self.pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
            # Alternating Complex Token-Mixer and Spectral Delay-Domain Mixer
            blocks = []
            for i in range(num_layers):
                if i % 2 == 0:
                    blocks.append(
                        ComplexTokenMixerBlock(
                            self.num_tokens, d_model, d_token_mix, d_channel_mix, act, negative_slope
                        )
                    )
                else:
                    blocks.append(
                        SpectralDelayMixerBlock(self.num_tokens, d_model, d_channel_mix, act, negative_slope)
                    )
            self.blocks = nn.ModuleList(blocks)
            self.norm = nn.LayerNorm(d_model, eps=1e-6)
            self.head_proj = nn.Linear(d_model, 16 * 12 * 3)
            self.refine_conv = nn.Sequential(
                nn.Conv2d(16, 16, kernel_size=(5, 3), padding=(2, 1)),
                make_activation(act, negative_slope),
                nn.Conv2d(16, 2, kernel_size=(3, 3), padding=(1, 1)),
            )
        else:
            raise ValueError(f"Unknown arch: {arch!r}")

    def _run_backbone(self, x_in: torch.Tensor) -> torch.Tensor:
        """Map (B, in_ch, 240, 3) -> delta (B, 2, 240, 3)."""
        B = x_in.shape[0]
        feat = self.stem(x_in)  # (B, d_model, n_f, n_t)

        if self.arch == "axial_3way":
            x = feat.permute(0, 2, 3, 1)  # (B, 20, 3, d_model)
            x = x + self.pos_emb_f + self.pos_emb_t
            for blk in self.blocks:
                x = blk(x)
            x = self.norm(x)
            y = self.head(x).reshape(B, self.n_f, self.n_t, 2, 12, 1)
            return y.permute(0, 3, 1, 4, 2, 5).reshape(B, 2, self.n_sc, self.n_sym)

        if self.arch == "patch_12x1":
            n_f, n_t = self.n_sc // 12, self.n_sym
            x = feat.permute(0, 2, 3, 1).reshape(B, n_f * n_t, self.d_model)
            for blk in self.blocks:
                x = blk(x)
            x = self.norm(x)
            y = self.head(x).reshape(B, n_f, n_t, 2, 12, 1)
            return y.permute(0, 3, 1, 4, 2, 5).reshape(B, 2, self.n_sc, self.n_sym)

        # All 12x3 architectures: (B, d_model, 20, 1) -> (B, 20, d_model)
        n_f = self.n_sc // 12
        x = feat.squeeze(-1).transpose(1, 2)  # (B, 20, d_model)
        if self.pos_emb is not None:
            x = x + self.pos_emb
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        if self.arch in {"overlap_complex_12x3", "phase_equiv_hybrid"}:
            y = self.head_proj(x).reshape(B, n_f, 16, 12, 3)
            y = y.permute(0, 2, 1, 3, 4).reshape(B, 16, self.n_sc, self.n_sym)
            return self.refine_conv(y)

        y = self.head(x).reshape(B, n_f, 2, 12, 3)
        return y.permute(0, 2, 1, 3, 4).reshape(B, 2, self.n_sc, self.n_sym)

    def forward(
        self,
        x_in: torch.Tensor,
        base_grid: torch.Tensor,
        r_p: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict vectorized complex channel (B, 720)."""
        rms: torch.Tensor | None = None
        if self.rms_scale_equivariant:
            if r_p is None:
                raise ValueError("r_p is required when rms_scale_equivariant=True")
            rms = torch.sqrt(r_p.abs().square().mean(dim=1) + 1e-12).to(torch.float32)  # (B,)
            inv_rms = 1.0 / rms
            r_p = r_p * inv_rms[:, None]
            base_grid = base_grid * inv_rms[:, None, None]
            if x_in.shape[1] > 2:
                x_in = torch.cat([x_in[:, :2] * inv_rms[:, None, None, None], x_in[:, 2:]], dim=1)
            else:
                x_in = x_in * inv_rms[:, None, None, None]

        if self.use_phase_derot:
            if r_p is None:
                raise ValueError("r_p is required for phase_equiv_hybrid")
            wf, wt, cf, ct = estimate_coarse_sto_cfo_with_confidence(r_p)
            gf = torch.sigmoid(self.gate_alpha_f * cf + self.gate_beta_f)
            gt = torch.sigmoid(self.gate_alpha_t * ct + self.gate_beta_t)
            wf_eff = gf * wf
            wt_eff = gt * wt

            rot_in = build_phase_rotator(wf_eff, wt_eff, sign=-1.0, n_sc=self.n_sc, n_sym=self.n_sym)
            # Derotate complex channels [0, 1] of x_in and base_grid
            xc = torch.complex(x_in[:, 0].float(), x_in[:, 1].float()) * rot_in
            if x_in.shape[1] > 2:
                x_in_d = torch.cat([xc.real.unsqueeze(1), xc.imag.unsqueeze(1), x_in[:, 2:]], dim=1)
            else:
                x_in_d = torch.stack([xc.real, xc.imag], dim=1)
            base_d = base_grid * rot_in

            delta = self._run_backbone(x_in_d)
            h_d = base_d + torch.complex(delta[:, 0].float(), delta[:, 1].float())
            rot_out = build_phase_rotator(wf_eff, wt_eff, sign=+1.0, n_sc=self.n_sc, n_sym=self.n_sym)
            h_out = vec_grid(h_d * rot_out)
        else:
            delta = self._run_backbone(x_in)
            h_pred = base_grid + torch.complex(delta[:, 0].float(), delta[:, 1].float())
            h_out = vec_grid(h_pred)

        if rms is not None:
            h_out = h_out * rms[:, None]
        return h_out
