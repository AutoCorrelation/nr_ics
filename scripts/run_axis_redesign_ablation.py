"""Axis-redesign ablation suite for 5G NR SSB PBCH channel estimation (Exp 0 - Exp 3 + OOD).

Validates the 4 mathematical findings on USRP n78 Step 1 (TDL-B NLOS & TDL-D LOS):
  - Exp 0: RB boundary block-artifact decomposition (k mod 12 in {0..11}, interior vs edge)
  - Exp 1: 12x1 vs 12x3 (No Mask/Pos) vs 12x3 + SSS Mask + Learnable RB PosEmb
  - Exp 2: Complex-Valued Token-Mixing (d=64 Lite) + Frequency 1D Depthwise Conv (k=3)
  - Exp 3: Zero-parameter Coarse STO/CFO Derotation + PatchMixer-AMMSE (0.85M FLOPs) & Direct
  - Exp 4 (Mini OOD): Train on ±4 samp / ±350 Hz -> Test on ±8 samp / ±700 Hz

All outputs are written strictly under ``results/axis_redesign_ablation/``.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from scripts.compare_direct_vs_ammse_patchmixer import (
    DirectPatchMixerEstimator,
    compute_direct_patchmixer_flops,
)
from scripts.run_step1_assumption_diagnostics import (
    apply_per_v_filter,
    apply_sto_cfo_conditional_lmmse,
    build_lmmse_bank_for_sigma2,
    compute_pilot_phase_factors,
    fit_cov_per_v,
)
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.data.scenarios import apply_sto_cfo_impairments
from src.eval.complexity import compute_full_filter_complexity
from src.eval.runner import (
    EarlyStopping,
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.eval.step1_runner import build_ls2d_preinterpolator
from src.models.ammse import AMMSEModel, MixerEncoderBlock, PatchMixerAMMSE, _to_complex_pilots
from src.models.losses import pbch_masked_nmse_loss
from src.standard.pbch import extract_pbch_re_multi_pci
from src.standard.ssb import SSBGridSpec, unvec_grid, vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything

SNR_LIST: list[float] = [-6.0, 0.0, 10.0, 20.0]
SCENARIOS: list[str] = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
OUT_DIR = Path("results/axis_redesign_ablation")
N_SUBCARRIERS = 240
N_SYMBOLS = 3
N_FFT = 512


# ---------------------------------------------------------------------------
# 1. Zero-parameter Coarse STO/CFO Estimator & Derotation Wrapper
# ---------------------------------------------------------------------------


def estimate_coarse_sto_cfo(
    r_p: torch.Tensor,
    n_fft: int = N_FFT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate per-sample coarse (sto_samples, cfo_deg_per_sym) from 144 de-rotated pilots.

    Pilot layout in r_p (B, 144):
      - sym 1 (SSB sym 1): indices 0..59   (60 pilots, stride 4 SC)
      - sym 2 (SSB sym 2): indices 60..83  (12 low + 12 high outer pilots, stride 4 SC)
      - sym 3 (SSB sym 3): indices 84..143 (60 pilots, stride 4 SC)

    Phase convention in ``apply_sto_cfo_impairments``:
      ``H_eff[k, m] = H_clean[k, m] * exp(-j * 2*pi * k * sto / n_fft) * exp(j * m * cfo_rad)``
    Therefore:
      - Frequency lag Δk=4: ``r_p[k+4] * conj(r_p[k]) ~ exp(-j * 2*pi * 4 * (sto + tau_bar) / n_fft)``
      - Temporal lag Δm=2 (sym 3 vs sym 1): ``s3 * conj(s1) ~ exp(+j * 2 * cfo_rad)``
    """
    s1 = r_p[:, 0:60]
    s2_lo = r_p[:, 60:72]
    s2_hi = r_p[:, 72:84]
    s3 = r_p[:, 84:144]

    # Sum all 140 adjacent Δk=4 pilot pairs across all 3 symbols
    corr_f = (
        (s1[:, 1:] * s1[:, :-1].conj()).sum(dim=-1)
        + (s2_lo[:, 1:] * s2_lo[:, :-1].conj()).sum(dim=-1)
        + (s2_hi[:, 1:] * s2_hi[:, :-1].conj()).sum(dim=-1)
        + (s3[:, 1:] * s3[:, :-1].conj()).sum(dim=-1)
    )
    angle_f = torch.angle(corr_f)  # in [-pi, pi] -> covers [-64, +64] samples unambiguously
    sto_hat = -angle_f * (float(n_fft) / (2.0 * math.pi * 4.0))

    # Temporal correlation across sym 3 vs sym 1 (60 common subcarriers, Δm=2)
    corr_t2 = (s3 * s1.conj()).sum(dim=-1)
    cfo_rad_hat = 0.5 * torch.angle(corr_t2)  # covers [-90, +90] deg/sym unambiguously
    cfo_deg_hat = cfo_rad_hat * (180.0 / math.pi)
    return sto_hat.float(), cfo_deg_hat.float()


def derotate_pilots(
    r_p: torch.Tensor,
    pci: torch.Tensor,
    sto_hat: torch.Tensor,
    cfo_deg_hat: torch.Tensor,
    n_fft: int = N_FFT,
) -> torch.Tensor:
    """Apply D_p^H(sto_hat, cfo_deg_hat) to r_p (B, 144)."""
    out = torch.empty_like(r_p)
    v_all = pci % 4
    for v in range(4):
        idx = torch.nonzero(v_all == v, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        D_p = compute_pilot_phase_factors(sto_hat[idx], cfo_deg_hat[idx], v=v, n_fft=n_fft)
        out[idx] = r_p[idx] * D_p.conj()
    return out


def rerotate_grid_vec(
    h_vec: torch.Tensor,
    sto_hat: torch.Tensor,
    cfo_deg_hat: torch.Tensor,
    n_fft: int = N_FFT,
) -> torch.Tensor:
    """Apply D_h(sto_hat, cfo_deg_hat) to vectorized grid (B, 720)."""
    H_grid = unvec_grid(h_vec, N_SUBCARRIERS, N_SYMBOLS)
    H_rot = apply_sto_cfo_impairments(
        H_grid,
        sto_samples=sto_hat,
        cfo_deg_per_sym=cfo_deg_hat,
        symbol_indices=(1, 2, 3),
        n_fft=n_fft,
    )
    return vec_grid(H_rot)


def derotate_grid_vec(
    h_vec: torch.Tensor,
    sto_hat: torch.Tensor,
    cfo_deg_hat: torch.Tensor,
    n_fft: int = N_FFT,
) -> torch.Tensor:
    """Apply D_h^H(sto_hat, cfo_deg_hat) to vectorized grid (B, 720)."""
    return rerotate_grid_vec(h_vec, -sto_hat, -cfo_deg_hat, n_fft=n_fft)


# ---------------------------------------------------------------------------
# 2. Complex-Valued Token-Mixing & 12x3 Axis-Redesigned Direct PatchMixer
# ---------------------------------------------------------------------------


class ComplexTokenMLP(nn.Module):
    """Complex 2x2 block-structured Token-Mixing MLP across S tokens.

    Interprets feature dimension ``d_model = 2 * C_c`` as ``C_c`` complex pairs
    ``(x_r, x_i)`` and applies complex linear projections along the token axis:
        ``y_r = W_r x_r - W_i x_i``,  ``y_i = W_i x_r + W_r x_i``
    with split-GELU nonlinearity, enabling 1-hop phase rotation across frequency/delay.
    """

    def __init__(self, num_tokens: int, d_token_mix: int) -> None:
        super().__init__()
        self.fc1_r = nn.Linear(num_tokens, d_token_mix)
        self.fc1_i = nn.Linear(num_tokens, d_token_mix, bias=False)
        self.fc2_r = nn.Linear(d_token_mix, num_tokens)
        self.fc2_i = nn.Linear(d_token_mix, num_tokens, bias=False)
        self.act = nn.GELU()

        # Small init on imaginary cross-weights for smooth start near real identity
        nn.init.normal_(self.fc1_i.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc2_i.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, 2*C_c) -> transpose to (B, 2*C_c, S) -> split (B, C_c, S)
        xt = x.transpose(1, 2)
        xr, xi = torch.chunk(xt, 2, dim=1)

        # Layer 1 complex matmul
        hr = self.fc1_r(xr) - self.fc1_i(xi)
        hi = self.fc1_i(xr) + self.fc1_r(xi)
        hr = self.act(hr)
        hi = self.act(hi)

        # Layer 2 complex matmul
        yr = self.fc2_r(hr) - self.fc2_i(hi)
        yi = self.fc2_i(hr) + self.fc2_r(hi)
        return torch.cat([yr, yi], dim=1).transpose(1, 2)


class RedesignedMixerBlock(nn.Module):
    """Mixer block supporting real or complex Token-Mixing and optional freq 1D DWConv."""

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        d_token_mix: int,
        d_channel_mix: int,
        complex_token_mix: bool = False,
        use_freq_dwconv: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.complex_token_mix = complex_token_mix
        if complex_token_mix:
            if d_model % 2 != 0:
                raise ValueError("d_model must be even for complex_token_mix")
            self.token_mix: nn.Module = ComplexTokenMLP(num_tokens, d_token_mix)
        else:
            self.token_mix = nn.Sequential(
                nn.Linear(num_tokens, d_token_mix),
                nn.GELU(),
                nn.Linear(d_token_mix, num_tokens),
            )

        self.use_freq_dwconv = use_freq_dwconv
        if use_freq_dwconv:
            self.dwconv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        else:
            self.dwconv = None

        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.channel_mix = nn.Sequential(
            nn.Linear(d_model, d_channel_mix),
            nn.GELU(),
            nn.Linear(d_channel_mix, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Token mixing
        h = self.norm1(x)
        if self.complex_token_mix:
            x = x + self.token_mix(h)
        else:
            x = x + self.token_mix(h.transpose(1, 2)).transpose(1, 2)

        # Optional local frequency continuity depthwise conv across adjacent RBs
        if self.dwconv is not None:
            x = x + self.dwconv(x.transpose(1, 2)).transpose(1, 2)

        # Channel mixing
        x = x + self.channel_mix(self.norm2(x))
        return x


class DirectPatchMixer12x3(nn.Module):
    """Time-in-Channel (12x3 -> 20 RB tokens) Direct Residual PatchMixer.

    Supports ablation switches for:
      - ``use_sss_mask``: adds 1-bit symbol-2 pilot-presence mask channel (0 for center 12 RB, 1 for outer 8 RB)
      - ``use_rb_pos_emb``: adds learnable (1, 20, d_model) RB positional embedding
      - ``complex_token_mix``: uses Complex 2x2 block Token-Mixing MLP
      - ``use_freq_dwconv``: adds 1D Depthwise Conv (k=3) between RB tokens for boundary continuity
      - ``overlap_embed``: uses overlapping freq Conv2d(k=(16,3), s=(12,3), pad=(2,0))
    """

    def __init__(
        self,
        d_model: int = 128,
        d_token_mix: int = 64,
        d_channel_mix: int = 256,
        num_layers: int = 2,
        use_sss_mask: bool = True,
        use_rb_pos_emb: bool = True,
        complex_token_mix: bool = False,
        use_freq_dwconv: bool = False,
        overlap_embed: bool = False,
    ) -> None:
        super().__init__()
        self.n_subcarriers = N_SUBCARRIERS
        self.n_symbols = N_SYMBOLS
        self.nm = N_SUBCARRIERS * N_SYMBOLS
        self.pf, self.pt = 12, 3
        self.num_tokens = N_SUBCARRIERS // 12  # 20 RB tokens
        self.patch_re = 36
        self.d_model = int(d_model)
        self.d_token_mix = int(d_token_mix)
        self.d_channel_mix = int(d_channel_mix)
        self.num_layers = int(num_layers)
        self.use_sss_mask = bool(use_sss_mask)
        self.use_rb_pos_emb = bool(use_rb_pos_emb)
        self.complex_token_mix = bool(complex_token_mix)
        self.use_freq_dwconv = bool(use_freq_dwconv)
        self.overlap_embed = bool(overlap_embed)

        in_ch = 3 if use_sss_mask else 2
        if overlap_embed:
            self.patch_embed = nn.Conv2d(in_ch, self.d_model, kernel_size=(16, 3), stride=(12, 3), padding=(2, 0))
        else:
            self.patch_embed = nn.Conv2d(in_ch, self.d_model, kernel_size=(12, 3), stride=(12, 3))

        # Static SSB symbol-2 pilot availability mask: (1, 1, 240, 3)
        # Sym 1 & 3 have pilots everywhere (1.0); Sym 2 has pilots only on outer bands k<48 or k>=192
        mask = torch.ones((1, 1, N_SUBCARRIERS, N_SYMBOLS), dtype=torch.float32)
        mask[:, :, 48:192, 1] = 0.0
        self.register_buffer("sss_mask", mask, persistent=False)

        if use_rb_pos_emb:
            self.rb_pos_emb = nn.Parameter(torch.randn(1, self.num_tokens, self.d_model) * 0.02)
        else:
            self.rb_pos_emb = None

        self.blocks = nn.ModuleList(
            [
                RedesignedMixerBlock(
                    num_tokens=self.num_tokens,
                    d_model=self.d_model,
                    d_token_mix=self.d_token_mix,
                    d_channel_mix=self.d_channel_mix,
                    complex_token_mix=complex_token_mix,
                    use_freq_dwconv=use_freq_dwconv,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(self.d_model, eps=1e-6)
        self.head = nn.Linear(self.d_model, 2 * self.patch_re)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def _vec_to_2d_grid(self, h_init: torch.Tensor) -> torch.Tensor:
        h_c = _to_complex_pilots(h_init)
        B = h_c.shape[0]
        grid = h_c.reshape(B, self.n_symbols, self.n_subcarriers).transpose(1, 2).contiguous()
        ri = torch.stack([grid.real.float(), grid.imag.float()], dim=1)  # (B, 2, 240, 3)
        if self.use_sss_mask:
            m = self.sss_mask.expand(B, -1, -1, -1)
            return torch.cat([ri, m], dim=1)
        return ri

    def forward(self, h_init: torch.Tensor) -> torch.Tensor:
        h_c = _to_complex_pilots(h_init)
        B = h_c.shape[0]
        x = self.patch_embed(self._vec_to_2d_grid(h_c))  # (B, d_model, 20, 1)
        x = x.squeeze(-1).transpose(1, 2)  # (B, 20, d_model)
        if self.rb_pos_emb is not None:
            x = x + self.rb_pos_emb
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        # (B, 20, 2, 12, 3) -> (B, 2, 3, 20, 12) -> column-major (B, 2, 720)
        y = self.head(x).reshape(B, self.num_tokens, 2, self.pf, self.pt)
        y = y.permute(0, 2, 4, 1, 3).reshape(B, 2, self.nm)
        delta_h = torch.complex(y[:, 0].float(), y[:, 1].float())
        return h_c + delta_h


def compute_12x3_flops(model: DirectPatchMixer12x3) -> dict[str, int]:
    """Exact per-SSB real FLOPs for DirectPatchMixer12x3."""
    S = model.num_tokens  # 20
    D = model.d_model
    d_tok = model.d_token_mix
    d_ch = model.d_channel_mix
    L = model.num_layers
    in_ch = 3 if model.use_sss_mask else 2
    k_re = (16 * 3) if model.overlap_embed else (12 * 3)

    embed = S * (2 * (in_ch * k_re) * D)
    pos = (S * D) if model.use_rb_pos_emb else 0

    if model.complex_token_mix:
        # C_c = D/2 complex channels; each complex linear has 4 real matmuls (2*S*d_tok each for Wr, Wi)
        c_c = D // 2
        token_mlp = c_c * 4 * (2 * S * d_tok + 2 * d_tok * S)
        gelu_tok = 8 * D * d_tok
    else:
        token_mlp = D * (2 * S * d_tok + 2 * d_tok * S)
        gelu_tok = 8 * D * d_tok

    dwconv = (S * D * (2 * 3 + 1)) if model.use_freq_dwconv else 0
    channel_mlp = S * (2 * D * d_ch + 2 * d_ch * D)
    ln_res_gelu = 2 * (5 * S * D) + gelu_tok + (8 * S * d_ch) + 2 * (S * D)
    blocks = L * (token_mlp + dwconv + channel_mlp + ln_res_gelu)

    final_ln = 5 * S * D
    head = S * (2 * D * (2 * 36))
    out_res = 2 * 720
    return {
        "total_flops": int(embed + pos + blocks + final_ln + head + out_res),
        "params": int(sum(p.numel() for p in model.parameters())),
    }


def compute_coarse_derot_flops() -> int:
    """Real FLOPs for Coarse STO/CFO correlation + 144-pilot derot + 720-RE rerot."""
    # 140 freq pairs + 60 temp pairs = 200 complex muls + adds (~1600 FLOPs)
    # 144 pilot derot + 720 grid rerot = 864 complex muls (~5184 FLOPs) + trig (~10k)
    return 18000


# ---------------------------------------------------------------------------
# 3. Diagnostic Decomposition Helpers (Exp 0 & Exp 1)
# ---------------------------------------------------------------------------


def decompose_rb_boundary_nmse(
    h_pred: torch.Tensor,
    h_true: torch.Tensor,
    pci: torch.Tensor,
) -> dict[str, Any]:
    """Decompose PBCH-432 NMSE by subcarrier offset k mod 12 (0..11) and interior vs edge."""
    H_p = unvec_grid(h_pred, N_SUBCARRIERS, N_SYMBOLS)  # (B, 240, 3)
    H_t = unvec_grid(h_true, N_SUBCARRIERS, N_SYMBOLS)
    err2 = (H_p - H_t).abs().pow(2)  # (B, 240, 3)
    sig2 = H_t.abs().pow(2)

    # Build PBCH data RE mask (B, 240, 3): exclude DM-RS (k % 4 == v) and SSS (sym 2, 48..191)
    B = h_pred.shape[0]
    dev = h_pred.device
    k_grid = torch.arange(N_SUBCARRIERS, device=dev)[None, :, None]  # (1, 240, 1)
    v_b = (pci % 4)[:, None, None]  # (B, 1, 1)
    is_dmrs = (k_grid % 4) == v_b  # (B, 240, 1)
    pbch_mask = (~is_dmrs).expand(B, N_SUBCARRIERS, N_SYMBOLS).clone()
    pbch_mask[:, 48:192, 1] = False

    per_mod12_db: list[float] = []
    for r in range(12):
        sub_mask = pbch_mask[:, r::12, :]
        e_sum = err2[:, r::12, :][sub_mask].sum().item()
        s_sum = sig2[:, r::12, :][sub_mask].sum().item()
        per_mod12_db.append(round(10.0 * math.log10(max(e_sum / max(s_sum, 1e-12), 1e-12)), 4))

    interior_idx = [2, 3, 4, 5, 6, 7, 8, 9]
    edge_idx = [0, 1, 10, 11]
    e_int = sum(err2[:, r::12, :][pbch_mask[:, r::12, :]].sum().item() for r in interior_idx)
    s_int = sum(sig2[:, r::12, :][pbch_mask[:, r::12, :]].sum().item() for r in interior_idx)
    e_edg = sum(err2[:, r::12, :][pbch_mask[:, r::12, :]].sum().item() for r in edge_idx)
    s_edg = sum(sig2[:, r::12, :][pbch_mask[:, r::12, :]].sum().item() for r in edge_idx)

    int_db = 10.0 * math.log10(max(e_int / max(s_int, 1e-12), 1e-12))
    edg_db = 10.0 * math.log10(max(e_edg / max(s_edg, 1e-12), 1e-12))

    # Outer 8 RB (k<48 or k>=192) vs Center 12 RB (48<=k<192)
    outer_mask = pbch_mask.clone()
    outer_mask[:, 48:192, :] = False
    center_mask = pbch_mask.clone()
    center_mask[:, :48, :] = False
    center_mask[:, 192:, :] = False
    outer_db = 10.0 * math.log10(max(err2[outer_mask].sum().item() / max(sig2[outer_mask].sum().item(), 1e-12), 1e-12))
    center_db = 10.0 * math.log10(max(err2[center_mask].sum().item() / max(sig2[center_mask].sum().item(), 1e-12), 1e-12))

    return {
        "per_mod12_db": per_mod12_db,
        "interior_db": round(int_db, 4),
        "edge_db": round(edg_db, 4),
        "edge_minus_interior_db": round(edg_db - int_db, 4),
        "outer_8rb_db": round(outer_db, 4),
        "center_12rb_db": round(center_db, 4),
    }


def decompose_cfo_nmse(
    h_pred: torch.Tensor,
    h_true: torch.Tensor,
    pci: torch.Tensor,
    cfo_deg: torch.Tensor,
) -> dict[str, float]:
    """Compare PBCH-432 NMSE for small CFO (|cfo| <= 1.8 deg/sym ≈ 150 Hz) vs large (> 3.0 deg/sym ≈ 250 Hz)."""
    abs_cfo = cfo_deg.abs()
    m_lo = abs_cfo <= 1.8
    m_hi = abs_cfo >= 3.0
    nmse_lo = evaluate_predictions_multi_pci(h_pred[m_lo], h_true[m_lo], pci[m_lo], grid_mode="pbch_symbols")["nmse_pbch_db"]
    nmse_hi = evaluate_predictions_multi_pci(h_pred[m_hi], h_true[m_hi], pci[m_hi], grid_mode="pbch_symbols")["nmse_pbch_db"]
    return {
        "low_cfo_db": round(float(nmse_lo), 4),
        "high_cfo_db": round(float(nmse_hi), 4),
        "high_minus_low_db": round(float(nmse_hi - nmse_lo), 4),
    }


# ---------------------------------------------------------------------------
# 4. Training Runners
# ---------------------------------------------------------------------------


def train_direct_model(
    model: nn.Module,
    hi_tr: torch.Tensor,
    h_tr: torch.Tensor,
    pci_tr: torch.Tensor,
    hi_va: torch.Tensor,
    h_va: torch.Tensor,
    pci_va: torch.Tensor,
    seed: int,
    device: torch.device,
    batch_size: int = 512,
    epochs: int = 100,
    patience: int = 20,
    lr: float = 1.5e-3,
) -> dict[str, Any]:
    opt = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    stopper = EarlyStopping(patience=patience)
    n_tr = hi_tr.shape[0]
    perm_gen = torch.Generator(device=device).manual_seed(seed + 999)

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=perm_gen, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_hat = model(hi_tr[idx])
            loss = pbch_masked_nmse_loss(h_hat, h_tr[idx], pci_tr[idx], grid_mode="pbch_symbols")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_loss = pbch_masked_nmse_loss(model(hi_va), h_va, pci_va, grid_mode="pbch_symbols").item()
        if stopper.step(v_loss, model, ep):
            break

    elapsed = time.perf_counter() - t0
    stopper.restore_best(model)
    model.eval()
    return {"model": model, "best_epoch": int(stopper.best_epoch), "elapsed_s": float(elapsed)}


def train_ammse_global_filter(
    hi_tr: torch.Tensor,
    h_tr: torch.Tensor,
    pci_tr: torch.Tensor,
    hi_va: torch.Tensor,
    h_va: torch.Tensor,
    pci_va: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = PatchMixerAMMSE(
        n_subcarriers=240,
        n_symbols=3,
        patch_size=(12, 1),
        d_model=128,
        d_token_mix=64,
        d_channel_mix=256,
        num_layers=2,
        dropout=0.0,
        filter_mode="global_token",
    ).to(device)
    opt = Adam(model.parameters(), lr=1e-3)
    epochs = 800
    eval_every = 10
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    stopper = EarlyStopping(patience=20)

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            W = model.generate_filter(hi_tr[:1])
        h_hat = hi_tr @ W[0].T
        loss = pbch_masked_nmse_loss(h_hat, h_tr, pci_tr, grid_mode="pbch_symbols")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                W_val = model.generate_filter(hi_va[:1])
                v_loss = pbch_masked_nmse_loss(
                    hi_va @ W_val[0].T, h_va, pci_va, grid_mode="pbch_symbols"
                ).item()
            if stopper.step(v_loss, model, ep):
                break

    elapsed = time.perf_counter() - t0
    stopper.restore_best(model)
    model.eval()
    return {
        "W": model.export_linear_filter().detach().cpu(),
        "best_epoch": int(stopper.best_epoch),
        "elapsed_s": float(elapsed),
    }


# ---------------------------------------------------------------------------
# 5. Plotting & Markdown Report
# ---------------------------------------------------------------------------


def save_plots(
    all_rows: list[dict[str, Any]],
    exp0_data: dict[str, Any],
    ood_rows: list[dict[str, Any]],
    flops_map: dict[str, float],
    out_dir: Path,
) -> None:
    # Fig 1: Exp 0 RB boundary k mod 12 profile at 0 dB & 20 dB (TDL-B & TDL-D)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
    for ax, sc in zip(axes, SCENARIOS):
        sc_lbl = "TDL-B (NLOS)" if "tdl_b" in sc else "TDL-D (LOS)"
        sub = exp0_data[f"{sc}_snr0.0"]
        x = np.arange(12)
        for mname, style in [
            ("In-Domain 2D-LMMSE", "k:"),
            ("Direct-12x1 (Baseline)", "o-"),
            ("Direct-12x3 + Mask/Pos", "s--"),
            ("Complex-12x3-Lite + DWConv", "^-"),
        ]:
            if mname in sub:
                ax.plot(x, sub[mname]["per_mod12_db"], style, label=mname, linewidth=1.6)
        ax.axvspan(-0.4, 1.4, color="red", alpha=0.07, label="RB Edge {0,1,10,11}")
        ax.axvspan(9.6, 11.4, color="red", alpha=0.07)
        ax.set_title(f"{sc_lbl} — Exp 0: NMSE by (k mod 12) @ 0 dB")
        ax.set_xlabel("Subcarrier Offset within RB (k mod 12)")
        ax.set_ylabel("PBCH NMSE (dB)")
        ax.set_xticks(x)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp0_rb_boundary.png", dpi=180)
    plt.close(fig)

    # Fig 2: FLOPs vs PBCH-432 NMSE Pareto Frontier @ 0 dB
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, sc in zip(axes, SCENARIOS):
        sc_lbl = "TDL-B (NLOS)" if "tdl_b" in sc else "TDL-D (LOS)"
        sub = [r for r in all_rows if r["scenario"] == sc and r["snr_db"] == 0.0]
        for r in sub:
            m = r["method"]
            if m not in flops_map:
                continue
            fl_m = flops_map[m] / 1e6
            nmse = r["nmse_pbch_db"]
            marker = "*" if "Oracle" in m else ("D" if "Derot" in m else "o")
            size = 120 if "Derot" in m or "Oracle" in m else 65
            ax.scatter(fl_m, nmse, s=size, marker=marker, zorder=4)
            ax.annotate(m, (fl_m, nmse), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
        ax.set_xscale("log")
        ax.set_title(f"{sc_lbl} — FLOPs vs PBCH-432 NMSE @ 0 dB")
        ax.set_xlabel("Inference FLOPs / SSB (Millions, log scale)")
        ax.set_ylabel("PBCH-432 NMSE (dB, lower is better)")
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_pareto_flops_nmse_0db.png", dpi=180)
    plt.close(fig)

    # Fig 3: OOD Sync Stress Test (±4/±350 vs ±8/±700 @ 0 dB)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, sc in zip(axes, SCENARIOS):
        sc_lbl = "TDL-B (NLOS)" if "tdl_b" in sc else "TDL-D (LOS)"
        sub = [r for r in ood_rows if r["scenario"] == sc]
        names = [r["method"] for r in sub]
        id_vals = [r["id_nmse_db"] for r in sub]
        ood_vals = [r["ood_nmse_db"] for r in sub]
        idx = np.arange(len(names))
        w = 0.36
        ax.bar(idx - w / 2, id_vals, w, label="In-Dist (±4 samp / ±350 Hz)", color="#1f77b4")
        ax.bar(idx + w / 2, ood_vals, w, label="OOD (±8 samp / ±700 Hz)", color="#d62728")
        ax.set_xticks(idx)
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
        ax.set_title(f"{sc_lbl} — OOD Sync Stress Test @ 0 dB")
        ax.set_ylabel("PBCH-432 NMSE (dB)")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_ood_sync_stress_0db.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Main Execution
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    seed = 42
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Instantiate dummy models to record exact FLOPs & params
    m_12x1 = DirectPatchMixerEstimator(patch_size=(12, 1), d_model=128, d_token_mix=64, d_channel_mix=256, num_layers=2)
    m_12x3_nomask = DirectPatchMixer12x3(d_model=128, d_token_mix=64, d_channel_mix=256, num_layers=2, use_sss_mask=False, use_rb_pos_emb=False)
    m_12x3_maskpos = DirectPatchMixer12x3(d_model=128, d_token_mix=64, d_channel_mix=256, num_layers=2, use_sss_mask=True, use_rb_pos_emb=True)
    m_12x3_cplx_lite = DirectPatchMixer12x3(
        d_model=64, d_token_mix=32, d_channel_mix=128, num_layers=2,
        use_sss_mask=True, use_rb_pos_emb=True, complex_token_mix=True, use_freq_dwconv=True, overlap_embed=False,
    )
    m_12x3_cplx_ovlp = DirectPatchMixer12x3(
        d_model=64, d_token_mix=32, d_channel_mix=128, num_layers=2,
        use_sss_mask=True, use_rb_pos_emb=True, complex_token_mix=True, use_freq_dwconv=False, overlap_embed=True,
    )

    fl_lmmse = compute_full_filter_complexity(720, 144)["flops"]
    fl_derot = compute_coarse_derot_flops()
    fl_12x1 = compute_direct_patchmixer_flops()["total_flops"]
    fl_12x3_nomask = compute_12x3_flops(m_12x3_nomask)["total_flops"]
    fl_12x3_maskpos = compute_12x3_flops(m_12x3_maskpos)["total_flops"]
    fl_cplx_lite = compute_12x3_flops(m_12x3_cplx_lite)["total_flops"]
    fl_cplx_ovlp = compute_12x3_flops(m_12x3_cplx_ovlp)["total_flops"]

    flops_map: dict[str, float] = {
        "In-Domain 2D-LMMSE": float(fl_lmmse),
        "STO/CFO Cond Oracle": float(fl_lmmse),
        "Coarse Derot + 2D-LMMSE": float(fl_lmmse + fl_derot),
        "Coarse Derot + AMMSE (W_eff)": float(fl_lmmse + fl_derot),
        "Direct-12x1 (Baseline)": float(fl_12x1),
        "Direct-12x3 (No Mask/Pos)": float(fl_12x3_nomask),
        "Direct-12x3 + Mask/Pos": float(fl_12x3_maskpos),
        "Complex-12x3-Lite + DWConv": float(fl_cplx_lite),
        "Complex-12x3-Lite + Overlap": float(fl_cplx_ovlp),
        "Coarse Derot + Complex-12x3-Lite": float(fl_cplx_lite + fl_derot),
    }
    params_map: dict[str, int] = {
        "In-Domain 2D-LMMSE": int(compute_full_filter_complexity(720, 144)["real_params"] * 4),
        "STO/CFO Cond Oracle": int(compute_full_filter_complexity(720, 144)["real_params"] * 4),
        "Coarse Derot + 2D-LMMSE": int(compute_full_filter_complexity(720, 144)["real_params"] * 4),
        "Coarse Derot + AMMSE (W_eff)": int(compute_full_filter_complexity(720, 144)["real_params"] * 4),
        "Direct-12x1 (Baseline)": int(sum(p.numel() for p in m_12x1.parameters())),
        "Direct-12x3 (No Mask/Pos)": int(compute_12x3_flops(m_12x3_nomask)["params"]),
        "Direct-12x3 + Mask/Pos": int(compute_12x3_flops(m_12x3_maskpos)["params"]),
        "Complex-12x3-Lite + DWConv": int(compute_12x3_flops(m_12x3_cplx_lite)["params"]),
        "Complex-12x3-Lite + Overlap": int(compute_12x3_flops(m_12x3_cplx_ovlp)["params"]),
        "Coarse Derot + Complex-12x3-Lite": int(compute_12x3_flops(m_12x3_cplx_lite)["params"]),
    }

    print("[FLOPs & Inference Params Summary]")
    for k, fl in flops_map.items():
        print(f"  {k:34s} | {fl/1e6:6.3f} M FLOPs | {params_map[k]:8d} real params")

    ls2d = build_ls2d_preinterpolator(grid_mode="pbch_symbols", boundary_mode="hold", device=dev)
    all_rows: list[dict[str, Any]] = []
    exp0_data: dict[str, Any] = {}
    cfo_data: dict[str, Any] = {}
    ood_rows: list[dict[str, Any]] = []

    for sc in SCENARIOS:
        print(f"\n==================== {sc} ====================")
        ds = torch.load(f"data/processed/{sc}_20000t_seed42.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)

        H_tr, pci_tr = sp.train["H"], sp.train["pci"].to(dev)
        H_va, pci_va = sp.val["H"], sp.val["pci"].to(dev)
        H_te, pci_te = sp.test["H"], sp.test["pci"].to(dev)
        sto_tr, cfo_tr = sp.train["sto_samples"], sp.train["cfo_deg_per_sym"]
        sto_te, cfo_te = sp.test["sto_samples"].to(dev), sp.test["cfo_deg_per_sym"].to(dev)
        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))

        # Reference LMMSE covariances
        cov_in = fit_cov_per_v(H_tr, sp.train["pci"], device=dev)
        H_tr_true_derot = apply_sto_cfo_impairments(H_tr, -sto_tr, -cfo_tr, symbol_indices=(1, 2, 3), n_fft=N_FFT)
        cov_oracle = fit_cov_per_v(H_tr_true_derot, sp.train["pci"], device=dev)

        # Prepare OOD Test Channel (±8 samples / ±700 Hz = ±8.4 deg/sym) from H_clean
        H_te_clean = sp.test["H_clean"]
        ood_gen = torch.Generator(device="cpu").manual_seed(seed + 8888)
        n_te = H_te_clean.shape[0]
        sto_ood = (torch.rand(n_te, generator=ood_gen) * 2.0 - 1.0) * 8.0
        cfo_ood = (torch.rand(n_te, generator=ood_gen) * 2.0 - 1.0) * 8.4  # ±700 Hz @ 30kHz SCS
        H_te_ood = apply_sto_cfo_impairments(H_te_clean, sto_ood, cfo_ood, symbol_indices=(1, 2, 3), n_fft=N_FFT)
        h_te_ood_vec = vec_grid(H_te_ood.to(device=dev, dtype=torch.complex64))

        for snr_db in SNR_LIST:
            snr_tag = int(round(snr_db * 100))
            rp_tr, h_tr, sigma2 = generate_noisy_pilots_multi_pci(H_tr, pci_tr, snr_db, seed=seed + snr_tag, device=dev)
            rp_va, h_va, _ = generate_noisy_pilots_multi_pci(H_va, pci_va, snr_db, seed=seed + 100000 + snr_tag, device=dev)
            rp_te, _, _ = generate_noisy_pilots_multi_pci(H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev)

            with torch.no_grad():
                hi_tr = ls2d.estimate(rp_tr, pci_tr)
                hi_va = ls2d.estimate(rp_va, pci_va)
                hi_te = ls2d.estimate(rp_te, pci_te)

                # Coarse STO/CFO derotation on Train / Val / Test
                sto_hat_tr, cfo_hat_tr = estimate_coarse_sto_cfo(rp_tr)
                sto_hat_va, cfo_hat_va = estimate_coarse_sto_cfo(rp_va)
                sto_hat_te, cfo_hat_te = estimate_coarse_sto_cfo(rp_te)

                rp_tr_d = derotate_pilots(rp_tr, pci_tr, sto_hat_tr, cfo_hat_tr)
                rp_va_d = derotate_pilots(rp_va, pci_va, sto_hat_va, cfo_hat_va)
                rp_te_d = derotate_pilots(rp_te, pci_te, sto_hat_te, cfo_hat_te)

                hi_tr_d = ls2d.estimate(rp_tr_d, pci_tr)
                hi_va_d = ls2d.estimate(rp_va_d, pci_va)
                hi_te_d = ls2d.estimate(rp_te_d, pci_te)

                h_tr_d = derotate_grid_vec(h_tr, sto_hat_tr, cfo_hat_tr)
                h_va_d = derotate_grid_vec(h_va, sto_hat_va, cfo_hat_va)

                # Zero-training Coarse Derot + Sample 2D-LMMSE covariance fitted on coarse-derotated Train H
                H_tr_cd = unvec_grid(h_tr_d.cpu(), N_SUBCARRIERS, N_SYMBOLS)
                cov_cd = fit_cov_per_v(H_tr_cd, sp.train["pci"], device=dev)

                W_in = build_lmmse_bank_for_sigma2(cov_in, sigma2)
                W_orc = build_lmmse_bank_for_sigma2(cov_oracle, sigma2)
                W_cd = build_lmmse_bank_for_sigma2(cov_cd, sigma2)

                pred_in = apply_per_v_filter(W_in, rp_te, pci_te)
                pred_orc = apply_sto_cfo_conditional_lmmse(W_orc, rp_te, pci_te, sto_te, cfo_te)
                pred_cd_lmmse = rerotate_grid_vec(apply_per_v_filter(W_cd, rp_te_d, pci_te), sto_hat_te, cfo_hat_te)

            # Train neural candidates
            torch.manual_seed(seed)
            r_12x1 = train_direct_model(
                DirectPatchMixerEstimator(patch_size=(12, 1), d_model=128, d_token_mix=64, d_channel_mix=256, num_layers=2).to(dev),
                hi_tr, h_tr, pci_tr, hi_va, h_va, pci_va, seed=seed, device=dev,
            )
            torch.manual_seed(seed)
            r_12x3_no = train_direct_model(
                DirectPatchMixer12x3(d_model=128, d_token_mix=64, d_channel_mix=256, num_layers=2, use_sss_mask=False, use_rb_pos_emb=False).to(dev),
                hi_tr, h_tr, pci_tr, hi_va, h_va, pci_va, seed=seed, device=dev,
            )
            torch.manual_seed(seed)
            r_12x3_mp = train_direct_model(
                DirectPatchMixer12x3(d_model=128, d_token_mix=64, d_channel_mix=256, num_layers=2, use_sss_mask=True, use_rb_pos_emb=True).to(dev),
                hi_tr, h_tr, pci_tr, hi_va, h_va, pci_va, seed=seed, device=dev,
            )
            torch.manual_seed(seed)
            r_cplx_dw = train_direct_model(
                DirectPatchMixer12x3(
                    d_model=64, d_token_mix=32, d_channel_mix=128, num_layers=2,
                    use_sss_mask=True, use_rb_pos_emb=True, complex_token_mix=True, use_freq_dwconv=True, overlap_embed=False,
                ).to(dev),
                hi_tr, h_tr, pci_tr, hi_va, h_va, pci_va, seed=seed, device=dev,
            )
            torch.manual_seed(seed)
            r_cplx_ov = train_direct_model(
                DirectPatchMixer12x3(
                    d_model=64, d_token_mix=32, d_channel_mix=128, num_layers=2,
                    use_sss_mask=True, use_rb_pos_emb=True, complex_token_mix=True, use_freq_dwconv=False, overlap_embed=True,
                ).to(dev),
                hi_tr, h_tr, pci_tr, hi_va, h_va, pci_va, seed=seed, device=dev,
            )
            # Exp 3: Coarse Derot + AMMSE (global_token) & Coarse Derot + Complex-12x3-Lite
            r_cd_ammse = train_ammse_global_filter(hi_tr_d, h_tr_d, pci_tr, hi_va_d, h_va_d, pci_va, seed=seed, device=dev)
            torch.manual_seed(seed)
            r_cd_cplx = train_direct_model(
                DirectPatchMixer12x3(
                    d_model=64, d_token_mix=32, d_channel_mix=128, num_layers=2,
                    use_sss_mask=True, use_rb_pos_emb=True, complex_token_mix=True, use_freq_dwconv=True, overlap_embed=False,
                ).to(dev),
                hi_tr_d, h_tr_d, pci_tr, hi_va_d, h_va_d, pci_va, seed=seed, device=dev,
            )

            with torch.no_grad():
                eval_preds: dict[str, torch.Tensor] = {
                    "In-Domain 2D-LMMSE": pred_in,
                    "STO/CFO Cond Oracle": pred_orc,
                    "Coarse Derot + 2D-LMMSE": pred_cd_lmmse,
                    "Direct-12x1 (Baseline)": r_12x1["model"](hi_te),
                    "Direct-12x3 (No Mask/Pos)": r_12x3_no["model"](hi_te),
                    "Direct-12x3 + Mask/Pos": r_12x3_mp["model"](hi_te),
                    "Complex-12x3-Lite + DWConv": r_cplx_dw["model"](hi_te),
                    "Complex-12x3-Lite + Overlap": r_cplx_ov["model"](hi_te),
                    "Coarse Derot + AMMSE (W_eff)": rerotate_grid_vec(
                        AMMSEModel.apply_linear_filter(r_cd_ammse["W"].to(dev), hi_te_d), sto_hat_te, cfo_hat_te
                    ),
                    "Coarse Derot + Complex-12x3-Lite": rerotate_grid_vec(
                        r_cd_cplx["model"](hi_te_d), sto_hat_te, cfo_hat_te
                    ),
                }

            line = [f"SNR={snr_db:5.1f} dB"]
            for mname, h_pred in eval_preds.items():
                nmse = float(evaluate_predictions_multi_pci(h_pred, h_te_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"])
                all_rows.append(
                    {
                        "scenario": sc,
                        "snr_db": snr_db,
                        "method": mname,
                        "flops_m": round(flops_map[mname] / 1e6, 3),
                        "params": params_map[mname],
                        "nmse_pbch_db": round(nmse, 4),
                    }
                )
                if mname in (
                    "In-Domain 2D-LMMSE",
                    "Direct-12x1 (Baseline)",
                    "Direct-12x3 + Mask/Pos",
                    "Complex-12x3-Lite + DWConv",
                    "Coarse Derot + AMMSE (W_eff)",
                    "Coarse Derot + Complex-12x3-Lite",
                ):
                    short = mname.replace("Direct-", "D-").replace("Complex-12x3-Lite", "Cplx12x3").replace("Coarse Derot + ", "CD+")
                    line.append(f"{short}:{nmse:6.2f}")
            print(" | ".join(line))

            # Exp 0 & Exp 1 Diagnostics at 0 dB and 20 dB
            if snr_db in (0.0, 20.0):
                key = f"{sc}_snr{snr_db:.1f}"
                exp0_data[key] = {}
                cfo_data[key] = {}
                for mname in (
                    "In-Domain 2D-LMMSE",
                    "Direct-12x1 (Baseline)",
                    "Direct-12x3 (No Mask/Pos)",
                    "Direct-12x3 + Mask/Pos",
                    "Complex-12x3-Lite + DWConv",
                    "Complex-12x3-Lite + Overlap",
                    "Coarse Derot + AMMSE (W_eff)",
                    "Coarse Derot + Complex-12x3-Lite",
                ):
                    exp0_data[key][mname] = decompose_rb_boundary_nmse(eval_preds[mname], h_te_vec, pci_te)
                    cfo_data[key][mname] = decompose_cfo_nmse(eval_preds[mname], h_te_vec, pci_te, cfo_te)

            # Mini OOD Stress Test at 0 dB (±8 samples / ±700 Hz)
            if snr_db == 0.0:
                rp_ood, _, _ = generate_noisy_pilots_multi_pci(H_te_ood, pci_te, snr_db, seed=seed + 700000, device=dev)
                with torch.no_grad():
                    hi_ood = ls2d.estimate(rp_ood, pci_te)
                    sto_hat_ood, cfo_hat_ood = estimate_coarse_sto_cfo(rp_ood)
                    rp_ood_d = derotate_pilots(rp_ood, pci_te, sto_hat_ood, cfo_hat_ood)
                    hi_ood_d = ls2d.estimate(rp_ood_d, pci_te)

                    ood_preds = {
                        "In-Domain 2D-LMMSE": apply_per_v_filter(W_in, rp_ood, pci_te),
                        "Coarse Derot + 2D-LMMSE": rerotate_grid_vec(
                            apply_per_v_filter(W_cd, rp_ood_d, pci_te), sto_hat_ood, cfo_hat_ood
                        ),
                        "Direct-12x1 (Baseline)": r_12x1["model"](hi_ood),
                        "Direct-12x3 + Mask/Pos": r_12x3_mp["model"](hi_ood),
                        "Complex-12x3-Lite + DWConv": r_cplx_dw["model"](hi_ood),
                        "Coarse Derot + AMMSE (W_eff)": rerotate_grid_vec(
                            AMMSEModel.apply_linear_filter(r_cd_ammse["W"].to(dev), hi_ood_d), sto_hat_ood, cfo_hat_ood
                        ),
                        "Coarse Derot + Complex-12x3-Lite": rerotate_grid_vec(
                            r_cd_cplx["model"](hi_ood_d), sto_hat_ood, cfo_hat_ood
                        ),
                    }
                    print(f"  [OOD ±8 samp / ±700 Hz @ 0 dB — {sc}]")
                    for mname, hp_ood in ood_preds.items():
                        id_val = float(evaluate_predictions_multi_pci(eval_preds[mname], h_te_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"])
                        ood_val = float(evaluate_predictions_multi_pci(hp_ood, h_te_ood_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"])
                        ood_rows.append(
                            {
                                "scenario": sc,
                                "method": mname,
                                "id_nmse_db": round(id_val, 4),
                                "ood_nmse_db": round(ood_val, 4),
                                "degradation_db": round(ood_val - id_val, 4),
                            }
                        )
                        print(f"    {mname:34s}: ID={id_val:6.2f} dB -> OOD={ood_val:6.2f} dB (Δ={ood_val - id_val:+5.2f} dB)")

    # Save outputs
    with open(OUT_DIR / "ablation_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    with open(OUT_DIR / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "flops_map": flops_map,
                "params_map": params_map,
                "rows": all_rows,
                "exp0_rb_boundary": exp0_data,
                "exp1_cfo_decomposition": cfo_data,
                "ood_stress_0db": ood_rows,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            },
            f,
            indent=2,
        )

    save_plots(all_rows, exp0_data, ood_rows, flops_map, OUT_DIR)
    print(f"\n[Done] All axis-redesign ablation results saved to {OUT_DIR} ({time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
