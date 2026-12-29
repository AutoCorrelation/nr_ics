"""Physics-grounded Delay-Subspace neural channel estimation blocks for 5G NR SSB PBCH DM-RS.

Exploits three exact structural properties of 3GPP TS 38.211 SSB PBCH DM-RS:
1. Exact v-invariant delay-subspace formulation via k_rel = k - v (v = PCI % 4):
   pilot forward matrices F0 (60, D), F1 (24, D) and Gram matrices G0, G1 are identical
   for all v in {0, 1, 2, 3}. Only the final synthesis F_syn[v] depends on v.
2. Blind coherent front-end (strictly U(1) phase-invariant & R_+ scale-invariant):
   Hann-windowed 128-pt IFFT noise-tail variance + bounded 256-pt (0.5-sample) coherent
   periodogram peak with parabolic interpolation + soft-gated derotation.
3. Exact U(1) global-phase equivariance & R_+ RMS scale equivariance across 4 block structures:
   - B1: ``u1_wiener_dc``       (Complex DW/PW delay conv + U(1) Wiener gate + HQS DC)
   - B2: ``delay_attn_dc``      (Hermitian complex delay self-attention + rel-pos bias + HQS DC)
   - B3: ``dyn_wiener_3x3_dc``  (Per-delay dynamic 3-tap x 3-sym complex Wiener hypernet + HQS DC)
   - B4: ``dual_domain_df_dc``  (Alternating delay-time Wiener DC + comb-4 freq complex mixing)
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.standard.ssb import vec_grid

BlockType = Literal[
    "u1_wiener_dc",
    "delay_attn_dc",
    "dyn_wiener_3x3_dc",
    "dual_domain_df_dc",
]


# ---------------------------------------------------------------------------
# 1. Exact v-invariant delay-subspace operators (float32/complex64)
# ---------------------------------------------------------------------------


class DelaySubspaceOperators(nn.Module):
    """Precomputed exact v-invariant delay-domain operators for SSB PBCH DM-RS."""

    def __init__(
        self,
        d_min: int = -8,
        d_max: int = 32,
        n_sc: int = 240,
        n_sym: int = 3,
        n_fft: int = 512,
        eig_tol: float = 1e-8,
    ) -> None:
        super().__init__()
        if n_sc != 240 or n_sym != 3:
            raise ValueError(f"Currently supports SSB PBCH grid (240, 3), got ({n_sc}, {n_sym})")
        if d_max <= d_min:
            raise ValueError(f"d_max ({d_max}) must exceed d_min ({d_min})")

        self.d_min = int(d_min)
        self.d_max = int(d_max)
        self.num_delays = self.d_max - self.d_min
        self.n_sc = int(n_sc)
        self.n_sym = int(n_sym)
        self.n_fft = int(n_fft)
        self.nm = self.n_sc * self.n_sym

        # Compute all basis / Gram / eigendecomposition buffers in float64/complex128
        d_grid = torch.arange(self.d_min, self.d_max, dtype=torch.float64)  # (D,)
        n_full = torch.arange(60, dtype=torch.float64)
        n_sym2 = torch.cat([torch.arange(0, 12), torch.arange(48, 60)]).to(torch.float64)

        k_rel_0 = 4.0 * n_full  # (60,)
        k_rel_1 = 4.0 * n_sym2  # (24,)

        # Exact forward pilot matrices: F[n, d] = exp(-j * 2*pi * k_rel * d / n_fft)
        F0 = torch.exp(-1j * 2.0 * math.pi * k_rel_0[:, None] * d_grid[None, :] / float(n_fft))
        F1 = torch.exp(-1j * 2.0 * math.pi * k_rel_1[:, None] * d_grid[None, :] / float(n_fft))

        F0_adj = F0.conj().T / 60.0  # (D, 60)
        F1_adj = F1.conj().T / 24.0  # (D, 24)

        G0 = (F0.conj().T @ F0) / 60.0  # (D, D)
        G1 = (F1.conj().T @ F1) / 24.0  # (D, D)
        G0 = 0.5 * (G0 + G0.conj().T)
        G1 = 0.5 * (G1 + G1.conj().T)

        lam0, Q0 = torch.linalg.eigh(G0)
        lam1, Q1 = torch.linalg.eigh(G1)
        lam0 = lam0.clamp(min=0.0)
        lam1 = lam1.clamp(min=0.0)

        # Truncated active eigen-subspaces for exact fast low-rank HQS Data-Consistency
        self.eig_tol = float(eig_tol)
        mask0 = lam0 > self.eig_tol
        mask1 = lam1 > self.eig_tol
        Q0_r = Q0[:, mask0]
        lam0_r = lam0[mask0]
        Q1_r = Q1[:, mask1]
        lam1_r = lam1[mask1]
        self.r0 = int(lam0_r.numel())
        self.r1 = int(lam1_r.numel())

        # Bounded CFO hypothesis grid for 3-symbol coherent periodogram: [-16, -8, 0, +8, +16] deg/sym
        omega_grid_rad = torch.linspace(-16.0, 16.0, 5, dtype=torch.float64) * (math.pi / 180.0)
        omega_ph_grid = torch.polar(torch.ones_like(omega_grid_rad), omega_grid_rad)  # (5,)

        # Synthesis matrices F_syn[v, k, d] = exp(-j * 2*pi * (k - v) * d / n_fft)
        k_all = torch.arange(n_sc, dtype=torch.float64)
        k_rel_grid = torch.stack([k_all - float(v) for v in range(4)], dim=0)  # (4, 240)
        F_syn = torch.exp(
            -1j * 2.0 * math.pi * k_rel_grid[:, :, None] * d_grid[None, None, :] / float(n_fft)
        )  # (4, 240, D)

        # Unit-L2-norm Hann window for 128-pt noise-tail variance estimation
        hann = torch.hann_window(60, periodic=True, dtype=torch.float64)
        hann = hann / torch.sqrt((hann**2).sum())

        # Bounded search indices for 256-pt (0.5-sample) periodogram: tau in [-8.5, +12.0]
        # index 239..255 -> -17..-1 (-8.5..-0.5); index 0..24 -> 0..24 (0.0..+12.0)
        search_idx = torch.cat([torch.arange(239, 256), torch.arange(0, 25)]).to(torch.long)
        bin_offsets = torch.arange(search_idx.numel(), dtype=torch.float32)  # 0..41
        neg_mask = (bin_offsets < 17.0).to(torch.float32)

        # Relative pilot coordinates matching k_rel = k - v and m_rel = m_ssb - 2 in {-1, 0, +1}
        k_rel_p = torch.cat([k_rel_0, k_rel_1, k_rel_0], dim=0)  # (144,)
        m_rel_p = torch.cat(
            [
                torch.full((60,), -1.0, dtype=torch.float64),
                torch.zeros((24,), dtype=torch.float64),
                torch.full((60,), +1.0, dtype=torch.float64),
            ],
            dim=0,
        )  # (144,)
        m_rel_grid = torch.tensor([-1.0, 0.0, +1.0], dtype=torch.float64)

        # Binary comb-4 availability mask on symbol 2 (1 on outer 24, 0 on SSS hole 12..47)
        sym2_f_mask = torch.zeros((1, 1, 60), dtype=torch.float32)
        sym2_f_mask[:, :, :12] = 1.0
        sym2_f_mask[:, :, 48:] = 1.0

        self.register_buffer("F0", F0.to(torch.complex64), persistent=False)
        self.register_buffer("F1", F1.to(torch.complex64), persistent=False)
        self.register_buffer("F0_adj", F0_adj.to(torch.complex64), persistent=False)
        self.register_buffer("F1_adj", F1_adj.to(torch.complex64), persistent=False)
        self.register_buffer("G0", G0.to(torch.complex64), persistent=False)
        self.register_buffer("G1", G1.to(torch.complex64), persistent=False)
        self.register_buffer("Q0", Q0.to(torch.complex64), persistent=False)
        self.register_buffer("Q0_h", Q0.conj().T.to(torch.complex64), persistent=False)
        self.register_buffer("lam0", lam0.to(torch.float32), persistent=False)
        self.register_buffer("Q1", Q1.to(torch.complex64), persistent=False)
        self.register_buffer("Q1_h", Q1.conj().T.to(torch.complex64), persistent=False)
        self.register_buffer("lam1", lam1.to(torch.float32), persistent=False)
        self.register_buffer("Q0_r", Q0_r.to(torch.complex64), persistent=False)
        self.register_buffer("Q0_rh", Q0_r.conj().T.to(torch.complex64), persistent=False)
        self.register_buffer("lam0_r", lam0_r.to(torch.float32), persistent=False)
        self.register_buffer("Q1_r", Q1_r.to(torch.complex64), persistent=False)
        self.register_buffer("Q1_rh", Q1_r.conj().T.to(torch.complex64), persistent=False)
        self.register_buffer("lam1_r", lam1_r.to(torch.float32), persistent=False)
        self.register_buffer("omega_ph_grid", omega_ph_grid.to(torch.complex64), persistent=False)
        self.register_buffer("F_syn", F_syn.to(torch.complex64), persistent=False)
        self.register_buffer("hann_win", hann.to(torch.float32), persistent=False)
        self.register_buffer("search_idx", search_idx, persistent=False)
        self.register_buffer("bin_offsets", bin_offsets, persistent=False)
        self.register_buffer("neg_mask", neg_mask, persistent=False)
        self.register_buffer("k_rel_p", k_rel_p.to(torch.float32), persistent=False)
        self.register_buffer("m_rel_p", m_rel_p.to(torch.float32), persistent=False)
        self.register_buffer("k_rel_grid", k_rel_grid.to(torch.float32), persistent=False)
        self.register_buffer("m_rel_grid", m_rel_grid.to(torch.float32), persistent=False)
        self.register_buffer("sym2_f_mask", sym2_f_mask, persistent=False)

    def hqs_solve(
        self,
        g_mf: torch.Tensor,
        g_prior: torch.Tensor | None,
        mu: torch.Tensor,
        mode: int,
    ) -> torch.Tensor:
        """Solve (G_m + mu * I) g = g_mf + mu * g_prior in exact float32/complex64."""
        g_mf_c = g_mf.to(torch.complex64)
        mu_f = mu.to(torch.float32).reshape(-1, 1)
        if g_prior is not None:
            rhs = g_mf_c + mu_f.to(torch.complex64) * g_prior.to(torch.complex64)
        else:
            rhs = g_mf_c

        if mode == 0:
            Q_h, Q, lam = self.Q0_h, self.Q0, self.lam0
        elif mode == 1:
            Q_h, Q, lam = self.Q1_h, self.Q1, self.lam1
        else:
            raise ValueError(f"mode must be 0 or 1, got {mode}")

        proj = rhs @ Q_h.T  # (B, D)
        denom = (lam[None, :] + mu_f).clamp(min=1e-6)
        proj = proj / denom
        return proj @ Q.T

    def apply_gram(self, g_cur: torch.Tensor) -> torch.Tensor:
        """Compute [G0 g0, G1 g1, G0 g2] for g_cur of shape (B, D, 3)."""
        gc = g_cur.to(torch.complex64)
        r0 = gc[:, :, 0] @ self.G0.T
        r1 = gc[:, :, 1] @ self.G1.T
        r2 = gc[:, :, 2] @ self.G0.T
        return torch.stack([r0, r1, r2], dim=-1)

    def project_pilots_mf(self, rp_al: torch.Tensor) -> torch.Tensor:
        """Matched-filter projection of aligned pilots (B, 144) -> (B, D, 3)."""
        rp_c = rp_al.to(torch.complex64)
        g0 = rp_c[:, :60] @ self.F0_adj.T
        g1 = rp_c[:, 60:84] @ self.F1_adj.T
        g2 = rp_c[:, 84:144] @ self.F0_adj.T
        return torch.stack([g0, g1, g2], dim=-1)

    def project_pilots_mf_and_eig(
        self, rp_al: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Matched-filter projection plus precomputed active-subspace eigen coefficients."""
        g_mf = self.project_pilots_mf(rp_al)
        e0 = g_mf[:, :, 0] @ self.Q0_rh.T  # (B, r0)
        e1 = g_mf[:, :, 1] @ self.Q1_rh.T  # (B, r1)
        e2 = g_mf[:, :, 2] @ self.Q0_rh.T  # (B, r0)
        return g_mf, (e0, e1, e2)

    def fast_init_hqs(
        self,
        g_mf_eigs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        mu0_init: torch.Tensor,
        mu1_init: torch.Tensor,
    ) -> torch.Tensor:
        """Exact low-rank initial HQS solve across sym 0, 1, 2 (fills sym 2 SSS hole from sym 0/2)."""
        e0, e1, e2 = g_mf_eigs
        mu0 = mu0_init.to(torch.float32).reshape(-1, 1)
        mu1 = mu1_init.to(torch.float32).reshape(-1, 1)
        d0 = (self.lam0_r[None, :] + mu0).clamp(min=1e-6)
        d1 = (self.lam1_r[None, :] + mu1).clamp(min=1e-6)

        g0_i = (e0 / d0) @ self.Q0_r.T
        g2_i = (e2 / d0) @ self.Q0_r.T
        s2_prior = 0.5 * (g0_i + g2_i)
        p_eig1 = s2_prior @ self.Q1_rh.T
        g1_i = s2_prior + ((e1 - self.lam1_r[None, :] * p_eig1) / d1) @ self.Q1_r.T
        return torch.stack([g0_i, g1_i, g2_i], dim=-1)

    def fast_hqs_and_residual(
        self,
        g_cur: torch.Tensor,
        g_mf_eigs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        mu0: torch.Tensor,
        mu1: torch.Tensor,
        blend: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact low-rank HQS Data-Consistency update and residual u = g_mf - G @ g_cur."""
        gc = g_cur.to(torch.complex64)
        e0, e1, e2 = g_mf_eigs
        mu0_f = mu0.to(torch.float32).reshape(-1, 1)
        mu1_f = mu1.to(torch.float32).reshape(-1, 1)
        bl_f = blend.to(torch.float32).reshape(-1, 1)

        d0 = (self.lam0_r[None, :] + mu0_f).clamp(min=1e-6)
        d1 = (self.lam1_r[None, :] + mu1_f).clamp(min=1e-6)
        lam0 = self.lam0_r[None, :]
        lam1 = self.lam1_r[None, :]

        g0_eig = gc[:, :, 0] @ self.Q0_rh.T
        res0_eig = e0 - lam0 * g0_eig
        u0 = res0_eig @ self.Q0_r.T
        g0_dc = gc[:, :, 0] + (res0_eig / d0) @ self.Q0_r.T

        g2_eig = gc[:, :, 2] @ self.Q0_rh.T
        res2_eig = e2 - lam0 * g2_eig
        u2 = res2_eig @ self.Q0_r.T
        g2_dc = gc[:, :, 2] + (res2_eig / d0) @ self.Q0_r.T

        g1_eig = gc[:, :, 1] @ self.Q1_rh.T
        u1 = (e1 - lam1 * g1_eig) @ self.Q1_r.T
        s2_prior = (1.0 - bl_f) * gc[:, :, 1] + bl_f * (0.5 * (g0_dc + g2_dc))
        p_eig1 = s2_prior @ self.Q1_rh.T
        g1_dc = s2_prior + ((e1 - lam1 * p_eig1) / d1) @ self.Q1_r.T

        return torch.stack([g0_dc, g1_dc, g2_dc], dim=-1), torch.stack([u0, u1, u2], dim=-1)

    def extract_blind_delay_context(
        self,
        rp_norm: torch.Tensor,
        use_3sym_periodogram: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly U(1)-invariant & R_+-invariant blind delay context.

        Returns:
            ctx: (B, 12) float32 global context
            noise_hat: (B, 1) float32 blind noise variance (relative to unit total pilot power)
            tau_peak: (B,) float32 coherent peak delay in samples (at n_fft=512)
            omega_t_peak: (B,) float32 peak temporal phase slope in rad/symbol
        """
        rp_c = rp_norm.to(torch.complex64)
        B = rp_c.shape[0]
        dev = rp_c.device
        b_ar = torch.arange(B, device=dev)

        s0 = rp_c[:, :60]
        s1_l = rp_c[:, 60:72]
        s1_r = rp_c[:, 72:84]
        s2 = rp_c[:, 84:144]

        # 1. Hann-windowed 128-pt IFFT noise-tail variance estimate
        win = self.hann_win[None, :]
        Z_w0 = torch.fft.ifft(s0 * win, n=128, dim=1) * 128.0
        Z_w2 = torch.fft.ifft(s2 * win, n=128, dim=1) * 128.0
        noise_hat = 0.5 * (
            Z_w0[:, 45:110].abs().square().mean(dim=1)
            + Z_w2[:, 45:110].abs().square().mean(dim=1)
        )
        noise_hat = noise_hat.clamp(min=1e-6)  # (B,)

        # 2. Bounded 256-pt (0.5-sample) coherent periodogram
        Z0 = torch.fft.ifft(s0, n=256, dim=1) * 256.0
        Z2 = torch.fft.ifft(s2, n=256, dim=1) * 256.0
        cross_all = Z2 * Z0.conj()

        if use_3sym_periodogram:
            # Use all 144 pilots with bounded physical CFO hypotheses [-16, -8, 0, +8, +16] deg/sym
            s1_pad = torch.zeros_like(s0)
            s1_pad[:, :12] = s1_l
            s1_pad[:, 48:] = s1_r
            Z1 = torch.fft.ifft(s1_pad, n=256, dim=1) * 256.0
            Z0_sub = Z0[:, self.search_idx]
            Z1_sub = Z1[:, self.search_idx]
            Z2_sub = Z2[:, self.search_idx]

            p_sub = torch.full((B, self.search_idx.numel()), -1.0, device=dev, dtype=torch.float32)
            best_om_idx = torch.zeros((B, self.search_idx.numel()), device=dev, dtype=torch.long)
            for h in range(self.omega_ph_grid.numel()):
                ph = self.omega_ph_grid[h]
                pw_h = (Z0_sub * ph + Z1_sub + Z2_sub * ph.conj()).abs().square()
                better = pw_h > p_sub
                p_sub = torch.where(better, pw_h, p_sub)
                best_om_idx = torch.where(better, h, best_om_idx)

            best = p_sub.argmax(dim=1)  # (B,)
            idx_b = self.search_idx[best]
            idx_m = (idx_b - 1) % 256
            idx_p = (idx_b + 1) % 256
            win_om = self.omega_ph_grid[best_om_idx[b_ar, best]]
            win_om_c = win_om.conj()

            pm = (Z0[b_ar, idx_m] * win_om + Z1[b_ar, idx_m] + Z2[b_ar, idx_m] * win_om_c).abs().square()
            p0 = (Z0[b_ar, idx_b] * win_om + Z1[b_ar, idx_b] + Z2[b_ar, idx_b] * win_om_c).abs().square()
            pp = (Z0[b_ar, idx_p] * win_om + Z1[b_ar, idx_p] + Z2[b_ar, idx_p] * win_om_c).abs().square()
            ym = torch.log(pm.clamp(min=1e-12))
            y0 = torch.log(p0.clamp(min=1e-12))
            yp = torch.log(pp.clamp(min=1e-12))
            denom = ym - 2.0 * y0 + yp
            denom_safe = torch.where(denom < -1e-6, denom, torch.full_like(denom, -1e-6))
            delta = (0.5 * (ym - yp) / denom_safe).clamp(-0.5, 0.5)
            tau_peak = (best.float() - 17.0 + delta) * 0.5
            peak_noise_scale = 144.0
        else:
            coh = Z0.abs().square() + Z2.abs().square() + 2.0 * cross_all.abs()
            p_sub = coh[:, self.search_idx]  # (B, 42)
            best = p_sub.argmax(dim=1)  # (B,)
            idx_b = self.search_idx[best]
            idx_m = (idx_b - 1) % 256
            idx_p = (idx_b + 1) % 256

            ym = torch.log(coh[b_ar, idx_m].clamp(min=1e-12))
            y0 = torch.log(coh[b_ar, idx_b].clamp(min=1e-12))
            yp = torch.log(coh[b_ar, idx_p].clamp(min=1e-12))
            denom = ym - 2.0 * y0 + yp
            denom_safe = torch.where(denom < -1e-6, denom, torch.full_like(denom, -1e-6))
            delta = (0.5 * (ym - yp) / denom_safe).clamp(-0.5, 0.5)
            tau_peak = (best.float() - 17.0 + delta) * 0.5
            peak_noise_scale = 240.0

        cross_pk = cross_all[b_ar, idx_b]
        omega_t_peak = 0.5 * torch.atan2(cross_pk.imag, cross_pk.real + 1e-12)

        # 3. 12-dim strictly U(1)-invariant & R_+-invariant context vector
        peak_val = p_sub[b_ar, best]
        p_sum = p_sub.sum(dim=1) + 1e-6
        p_mean = p_sub.mean(dim=1) + 1e-6

        pk_pow = 0.5 * (Z0[b_ar, idx_b].abs().square() + Z2[b_ar, idx_b].abs().square()) + 1e-6
        peak_coh = (cross_pk.abs() / pk_pow).clamp(0.0, 1.0)

        # Energy within +-1 bin of peak
        dist = (self.bin_offsets[None, :] - best.float()[:, None]).abs()
        top3_mask = (dist <= 1.0).float()
        top3_energy_frac = (p_sub * top3_mask).sum(dim=1) / p_sum

        # Power-weighted delay spread proxy inside search window
        w_p = p_sub / p_sum[:, None]
        mean_pos = (w_p * self.bin_offsets[None, :]).sum(dim=1, keepdim=True)
        delay_var = (w_p * (self.bin_offsets[None, :] - mean_pos).square()).sum(dim=1)
        delay_spread_proxy = torch.sqrt(delay_var.clamp(min=0.0)) / 10.0

        # Negative-delay energy fraction
        inband_neg_ratio = (p_sub * self.neg_mask[None, :]).sum(dim=1) / p_sum

        # Lag-4 frequency & lag-2 temporal normalized correlation magnitudes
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
        lag4_cf = (corr_f.abs() / pow_f).clamp(0.0, 1.0)

        corr_t2 = (s2 * s0.conj()).sum(dim=1)
        pow_t2 = (s2.abs().square() + s0.abs().square()).sum(dim=1) * 0.5 + 1e-8
        lag2_ct = (corr_t2.abs() / pow_t2).clamp(0.0, 1.0)

        ctx = torch.stack(
            [
                torch.log(noise_hat + 1e-6),
                torch.log((1.0 - noise_hat).clamp(min=1e-4) / (noise_hat + 1e-6)),
                torch.log(peak_val / p_mean + 1e-6),
                torch.log(peak_val / (peak_noise_scale * noise_hat + 1e-6) + 1e-6),
                peak_coh,
                tau_peak / 8.0,
                omega_t_peak / 0.3,
                top3_energy_frac,
                delay_spread_proxy,
                inband_neg_ratio,
                lag4_cf,
                lag2_ct,
            ],
            dim=-1,
        ).to(torch.float32)

        return ctx, noise_hat.unsqueeze(-1).to(torch.float32), tau_peak.to(torch.float32), omega_t_peak.to(torch.float32)


# ---------------------------------------------------------------------------
# 2. Exact U(1)-equivariant complex primitives (zero bias in complex paths)
# ---------------------------------------------------------------------------


class ComplexLinearNoBias(nn.Module):
    """Bias-free complex linear layer over channel dimension: exact U(1)-equivariant."""

    def __init__(self, in_ch: int, out_ch: int, init_scale: float = 1.0) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.w_r = nn.Linear(self.in_ch, self.out_ch, bias=False)
        self.w_i = nn.Linear(self.in_ch, self.out_ch, bias=False)
        std = init_scale / math.sqrt(max(self.in_ch, 1))
        nn.init.normal_(self.w_r.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_i.weight, mean=0.0, std=std * 0.5)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Transform complex tensor ``(..., in_ch) -> (..., out_ch)``."""
        zr, zi = z.real.float(), z.imag.float()
        yr = self.w_r(zr) - self.w_i(zi)
        yi = self.w_i(zr) + self.w_r(zi)
        return torch.complex(yr, yi)


class ComplexConv1dNoBias(nn.Module):
    """Bias-free complex 1D convolution along delay/freq axis: U(1) & shift-equivariant."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be odd for symmetric padding, got {kernel_size}")
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.groups = int(groups)
        self.padding = self.dilation * (self.kernel_size - 1) // 2
        self.conv_r = nn.Conv1d(
            self.in_ch,
            self.out_ch,
            kernel_size=self.kernel_size,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=False,
        )
        self.conv_i = nn.Conv1d(
            self.in_ch,
            self.out_ch,
            kernel_size=self.kernel_size,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=False,
        )
        fan_in = (self.in_ch // self.groups) * self.kernel_size
        std = 1.0 / math.sqrt(max(fan_in, 1))
        nn.init.normal_(self.conv_r.weight, mean=0.0, std=std)
        nn.init.normal_(self.conv_i.weight, mean=0.0, std=std * 0.5)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Transform complex tensor ``(B, in_ch, D) -> (B, out_ch, D)``."""
        zr, zi = z.real.float(), z.imag.float()
        yr = self.conv_r(zr) - self.conv_i(zi)
        yi = self.conv_i(zr) + self.conv_r(zi)
        return torch.complex(yr, yi)


def complex_rms_norm(z: torch.Tensor, dim: int = 1, eps: float = 1e-6) -> torch.Tensor:
    """Strictly U(1)-equivariant complex RMS normalization along ``dim``."""
    pow_mean = (z.real.float().square() + z.imag.float().square()).mean(dim=dim, keepdim=True)
    return z * torch.rsqrt(pow_mean + eps)


def extract_delay_invariants(
    g_cur: torch.Tensor,
    g_dc: torch.Tensor,
    u: torch.Tensor,
    Z: torch.Tensor | None,
    ctx: torch.Tensor,
) -> torch.Tensor:
    """Build strictly U(1)-global-phase-invariant per-delay real features ``(B, F_inv, D)``.

    Channels:
      - |g_cur[0..2]|, |g_dc[0..2]|, |u[0..2]|, log(|g_dc[0..2]| + 1e-4)  -> 12
      - Inter-symbol Hermitian cross-products (raw Re/Im + norm Re/Im)    -> 12
      - Adjacent-delay Hermitian cross-product (avg sym 0/2, Re/Im)       -> 2
      - Optional latent complex magnitudes |Z| (B, C, D)                  -> C
      - Broadcast global context ctx (B, 12, 1)                           -> 12
    Total: 38 + C channels.
    """
    B, D, _ = g_dc.shape
    gc = g_cur.to(torch.complex64)
    gd = g_dc.to(torch.complex64)
    uc = u.to(torch.complex64)

    mag_g = gc.abs()  # (B, D, 3)
    mag_d = gd.abs()  # (B, D, 3)
    mag_u = uc.abs()  # (B, D, 3)
    log_d = torch.log(mag_d + 1e-4)

    # Inter-symbol Hermitian cross-products
    c20 = gd[:, :, 2] * gd[:, :, 0].conj()
    c10 = gd[:, :, 1] * gd[:, :, 0].conj()
    c21 = gd[:, :, 2] * gd[:, :, 1].conj()
    pwr_02 = (mag_d[:, :, 0].square() + mag_d[:, :, 2].square()) * 0.5 + 1e-4
    pwr_01 = (mag_d[:, :, 0].square() + mag_d[:, :, 1].square()) * 0.5 + 1e-4
    pwr_12 = (mag_d[:, :, 1].square() + mag_d[:, :, 2].square()) * 0.5 + 1e-4

    raw_cross = torch.stack([c20.real, c20.imag, c10.real, c10.imag, c21.real, c21.imag], dim=1)
    norm_cross = torch.stack(
        [
            c20.real / pwr_02,
            c20.imag / pwr_02,
            c10.real / pwr_01,
            c10.imag / pwr_01,
            c21.real / pwr_12,
            c21.imag / pwr_12,
        ],
        dim=1,
    )

    # Adjacent-delay Hermitian cross-product (captures fractional-delay sinc phase)
    adj_c = 0.5 * (
        gd[:, 1:, 0] * gd[:, :-1, 0].conj() + gd[:, 1:, 2] * gd[:, :-1, 2].conj()
    )  # (B, D-1)
    adj_pad = F.pad(adj_c, (0, 1))  # (B, D)
    adj_ri = torch.stack([adj_pad.real, adj_pad.imag], dim=1)  # (B, 2, D)

    ctx_b = ctx.unsqueeze(-1).expand(-1, -1, D)  # (B, 12, D)

    feats = [
        mag_g.transpose(1, 2),
        mag_d.transpose(1, 2),
        mag_u.transpose(1, 2),
        log_d.transpose(1, 2),
        raw_cross,
        norm_cross,
        adj_ri,
    ]
    if Z is not None:
        feats.append(Z.abs().float())
    feats.append(ctx_b)
    return torch.cat(feats, dim=1)


# ---------------------------------------------------------------------------
# 3. Shared Analytic HQS Data-Consistency Sub-Module
# ---------------------------------------------------------------------------


class AnalyticHQSDC(nn.Module):
    """Per-layer learned SNR-scaled HQS Data-Consistency update in v-invariant delay space."""

    def __init__(self, ctx_dim: int = 12, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = bool(enabled)
        if self.enabled:
            self.mu_net = nn.Sequential(
                nn.Linear(ctx_dim, 24),
                nn.LeakyReLU(0.2, inplace=False),
                nn.Linear(24, 3),  # mu0_scale, mu1_scale, sym2_blend_logit
            )
            nn.init.zeros_(self.mu_net[-1].weight)
            nn.init.constant_(self.mu_net[-1].bias, 0.0)

    def forward(
        self,
        ops: DelaySubspaceOperators,
        g_cur: torch.Tensor,
        g_mf: torch.Tensor,
        ctx: torch.Tensor,
        noise_hat: torch.Tensor,
        g_mf_eigs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(g_dc: (B, D, 3), u: (B, D, 3))``."""
        if g_mf_eigs is not None and self.enabled:
            raw = self.mu_net(ctx)  # (B, 3)
            n_clamped = noise_hat.clamp(min=1e-4)  # (B, 1)
            mu0 = F.softplus(raw[:, 0:1]) * n_clamped + 1e-4
            mu1 = F.softplus(raw[:, 1:2]) * n_clamped + 1e-4
            blend = torch.sigmoid(raw[:, 2:3])  # (B, 1)
            return ops.fast_hqs_and_residual(g_cur, g_mf_eigs, mu0, mu1, blend)

        u = g_mf - ops.apply_gram(g_cur)
        if not self.enabled:
            return g_cur, u

        raw = self.mu_net(ctx)  # (B, 3)
        n_clamped = noise_hat.clamp(min=1e-4)  # (B, 1)
        mu0 = F.softplus(raw[:, 0:1]) * n_clamped + 1e-4
        mu1 = F.softplus(raw[:, 1:2]) * n_clamped + 1e-4
        blend = torch.sigmoid(raw[:, 2:3]).unsqueeze(-1)  # (B, 1) -> broadcast over D

        g0_dc = ops.hqs_solve(g_mf[:, :, 0], g_cur[:, :, 0], mu0, mode=0)
        g2_dc = ops.hqs_solve(g_mf[:, :, 2], g_cur[:, :, 2], mu0, mode=0)
        s2_prior = (1.0 - blend.squeeze(-1)) * g_cur[:, :, 1] + blend.squeeze(-1) * (
            0.5 * (g0_dc + g2_dc)
        )
        g1_dc = ops.hqs_solve(g_mf[:, :, 1], s2_prior, mu1, mode=1)
        g_dc = torch.stack([g0_dc, g1_dc, g2_dc], dim=-1)
        return g_dc, u


# ---------------------------------------------------------------------------
# 4. Real-valued U(1)-invariant Delay Wiener Gate / Hypernet Helper
# ---------------------------------------------------------------------------


class DelayInvariantConvNet(nn.Module):
    """Lightweight multi-scale 1D real ConvNet with global pooling on U(1)-invariant delay features."""

    def __init__(self, in_ch: int, hidden_ch: int, out_ch: int) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.hidden_ch = int(hidden_ch)
        self.out_ch = int(out_ch)
        self.in_proj = nn.Conv1d(self.in_ch, self.hidden_ch, kernel_size=1)
        self.dw1 = nn.Conv1d(self.hidden_ch, self.hidden_ch, kernel_size=5, padding=2, groups=self.hidden_ch)
        self.pw1 = nn.Conv1d(self.hidden_ch, self.hidden_ch, kernel_size=1)
        self.dw2 = nn.Conv1d(
            self.hidden_ch, self.hidden_ch, kernel_size=3, padding=2, dilation=2, groups=self.hidden_ch
        )
        self.pw2 = nn.Conv1d(self.hidden_ch * 2, self.hidden_ch, kernel_size=1)
        self.out_proj = nn.Conv1d(self.hidden_ch, self.out_ch, kernel_size=1)
        self.act = nn.LeakyReLU(0.2, inplace=False)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.in_proj(x))
        h = h + self.act(self.pw1(self.dw1(h)))
        h2 = self.dw2(h)
        h_pool = h2.mean(dim=-1, keepdim=True).expand_as(h2)
        h = h + self.act(self.pw2(torch.cat([h2, h_pool], dim=1)))
        return self.out_proj(h)


# ---------------------------------------------------------------------------
# 5. Four Candidate Block Structures (B1, B2, B3, B4)
# ---------------------------------------------------------------------------


class U1WienerDCBlock(nn.Module):
    """Block B1: Strict U(1) Complex DW/PW Delay-Conv + Wiener Gate + Analytic HQS DC."""

    def __init__(
        self,
        d_latent: int = 32,
        c_gate: int = 32,
        use_dc: bool = True,
        ctx_dim: int = 12,
    ) -> None:
        super().__init__()
        self.d_latent = int(d_latent)
        self.c_gate = int(c_gate)
        self.use_dc = bool(use_dc)
        self.dc = AnalyticHQSDC(ctx_dim=ctx_dim, enabled=use_dc)

        self.in_proj = ComplexLinearNoBias(9, self.d_latent)
        self.dw_d1 = ComplexConv1dNoBias(self.d_latent, self.d_latent, kernel_size=5, dilation=1, groups=self.d_latent)
        self.dw_d2 = ComplexConv1dNoBias(self.d_latent, self.d_latent, kernel_size=5, dilation=2, groups=self.d_latent)
        self.pw = ComplexLinearNoBias(self.d_latent, self.d_latent)

        inv_ch = 38 + self.d_latent
        out_gate = 2 * self.d_latent + 6  # (w_r, w_i) for Z + (s_r, s_i) for g_dc[0..2]
        self.gate_net = DelayInvariantConvNet(in_ch=inv_ch, hidden_ch=self.c_gate, out_ch=out_gate)

        self.out_proj = ComplexLinearNoBias(self.d_latent, 3, init_scale=0.1)

    def forward(
        self,
        ops: DelaySubspaceOperators,
        g_cur: torch.Tensor,
        Z_cur: torch.Tensor,
        g_mf: torch.Tensor,
        rp_al: torch.Tensor,
        ctx: torch.Tensor,
        noise_hat: torch.Tensor,
        g_mf_eigs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del rp_al  # unused by B1
        g_dc, u = self.dc(ops, g_cur, g_mf, ctx, noise_hat, g_mf_eigs=g_mf_eigs)

        # (B, D, 9) -> (B, C, D)
        feat_c = torch.cat([g_cur, g_dc, u], dim=-1)
        Z_in = Z_cur + self.in_proj(feat_c).transpose(1, 2)

        # Multi-scale complex depthwise delay filtering + pointwise mixing
        Z_n = complex_rms_norm(Z_in, dim=1)
        Z_conv = self.dw_d1(Z_n) + self.dw_d2(Z_n)
        Z_mix = self.pw(Z_conv.transpose(1, 2)).transpose(1, 2)

        # Strictly U(1)-invariant complex Wiener gate
        inv = extract_delay_invariants(g_cur, g_dc, u, Z_in, ctx)
        gate_out = self.gate_net(inv)  # (B, 2C + 6, D)
        C = self.d_latent
        wr = torch.tanh(gate_out[:, :C, :])
        wi = 0.5 * torch.tanh(gate_out[:, C : 2 * C, :])
        w_z = torch.complex(1.0 + wr, wi)
        Z_next = Z_in + w_z * Z_mix

        # Direct per-delay 3-symbol shrinkage gate on g_dc
        sr = 0.5 * torch.tanh(gate_out[:, 2 * C : 2 * C + 3, :]).transpose(1, 2)  # (B, D, 3)
        si = 0.25 * torch.tanh(gate_out[:, 2 * C + 3 : 2 * C + 6, :]).transpose(1, 2)
        g_dc_gated = g_dc * torch.complex(1.0 + sr, si)

        delta_g = self.out_proj(Z_next.transpose(1, 2))  # (B, D, 3)
        g_next = g_dc_gated + delta_g
        return g_next, Z_next


class DelayAttnDCBlock(nn.Module):
    """Block B2: U(1)-Equivariant Hermitian Complex Multi-Head Delay Self-Attention + HQS DC."""

    def __init__(
        self,
        num_delays: int = 40,
        d_latent: int = 32,
        num_heads: int = 4,
        c_gate: int = 32,
        use_dc: bool = True,
        ctx_dim: int = 12,
    ) -> None:
        super().__init__()
        if d_latent % num_heads != 0:
            raise ValueError(f"d_latent ({d_latent}) must be divisible by num_heads ({num_heads})")
        self.num_delays = int(num_delays)
        self.d_latent = int(d_latent)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_latent // self.num_heads
        self.c_gate = int(c_gate)
        self.use_dc = bool(use_dc)

        self.dc = AnalyticHQSDC(ctx_dim=ctx_dim, enabled=use_dc)
        self.in_proj = ComplexLinearNoBias(9, self.d_latent)

        self.q_proj = ComplexLinearNoBias(self.d_latent, self.d_latent)
        self.k_proj = ComplexLinearNoBias(self.d_latent, self.d_latent)
        self.v_proj = ComplexLinearNoBias(self.d_latent, self.d_latent)
        self.attn_out = ComplexLinearNoBias(self.d_latent, self.d_latent)

        # Learnable relative delay bias (shift-equivariant to STO)
        self.rel_pos_bias = nn.Parameter(torch.zeros(self.num_heads, 2 * self.num_delays - 1))
        idx = torch.arange(self.num_delays, dtype=torch.long)
        rel_idx = (idx[:, None] - idx[None, :]) + (self.num_delays - 1)  # (D, D)
        self.register_buffer("rel_idx", rel_idx, persistent=False)

        # Context-conditioned attention temperature & FiLM gate
        self.ctx_attn_net = nn.Sequential(
            nn.Linear(ctx_dim, 24),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Linear(24, self.num_heads),
        )
        nn.init.zeros_(self.ctx_attn_net[-1].weight)
        nn.init.zeros_(self.ctx_attn_net[-1].bias)

        # Lightweight Wiener gate + complex pointwise FFN
        self.pw_ffn = ComplexLinearNoBias(self.d_latent, self.d_latent)
        inv_ch = 38 + self.d_latent
        self.gate_net = DelayInvariantConvNet(in_ch=inv_ch, hidden_ch=self.c_gate, out_ch=2 * self.d_latent + 6)
        self.out_proj = ComplexLinearNoBias(self.d_latent, 3, init_scale=0.1)

    def forward(
        self,
        ops: DelaySubspaceOperators,
        g_cur: torch.Tensor,
        Z_cur: torch.Tensor,
        g_mf: torch.Tensor,
        rp_al: torch.Tensor,
        ctx: torch.Tensor,
        noise_hat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del rp_al  # unused by B2
        B, D, _ = g_cur.shape
        g_dc, u = self.dc(ops, g_cur, g_mf, ctx, noise_hat)

        feat_c = torch.cat([g_cur, g_dc, u], dim=-1)
        Z_in = Z_cur + self.in_proj(feat_c).transpose(1, 2)  # (B, C, D)

        Z_n = complex_rms_norm(Z_in, dim=1).transpose(1, 2)  # (B, D, C)
        Q = self.q_proj(Z_n).reshape(B, D, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B, H, D, hd)
        K = self.k_proj(Z_n).reshape(B, D, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.v_proj(Z_n).reshape(B, D, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Real Hermitian inner product: Re(<q_i, k_j>) = Qr Kr^T + Qi Ki^T (strictly U(1)-invariant!)
        Qr, Qi = Q.real.float(), Q.imag.float()
        Kr, Ki = K.real.float(), K.imag.float()
        logits = torch.matmul(Qr, Kr.transpose(-2, -1)) + torch.matmul(Qi, Ki.transpose(-2, -1))
        temp = torch.exp(0.5 * torch.tanh(self.ctx_attn_net(ctx)))[:, :, None, None]  # (B, H, 1, 1)
        scale = temp / math.sqrt(float(self.head_dim))
        rpb = self.rel_pos_bias[:, self.rel_idx]  # (H, D, D)
        attn = torch.softmax(logits * scale + rpb[None, :, :, :], dim=-1)  # real (B, H, D, D)

        # Real attention weights applied linearly to complex V -> exact U(1)-equivariant!
        Vr, Vi = V.real.float(), V.imag.float()
        Or = torch.matmul(attn, Vr).permute(0, 2, 1, 3).reshape(B, D, self.d_latent)
        Oi = torch.matmul(attn, Vi).permute(0, 2, 1, 3).reshape(B, D, self.d_latent)
        Z_attn = Z_in + self.attn_out(torch.complex(Or, Oi)).transpose(1, 2)

        # Lightweight U(1) Wiener gate + pointwise complex FFN
        Z_mix = self.pw_ffn(complex_rms_norm(Z_attn, dim=1).transpose(1, 2)).transpose(1, 2)
        inv = extract_delay_invariants(g_cur, g_dc, u, Z_attn, ctx)
        gate_out = self.gate_net(inv)
        C = self.d_latent
        wr = torch.tanh(gate_out[:, :C, :])
        wi = 0.5 * torch.tanh(gate_out[:, C : 2 * C, :])
        Z_next = Z_attn + torch.complex(1.0 + wr, wi) * Z_mix

        sr = 0.5 * torch.tanh(gate_out[:, 2 * C : 2 * C + 3, :]).transpose(1, 2)
        si = 0.25 * torch.tanh(gate_out[:, 2 * C + 3 : 2 * C + 6, :]).transpose(1, 2)
        g_dc_gated = g_dc * torch.complex(1.0 + sr, si)

        delta_g = self.out_proj(Z_next.transpose(1, 2))
        g_next = g_dc_gated + delta_g
        return g_next, Z_next


class DynWiener3x3DCBlock(nn.Module):
    """Block B3: Per-delay dynamic 3-tap x 3-sym complex Wiener hypernetwork + Analytic HQS DC.

    At every frame b and delay bin d, directly outputs a complex linear filter:
        g_next[b, d] = W_t[b, d] @ g_dc[b, d]
                     + W_u[b, d] @ u[b, d]
                     + W_m[b, d] @ g_dc[b, d - 1]
                     + W_p[b, d] @ g_dc[b, d + 1]
                     + W_prev[b, d] @ g_cur[b, d]
    Initialized as identity on g_dc and zero elsewhere. Strictly U(1)-equivariant.
    """

    def __init__(
        self,
        c_hyper: int = 64,
        use_dc: bool = True,
        ctx_dim: int = 12,
    ) -> None:
        super().__init__()
        self.c_hyper = int(c_hyper)
        self.use_dc = bool(use_dc)
        self.dc = AnalyticHQSDC(ctx_dim=ctx_dim, enabled=use_dc)

        # 5 matrices of shape (3, 3) complex = 5 * 18 = 90 real outputs per delay bin
        inv_ch = 38
        self.hyper_net = DelayInvariantConvNet(in_ch=inv_ch, hidden_ch=self.c_hyper, out_ch=90)

        # Learnable base residual coefficients (initialized to identity on g_dc)
        self.base_wt_r = nn.Parameter(torch.eye(3))
        self.base_wt_i = nn.Parameter(torch.zeros(3, 3))

    def _matvec_c(self, W_ri: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Apply per-delay 3x3 complex matrix W_ri ``(B, D, 18)`` to ``x (B, D, 3)``."""
        Wr = W_ri[:, :, :9].reshape(x.shape[0], x.shape[1], 3, 3)
        Wi = W_ri[:, :, 9:].reshape(x.shape[0], x.shape[1], 3, 3)
        W = torch.complex(Wr, Wi)
        return torch.einsum("bdij,bdj->bdi", W, x.to(torch.complex64))

    def forward(
        self,
        ops: DelaySubspaceOperators,
        g_cur: torch.Tensor,
        Z_cur: torch.Tensor | None,
        g_mf: torch.Tensor,
        rp_al: torch.Tensor,
        ctx: torch.Tensor,
        noise_hat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del rp_al  # unused by B3
        g_dc, u = self.dc(ops, g_cur, g_mf, ctx, noise_hat)

        inv = extract_delay_invariants(g_cur, g_dc, u, None, ctx)  # (B, 38, D)
        W_all = self.hyper_net(inv).transpose(1, 2)  # (B, D, 90)

        # Smooth bounded deltas around identity for numerical stability across -8..20 dB
        wt_d = W_all[:, :, 0:18]
        wu = 0.5 * torch.tanh(W_all[:, :, 18:36])
        wm = 0.5 * torch.tanh(W_all[:, :, 36:54])
        wp = 0.5 * torch.tanh(W_all[:, :, 54:72])
        wprev = 0.5 * torch.tanh(W_all[:, :, 72:90])

        # Base identity + bounded hypernet delta for W_t
        wt_r = self.base_wt_r[None, None, :, :] + torch.tanh(wt_d[:, :, :9].reshape(g_dc.shape[0], g_dc.shape[1], 3, 3))
        wt_i = self.base_wt_i[None, None, :, :] + 0.5 * torch.tanh(
            wt_d[:, :, 9:].reshape(g_dc.shape[0], g_dc.shape[1], 3, 3)
        )
        g_next = torch.einsum("bdij,bdj->bdi", torch.complex(wt_r, wt_i), g_dc.to(torch.complex64))
        g_next = g_next + self._matvec_c(wu, u)

        g_m = F.pad(g_dc[:, :-1, :], (0, 0, 1, 0))  # shifted right -> index d holds d-1
        g_p = F.pad(g_dc[:, 1:, :], (0, 0, 0, 1))   # shifted left  -> index d holds d+1
        g_next = g_next + self._matvec_c(wm, g_m)
        g_next = g_next + self._matvec_c(wp, g_p)
        g_next = g_next + self._matvec_c(wprev, g_cur)
        return g_next, Z_cur


class DualDomainDFDCBlock(nn.Module):
    """Block B4: Alternating Delay-Time U(1) Wiener DC + Comb-4 Frequency-Domain Complex Mixing."""

    def __init__(
        self,
        d_latent: int = 32,
        c_gate: int = 32,
        c_freq: int = 16,
        use_dc: bool = True,
        ctx_dim: int = 12,
    ) -> None:
        super().__init__()
        self.d_latent = int(d_latent)
        self.c_gate = int(c_gate)
        self.c_freq = int(c_freq)
        self.use_dc = bool(use_dc)

        self.delay_blk = U1WienerDCBlock(
            d_latent=self.d_latent,
            c_gate=self.c_gate,
            use_dc=use_dc,
            ctx_dim=ctx_dim,
        )

        # Comb-4 (60-point) v-invariant frequency-domain U(1)-equivariant refinement sub-block
        self.f_in = ComplexLinearNoBias(6, self.c_freq)
        self.f_dw = ComplexConv1dNoBias(self.c_freq, self.c_freq, kernel_size=5, dilation=1, groups=self.c_freq)
        self.f_pw = ComplexLinearNoBias(self.c_freq, self.c_freq)
        # Real frequency gate invariants: |h_f|(3) + |res_f|(3) + |z_f|(c_freq) + sym2_mask(1) + ctx(12)
        f_inv_ch = 7 + self.c_freq + ctx_dim
        self.f_gate = nn.Sequential(
            nn.Conv1d(f_inv_ch, 24, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv1d(24, 2 * self.c_freq, kernel_size=1),
        )
        nn.init.zeros_(self.f_gate[-1].weight)
        nn.init.zeros_(self.f_gate[-1].bias)
        self.f_out = ComplexLinearNoBias(self.c_freq, 3, init_scale=0.1)

    def forward(
        self,
        ops: DelaySubspaceOperators,
        g_cur: torch.Tensor,
        Z_cur: torch.Tensor,
        g_mf: torch.Tensor,
        rp_al: torch.Tensor,
        ctx: torch.Tensor,
        noise_hat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_mid, Z_next = self.delay_blk(ops, g_cur, Z_cur, g_mf, rp_al, ctx, noise_hat)

        # Map delay state to exact v-invariant 60-point comb-4 frequency lattice
        B = g_mid.shape[0]
        F0_t = ops.F0.T  # (D, 60)
        h_f0 = g_mid[:, :, 0] @ F0_t
        h_f1 = g_mid[:, :, 1] @ F0_t
        h_f2 = g_mid[:, :, 2] @ F0_t
        h_f = torch.stack([h_f0, h_f1, h_f2], dim=-1)  # (B, 60, 3)

        # Exact pilot residual on comb-4 lattice (0 inside symbol-2 SSS hole)
        res_f = torch.zeros_like(h_f)
        res_f[:, :, 0] = rp_al[:, :60] - h_f0
        res_f[:, :12, 1] = rp_al[:, 60:72] - h_f1[:, :12]
        res_f[:, 48:60, 1] = rp_al[:, 72:84] - h_f1[:, 48:60]
        res_f[:, :, 2] = rp_al[:, 84:144] - h_f2

        z_f = self.f_in(torch.cat([h_f, res_f], dim=-1)).transpose(1, 2)  # (B, C_f, 60)
        z_fn = complex_rms_norm(z_f, dim=1)
        z_fmix = self.f_pw(self.f_dw(z_fn).transpose(1, 2)).transpose(1, 2)

        f_inv = torch.cat(
            [
                h_f.abs().transpose(1, 2),
                res_f.abs().transpose(1, 2),
                z_f.abs().float(),
                ops.sym2_f_mask.expand(B, -1, -1),
                ctx.unsqueeze(-1).expand(-1, -1, 60),
            ],
            dim=1,
        )
        fg = self.f_gate(f_inv)
        cf = self.c_freq
        w_f = torch.complex(1.0 + torch.tanh(fg[:, :cf, :]), 0.5 * torch.tanh(fg[:, cf:, :]))
        z_fout = z_f + w_f * z_fmix

        delta_f = self.f_out(z_fout.transpose(1, 2))  # (B, 60, 3)
        F0_adj_t = ops.F0_adj.T  # (60, D)
        dg0 = delta_f[:, :, 0] @ F0_adj_t
        dg1 = delta_f[:, :, 1] @ F0_adj_t
        dg2 = delta_f[:, :, 2] @ F0_adj_t
        g_next = g_mid + torch.stack([dg0, dg1, dg2], dim=-1)
        return g_next, Z_next


# ---------------------------------------------------------------------------
# 6. Unified Delay-Subspace Channel Estimator Wrapper
# ---------------------------------------------------------------------------


class DelayDomainCEModel(nn.Module):
    """Unified wrapper supporting all 4 delay-subspace block structures + ablations.

    Strict fairness contract:
      - ``forward(r_p, pci)`` accepts ONLY noisy de-rotated pilots ``r_p (B, 144)``
        and cell ID ``pci (B,)`` (used solely for ``v = pci % 4`` synthesis matrix lookup).
      - Strictly RMS scale-equivariant (R_+) and global-phase equivariant (U(1)).
      - Pure float32/complex64 execution inside all FFT/HQS/rotation operators.
    """

    VALID_BLOCKS = {
        "u1_wiener_dc",
        "delay_attn_dc",
        "dyn_wiener_3x3_dc",
        "dual_domain_df_dc",
    }

    def __init__(
        self,
        block_type: BlockType = "u1_wiener_dc",
        d_min: int = -8,
        d_max: int = 32,
        num_layers: int = 4,
        d_latent: int = 32,
        c_gate: int = 32,
        c_hyper: int = 64,
        c_freq: int = 16,
        num_heads: int = 4,
        use_coherent_align: bool = True,
        use_dc: bool = True,
        use_fast_eigen_hqs: bool = False,
        use_3sym_periodogram: bool = False,
        n_sc: int = 240,
        n_sym: int = 3,
        n_fft: int = 512,
        eig_tol: float = 1e-8,
    ) -> None:
        super().__init__()
        if block_type not in self.VALID_BLOCKS:
            raise ValueError(f"Unknown block_type {block_type!r}; expected one of {sorted(self.VALID_BLOCKS)}")

        self.block_type = str(block_type)
        self.d_min = int(d_min)
        self.d_max = int(d_max)
        self.num_delays = self.d_max - self.d_min
        self.num_layers = int(num_layers)
        self.d_latent = int(d_latent)
        self.c_gate = int(c_gate)
        self.c_hyper = int(c_hyper)
        self.c_freq = int(c_freq)
        self.num_heads = int(num_heads)
        self.use_coherent_align = bool(use_coherent_align)
        self.use_dc = bool(use_dc)
        self.use_fast_eigen_hqs = bool(use_fast_eigen_hqs)
        self.use_3sym_periodogram = bool(use_3sym_periodogram)
        self.n_sc = int(n_sc)
        self.n_sym = int(n_sym)
        self.n_fft = int(n_fft)
        self.eig_tol = float(eig_tol)
        self.nm = self.n_sc * self.n_sym
        self.ctx_dim = 12

        self.ops = DelaySubspaceOperators(
            d_min=self.d_min,
            d_max=self.d_max,
            n_sc=self.n_sc,
            n_sym=self.n_sym,
            n_fft=self.n_fft,
            eig_tol=self.eig_tol,
        )

        # Soft-gated coherent alignment (starts active ~sigmoid(1.5)=0.82)
        if self.use_coherent_align:
            self.align_gate_net: nn.Module | None = nn.Sequential(
                nn.Linear(self.ctx_dim, 24),
                nn.LeakyReLU(0.2, inplace=False),
                nn.Linear(24, 2),
            )
            nn.init.zeros_(self.align_gate_net[-1].weight)
            nn.init.constant_(self.align_gate_net[-1].bias, 1.5)
        else:
            self.align_gate_net = None

        # Initial closed-form SNR-adaptive HQS regularization
        self.init_mu_net = nn.Sequential(
            nn.Linear(self.ctx_dim, 24),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Linear(24, 2),  # mu0_init_scale, mu1_init_scale
        )
        nn.init.zeros_(self.init_mu_net[-1].weight)
        nn.init.zeros_(self.init_mu_net[-1].bias)

        # Latent initializer for blocks carrying a complex hidden tensor Z
        self.uses_latent = self.block_type != "dyn_wiener_3x3_dc"
        if self.uses_latent:
            self.stem_z: nn.Module | None = ComplexLinearNoBias(6, self.d_latent)
        else:
            self.stem_z = None

        blocks: list[nn.Module] = []
        for _ in range(self.num_layers):
            if self.block_type == "u1_wiener_dc":
                blocks.append(
                    U1WienerDCBlock(
                        d_latent=self.d_latent,
                        c_gate=self.c_gate,
                        use_dc=self.use_dc,
                        ctx_dim=self.ctx_dim,
                    )
                )
            elif self.block_type == "delay_attn_dc":
                blocks.append(
                    DelayAttnDCBlock(
                        num_delays=self.num_delays,
                        d_latent=self.d_latent,
                        num_heads=self.num_heads,
                        c_gate=self.c_gate,
                        use_dc=self.use_dc,
                        ctx_dim=self.ctx_dim,
                    )
                )
            elif self.block_type == "dyn_wiener_3x3_dc":
                blocks.append(
                    DynWiener3x3DCBlock(
                        c_hyper=self.c_hyper,
                        use_dc=self.use_dc,
                        ctx_dim=self.ctx_dim,
                    )
                )
            elif self.block_type == "dual_domain_df_dc":
                blocks.append(
                    DualDomainDFDCBlock(
                        d_latent=self.d_latent,
                        c_gate=self.c_gate,
                        c_freq=self.c_freq,
                        use_dc=self.use_dc,
                        ctx_dim=self.ctx_dim,
                    )
                )
        self.blocks = nn.ModuleList(blocks)

    @torch.no_grad()
    def get_align_gate_stats(self, r_p: torch.Tensor) -> dict[str, float]:
        """Diagnostic helper reporting mean coherent alignment gates and blind SNR."""
        rp_c = r_p.to(torch.complex64)
        rms = torch.sqrt(rp_c.abs().square().mean(dim=1) + 1e-12)
        rp_norm = rp_c / rms[:, None]
        ctx, noise_hat, tau_peak, omega_t_peak = self.ops.extract_blind_delay_context(
            rp_norm, use_3sym_periodogram=self.use_3sym_periodogram
        )
        if self.align_gate_net is not None:
            gates = torch.sigmoid(self.align_gate_net(ctx))
            gf_m = float(gates[:, 0].mean().item())
            gt_m = float(gates[:, 1].mean().item())
        else:
            gf_m, gt_m = 0.0, 0.0
        return {
            "mean_gf": gf_m,
            "mean_gt": gt_m,
            "mean_noise_hat": float(noise_hat.mean().item()),
            "mean_abs_tau_peak": float(tau_peak.abs().mean().item()),
            "mean_abs_omega_peak": float(omega_t_peak.abs().mean().item()),
        }

    def forward(self, r_p: torch.Tensor, pci: torch.Tensor | int) -> torch.Tensor:
        """Estimate vectorized PBCH channel grid ``(B, 720)`` complex64 from ``(r_p, pci)``."""
        rp_c = r_p.to(torch.complex64)
        B = rp_c.shape[0]
        dev = rp_c.device

        # 1. Exact RMS normalization (R_+ scale-equivariance)
        rms = torch.sqrt(rp_c.abs().square().mean(dim=1) + 1e-12).to(torch.float32)  # (B,)
        rp_norm = rp_c / rms[:, None]

        # 2. Blind coherent front-end & U(1)-invariant context
        ctx, noise_hat, tau_peak, omega_t_peak = self.ops.extract_blind_delay_context(
            rp_norm, use_3sym_periodogram=self.use_3sym_periodogram
        )

        tau_eff: torch.Tensor | None = None
        omega_eff: torch.Tensor | None = None
        if self.use_coherent_align and self.align_gate_net is not None:
            gates = torch.sigmoid(self.align_gate_net(ctx))  # (B, 2)
            tau_eff = gates[:, 0] * tau_peak
            omega_eff = gates[:, 1] * omega_t_peak
            phase_in = (
                (2.0 * math.pi / float(self.n_fft)) * tau_eff[:, None] * self.ops.k_rel_p[None, :]
                - omega_eff[:, None] * self.ops.m_rel_p[None, :]
            )
            rp_al = rp_norm * torch.polar(torch.ones_like(phase_in), phase_in).to(torch.complex64)
        else:
            rp_al = rp_norm

        # 3. Exact v-invariant matched-filter projection & SNR-adaptive initial HQS solve
        raw_init = self.init_mu_net(ctx)
        n_clamped = noise_hat.clamp(min=1e-4)
        mu0_init = F.softplus(raw_init[:, 0:1]) * n_clamped + 1e-4
        mu1_init = F.softplus(raw_init[:, 1:2]) * n_clamped + 1e-4

        g_mf_eigs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if self.use_fast_eigen_hqs:
            g_mf, g_mf_eigs = self.ops.project_pilots_mf_and_eig(rp_al)
            g_cur = self.ops.fast_init_hqs(g_mf_eigs, mu0_init, mu1_init)
        else:
            g_mf = self.ops.project_pilots_mf(rp_al)  # (B, D, 3)
            g0_i = self.ops.hqs_solve(g_mf[:, :, 0], None, mu0_init, mode=0)
            g2_i = self.ops.hqs_solve(g_mf[:, :, 2], None, mu0_init, mode=0)
            g1_i = self.ops.hqs_solve(g_mf[:, :, 1], 0.5 * (g0_i + g2_i), mu1_init, mode=1)
            g_cur = torch.stack([g0_i, g1_i, g2_i], dim=-1)  # (B, D, 3)

        Z_cur: torch.Tensor | None = None
        if self.stem_z is not None:
            Z_cur = self.stem_z(torch.cat([g_mf, g_cur], dim=-1)).transpose(1, 2)  # (B, C, D)

        # 4. Iterative Delay-Subspace refinement blocks
        for blk in self.blocks:
            if self.use_fast_eigen_hqs and isinstance(blk, U1WienerDCBlock):
                g_cur, Z_cur = blk(self.ops, g_cur, Z_cur, g_mf, rp_al, ctx, noise_hat, g_mf_eigs=g_mf_eigs)
            else:
                g_cur, Z_cur = blk(self.ops, g_cur, Z_cur, g_mf, rp_al, ctx, noise_hat)

        # 5. Exact v-dependent frequency synthesis: H_d[b, k, m] = sum_d F_syn[v_b, k, d] * g[b, d, m]
        if isinstance(pci, int):
            v_idx = torch.full((B,), int(pci) % 4, dtype=torch.long, device=dev)
        else:
            v_idx = (pci.to(device=dev, dtype=torch.long).reshape(-1)) % 4

        H_d = torch.empty((B, self.n_sc, self.n_sym), dtype=torch.complex64, device=dev)
        for v in range(4):
            mask = v_idx == v
            if not bool(torch.any(mask)):
                continue
            F_v = self.ops.F_syn[v]  # (240, D)
            # (Nv, D, 3) -> (Nv, 240, 3)
            H_d[mask] = torch.einsum("kd,bdm->bkm", F_v, g_cur[mask])

        # 6. Re-apply coherent alignment phase (using exact matching k_rel = k - v) & RMS rescale
        if tau_eff is not None and omega_eff is not None:
            k_rel_b = self.ops.k_rel_grid[v_idx]  # (B, 240)
            phase_out = (
                (-2.0 * math.pi / float(self.n_fft)) * tau_eff[:, None, None] * k_rel_b[:, :, None]
                + omega_eff[:, None, None] * self.ops.m_rel_grid[None, None, :]
            )
            H_pred = H_d * torch.polar(torch.ones_like(phase_out), phase_out).to(torch.complex64)
        else:
            H_pred = H_d

        h_out = vec_grid(H_pred)
        return h_out * rms[:, None]


# ---------------------------------------------------------------------------
# 7. Exact analytical FLOP counter (1 real MAC=2, 1 complex MAC=8, 1 cmult=6)
# ---------------------------------------------------------------------------


def _c_linear_flops(n_tokens: int, in_ch: int, out_ch: int) -> int:
    # Each complex output = in_ch complex mults + (in_ch - 1) complex adds = 8*in_ch - 2
    return int(n_tokens * out_ch * (8 * in_ch - 2))


def _c_conv1d_flops(length: int, in_ch: int, out_ch: int, kernel_size: int, groups: int = 1) -> int:
    taps = (in_ch // groups) * kernel_size
    return int(length * out_ch * (8 * taps - 2))


def _r_linear_flops(n_tokens: int, in_ch: int, out_ch: int, bias: bool = True) -> int:
    return int(n_tokens * out_ch * (2 * in_ch - (0 if bias else 1)))


def _r_conv1d_flops(length: int, in_ch: int, out_ch: int, kernel_size: int, groups: int = 1, bias: bool = True) -> int:
    taps = (in_ch // groups) * kernel_size
    return int(length * out_ch * (2 * taps - (0 if bias else 1)))


def _hqs_flops(D: int, has_prior: bool = True) -> int:
    # Q^H @ rhs (8*D^2 - 2*D) + real div (2*D) + Q @ proj (8*D^2 - 2*D) + optional prior add (4*D)
    return int(2 * D * (8 * D - 2) + 2 * D + (4 * D if has_prior else 0))


def _delay_inv_conv_flops(D: int, in_ch: int, hidden_ch: int, out_ch: int) -> int:
    f = 0
    f += _r_conv1d_flops(D, in_ch, hidden_ch, 1) + D * hidden_ch  # in_proj + lrelu
    f += _r_conv1d_flops(D, hidden_ch, hidden_ch, 5, groups=hidden_ch)  # dw1
    f += _r_conv1d_flops(D, hidden_ch, hidden_ch, 1) + 2 * D * hidden_ch  # pw1 + lrelu + res
    f += _r_conv1d_flops(D, hidden_ch, hidden_ch, 3, groups=hidden_ch)  # dw2
    f += D * hidden_ch  # mean pool across D
    f += _r_conv1d_flops(D, 2 * hidden_ch, hidden_ch, 1) + 2 * D * hidden_ch  # pw2 + lrelu + res
    f += _r_conv1d_flops(D, hidden_ch, out_ch, 1)  # out_proj
    return int(f)


def _fast_hqs_dc_flops(D: int, r0: int, r1: int) -> int:
    # sym 0 & 2: Q_rh @ g_cur + res_eig + Q_r @ res_eig (u) + div + Q_r @ (res_eig/(lam+mu)) + add
    f0 = r0 * (8 * D - 2) + 4 * r0 + D * (8 * r0 - 2) + 2 * r0 + D * (8 * r0 - 2) + 2 * D
    # sym 1: g1_eig + u1 + s2_prior + p_eig1 + g1_dc
    f1 = (
        r1 * (8 * D - 2)
        + 4 * r1
        + D * (8 * r1 - 2)
        + 6 * D
        + r1 * (8 * D - 2)
        + 4 * r1
        + 2 * r1
        + D * (8 * r1 - 2)
        + 2 * D
    )
    return int(2 * f0 + f1)


def estimate_delay_model_flops(model: DelayDomainCEModel) -> dict[str, int]:
    """Return exact per-SSB real FLOP breakdown and parameter count for ``DelayDomainCEModel``."""
    D = model.num_delays
    r0 = model.ops.r0
    r1 = model.ops.r1
    N = model.n_sc
    M = model.n_sym
    L = 144
    ctx_dim = model.ctx_dim

    # --- Frontend ---
    # RMS norm (144)
    fe = 2 * L + L + 144
    # 2x 128-pt complex FFT (Hann window + 5*N*log2(N) complex ops scaled conservatively) + noise tail
    fe += 2 * 60 + 2 * (5 * 128 * 7) + 2 * (65 * 3)
    # 256-pt complex FFT + periodogram + parabolic + atan2
    if model.use_3sym_periodogram:
        # 3x 256-pt FFT + 5 bounded CFO hypotheses x 42 bins + parabolic on 3 neighbors
        fe += 3 * (5 * 256 * 8) + 5 * 42 * 16 + 42 * 10 + 3 * 16
    else:
        fe += 2 * (5 * 256 * 8) + 256 * 12 + 42 * 10
    # 12-dim context correlations (lag-4 freq + lag-2 temp + spread stats)
    fe += (140 + 60) * 10 + 42 * 12
    # Coherent alignment gate MLP + pilot derotation (144 complex mults)
    if model.use_coherent_align:
        fe += _r_linear_flops(1, ctx_dim, 24) + 24 + _r_linear_flops(1, 24, 2) + 8
        fe += L * (6 + 4)  # phase eval + complex mult
    # Matched-filter projection F0_adj(D,60) x2 + F1_adj(D,24)
    fe += 2 * D * (8 * 60 - 2) + D * (8 * 24 - 2)
    # Initial mu net + 3 HQS solves (sym0,2 no prior; sym1 prior average)
    fe += _r_linear_flops(1, ctx_dim, 24) + 24 + _r_linear_flops(1, 24, 2) + 12
    if model.use_fast_eigen_hqs:
        # Precompute g_mf_eig once: 2 * (r0, D) + (r1, D)
        fe += 2 * r0 * (8 * D - 2) + r1 * (8 * D - 2)
        # g0_i, g2_i: 2 * (div r0 + Q0_r @ (e/d))
        fe += 2 * (2 * r0 + D * (8 * r0 - 2))
        # g1_i: s2_prior + p_eig1 + res/div + Q1_r @ ... + add
        fe += 4 * D + r1 * (8 * D - 2) + 6 * r1 + D * (8 * r1 - 2) + 2 * D
    else:
        fe += 2 * _hqs_flops(D, has_prior=False) + _hqs_flops(D, has_prior=True) + 2 * D
    if model.uses_latent:
        fe += _c_linear_flops(D, 6, model.d_latent)

    # --- Backbone ---
    def _u1_block_flops(c_lat: int, c_gate: int, use_dc: bool) -> int:
        if model.use_fast_eigen_hqs and use_dc:
            bf = _r_linear_flops(1, ctx_dim, 24) + 24 + _r_linear_flops(1, 24, 3) + 16
            bf += _fast_hqs_dc_flops(D, r0, r1)
        else:
            bf = 3 * D * (8 * D - 2) + 6 * D  # apply_gram + residual u
            if use_dc:
                bf += _r_linear_flops(1, ctx_dim, 24) + 24 + _r_linear_flops(1, 24, 3) + 16
                bf += 3 * _hqs_flops(D, has_prior=True) + 8 * D
        bf += _c_linear_flops(D, 9, c_lat) + 2 * D * c_lat  # in_proj + res
        bf += 4 * D * c_lat  # complex_rms_norm
        bf += 2 * _c_conv1d_flops(D, c_lat, c_lat, 5, groups=c_lat) + 2 * D * c_lat  # dw1 + dw2 + add
        bf += _c_linear_flops(D, c_lat, c_lat)  # pw
        # extract_delay_invariants + gate net
        bf += D * (18 + 24 + 4 + c_lat * 2)
        bf += _delay_inv_conv_flops(D, 38 + c_lat, c_gate, 2 * c_lat + 6)
        bf += D * c_lat * (4 + 6 + 2) + D * 3 * (4 + 6)  # tanh/gate mults/adds
        bf += _c_linear_flops(D, c_lat, 3) + 6 * D  # out_proj + g_next add
        return bf

    bb = 0
    for _ in range(model.num_layers):
        if model.block_type == "u1_wiener_dc":
            bb += _u1_block_flops(model.d_latent, model.c_gate, model.use_dc)
        elif model.block_type == "delay_attn_dc":
            C = model.d_latent
            H = model.num_heads
            hd = model.head_dim if hasattr(model, "head_dim") else (C // H)
            bf = 3 * D * (8 * D - 2) + 6 * D
            if model.use_dc:
                bf += _r_linear_flops(1, ctx_dim, 24) + 24 + _r_linear_flops(1, 24, 3) + 16
                bf += 3 * _hqs_flops(D, has_prior=True) + 8 * D
            bf += _c_linear_flops(D, 9, C) + 2 * D * C
            bf += 4 * D * C  # rms norm
            bf += 4 * _c_linear_flops(D, C, C) + 2 * D * C  # Q,K,V,out + res
            # ctx_attn_net
            bf += _r_linear_flops(1, ctx_dim, 24) + 24 + _r_linear_flops(1, 24, H) + 4 * H
            # Re(Q K^H): 2 real matmuls (H, D, hd) x (H, hd, D) + bias + softmax + 2 real matmuls attn @ V
            bf += H * D * D * (4 * hd + 1) + H * D * D * 4 + H * D * hd * (4 * D)
            # Wiener gate + pw_ffn + out_proj
            bf += 4 * D * C + _c_linear_flops(D, C, C)
            bf += D * (18 + 24 + 4 + C * 2)
            bf += _delay_inv_conv_flops(D, 38 + C, model.c_gate, 2 * C + 6)
            bf += D * C * (4 + 6 + 2) + D * 3 * (4 + 6)
            bf += _c_linear_flops(D, C, 3) + 6 * D
            bb += bf
        elif model.block_type == "dyn_wiener_3x3_dc":
            bf = 3 * D * (8 * D - 2) + 6 * D
            if model.use_dc:
                bf += _r_linear_flops(1, ctx_dim, 24) + 24 + _r_linear_flops(1, 24, 3) + 16
                bf += 3 * _hqs_flops(D, has_prior=True) + 8 * D
            bf += D * (18 + 24 + 4)
            bf += _delay_inv_conv_flops(D, 38, model.c_hyper, 90)
            # tanh bounds + 5 dynamic 3x3 complex matvecs per delay
            bf += D * 90 * 2 + 5 * D * 3 * (8 * 3 - 2) + 4 * D * 6
            bb += bf
        elif model.block_type == "dual_domain_df_dc":
            cf = model.c_freq
            bf = _u1_block_flops(model.d_latent, model.c_gate, model.use_dc)
            # F0 @ g (60, D) x3
            bf += 3 * 60 * (8 * D - 2)
            # residual (144 complex subtractions)
            bf += L * 2
            bf += _c_linear_flops(60, 6, cf) + 4 * 60 * cf
            bf += _c_conv1d_flops(60, cf, cf, 5, groups=cf)
            bf += _c_linear_flops(60, cf, cf)
            # freq gate
            f_inv = 7 + cf + ctx_dim
            bf += 60 * (6 + cf * 2)
            bf += _r_conv1d_flops(60, f_inv, 24, 5) + 60 * 24 + _r_conv1d_flops(60, 24, 2 * cf, 1)
            bf += 60 * cf * (4 + 6 + 2)
            bf += _c_linear_flops(60, cf, 3)
            # F0_adj @ delta_f (D, 60) x3 + add to g_mid
            bf += 3 * D * (8 * 60 - 2) + 6 * D
            bb += bf

    # --- Synthesis ---
    # F_syn[v] @ g: 3 * 240 * D complex MACs
    syn = M * N * (8 * D - 2)
    if model.use_coherent_align:
        syn += M * N * (6 + 4)  # re-rotation phase + complex mult
    syn += 2 * M * N  # RMS rescale

    n_params = int(sum(p.numel() for p in model.parameters()))
    return {
        "frontend_flops": int(fe),
        "backbone_flops": int(bb),
        "synthesis_flops": int(syn),
        "total_flops": int(fe + bb + syn),
        "n_params": n_params,
    }


__all__ = [
    "AnalyticHQSDC",
    "BlockType",
    "ComplexConv1dNoBias",
    "ComplexLinearNoBias",
    "DelayAttnDCBlock",
    "DelayDomainCEModel",
    "DelayInvariantConvNet",
    "DelaySubspaceOperators",
    "DualDomainDFDCBlock",
    "DynWiener3x3DCBlock",
    "U1WienerDCBlock",
    "complex_rms_norm",
    "estimate_delay_model_flops",
    "extract_delay_invariants",
]
