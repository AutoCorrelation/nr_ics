"""Generate IEEE-paper-ready diagnostic & interpretability figures for U1WienerDC-OAI-Lite.

Figures saved under reports/figures/:
  1. fig_u1_wiener_dc_pipeline_trace.png
     Single-sample end-to-end trace: (H_true, H_init, H_pred, |err|), pilot phase alignment,
     delay power profile (g_mf -> g_init -> g_pred), Sym-2 SSS hole cross-section, stage NMSE.
  2. fig_u1_wiener_dc_eig_and_snr_gates.png
     G0/G1 eigenvalue spectra with eig_tol cutoff (r0/r1), blind noise_hat vs SNR,
     coherent alignment gates (g_f, g_t) vs SNR, and learned HQS mu vs SNR.
  3. fig_u1_wiener_dc_gates_and_residuals.png
     Residual |u| reduction across layers, Wiener shrinkage gate (1 + s_r) heatmap,
     latent gate |w_z| heatmap, and layer-wise NMSE progression across SNRs.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.eval.runner import generate_noisy_pilots_multi_pci
from src.models.delay_ce import (
    DelayDomainCEModel,
    U1WienerDCBlock,
    complex_rms_norm,
    extract_delay_invariants,
)
from src.standard.ssb import vec_grid
from src.utils.seed import seed_everything


def _setup_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "savefig.dpi": 220,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _pbch_data_mask(n_sc: int = 240, n_sym: int = 3) -> np.ndarray:
    """Boolean mask (240, 3) for the 432 PBCH data REs (excluding DM-RS and SSS hole)."""
    mask = np.ones((n_sc, n_sym), dtype=bool)
    # SSS hole on sym 2 (index 1): subcarriers 48..191
    mask[48:192, 1] = False
    return mask


def _nmse_db(h_pred: np.ndarray, h_true: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        hp = h_pred[mask]
        ht = h_true[mask]
    else:
        hp = h_pred.reshape(-1)
        ht = h_true.reshape(-1)
    num = np.sum(np.abs(hp - ht) ** 2)
    den = np.sum(np.abs(ht) ** 2) + 1e-12
    return float(10.0 * np.log10((num + 1e-12) / den))


def _synthesize_grid(
    model: DelayDomainCEModel,
    g: torch.Tensor,
    pci: torch.Tensor,
    tau_eff: torch.Tensor | None,
    omega_eff: torch.Tensor | None,
    rms: torch.Tensor,
) -> torch.Tensor:
    B = g.shape[0]
    dev = g.device
    v_idx = (pci.to(device=dev, dtype=torch.long).reshape(-1)) % 4
    H_d = torch.empty((B, model.n_sc, model.n_sym), dtype=torch.complex64, device=dev)
    for v in range(4):
        mask = v_idx == v
        if not bool(torch.any(mask)):
            continue
        H_d[mask] = torch.einsum("kd,bdm->bkm", model.ops.F_syn[v], g[mask])
    if tau_eff is not None and omega_eff is not None:
        k_rel_b = model.ops.k_rel_grid[v_idx]
        phase_out = (
            (-2.0 * math.pi / float(model.n_fft)) * tau_eff[:, None, None] * k_rel_b[:, :, None]
            + omega_eff[:, None, None] * model.ops.m_rel_grid[None, None, :]
        )
        H_pred = H_d * torch.polar(torch.ones_like(phase_out), phase_out).to(torch.complex64)
    else:
        H_pred = H_d
    return H_pred * rms[:, None, None]


@torch.no_grad()
def trace_model_intermediates(
    model: DelayDomainCEModel, r_p: torch.Tensor, pci: torch.Tensor
) -> dict[str, Any]:
    """Run DelayDomainCEModel step-by-step and capture all intermediate tensors."""
    ops = model.ops
    rp_c = r_p.to(torch.complex64)
    rms = torch.sqrt(rp_c.abs().square().mean(dim=1) + 1e-12).to(torch.float32)
    rp_norm = rp_c / rms[:, None]

    ctx, noise_hat, tau_peak, omega_t_peak = ops.extract_blind_delay_context(
        rp_norm, use_3sym_periodogram=model.use_3sym_periodogram
    )

    tau_eff = None
    omega_eff = None
    gf = torch.zeros_like(noise_hat)
    gt = torch.zeros_like(noise_hat)
    if model.use_coherent_align and model.align_gate_net is not None:
        gates = torch.sigmoid(model.align_gate_net(ctx))
        gf, gt = gates[:, 0], gates[:, 1]
        tau_eff = gf * tau_peak
        omega_eff = gt * omega_t_peak
        phase_in = (
            (2.0 * math.pi / float(model.n_fft)) * tau_eff[:, None] * ops.k_rel_p[None, :]
            - omega_eff[:, None] * ops.m_rel_p[None, :]
        )
        rp_al = rp_norm * torch.polar(torch.ones_like(phase_in), phase_in).to(torch.complex64)
    else:
        rp_al = rp_norm

    raw_init = model.init_mu_net(ctx)
    n_clamped = noise_hat.clamp(min=1e-4)
    mu0_init = F.softplus(raw_init[:, 0:1]) * n_clamped + 1e-4
    mu1_init = F.softplus(raw_init[:, 1:2]) * n_clamped + 1e-4

    g_mf_eigs = None
    if model.use_fast_eigen_hqs:
        g_mf, g_mf_eigs = ops.project_pilots_mf_and_eig(rp_al)
        g_init = ops.fast_init_hqs(g_mf_eigs, mu0_init, mu1_init)
    else:
        g_mf = ops.project_pilots_mf(rp_al)
        g0_i = ops.hqs_solve(g_mf[:, :, 0], None, mu0_init, mode=0)
        g2_i = ops.hqs_solve(g_mf[:, :, 2], None, mu0_init, mode=0)
        g1_i = ops.hqs_solve(g_mf[:, :, 1], 0.5 * (g0_i + g2_i), mu1_init, mode=1)
        g_init = torch.stack([g0_i, g1_i, g2_i], dim=-1)

    g_cur = g_init
    Z_cur = model.stem_z(torch.cat([g_mf, g_cur], dim=-1)).transpose(1, 2) if model.stem_z is not None else None

    layer_traces: list[dict[str, torch.Tensor]] = []
    for blk in model.blocks:
        assert isinstance(blk, U1WienerDCBlock)
        g_dc, u = blk.dc(ops, g_cur, g_mf, ctx, noise_hat, g_mf_eigs=g_mf_eigs)
        raw_mu = blk.dc.mu_net(ctx)
        mu0_l = F.softplus(raw_mu[:, 0:1]) * n_clamped + 1e-4
        mu1_l = F.softplus(raw_mu[:, 1:2]) * n_clamped + 1e-4

        feat_c = torch.cat([g_cur, g_dc, u], dim=-1)
        Z_in = Z_cur + blk.in_proj(feat_c).transpose(1, 2)
        Z_n = complex_rms_norm(Z_in, dim=1)
        Z_conv = blk.dw_d1(Z_n) + blk.dw_d2(Z_n)
        Z_mix = blk.pw(Z_conv.transpose(1, 2)).transpose(1, 2)

        inv = extract_delay_invariants(g_cur, g_dc, u, Z_in, ctx)
        gate_out = blk.gate_net(inv)
        C = blk.d_latent
        wr = torch.tanh(gate_out[:, :C, :])
        wi = 0.5 * torch.tanh(gate_out[:, C : 2 * C, :])
        w_z = torch.complex(1.0 + wr, wi)
        Z_next = Z_in + w_z * Z_mix

        sr = 0.5 * torch.tanh(gate_out[:, 2 * C : 2 * C + 3, :]).transpose(1, 2)
        si = 0.25 * torch.tanh(gate_out[:, 2 * C + 3 : 2 * C + 6, :]).transpose(1, 2)
        g_dc_gated = g_dc * torch.complex(1.0 + sr, si)
        delta_g = blk.out_proj(Z_next.transpose(1, 2))
        g_next = g_dc_gated + delta_g

        layer_traces.append({
            "g_dc": g_dc,
            "u": u,
            "w_z": w_z,
            "sr": sr,
            "si": si,
            "g_next": g_next,
            "mu0": mu0_l.squeeze(-1),
            "mu1": mu1_l.squeeze(-1),
            "H_dc": _synthesize_grid(model, g_dc, pci, tau_eff, omega_eff, rms),
            "H_next": _synthesize_grid(model, g_next, pci, tau_eff, omega_eff, rms),
        })
        g_cur, Z_cur = g_next, Z_next

    H_mf = _synthesize_grid(model, g_mf, pci, tau_eff, omega_eff, rms)
    H_init = _synthesize_grid(model, g_init, pci, tau_eff, omega_eff, rms)
    H_pred = layer_traces[-1]["H_next"]

    return {
        "rms": rms,
        "rp_norm": rp_norm,
        "rp_al": rp_al,
        "noise_hat": noise_hat,
        "tau_peak": tau_peak,
        "omega_t_peak": omega_t_peak,
        "gf": gf,
        "gt": gt,
        "mu0_init": mu0_init.squeeze(-1),
        "mu1_init": mu1_init.squeeze(-1),
        "g_mf": g_mf,
        "g_init": g_init,
        "g_pred": g_cur,
        "H_mf": H_mf,
        "H_init": H_init,
        "H_pred": H_pred,
        "layers": layer_traces,
    }


def _vec_to_grid_240x3(h_vec: np.ndarray) -> np.ndarray:
    """Convert symbol-major (720,) -> (240, 3)."""
    return h_vec.reshape(3, 240).T


def make_fig1_pipeline_trace(
    model: DelayDomainCEModel,
    H_te: torch.Tensor,
    pci_te: torch.Tensor,
    out_path: Path,
) -> None:
    sample_idx = 3
    snr_db = 0.0
    rp, h_true_vec, _ = generate_noisy_pilots_multi_pci(
        H_te[sample_idx : sample_idx + 1],
        pci_te[sample_idx : sample_idx + 1],
        snr_db,
        seed=4201,
        device=torch.device("cpu"),
    )
    tr = trace_model_intermediates(model, rp, pci_te[sample_idx : sample_idx + 1])

    H_true = _vec_to_grid_240x3(h_true_vec[0].numpy())
    H_mf = tr["H_mf"][0].numpy()
    H_init = tr["H_init"][0].numpy()
    H_l1 = tr["layers"][0]["H_next"][0].numpy()
    H_pred = tr["H_pred"][0].numpy()
    err_map = np.abs(H_pred - H_true)
    pbch_mask = _pbch_data_mask()

    v_int = int(pci_te[sample_idx].item()) % 4
    d_grid = np.arange(model.d_min, model.d_max)
    vmax = float(np.percentile(np.abs(H_true), 99))

    fig = plt.figure(figsize=(15.0, 7.8))
    gs = fig.add_gridspec(2, 4, hspace=0.44, wspace=0.40)

    # Row 1: 2D channel magnitude grids (240 x 3)
    panels = [
        (H_true, "|H_true| (Ground Truth)", "viridis", 0, vmax),
        (H_init, f"|H_init| Eigen-HQS ({_nmse_db(H_init, H_true, pbch_mask):.2f} dB)", "viridis", 0, vmax),
        (H_pred, f"|H_pred| U1WienerDC ({_nmse_db(H_pred, H_true, pbch_mask):.2f} dB)", "viridis", 0, vmax),
        (err_map, "|H_pred - H_true| Error", "magma", 0, float(np.percentile(err_map, 99.5))),
    ]
    for col, (mat, title, cmap, vmin, vmax_c) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(
            np.abs(mat), aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax_c,
            extent=[-0.5, 2.5, 0, 239]
        )
        # Highlight Sym-2 SSS hole
        rect = patches.Rectangle((0.5, 48), 1.0, 144, linewidth=1.2, edgecolor="white", facecolor="none", linestyle="--")
        ax.add_patch(rect)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Sym 1", "Sym 2\n(SSS)", "Sym 3"])
        if col == 0:
            ax.set_ylabel("Subcarrier k (0..239)")
        ax.set_title(title, fontsize=9.8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Row 2, Col 0: Pilot phase before vs after coherent alignment (Sym 1)
    ax0 = fig.add_subplot(gs[1, 0])
    k_p0 = 4 * np.arange(60) + v_int
    ph_raw = np.unwrap(np.angle(tr["rp_norm"][0, :60].numpy()))
    ph_al = np.unwrap(np.angle(tr["rp_al"][0, :60].numpy()))
    # Shift both to start at 0 for visual slope comparison
    ax0.plot(k_p0, ph_raw - ph_raw[0], color="#d95f02", lw=1.6, label="Before align (r_p)")
    ax0.plot(k_p0, ph_al - ph_al[0], color="#1b9e77", lw=1.6, label="After align (r_p,al)")
    ax0.set_title(f"(e) Sym-1 Pilot Phase\n(gf={tr['gf'][0]:.2f}, τ={tr['tau_peak'][0]:.2f} samp)")
    ax0.set_xlabel("Subcarrier k")
    ax0.set_ylabel("Unwrapped Phase (rad)")
    ax0.legend(loc="best")

    # Row 2, Col 1: Delay-domain magnitude profile (averaged over 3 symbols)
    ax1 = fig.add_subplot(gs[1, 1])
    g_mf_mag = np.sqrt(np.mean(np.abs(tr["g_mf"][0].numpy()) ** 2, axis=-1))
    g_init_mag = np.sqrt(np.mean(np.abs(tr["g_init"][0].numpy()) ** 2, axis=-1))
    g_pred_mag = np.sqrt(np.mean(np.abs(tr["g_pred"][0].numpy()) ** 2, axis=-1))
    ax1.plot(d_grid, g_mf_mag, color="#7570b3", lw=1.3, alpha=0.85, linestyle=":", label="|g_mf| (MF)")
    ax1.plot(d_grid, g_init_mag, color="#d95f02", lw=1.5, linestyle="--", label="|g_init| (Eigen-HQS)")
    ax1.plot(d_grid, g_pred_mag, color="#1b9e77", lw=1.9, label="|g_pred| (Final)")
    ax1.set_title("(f) Delay-Subspace Profile (RMS/sym)")
    ax1.set_xlabel("Delay bin d (samples)")
    ax1.set_ylabel("RMS Magnitude")
    ax1.legend(loc="upper right")

    # Row 2, Col 2: Sym-2 (SSS hole) subcarrier cross-section
    ax2 = fig.add_subplot(gs[1, 2])
    k_all = np.arange(240)
    ax2.axvspan(48, 191, color="#e6e6e6", alpha=0.8, label="SSS hole (no pilot)")
    ax2.plot(k_all, np.abs(H_true[:, 1]), color="black", lw=1.7, label="|H_true|")
    ax2.plot(k_all, np.abs(H_init[:, 1]), color="#d95f02", lw=1.2, linestyle="--", label="|H_init|")
    ax2.plot(k_all, np.abs(H_pred[:, 1]), color="#1b9e77", lw=1.4, label="|H_pred|")
    ax2.set_title("(g) Sym-2 Cross-Section (SSS Hole)")
    ax2.set_xlabel("Subcarrier k")
    ax2.set_ylabel("|H[k, sym=2]|")
    ax2.legend(loc="upper center", ncol=2, fontsize=6.8, framealpha=0.9)

    # Row 2, Col 3: Stage-by-stage NMSE (dB)
    ax3 = fig.add_subplot(gs[1, 3])
    stages = ["MF\n(g_mf)", "Eigen-HQS\n(g_init)", "Layer 1\n(g_1)", "Layer 2\n(Final)"]
    vals = [
        _nmse_db(H_mf, H_true, pbch_mask),
        _nmse_db(H_init, H_true, pbch_mask),
        _nmse_db(H_l1, H_true, pbch_mask),
        _nmse_db(H_pred, H_true, pbch_mask),
    ]
    colors = ["#8da0cb", "#fc8d62", "#66c2a5", "#1b9e77"]
    bars = ax3.bar(stages, vals, color=colors, edgecolor="black", linewidth=0.7, width=0.58)
    for b, val in zip(bars, vals):
        y_pos = val - 0.6 if val < 0 else val + 0.3
        va = "top" if val < 0 else "bottom"
        ax3.text(b.get_x() + b.get_width() / 2.0, y_pos, f"{val:.2f}", ha="center", va=va, fontsize=8.3, fontweight="bold")
    ax3.set_title("(h) Stage-by-Stage PBCH NMSE")
    ax3.set_ylabel("NMSE (dB, lower is better)")
    ax3.set_ylim(min(vals) - 2.6, max(0.0, max(vals) + 1.5))

    fig.suptitle(
        f"U1WienerDC-OAI-Lite End-to-End Pipeline Trace (TDL-B Step 1, SNR = {snr_db:.0f} dB, PCI mod 4 = {v_int})",
        fontsize=12.5, fontweight="bold", y=0.98
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig2_eig_and_snr_gates(
    model: DelayDomainCEModel,
    ds_test: dict[str, dict[str, torch.Tensor]],
    out_path: Path,
) -> None:
    ops = model.ops
    snrs = [-8.0, -6.0, -4.0, -2.0, 0.0, 5.0, 10.0, 15.0, 20.0]
    n_eval = 256

    stats: dict[str, dict[str, list[float]]] = {}
    for sc in ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]:
        H_sub = ds_test[sc]["H"][:n_eval]
        pci_sub = ds_test[sc]["pci"][:n_eval]
        rec = {"noise_hat": [], "gf": [], "gt": [], "mu0_init": [], "mu1_init": [], "mu0_l1": [], "mu1_l1": []}
        for snr_db in snrs:
            rp, _, _ = generate_noisy_pilots_multi_pci(
                H_sub, pci_sub, snr_db, seed=5500 + int(snr_db + 20), device=torch.device("cpu")
            )
            tr = trace_model_intermediates(model, rp, pci_sub)
            rec["noise_hat"].append(float(tr["noise_hat"].mean().item()))
            rec["gf"].append(float(tr["gf"].mean().item()))
            rec["gt"].append(float(tr["gt"].mean().item()))
            rec["mu0_init"].append(float(tr["mu0_init"].mean().item()))
            rec["mu1_init"].append(float(tr["mu1_init"].mean().item()))
            rec["mu0_l1"].append(float(tr["layers"][0]["mu0"].mean().item()))
            rec["mu1_l1"].append(float(tr["layers"][0]["mu1"].mean().item()))
        stats[sc] = rec

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6))
    fig.subplots_adjust(hspace=0.35, wspace=0.28)

    # (a) Eigenvalue spectrum of G0 and G1
    ax = axes[0, 0]
    lam0 = np.sort(ops.lam0.numpy())[::-1]
    lam1 = np.sort(ops.lam1.numpy())[::-1]
    idx = np.arange(1, len(lam0) + 1)
    ax.semilogy(idx, np.maximum(lam0, 1e-12), "o-", ms=4, color="#1f77b4", label=f"G0 (Sym 1/3, 60 pilots) — r0={ops.r0}")
    ax.semilogy(idx, np.maximum(lam1, 1e-12), "s-", ms=4, color="#d95f02", label=f"G1 (Sym 2, 24 pilots) — r1={ops.r1}")
    ax.axhline(model.eig_tol, color="#d62728", ls="--", lw=1.4, label=f"eig_tol = {model.eig_tol:.0e}")
    ax.axvline(ops.r0, color="#1f77b4", ls=":", alpha=0.7)
    ax.axvline(ops.r1, color="#d95f02", ls=":", alpha=0.7)
    ax.set_ylim(1e-11, 2e1)
    ax.set_title(f"(a) Gram Eigenvalue Spectrum (D={model.num_delays})")
    ax.set_xlabel("Eigenvalue Index (sorted)")
    ax.set_ylabel("Eigenvalue λ (log scale)")
    ax.legend(loc="lower left")

    # (b) Blind noise variance estimate vs true SNR
    ax = axes[0, 1]
    snrs_arr = np.array(snrs)
    ideal_nvar = 10.0 ** (-snrs_arr / 10.0)
    # normalized noise fraction sigma^2 / (1 + sigma^2)
    ideal_norm = ideal_nvar / (1.0 + ideal_nvar)
    ax.semilogy(snrs, ideal_norm, "k--", lw=1.3, label="Ideal σ² / (1 + σ²)")
    ax.semilogy(snrs, stats["tdl_b_usrp_n78_step1"]["noise_hat"], "o-", color="#1f77b4", label="TDL-B noise_hat")
    ax.semilogy(snrs, stats["tdl_d_usrp_n78_step1"]["noise_hat"], "s-", color="#1b9e77", label="TDL-D noise_hat")
    ax.set_title("(b) Blind Hann-IFFT Noise Estimate vs. SNR")
    ax.set_xlabel("True SNR (dB)")
    ax.set_ylabel("Estimated Noise Variance (log scale)")
    ax.legend(loc="lower left")

    # (c) Learned coherent alignment gates vs SNR
    ax = axes[1, 0]
    ax.plot(snrs, stats["tdl_b_usrp_n78_step1"]["gf"], "o-", color="#1f77b4", label="TDL-B g_f (STO gate)")
    ax.plot(snrs, stats["tdl_b_usrp_n78_step1"]["gt"], "o--", color="#6baed6", label="TDL-B g_t (CFO gate)")
    ax.plot(snrs, stats["tdl_d_usrp_n78_step1"]["gf"], "s-", color="#1b9e77", label="TDL-D g_f (STO gate)")
    ax.plot(snrs, stats["tdl_d_usrp_n78_step1"]["gt"], "s--", color="#74c476", label="TDL-D g_t (CFO gate)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("(c) Soft-Gated Coherent Alignment vs. SNR")
    ax.set_xlabel("True SNR (dB)")
    ax.set_ylabel("Gate Value ∈ [0, 1]")
    ax.legend(loc="best", ncol=2, fontsize=7.6)

    # (d) Learned SNR-adaptive HQS regularization mu vs SNR
    ax = axes[1, 1]
    ax.semilogy(snrs, stats["tdl_b_usrp_n78_step1"]["mu0_init"], "o-", color="#1f77b4", label="TDL-B μ0_init (Sym 1/3)")
    ax.semilogy(snrs, stats["tdl_b_usrp_n78_step1"]["mu1_init"], "o--", color="#6baed6", label="TDL-B μ1_init (Sym 2)")
    ax.semilogy(snrs, stats["tdl_d_usrp_n78_step1"]["mu0_init"], "s-", color="#1b9e77", label="TDL-D μ0_init (Sym 1/3)")
    ax.semilogy(snrs, stats["tdl_d_usrp_n78_step1"]["mu1_init"], "s--", color="#74c476", label="TDL-D μ1_init (Sym 2)")
    ax.set_title("(d) Adaptive HQS Regularization μ vs. SNR")
    ax.set_xlabel("True SNR (dB)")
    ax.set_ylabel("Regularization Weight μ (log scale)")
    ax.legend(loc="lower left", fontsize=7.6)

    fig.suptitle(
        "U1WienerDC-OAI-Lite: Low-Rank Eigen-Subspace & Blind SNR-Adaptive Controls",
        fontsize=12.5, fontweight="bold", y=0.98
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig3_gates_and_residuals(
    model: DelayDomainCEModel,
    H_te: torch.Tensor,
    pci_te: torch.Tensor,
    out_path: Path,
) -> None:
    d_grid = np.arange(model.d_min, model.d_max)
    n_eval = 256
    H_sub = H_te[:n_eval]
    pci_sub = pci_te[:n_eval]

    # Collect stats at SNR = 0 dB for interpretable gate/residual heatmaps
    rp0, _, _ = generate_noisy_pilots_multi_pci(
        H_sub, pci_sub, 0.0, seed=7700, device=torch.device("cpu")
    )
    tr0 = trace_model_intermediates(model, rp0, pci_sub)

    fig = plt.figure(figsize=(14.6, 7.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.38)

    # (a) Residual |u| across delay taps (Layer 1 vs Layer 2)
    ax_u = fig.add_subplot(gs[0, 0])
    for l_idx, color, ls in [(0, "#d95f02", "--"), (1, "#1b9e77", "-")]:
        u_rms = np.sqrt(np.mean(np.abs(tr0["layers"][l_idx]["u"].numpy()) ** 2, axis=(0, 2)))
        ax_u.plot(d_grid, u_rms, color=color, ls=ls, lw=1.8, label=f"Layer {l_idx + 1} |u|")
    ax_u.set_title("(a) Mean HQS Residual |u| (0 dB)")
    ax_u.set_xlabel("Delay bin d (samples)")
    ax_u.set_ylabel("RMS Residual |g_mf - G·g_cur|")
    ax_u.legend(loc="upper right")

    # (b) Wiener shrinkage gate (1 + sr) for Layer 1 & Layer 2
    for l_idx in range(2):
        ax = fig.add_subplot(gs[0, l_idx + 1])
        sr_mean = 1.0 + np.mean(tr0["layers"][l_idx]["sr"].numpy(), axis=0)  # (D, 3)
        im = ax.imshow(
            sr_mean.T, aspect="auto", origin="lower", cmap="coolwarm", vmin=0.5, vmax=1.5,
            extent=[model.d_min - 0.5, model.d_max - 0.5, -0.5, 2.5]
        )
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["Sym 1", "Sym 2", "Sym 3"])
        ax.set_xlabel("Delay bin d (samples)")
        ax.set_title(f"({'bc'[l_idx]}) Layer {l_idx + 1} Shrinkage Gate (1 + s_r)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # (d, e) Latent Wiener gate |w_z| (C x D) for Layer 1 & Layer 2
    for l_idx in range(2):
        ax = fig.add_subplot(gs[1, l_idx])
        wz_mean = np.mean(np.abs(tr0["layers"][l_idx]["w_z"].numpy()), axis=0)  # (C, D)
        im = ax.imshow(
            wz_mean, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=2.0,
            extent=[model.d_min - 0.5, model.d_max - 0.5, 0, wz_mean.shape[0] - 1]
        )
        ax.set_xlabel("Delay bin d (samples)")
        ax.set_ylabel("Latent Channel (0..15)")
        ax.set_title(f"({'de'[l_idx]}) Layer {l_idx + 1} Latent Gate |w_z|")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # (f) Layer-wise NMSE progression across SNRs
    ax_p = fig.add_subplot(gs[1, 2])
    snrs_plot = [-8.0, -4.0, 0.0, 5.0, 10.0, 20.0]
    pbch_mask = _pbch_data_mask()
    series = {"Eigen-HQS Init": [], "L1 HQS (g_dc)": [], "L1 Out (g_1)": [], "L2 Out (Final)": []}
    for snr_db in snrs_plot:
        rp_s, h_true_s, _ = generate_noisy_pilots_multi_pci(
            H_sub, pci_sub, snr_db, seed=8800 + int(snr_db + 20), device=torch.device("cpu")
        )
        tr_s = trace_model_intermediates(model, rp_s, pci_sub)
        H_true_np = h_true_s.numpy().reshape(-1, 3, 240).transpose(0, 2, 1)  # (B, 240, 3)
        m_b = pbch_mask[None, :, :]
        series["Eigen-HQS Init"].append(_nmse_db(tr_s["H_init"].numpy(), H_true_np, np.broadcast_to(m_b, H_true_np.shape)))
        series["L1 HQS (g_dc)"].append(_nmse_db(tr_s["layers"][0]["H_dc"].numpy(), H_true_np, np.broadcast_to(m_b, H_true_np.shape)))
        series["L1 Out (g_1)"].append(_nmse_db(tr_s["layers"][0]["H_next"].numpy(), H_true_np, np.broadcast_to(m_b, H_true_np.shape)))
        series["L2 Out (Final)"].append(_nmse_db(tr_s["H_pred"].numpy(), H_true_np, np.broadcast_to(m_b, H_true_np.shape)))

    styles = [
        ("Eigen-HQS Init", "#8da0cb", ":", "o"),
        ("L1 HQS (g_dc)", "#fc8d62", "--", "^"),
        ("L1 Out (g_1)", "#66c2a5", "-.", "s"),
        ("L2 Out (Final)", "#1b9e77", "-", "D"),
    ]
    for label, color, ls, mk in styles:
        ax_p.plot(snrs_plot, series[label], color=color, ls=ls, marker=mk, ms=4.5, lw=1.6, label=label)
    ax_p.set_title("(f) Layer-Wise PBCH NMSE Progression")
    ax_p.set_xlabel("SNR (dB)")
    ax_p.set_ylabel("PBCH NMSE (dB)")
    ax_p.legend(loc="lower left", fontsize=7.6)

    fig.suptitle(
        "U1WienerDC-OAI-Lite: Learned Wiener Shrinkage Gates & Iterative Refinement (TDL-B Step 1)",
        fontsize=12.5, fontweight="bold", y=0.98
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    seed_everything(42)
    _setup_ieee_style()

    ckpt_path = _REPO_ROOT / "models" / "u1_wiener_dc_oai_lite.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DelayDomainCEModel(**ck["cfg"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    print(f"[Model] Loaded {ckpt_path.name} | D={model.num_delays} [{model.d_min},{model.d_max}), "
          f"L={model.num_layers}, C={model.d_latent}, r0={model.ops.r0}, r1={model.ops.r1}")

    data_root = _REPO_ROOT / "data" / "processed"
    ds_test: dict[str, dict[str, torch.Tensor]] = {}
    for sc in ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]:
        ds = torch.load(data_root / f"{sc}_20000t_seed42.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)
        ds_test[sc] = sp.test

    fig_dir = _REPO_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    p1 = fig_dir / "fig_u1_wiener_dc_pipeline_trace.png"
    p2 = fig_dir / "fig_u1_wiener_dc_eig_and_snr_gates.png"
    p3 = fig_dir / "fig_u1_wiener_dc_gates_and_residuals.png"

    make_fig1_pipeline_trace(
        model, ds_test["tdl_b_usrp_n78_step1"]["H"], ds_test["tdl_b_usrp_n78_step1"]["pci"], p1
    )
    print(f"[Saved] {p1}")

    make_fig2_eig_and_snr_gates(model, ds_test, p2)
    print(f"[Saved] {p2}")

    make_fig3_gates_and_residuals(
        model, ds_test["tdl_b_usrp_n78_step1"]["H"], ds_test["tdl_b_usrp_n78_step1"]["pci"], p3
    )
    print(f"[Saved] {p3}")


if __name__ == "__main__":
    main()
