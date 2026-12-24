"""Standalone zero-training assumption diagnostics for USRP n78 Step 1 (Steps A-D).

All outputs are written strictly under ``results/step1_assumption_diagnostics/``.
Headline metrics: PBCH-432 NMSE (dB) and PBCH Polar SCL-8 BLER (CRC-24C).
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

from src.baselines.estimators import (
    LSChannelEstimator,
    OAIFilt8FIREstimator,
    _solve_lmmse_filter,
)
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.data.scenarios import apply_sto_cfo_impairments
from src.eval.runner import (
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.standard.pbch import (
    BCH_MIB_BITS,
    NUM_PBCH_DATA_RES,
    bch_payload_generate,
    equalize_pbch_siso,
    extract_pbch_re_multi_pci,
    pbch_decode_multi_pci,
    pbch_encode_multi_pci,
)
from src.standard.ssb import SSBGridSpec, unvec_grid, vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything

SNR_LIST: list[float] = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0]
BLER_SNR_MAX: float = 5.0  # Evaluate Polar SCL-8 BLER for SNR <= 5 dB; NMSE-only for 10, 20 dB
SCENARIOS: list[str] = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
OUT_DIR = Path("results/step1_assumption_diagnostics")
N_SUBCARRIERS = 240
N_SYMBOLS = 3
N_FFT = 512


# ---------------------------------------------------------------------------
# Helpers: 3-symbol averaging, LMMSE covariance/filter bank, STO/CFO rotation
# ---------------------------------------------------------------------------


def apply_3sym_avg(h_vec: torch.Tensor) -> torch.Tensor:
    """Apply fair 2D 3-symbol averaging on PBCH-symbol grid (B, 720) -> (B, 720).

    Outer bands (k=0..47 and k=192..239): average over all 3 symbols (m=0, 1, 2).
    Center band (k=48..191, SSS in sym 2): average over symbols 1 & 3 (m=0, 2).
    """
    H = unvec_grid(h_vec, N_SUBCARRIERS, N_SYMBOLS).clone()  # (B, 240, 3)
    outer_low = H[:, :48, :].mean(dim=-1, keepdim=True)
    outer_high = H[:, 192:, :].mean(dim=-1, keepdim=True)
    center = 0.5 * (H[:, 48:192, 0:1] + H[:, 48:192, 2:3])
    H[:, :48, :] = outer_low
    H[:, 192:, :] = outer_high
    H[:, 48:192, 0:1] = center
    H[:, 48:192, 1:2] = center
    H[:, 48:192, 2:3] = center
    return vec_grid(H)


def compute_pilot_phase_factors(
    sto_samples: torch.Tensor,
    cfo_deg_per_sym: torch.Tensor,
    v: int,
    n_fft: int = N_FFT,
) -> torch.Tensor:
    """Compute per-sample pilot phase rotation D_p(sto, cfo) of shape (B, 144)."""
    spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=str(sto_samples.device))
    dev = sto_samples.device
    k_list: list[int] = []
    m_list: list[int] = []
    # SSB symbol indices for pbch_symbols mode are (1, 2, 3)
    for m_rel, p_k in enumerate(spec.pilot_subcarriers_per_symbol):
        m_ssb = m_rel + 1
        for k in p_k.tolist():
            k_list.append(int(k))
            m_list.append(int(m_ssb))
    k_t = torch.tensor(k_list, device=dev, dtype=torch.float32)  # (144,)
    m_t = torch.tensor(m_list, device=dev, dtype=torch.float32)  # (144,)
    sto_t = sto_samples.to(device=dev, dtype=torch.float32).reshape(-1)
    cfo_rad = cfo_deg_per_sym.to(device=dev, dtype=torch.float32).reshape(-1) * (math.pi / 180.0)
    phase = (-2.0 * math.pi / float(n_fft)) * sto_t[:, None] * k_t[None, :] + cfo_rad[:, None] * m_t[None, :]
    return torch.complex(torch.cos(phase), torch.sin(phase)).to(torch.complex64)


def fit_cov_per_v(
    H_grid: torch.Tensor,
    pci: torch.Tensor,
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Estimate sample (R_hhp, R_hphp) in complex128 per v in {0, 1, 2, 3}."""
    covs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    pci_cpu = pci.cpu()
    v_all = pci_cpu % 4
    for v in range(4):
        mask = v_all == v
        H_v = H_grid[mask].to(device=device, dtype=torch.complex64)
        spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=str(device))
        h_vec = vec_grid(H_v).to(torch.complex128)  # (N_v, 720)
        hp = h_vec[:, spec.pilot_flat_indices]  # (N_v, 144)
        n_v = float(h_vec.shape[0])
        R_hhp = (h_vec.T @ hp.conj()) / n_v
        R_hphp = (hp.T @ hp.conj()) / n_v
        covs[v] = (R_hhp, R_hphp)
    return covs


def build_lmmse_bank_for_sigma2(
    covs: dict[int, tuple[torch.Tensor, torch.Tensor]],
    sigma2: float,
) -> dict[int, torch.Tensor]:
    """Build per-v LMMSE filter W (720, 144) complex64 for a given sigma2."""
    return {v: _solve_lmmse_filter(R_hhp, R_hphp, sigma2) for v, (R_hhp, R_hphp) in covs.items()}


def apply_per_v_filter(
    W_by_v: dict[int, torch.Tensor],
    r_p: torch.Tensor,
    pci: torch.Tensor,
) -> torch.Tensor:
    """Apply per-v linear filter W_v (720, 144) to r_p (B, 144) -> (B, 720)."""
    B = r_p.shape[0]
    out = torch.empty((B, N_SUBCARRIERS * N_SYMBOLS), dtype=torch.complex64, device=r_p.device)
    v_all = pci % 4
    for v in range(4):
        idx = torch.nonzero(v_all == v, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        out[idx] = r_p[idx] @ W_by_v[v].T
    return out


def apply_sto_cfo_conditional_lmmse(
    W_base_by_v: dict[int, torch.Tensor],
    r_p: torch.Tensor,
    pci: torch.Tensor,
    sto_samples: torch.Tensor,
    cfo_deg_per_sym: torch.Tensor,
) -> torch.Tensor:
    """De-rotate r_p by true (sto, cfo), apply W_base, then re-rotate h_hat."""
    B = r_p.shape[0]
    dev = r_p.device
    h_base_hat = torch.empty((B, N_SUBCARRIERS * N_SYMBOLS), dtype=torch.complex64, device=dev)
    v_all = pci % 4
    for v in range(4):
        idx = torch.nonzero(v_all == v, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        D_p = compute_pilot_phase_factors(sto_samples[idx], cfo_deg_per_sym[idx], v=v, n_fft=N_FFT)
        r_p_derot = r_p[idx] * D_p.conj()
        h_base_hat[idx] = r_p_derot @ W_base_by_v[v].T
    H_base_hat = unvec_grid(h_base_hat, N_SUBCARRIERS, N_SYMBOLS)
    H_rerot = apply_sto_cfo_impairments(
        H_base_hat,
        sto_samples=sto_samples,
        cfo_deg_per_sym=cfo_deg_per_sym,
        symbol_indices=(1, 2, 3),
        n_fft=N_FFT,
    )
    return vec_grid(H_rerot)


# ---------------------------------------------------------------------------
# Step C: Phase-invariant feature extraction & lightweight PyTorch linear probes
# ---------------------------------------------------------------------------


def build_delay_dft_matrix(v: int, delay_bins: list[int], n_fft: int = N_FFT, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Build F_p of shape (144, D) with F_p[l, d] = exp(-j 2pi k_l d / n_fft) / sqrt(144)."""
    spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=str(device))
    k_list: list[int] = []
    for p_k in spec.pilot_subcarriers_per_symbol:
        k_list.extend(int(k) for k in p_k.tolist())
    k_t = torch.tensor(k_list, device=device, dtype=torch.float32)  # (144,)
    d_t = torch.tensor(delay_bins, device=device, dtype=torch.float32)  # (D,)
    phase = (-2.0 * math.pi / float(n_fft)) * k_t[:, None] * d_t[None, :]
    return torch.complex(torch.cos(phase), torch.sin(phase)).to(torch.complex64) / math.sqrt(len(k_list))


def extract_phase_invariant_features(
    r_p: torch.Tensor,
    pci: torch.Tensor,
    delay_bins: list[int] | None = None,
    freq_lags: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract Set 1 (magnitude-only) and Set 2 (global-phase-invariant, relative-phase-preserving).

    Returns:
        (feat_set1, feat_set2) as float32 tensors on ``r_p.device``.
    """
    if delay_bins is None:
        delay_bins = list(range(-16, 48))  # D = 64 bins covering [-16, +47]

    dev = r_p.device
    B = r_p.shape[0]
    rms = torch.sqrt(torch.mean(r_p.abs() ** 2, dim=-1, keepdim=True).clamp(min=1e-12))
    rp_norm = r_p / rms  # (B, 144)

    # Split into per-symbol pilots: sym1 (0:60), sym2 (60:84 -> 12 low + 12 high), sym3 (84:144)
    s1 = rp_norm[:, 0:60]
    s2 = rp_norm[:, 60:84]
    s3 = rp_norm[:, 84:144]

    # Frequency lag autocorrelations across sym 1 & sym 3 (60 pilots each, stride 4 SC)
    rf_list: list[torch.Tensor] = []
    for lag in freq_lags:
        c1 = (s1[:, lag:] * s1[:, :-lag].conj()).mean(dim=-1)
        c3 = (s3[:, lag:] * s3[:, :-lag].conj()).mean(dim=-1)
        rf_list.append(0.5 * (c1 + c3))
    rf = torch.stack(rf_list, dim=-1)  # (B, n_lags) complex

    # Symbol lag autocorrelations on shared pilot subcarrier positions
    # Outer bands in sym 1 & sym 3 match sym 2's 24 pilots (first 12 and last 12)
    s1_outer = torch.cat([s1[:, :12], s1[:, -12:]], dim=-1)
    s3_outer = torch.cat([s3[:, :12], s3[:, -12:]], dim=-1)
    rt_12 = (s2 * s1_outer.conj()).mean(dim=-1)
    rt_23 = (s3_outer * s2.conj()).mean(dim=-1)
    rt_13 = (s3 * s1.conj()).mean(dim=-1)
    rt = torch.stack([rt_12, rt_23, rt_13], dim=-1)  # (B, 3) complex

    # Set 1: magnitude-only control
    feat_set1 = torch.cat([rf.abs(), rt.abs()], dim=-1).float()  # (B, n_lags + 3)

    # Set 2: two-sided wrapped delay power spectrum |F_p^H r_p_norm|^2 + Re/Im(r_f) + Re/Im(r_t)
    D = len(delay_bins)
    delay_spec = torch.empty((B, D), dtype=torch.float32, device=dev)
    v_all = pci % 4
    for v in range(4):
        idx = torch.nonzero(v_all == v, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        F_p = build_delay_dft_matrix(v, delay_bins, n_fft=N_FFT, device=dev)  # (144, D)
        proj = rp_norm[idx] @ F_p.conj()  # (N_v, D)
        delay_spec[idx] = proj.abs().pow(2).float()

    feat_set2 = torch.cat(
        [delay_spec, rf.real.float(), rf.imag.float(), rt.real.float(), rt.imag.float()],
        dim=-1,
    )
    return feat_set1, feat_set2


def _standardize(X_tr: torch.Tensor, X_te: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = X_tr.mean(dim=0, keepdim=True)
    std = X_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
    return (X_tr - mean) / std, (X_te - mean) / std


def fit_eval_ridge(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    alpha: float = 10.0,
) -> dict[str, float]:
    """Closed-form Ridge regression in float64."""
    Xtr, Xte = _standardize(X_tr.double(), X_te.double())
    ytr, yte = y_tr.double(), y_te.double()
    n_tr, d = Xtr.shape
    ones_tr = torch.ones((n_tr, 1), dtype=torch.float64, device=Xtr.device)
    ones_te = torch.ones((Xte.shape[0], 1), dtype=torch.float64, device=Xte.device)
    A_tr = torch.cat([Xtr, ones_tr], dim=1)
    A_te = torch.cat([Xte, ones_te], dim=1)
    reg = torch.eye(d + 1, dtype=torch.float64, device=Xtr.device) * alpha
    reg[-1, -1] = 0.0  # do not regularize bias
    w = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ ytr)
    pred = A_te @ w
    err = pred - yte
    return {
        "rmse": float(torch.sqrt(torch.mean(err ** 2)).item()),
        "mae": float(torch.mean(err.abs()).item()),
    }


def fit_eval_logreg(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    l2_reg: float = 1e-3,
    max_iter: int = 80,
) -> float:
    """L2-regularized binary Logistic Regression via PyTorch L-BFGS."""
    Xtr, Xte = _standardize(X_tr.double(), X_te.double())
    ytr = y_tr.double()
    yte = y_te.double()
    d = Xtr.shape[1]
    w = torch.zeros(d, dtype=torch.float64, device=Xtr.device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, device=Xtr.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = Xtr @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, ytr)
        loss = loss + 0.5 * l2_reg * torch.sum(w ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        preds = (Xte @ w + b >= 0.0).double()
        acc = float((preds == yte).double().mean().item())
    return acc


# ---------------------------------------------------------------------------
# Step D: Pilot-only noise variance estimator sigma_hat^2
# ---------------------------------------------------------------------------


def estimate_sigma2_high_delay(
    r_p: torch.Tensor,
    pci: torch.Tensor,
    n_fft: int = N_FFT,
) -> torch.Tensor:
    """Estimate per-sample noise variance sigma_hat^2 from high-delay-bin energy.

    Uses 128 delay bins ``[-64, +63]`` and averages ``|F_p^H r_p|^2`` strictly outside
    the signal support ``[-12, +32]``. Since ``F_p`` has unit-norm columns, for white
    circular noise ``z ~ CN(0, sigma^2 I)``, ``E[|f_d^H z|^2] = sigma^2`` directly.
    """
    dev = r_p.device
    B = r_p.shape[0]
    noise_bins = [d for d in range(-64, 64) if d < -12 or d > 32]
    sigma2_hat = torch.empty((B,), dtype=torch.float32, device=dev)
    v_all = pci % 4
    for v in range(4):
        idx = torch.nonzero(v_all == v, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        F_noise = build_delay_dft_matrix(v, noise_bins, n_fft=n_fft, device=dev)  # (144, D_n)
        proj = r_p[idx] @ F_noise.conj()
        sigma2_hat[idx] = proj.abs().pow(2).mean(dim=-1).float().clamp(min=1e-6)
    return sigma2_hat


# ---------------------------------------------------------------------------
# Evaluation helper (PBCH-432 NMSE & Polar SCL-8 BLER)
# ---------------------------------------------------------------------------


def eval_pbch_metrics(
    h_pred: torch.Tensor,
    h_te_vec: torch.Tensor,
    pci_te: torch.Tensor,
    y_d: torch.Tensor,
    sigma2: float,
    compute_bler: bool,
) -> tuple[float, float | None]:
    with torch.no_grad():
        m = evaluate_predictions_multi_pci(h_pred, h_te_vec, pci_te, grid_mode="pbch_symbols")
        nmse_pbch_db = float(m["nmse_pbch_db"])
        if not compute_bler:
            return nmse_pbch_db, None
        h_est_d = extract_pbch_re_multi_pci(h_pred, pci_te, grid_mode="pbch_symbols")
        eq_syms, no_eff = equalize_pbch_siso(y_d, h_est_d, sigma2=sigma2)
        dec = pbch_decode_multi_pci(eq_syms, no_eff, pci=pci_te, ssb_index=0, l_max=8, list_size=8)
        bler = float(dec["block_error"].float().mean().item())
        return nmse_pbch_db, bler


def interpolate_snr_at_bler(snr_list: list[float], bler_list: list[float | None], target: float = 0.01) -> float | None:
    """Log-linear interpolation of SNR (dB) where BLER crosses target (1%)."""
    pts = [(s, b) for s, b in zip(snr_list, bler_list) if b is not None]
    for i in range(len(pts) - 1):
        s0, b0 = pts[i]
        s1, b1 = pts[i + 1]
        if b0 >= target >= b1 and b0 > b1:
            y0 = math.log10(max(b0, 1e-6))
            y1 = math.log10(max(b1, 1e-6))
            yt = math.log10(target)
            frac = (yt - y0) / (y1 - y0)
            return round(s0 + frac * (s1 - s0), 3)
    return None


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_step_a_b(rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    methods_plot = [
        ("LS (1D + 3sym avg)", "--", "o", "#7f7f7f"),
        ("OAI filt8 + 3sym avg", "--", "s", "#8c564b"),
        ("Cross-Scenario 2D-LMMSE", ":", "^", "#d62728"),
        ("Pooled 2D-LMMSE", "-.", "v", "#ff7f0e"),
        ("In-Domain 2D-LMMSE", "-", "D", "#1f77b4"),
        ("Pooled + STO/CFO Cond Oracle", "-.", "P", "#9467bd"),
        ("Scenario + STO/CFO Cond Oracle", "-", "*", "#2ca02c"),
    ]
    for col, sc in enumerate(SCENARIOS):
        sc_label = "TDL-B (NLOS)" if "tdl_b" in sc else "TDL-D (LOS)"
        ax_nmse = axes[0, col]
        ax_bler = axes[1, col]
        for mname, ls, mk, color in methods_plot:
            sub = [r for r in rows if r["scenario"] == sc and r["method"] == mname]
            sub.sort(key=lambda x: x["snr_db"])
            snrs = [r["snr_db"] for r in sub]
            nmses = [r["nmse_pbch_db"] for r in sub]
            ax_nmse.plot(snrs, nmses, linestyle=ls, marker=mk, markersize=5, label=mname, color=color)

            b_snrs = [r["snr_db"] for r in sub if r["bler"] is not None]
            blers = [max(r["bler"], 1e-4) for r in sub if r["bler"] is not None]
            ax_bler.semilogy(b_snrs, blers, linestyle=ls, marker=mk, markersize=5, label=mname, color=color)

        ax_nmse.set_title(f"{sc_label} — PBCH-432 NMSE (dB)")
        ax_nmse.set_ylabel("PBCH-432 NMSE (dB)")
        ax_nmse.grid(True, alpha=0.3)
        ax_bler.set_title(f"{sc_label} — PBCH Polar SCL-8 BLER")
        ax_bler.set_xlabel("SNR (dB)")
        ax_bler.set_ylabel("BLER (CRC-24C)")
        ax_bler.axhline(0.01, color="black", linestyle=":", linewidth=1.0, label="1% BLER target")
        ax_bler.set_ylim(1e-4, 1.0)
        ax_bler.grid(True, which="both", alpha=0.3)

    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_step_c(probe_rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    snrs = [r["snr_db"] for r in probe_rows]
    ax1.plot(snrs, [r["set1_profile_acc"] * 100 for r in probe_rows], "o--", label="Set 1 (Mag-only)", color="#ff7f0e")
    ax1.plot(snrs, [r["set2_profile_acc"] * 100 for r in probe_rows], "s-", label="Set 2 (Delay Spec + Rel Phase)", color="#1f77b4")
    ax1.set_title("TDL-B vs TDL-D Linear Probe Accuracy")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("Classification Accuracy (%)")
    ax1.set_ylim(45, 102)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(snrs, [r["set1_sto_rmse"] for r in probe_rows], "o--", label="Set 1 (Mag-only)", color="#ff7f0e")
    ax2.plot(snrs, [r["set2_sto_rmse"] for r in probe_rows], "s-", label="Set 2 (Delay Spec + Rel Phase)", color="#1f77b4")
    ax2.set_title("STO Regression Linear Probe RMSE")
    ax2.set_xlabel("SNR (dB)")
    ax2.set_ylabel("STO RMSE (samples, ±4 range)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_step_d(rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    methods_d = [
        ("W_all_snr (Single)", "--", "o", "#d62728"),
        ("Pilot-est 3-Bank {-6,0,10}", "-.", "^", "#ff7f0e"),
        ("Pilot-est 9-Bank", "-", "s", "#2ca02c"),
        ("In-Domain 2D-LMMSE", ":", "D", "#1f77b4"),
    ]
    for col, sc in enumerate(SCENARIOS):
        sc_label = "TDL-B (NLOS)" if "tdl_b" in sc else "TDL-D (LOS)"
        ax_nmse = axes[0, col]
        ax_bler = axes[1, col]
        for mname, ls, mk, color in methods_d:
            sub = [r for r in rows if r["scenario"] == sc and r["method"] == mname]
            sub.sort(key=lambda x: x["snr_db"])
            snrs = [r["snr_db"] for r in sub]
            nmses = [r["nmse_pbch_db"] for r in sub]
            lbl = "Genie 9-Bank (In-Domain)" if mname == "In-Domain 2D-LMMSE" else mname
            ax_nmse.plot(snrs, nmses, linestyle=ls, marker=mk, markersize=5, label=lbl, color=color)

            b_snrs = [r["snr_db"] for r in sub if r["bler"] is not None]
            blers = [max(r["bler"], 1e-4) for r in sub if r["bler"] is not None]
            ax_bler.semilogy(b_snrs, blers, linestyle=ls, marker=mk, markersize=5, label=lbl, color=color)

        ax_nmse.set_title(f"{sc_label} — SNR Sensitivity (PBCH-432 NMSE)")
        ax_nmse.set_ylabel("PBCH-432 NMSE (dB)")
        ax_nmse.grid(True, alpha=0.3)
        ax_bler.set_title(f"{sc_label} — SNR Sensitivity (PBCH BLER)")
        ax_bler.set_xlabel("SNR (dB)")
        ax_bler.set_ylabel("BLER (CRC-24C)")
        ax_bler.axhline(0.01, color="black", linestyle=":", linewidth=1.0)
        ax_bler.set_ylim(1e-4, 1.0)
        ax_bler.grid(True, which="both", alpha=0.3)

    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    seed = 42
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load both cached datasets and split 12k / 4k / 4k
    splits: dict[str, Any] = {}
    for sc in SCENARIOS:
        ds_path = Path(f"data/processed/{sc}_20000t_seed42.pt")
        if not ds_path.exists():
            raise FileNotFoundError(f"Cached dataset not found: {ds_path}")
        ds = torch.load(ds_path, map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)
        splits[sc] = sp
        print(f"[Load] {sc}: Train={sp.train['H'].shape[0]}, Val={sp.val['H'].shape[0]}, Test={sp.test['H'].shape[0]}")

    has_sync_meta = all(
        ("sto_samples" in splits[sc].train and "cfo_deg_per_sym" in splits[sc].train)
        for sc in SCENARIOS
    )
    print(f"[Meta] sto_samples & cfo_deg_per_sym present: {has_sync_meta}")

    # Fit covariances for Step A (In-domain & Pooled)
    cov_indomain: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    for sc in SCENARIOS:
        cov_indomain[sc] = fit_cov_per_v(splits[sc].train["H"], splits[sc].train["pci"], device=dev)

    H_pool_tr = torch.cat([splits[SCENARIOS[0]].train["H"], splits[SCENARIOS[1]].train["H"]], dim=0)
    pci_pool_tr = torch.cat([splits[SCENARIOS[0]].train["pci"], splits[SCENARIOS[1]].train["pci"]], dim=0)
    cov_pooled = fit_cov_per_v(H_pool_tr, pci_pool_tr, device=dev)

    # Fit base (de-rotated) covariances for Step B
    cov_base_indomain: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    cov_base_pooled: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if has_sync_meta:
        H_base_list = []
        for sc in SCENARIOS:
            tr = splits[sc].train
            H_derot = apply_sto_cfo_impairments(
                tr["H"],
                sto_samples=-tr["sto_samples"],
                cfo_deg_per_sym=-tr["cfo_deg_per_sym"],
                symbol_indices=(1, 2, 3),
                n_fft=N_FFT,
            )
            cov_base_indomain[sc] = fit_cov_per_v(H_derot, tr["pci"], device=dev)
            H_base_list.append(H_derot)
        cov_base_pooled = fit_cov_per_v(torch.cat(H_base_list, dim=0), pci_pool_tr, device=dev)

    # Build classical 1D estimators per v
    ls_by_v = {
        v: LSChannelEstimator(SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=dev_str), boundary_mode="hold").get_filter()
        for v in range(4)
    }
    oai_by_v = {
        v: OAIFilt8FIREstimator(SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=dev_str)).get_filter()
        for v in range(4)
    }

    # Pre-build Step D filter banks (9-SNR, 3-SNR, and W_all_snr)
    sigma2_list = [10.0 ** (-s / 10.0) for s in SNR_LIST]
    sigma2_all_snr = float(np.mean(sigma2_list))
    bank_9: dict[str, dict[float, dict[int, torch.Tensor]]] = {sc: {} for sc in SCENARIOS}
    w_all_snr_bank: dict[str, dict[int, torch.Tensor]] = {}
    for sc in SCENARIOS:
        for s_db, sig2 in zip(SNR_LIST, sigma2_list):
            bank_9[sc][s_db] = build_lmmse_bank_for_sigma2(cov_indomain[sc], sig2)
        w_all_snr_bank[sc] = build_lmmse_bank_for_sigma2(cov_indomain[sc], sigma2_all_snr)
    bank_3_snrs = [-6.0, 0.0, 10.0]

    # Pre-generate deterministic PBCH TX symbols per scenario (CRN)
    tx_cache: dict[str, dict[str, torch.Tensor]] = {}
    for sc in SCENARIOS:
        te = splits[sc].test
        n_test = int(te["H"].shape[0])
        pci_te = te["pci"].to(dev)
        tx_gen = torch.Generator(device="cpu").manual_seed(seed + 77777)
        mib_bits = torch.randint(0, 2, (n_test, BCH_MIB_BITS), generator=tx_gen, dtype=torch.int64).to(dev)
        payload_bits = bch_payload_generate(mib_bits, sfn=0, n_hf=0, ssb_index=0, l_max=8)
        x_pbch = pbch_encode_multi_pci(payload_bits, pci=pci_te, ssb_index=0, l_max=8, device=dev)
        h_te_vec = vec_grid(te["H"].to(device=dev, dtype=torch.complex64))
        h_true_d = extract_pbch_re_multi_pci(h_te_vec, pci=pci_te, grid_mode="pbch_symbols")
        tx_cache[sc] = {"pci_te": pci_te, "x_pbch": x_pbch, "h_te_vec": h_te_vec, "h_true_d": h_true_d}

    # -----------------------------------------------------------------------
    # Run Steps A, B, D across all scenarios & SNRs
    # -----------------------------------------------------------------------
    all_rows: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        other_sc = SCENARIOS[1] if sc == SCENARIOS[0] else SCENARIOS[0]
        te = splits[sc].test
        H_te = te["H"]
        pci_te = tx_cache[sc]["pci_te"]
        x_pbch = tx_cache[sc]["x_pbch"]
        h_te_vec = tx_cache[sc]["h_te_vec"]
        h_true_d = tx_cache[sc]["h_true_d"]
        sto_te = te["sto_samples"].to(dev) if has_sync_meta else None
        cfo_te = te["cfo_deg_per_sym"].to(dev) if has_sync_meta else None
        n_test = int(H_te.shape[0])

        print(f"\n==================== Steps A/B/D: {sc} ====================")
        for snr_db in SNR_LIST:
            snr_tag = int(round(snr_db * 100))
            compute_bler = snr_db <= BLER_SNR_MAX
            rp_te, _, sigma2 = generate_noisy_pilots_multi_pci(
                H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev
            )
            data_gen = torch.Generator(device=dev).manual_seed(seed + 500000 + snr_tag)
            std = math.sqrt(sigma2 / 2.0)
            z_d = torch.complex(
                torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
                torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
            )
            y_d = h_true_d * x_pbch + z_d

            # Step A predictions
            W_in = bank_9[sc][snr_db]
            W_pool = build_lmmse_bank_for_sigma2(cov_pooled, sigma2)
            W_cross = bank_9[other_sc][snr_db]

            preds: list[tuple[str, str, torch.Tensor]] = [
                ("A", "In-Domain 2D-LMMSE", apply_per_v_filter(W_in, rp_te, pci_te)),
                ("A", "Pooled 2D-LMMSE", apply_per_v_filter(W_pool, rp_te, pci_te)),
                ("A", "Cross-Scenario 2D-LMMSE", apply_per_v_filter(W_cross, rp_te, pci_te)),
                ("A", "LS (1D + 3sym avg)", apply_3sym_avg(apply_per_v_filter(ls_by_v, rp_te, pci_te))),
                ("A", "OAI filt8 + 3sym avg", apply_3sym_avg(apply_per_v_filter(oai_by_v, rp_te, pci_te))),
            ]

            # Step B predictions
            if has_sync_meta and sto_te is not None and cfo_te is not None:
                W_base_sc = build_lmmse_bank_for_sigma2(cov_base_indomain[sc], sigma2)
                W_base_pool = build_lmmse_bank_for_sigma2(cov_base_pooled, sigma2)
                preds.append(
                    (
                        "B",
                        "Scenario + STO/CFO Cond Oracle",
                        apply_sto_cfo_conditional_lmmse(W_base_sc, rp_te, pci_te, sto_te, cfo_te),
                    )
                )
                preds.append(
                    (
                        "B",
                        "Pooled + STO/CFO Cond Oracle",
                        apply_sto_cfo_conditional_lmmse(W_base_pool, rp_te, pci_te, sto_te, cfo_te),
                    )
                )

            # Step D predictions
            preds.append(("D", "W_all_snr (Single)", apply_per_v_filter(w_all_snr_bank[sc], rp_te, pci_te)))

            sigma2_hat = estimate_sigma2_high_delay(rp_te, pci_te, n_fft=N_FFT)
            snr_hat_db = -10.0 * torch.log10(sigma2_hat.clamp(min=1e-6))

            for bank_name, bank_snrs in [
                ("Pilot-est 9-Bank", SNR_LIST),
                ("Pilot-est 3-Bank {-6,0,10}", bank_3_snrs),
            ]:
                snrs_t = torch.tensor(bank_snrs, device=dev, dtype=torch.float32)
                nearest_idx = torch.argmin((snr_hat_db[:, None] - snrs_t[None, :]).abs(), dim=1)
                h_sel = torch.empty((n_test, N_SUBCARRIERS * N_SYMBOLS), dtype=torch.complex64, device=dev)
                for b_i, s_cand in enumerate(bank_snrs):
                    m_idx = torch.nonzero(nearest_idx == b_i, as_tuple=False).squeeze(-1)
                    if m_idx.numel() == 0:
                        continue
                    h_sel[m_idx] = apply_per_v_filter(bank_9[sc][s_cand], rp_te[m_idx], pci_te[m_idx])
                preds.append(("D", bank_name, h_sel))

            summary_parts = [f"SNR={snr_db:5.1f} dB"]
            for step_tag, mname, h_pred in preds:
                nmse_db, bler = eval_pbch_metrics(h_pred, h_te_vec, pci_te, y_d, sigma2, compute_bler)
                all_rows.append(
                    {
                        "step": step_tag,
                        "scenario": sc,
                        "snr_db": snr_db,
                        "method": mname,
                        "nmse_pbch_db": round(nmse_db, 4),
                        "bler": round(bler, 6) if bler is not None else None,
                    }
                )
                if mname in ("In-Domain 2D-LMMSE", "Pooled 2D-LMMSE", "Scenario + STO/CFO Cond Oracle", "Pilot-est 9-Bank"):
                    b_s = f"{bler*100:5.2f}%" if bler is not None else "  N/A "
                    summary_parts.append(f"{mname[:12]}:{nmse_db:6.2f}dB({b_s})")
            print(" | ".join(summary_parts))

    # -----------------------------------------------------------------------
    # Step C: Single-Snapshot (144-RE) Phase-Invariant Feature Probes
    # -----------------------------------------------------------------------
    print("\n==================== Step C: Phase-Invariant Feature Probes ====================")
    probe_rows: list[dict[str, Any]] = []
    multi_snr_s1_tr, multi_snr_s2_tr, multi_snr_y_tr = [], [], []
    multi_snr_s1_te, multi_snr_s2_te, multi_snr_y_te = [], [], []

    H_b_tr, pci_b_tr = splits[SCENARIOS[0]].train["H"], splits[SCENARIOS[0]].train["pci"].to(dev)
    H_d_tr, pci_d_tr = splits[SCENARIOS[1]].train["H"], splits[SCENARIOS[1]].train["pci"].to(dev)
    H_b_te, pci_b_te = splits[SCENARIOS[0]].test["H"], splits[SCENARIOS[0]].test["pci"].to(dev)
    H_d_te, pci_d_te = splits[SCENARIOS[1]].test["H"], splits[SCENARIOS[1]].test["pci"].to(dev)

    y_prof_tr = torch.cat([torch.zeros(12000, device=dev), torch.ones(12000, device=dev)], dim=0)
    y_prof_te = torch.cat([torch.zeros(4000, device=dev), torch.ones(4000, device=dev)], dim=0)
    sto_tr_all = torch.cat(
        [splits[SCENARIOS[0]].train["sto_samples"], splits[SCENARIOS[1]].train["sto_samples"]], dim=0
    ).to(dev)
    sto_te_all = torch.cat(
        [splits[SCENARIOS[0]].test["sto_samples"], splits[SCENARIOS[1]].test["sto_samples"]], dim=0
    ).to(dev)

    for snr_db in SNR_LIST:
        snr_tag = int(round(snr_db * 100))
        rp_b_tr, _, _ = generate_noisy_pilots_multi_pci(H_b_tr, pci_b_tr, snr_db, seed=seed + 1000 + snr_tag, device=dev)
        rp_d_tr, _, _ = generate_noisy_pilots_multi_pci(H_d_tr, pci_d_tr, snr_db, seed=seed + 2000 + snr_tag, device=dev)
        rp_b_te, _, _ = generate_noisy_pilots_multi_pci(H_b_te, pci_b_te, snr_db, seed=seed + 300000 + snr_tag, device=dev)
        rp_d_te, _, _ = generate_noisy_pilots_multi_pci(H_d_te, pci_d_te, snr_db, seed=seed + 300000 + snr_tag, device=dev)

        rp_tr_all = torch.cat([rp_b_tr, rp_d_tr], dim=0)
        pci_tr_all = torch.cat([pci_b_tr, pci_d_tr], dim=0)
        rp_te_all = torch.cat([rp_b_te, rp_d_te], dim=0)
        pci_te_all = torch.cat([pci_b_te, pci_d_te], dim=0)

        f1_tr, f2_tr = extract_phase_invariant_features(rp_tr_all, pci_tr_all)
        f1_te, f2_te = extract_phase_invariant_features(rp_te_all, pci_te_all)

        acc1 = fit_eval_logreg(f1_tr, y_prof_tr, f1_te, y_prof_te)
        acc2 = fit_eval_logreg(f2_tr, y_prof_tr, f2_te, y_prof_te)
        sto1 = fit_eval_ridge(f1_tr, sto_tr_all, f1_te, sto_te_all)
        sto2 = fit_eval_ridge(f2_tr, sto_tr_all, f2_te, sto_te_all)

        probe_rows.append(
            {
                "snr_db": snr_db,
                "set1_profile_acc": round(acc1, 4),
                "set2_profile_acc": round(acc2, 4),
                "set1_sto_rmse": round(sto1["rmse"], 4),
                "set2_sto_rmse": round(sto2["rmse"], 4),
            }
        )
        print(
            f"SNR={snr_db:5.1f} dB | Profile Acc: Set1={acc1*100:5.2f}%, Set2={acc2*100:5.2f}% "
            f"| STO RMSE: Set1={sto1['rmse']:.3f}, Set2={sto2['rmse']:.3f}"
        )

        # Subsample 2,000 train / 1,000 test per SNR for pooled multi-SNR regression probe
        multi_snr_s1_tr.append(f1_tr[::12].cpu())
        multi_snr_s2_tr.append(f2_tr[::12].cpu())
        multi_snr_y_tr.append(torch.full((f1_tr[::12].shape[0],), snr_db))
        multi_snr_s1_te.append(f1_te[::8].cpu())
        multi_snr_s2_te.append(f2_te[::8].cpu())
        multi_snr_y_te.append(torch.full((f1_te[::8].shape[0],), snr_db))

    snr_probe_s1 = fit_eval_ridge(
        torch.cat(multi_snr_s1_tr, dim=0).to(dev),
        torch.cat(multi_snr_y_tr, dim=0).to(dev),
        torch.cat(multi_snr_s1_te, dim=0).to(dev),
        torch.cat(multi_snr_y_te, dim=0).to(dev),
    )
    snr_probe_s2 = fit_eval_ridge(
        torch.cat(multi_snr_s2_tr, dim=0).to(dev),
        torch.cat(multi_snr_y_tr, dim=0).to(dev),
        torch.cat(multi_snr_s2_te, dim=0).to(dev),
        torch.cat(multi_snr_y_te, dim=0).to(dev),
    )
    print(f"[Step C Multi-SNR] SNR MAE (dB): Set1={snr_probe_s1['mae']:.3f}, Set2={snr_probe_s2['mae']:.3f}")

    # -----------------------------------------------------------------------
    # Save CSV, JSON, Figures, and Markdown Report
    # -----------------------------------------------------------------------
    csv_path = OUT_DIR / "diagnostics_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "scenario", "snr_db", "method", "nmse_pbch_db", "bler"])
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = OUT_DIR / "diagnostics_summary.json"
    summary_payload = {
        "snr_list": SNR_LIST,
        "bler_evaluated_snr_max": BLER_SNR_MAX,
        "rows": all_rows,
        "step_c_probes": probe_rows,
        "step_c_multi_snr_mae_db": {
            "set1": round(snr_probe_s1["mae"], 4),
            "set2": round(snr_probe_s2["mae"], 4),
        },
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    plot_step_a_b(all_rows, OUT_DIR / "fig_stepA_B_headroom.png")
    plot_step_c(probe_rows, OUT_DIR / "fig_stepC_probe_identifiability.png")
    plot_step_d(all_rows, OUT_DIR / "fig_stepD_snr_sensitivity.png")

    # Write Markdown report
    _write_markdown_report(all_rows, probe_rows, snr_probe_s1["mae"], snr_probe_s2["mae"], OUT_DIR / "step1_diagnostics_report.md")
    print(f"\n[Done] All diagnostics saved to {OUT_DIR} ({time.perf_counter() - t_start:.1f}s)")


def _write_markdown_report(
    all_rows: list[dict[str, Any]],
    probe_rows: list[dict[str, Any]],
    snr_mae_s1: float,
    snr_mae_s2: float,
    out_path: Path,
) -> None:
    key_snrs = [-6.0, 0.0, 10.0, 20.0]
    lines: list[str] = [
        "# USRP n78 Step 1 Assumption Diagnostics Report",
        "",
        "- **Datasets**: `tdl_b_usrp_n78_step1` & `tdl_d_usrp_n78_step1` (Train 12k / Val 4k / Test 4k, CRN, stratified `v = PCI % 4`)",
        "- **Headline Metrics**: `PBCH-432 NMSE (dB)` across all 9 SNRs; `PBCH Polar SCL-8 BLER (CRC-24C)` for SNR ∈ `[-8, 5] dB` (10, 20 dB NMSE-only).",
        "",
    ]

    for sc in SCENARIOS:
        sc_title = "TDL-B (NLOS)" if "tdl_b" in sc else "TDL-D (LOS)"
        lines.append(f"## Steps A, B, D — {sc_title} (`{sc}`)")
        lines.append("")
        lines.append("| Step | Method | SNR @ 1% BLER (dB) | NMSE @ -6 dB | NMSE @ 0 dB | NMSE @ 10 dB | NMSE @ 20 dB |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")

        seen_methods: list[tuple[str, str]] = []
        for r in all_rows:
            if r["scenario"] == sc and (r["step"], r["method"]) not in seen_methods:
                seen_methods.append((r["step"], r["method"]))

        for step_tag, mname in seen_methods:
            sub = [r for r in all_rows if r["scenario"] == sc and r["method"] == mname]
            sub_by_snr = {r["snr_db"]: r for r in sub}
            snr_1pct = interpolate_snr_at_bler(
                SNR_LIST, [sub_by_snr[s]["bler"] for s in SNR_LIST], target=0.01
            )
            s1_str = f"{snr_1pct:.2f}" if snr_1pct is not None else "N/A"
            nmse_vals = [f"{sub_by_snr[s]['nmse_pbch_db']:.2f}" for s in key_snrs]
            lines.append(f"| {step_tag} | {mname} | {s1_str} | " + " | ".join(nmse_vals) + " |")
        lines.append("")

    lines.extend(
        [
            "## Step C — Single-Snapshot (144-RE) Phase-Invariant Feature Probes",
            "",
            f"- **Multi-SNR Ridge `snr_db` MAE**: Set 1 (Mag-only) = **{snr_mae_s1:.3f} dB**, Set 2 (Delay Spec + Rel Phase) = **{snr_mae_s2:.3f} dB**",
            "",
            "| SNR (dB) | Set 1 Profile Acc (%) | Set 2 Profile Acc (%) | Set 1 STO RMSE (samples) | Set 2 STO RMSE (samples) |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in probe_rows:
        lines.append(
            f"| {r['snr_db']:.1f} | {r['set1_profile_acc']*100:.2f} | {r['set2_profile_acc']*100:.2f} "
            f"| {r['set1_sto_rmse']:.4f} | {r['set2_sto_rmse']:.4f} |"
        )
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
