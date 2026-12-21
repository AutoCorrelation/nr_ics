"""Visualize 3GPP SSB grid layout and cached TDL-B/TDL-D ground-truth channel statistics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

from src.data.dataset import load_channel_cache, split_chronological
from src.standard.ssb import SSBGridSpec


def _build_ssb_grid_map(spec_full: SSBGridSpec) -> np.ndarray:
    """Return (240, 4) integer category map: 0=Guard, 1=PSS, 2=SSS, 3=PBCH Data, 4=PBCH DM-RS."""
    grid = np.zeros((240, 4), dtype=np.int32)
    # Sym 0: PSS 56..182
    grid[56:183, 0] = 1
    # Sym 2: SSS 56..182, Guard 48..55 and 183..191
    grid[56:183, 2] = 2
    # PBCH data flat indices (column-major k + 240 * m)
    for idx in spec_full.pbch_flat_indices.cpu().numpy():
        k = int(idx % 240)
        m = int(idx // 240)
        grid[k, m] = 3
    # PBCH DM-RS flat indices
    for idx in spec_full.pilot_flat_indices.cpu().numpy():
        k = int(idx % 240)
        m = int(idx // 240)
        grid[k, m] = 4
    return grid


def plot_ssb_grid_layout(out_path: Path) -> None:
    """Generate reports/figures/gt_ssb_grid_layout.png."""
    spec_full = SSBGridSpec(pci=0, grid_mode="full_ssb", device="cpu")
    grid = _build_ssb_grid_map(spec_full)

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d9d9d9", "#4c72b0", "#55a868", "#f0e442", "#d62728"])

    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1.0], height_ratios=[1.1, 1.0], wspace=0.28, hspace=0.35)

    # Main SSB 240x4 grid
    ax_main = fig.add_subplot(gs[:, 0])
    ax_main.imshow(grid, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    ax_main.set_xticks([0, 1, 2, 3])
    ax_main.set_xticklabels(["Sym 0\n(PSS)", "Sym 1\n(PBCH+DMRS)", "Sym 2\n(SSS+PBCH)", "Sym 3\n(PBCH+DMRS)"])
    ax_main.set_ylabel("Subcarrier Index k (0..239)")
    ax_main.set_title("3GPP TS 38.211 SSB Resource Grid (240 x 4 = 960 RE, PCI=0, v=0)")

    # Highlight Phase 1 target pbch_symbols (symbols 1..3 = 240x3 = 720 RE)
    rect = patches.Rectangle(
        (0.5, -0.5), 3.0, 240.0, linewidth=2.2, edgecolor="#1f77b4", facecolor="none", linestyle="--"
    )
    ax_main.add_patch(rect)
    ax_main.text(
        2.0, 243.5, "Phase 1 Target: pbch_symbols (240 x 3 = 720 RE)",
        ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1f77b4",
    )

    legend_handles = [
        patches.Patch(color="#4c72b0", label="PSS (127 RE)"),
        patches.Patch(color="#55a868", label="SSS (127 RE)"),
        patches.Patch(color="#d9d9d9", label="Guard (130 RE)"),
        patches.Patch(color="#f0e442", label="PBCH Data (432 RE)"),
        patches.Patch(color="#d62728", label="PBCH DM-RS (144 RE)"),
    ]
    ax_main.legend(handles=legend_handles, loc="upper left", fontsize=8, framealpha=0.92)

    # Zoomed inset of Sym 2 around SSS exclusion gap (k=36..203)
    ax_zoom = fig.add_subplot(gs[0, 1])
    ax_zoom.imshow(grid[36:204, 1:4], aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    ax_zoom.set_xticks([0, 1, 2])
    ax_zoom.set_xticklabels(["Sym 1", "Sym 2", "Sym 3"])
    yticks_rel = [0, 12, 20, 147, 156, 167]
    ax_zoom.set_yticks(yticks_rel)
    ax_zoom.set_yticklabels([str(36 + y) for y in yticks_rel])
    ax_zoom.set_ylabel("Subcarrier k")
    ax_zoom.set_title("Sym 2 SSS Exclusion Zoom (k=48..191, DM-RS: 60+24+60)")

    # QPSK DM-RS constellation
    ax_const = fig.add_subplot(gs[1, 1])
    dmrs = spec_full.dmrs_symbols.cpu().numpy()
    ax_const.scatter(dmrs.real, dmrs.imag, c="#d62728", s=45, alpha=0.85, edgecolors="k", linewidths=0.5)
    ax_const.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax_const.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    ax_const.set_xlim(-1.15, 1.15)
    ax_const.set_ylim(-1.15, 1.15)
    ax_const.set_aspect("equal")
    ax_const.set_xlabel("In-Phase (Re)")
    ax_const.set_ylabel("Quadrature (Im)")
    ax_const.set_title("144 QPSK PBCH DM-RS Symbols (Gold Seq, |x|=1)")
    ax_const.grid(True, linestyle=":", alpha=0.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _compute_empirical_pdp_and_tau_rms(H: torch.Tensor, scs_hz: float = 30e3, n_fft: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute zero-padded IFFT PDP (n_fft,) and per-frame RMS delay spread (ns)."""
    # H: (K, 240, M)
    K, N, M = H.shape
    # Windowed or rectangular IFFT along subcarrier axis
    H_f = H.permute(0, 2, 1).reshape(K * M, N)
    h_tau = torch.fft.ifft(H_f, n=n_fft, dim=-1)
    pdp_per_frame = (h_tau.abs() ** 2).reshape(K, M, n_fft).mean(dim=1)  # (K, n_fft)
    pdp_mean = pdp_per_frame.mean(dim=0).cpu().numpy()

    dt = 1.0 / (n_fft * scs_hz)
    taus_s = np.arange(n_fft, dtype=np.float64) * dt
    # Restrict delay window to causal half [0, n_fft//2) to exclude cyclic wrap-around leakage
    half = n_fft // 2
    taus_w = taus_s[:half]
    p_w = pdp_per_frame[:, :half].cpu().numpy()
    p_sum = np.maximum(p_w.sum(axis=1, keepdims=True), 1e-30)
    p_norm = p_w / p_sum
    tau_mean = (p_norm * taus_w[None, :]).sum(axis=1, keepdims=True)
    tau_rms_s = np.sqrt(((p_norm * ((taus_w[None, :] - tau_mean) ** 2)).sum(axis=1)))
    return taus_s[:half] * 1e9, pdp_mean[:half], tau_rms_s * 1e9


def plot_timeline_drift(
    H_b: torch.Tensor,
    H_d: torch.Tensor,
    out_path: Path,
) -> dict[str, Any]:
    """Generate reports/figures/gt_tdl_timeline_drift.png and return summary stats."""
    configs = [
        ("TDL-B (NLOS, 100ns base, 30 km/h base)", H_b, 100.0, 30.0),
        ("TDL-D (LOS, 100ns base, 120 km/h base)", H_d, 100.0, 120.0),
    ]
    n_chunks = 22
    chunk_size = 2000

    fig, axes = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
    stats: dict[str, Any] = {}

    for col, (title, H, ds_base_ns, spd_base_kmh) in enumerate(configs):
        chunk_idx = np.arange(n_chunks)
        frac = chunk_idx / (n_chunks - 1)
        local_ds = ds_base_ns * (0.6 + 1.0 * frac)
        local_spd = spd_base_kmh * (0.7 + 0.7 * frac)
        chunk_centers = chunk_idx * chunk_size + chunk_size / 2.0

        # Top row: scheduled drift
        ax0 = axes[0, col]
        ax0.axvspan(0, 36000, color="#1f77b4", alpha=0.08, label="Train (0..35,999)")
        ax0.axvspan(36000, 40000, color="#ff7f0e", alpha=0.12, label="Val (36,000..39,999)")
        ax0.axvspan(40000, 44000, color="#d62728", alpha=0.10, label="Test (40,000..43,999)")
        l1 = ax0.plot(chunk_centers, local_ds, "o-", color="#1f77b4", label="Scheduled DS (ns)")
        ax0.set_ylabel("Delay Spread (ns)", color="#1f77b4")
        ax0_r = ax0.twinx()
        l2 = ax0_r.plot(chunk_centers, local_spd, "s--", color="#d62728", label="Scheduled Speed (km/h)")
        ax0_r.set_ylabel("Speed (km/h)", color="#d62728")
        ax0.set_title(title)
        ax0.set_xlim(0, 44000)
        ax0.grid(True, linestyle=":", alpha=0.5)
        if col == 0:
            lines = l1 + l2
            labels = [x.get_label() for x in lines]
            ax0.legend(lines, labels, loc="upper left", fontsize=8)

        # Middle row: empirical chunk-averaged RMS DS and mean RE power
        _, _, tau_rms_ns = _compute_empirical_pdp_and_tau_rms(H)
        power_per_frame = (H.abs() ** 2).mean(dim=(1, 2)).cpu().numpy()
        emp_ds_chunks = [tau_rms_ns[i * chunk_size : (i + 1) * chunk_size].mean() for i in range(n_chunks)]
        emp_pwr_chunks = [power_per_frame[i * chunk_size : (i + 1) * chunk_size].mean() for i in range(n_chunks)]

        ax1 = axes[1, col]
        ax1.axvspan(0, 36000, color="#1f77b4", alpha=0.06)
        ax1.axvspan(36000, 40000, color="#ff7f0e", alpha=0.10)
        ax1.axvspan(40000, 44000, color="#d62728", alpha=0.08)
        p1 = ax1.plot(chunk_centers, emp_ds_chunks, "o-", color="#2ca02c", label="Empirical IFFT Tau_rms (ns)")
        ax1.set_ylabel("Empirical Tau_rms (ns)", color="#2ca02c")
        ax1_r = ax1.twinx()
        p2 = ax1_r.plot(chunk_centers, emp_pwr_chunks, "^:", color="#9467bd", label="Mean RE Power")
        ax1_r.set_ylabel("Mean RE Power", color="#9467bd")
        ax1_r.set_ylim(0.5, 1.5)
        ax1.set_xlim(0, 44000)
        ax1.grid(True, linestyle=":", alpha=0.5)
        if col == 0:
            lines1 = p1 + p2
            ax1.legend(lines1, [x.get_label() for x in lines1], loc="upper left", fontsize=8)

        # Bottom row: |H(k, frame, sym=1)| in dB (subsampled every 20 frames for crisp rendering)
        ax2 = axes[2, col]
        H_sub = H[::20, :, 1].abs().cpu().numpy().T  # (240, 2200)
        H_db = 20.0 * np.log10(np.maximum(H_sub, 1e-6))
        im = ax2.imshow(
            H_db,
            aspect="auto",
            origin="lower",
            extent=[0, 44000, 0, 239],
            cmap="viridis",
            vmin=-20.0,
            vmax=6.0,
        )
        ax2.axvline(36000, color="white", linestyle="--", linewidth=1.5)
        ax2.axvline(40000, color="red", linestyle="--", linewidth=1.5)
        ax2.set_xlabel("Chronological Frame Index (Train -> Val -> Test)")
        ax2.set_ylabel("Subcarrier k")
        ax2.set_title("|H(k, frame, sym=1)| (dB)")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

        key = "tdl_b" if col == 0 else "tdl_d"
        stats[key] = {
            "train_tau_rms_ns": float(tau_rms_ns[:36000].mean()),
            "test_tau_rms_ns": float(tau_rms_ns[40000:].mean()),
            "train_mean_power": float(power_per_frame[:36000].mean()),
            "test_mean_power": float(power_per_frame[40000:].mean()),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return stats


def _compute_empirical_corr(H: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Compute |R_f(dk)| for dk=0..120 and |R_t(dm)| for dm=0..2."""
    K, N, M = H.shape
    H_f = H.permute(0, 2, 1).reshape(K * M, N).to(torch.complex128)
    R_f = (H_f.T @ H_f.conj()) / float(K * M)
    R_f_norm = R_f.abs() / torch.clamp(R_f.diag().real.mean(), min=1e-30)
    rf_dk = np.array([float(R_f_norm.diagonal(offset=dk).mean().item()) for dk in range(121)])

    H_t = H.permute(0, 1, 2).reshape(K * N, M).to(torch.complex128)
    R_t = (H_t.T @ H_t.conj()) / float(K * N)
    R_t_norm = R_t.abs() / torch.clamp(R_t.diag().real.mean(), min=1e-30)
    rt_dm = np.array([float(R_t_norm.diagonal(offset=dm).mean().item()) for dm in range(M)])
    return rf_dk, rt_dm


def plot_covariance_and_pdp(
    H_b: torch.Tensor,
    H_d: torch.Tensor,
    out_path: Path,
) -> dict[str, Any]:
    """Generate reports/figures/gt_covariance_and_pdp.png and return correlation stats."""
    scs_hz = 30e3
    tau_max = 2.34e-6
    fd_nom = 50.0
    t_sym = 1.0 / ((scs_hz / 15e3) * 14.0 / 1e-3)

    dk = np.arange(121, dtype=np.float64)
    rf_nom = np.abs(np.sinc(dk * scs_hz * tau_max))
    dm = np.arange(3, dtype=np.float64)
    rt_nom = np.abs(np.array([torch.special.bessel_j0(torch.tensor(2.0 * math.pi * fd_nom * d * t_sym)).item() for d in dm]))

    fig, axes = plt.subplots(3, 2, figsize=(12.5, 10), constrained_layout=True)
    stats: dict[str, Any] = {}

    for col, (name, H) in enumerate([("TDL-B (NLOS)", H_b), ("TDL-D (LOS)", H_d)]):
        H_train = H[:36000]
        H_test = H[40000:44000]

        taus_ns, pdp_tr, _ = _compute_empirical_pdp_and_tau_rms(H_train)
        _, pdp_te, _ = _compute_empirical_pdp_and_tau_rms(H_test)
        pdp_tr_db = 10.0 * np.log10(np.maximum(pdp_tr / np.max(pdp_tr), 1e-8))
        pdp_te_db = 10.0 * np.log10(np.maximum(pdp_te / np.max(pdp_te), 1e-8))

        # Top row: PDP up to 3.5 us
        ax0 = axes[0, col]
        mask = taus_ns <= 3500.0
        ax0.plot(taus_ns[mask], pdp_tr_db[mask], label="Train (0..35,999)", linewidth=1.6)
        ax0.plot(taus_ns[mask], pdp_te_db[mask], "--", label="Test (40,000..43,999)", linewidth=1.6)
        ax0.axvline(tau_max * 1e9, color="#d62728", linestyle=":", linewidth=1.8, label="Nominal tau_max=2340 ns")
        ax0.set_xlabel("Excess Delay (ns)")
        ax0.set_ylabel("Normalized PDP (dB)")
        ax0.set_ylim(-50, 2)
        ax0.set_title(f"{name}: Empirical Delay Profile (IFFT)")
        ax0.grid(True, linestyle=":", alpha=0.5)
        ax0.legend(fontsize=8)

        rf_tr, rt_tr = _compute_empirical_corr(H_train)
        rf_te, rt_te = _compute_empirical_corr(H_test)

        # Middle row: |R_f(dk)|
        ax1 = axes[1, col]
        ax1.plot(dk, rf_tr, label="Train |R_f(dk)|", linewidth=1.8)
        ax1.plot(dk, rf_te, "--", label="Test |R_f(dk)|", linewidth=1.8)
        ax1.plot(dk, rf_nom, ":", color="#d62728", label="Nominal Uniform-PDP sinc", linewidth=1.8)
        ax1.set_xlabel("Subcarrier Separation dk")
        ax1.set_ylabel("|R_f(dk)|")
        ax1.set_ylim(0.0, 1.05)
        ax1.set_title(f"{name}: Frequency Autocorrelation")
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(fontsize=8)

        # Bottom row: |R_t(dm)|
        ax2 = axes[2, col]
        ax2.plot(dm, rt_tr, "o-", label="Train |R_t(dm)|", linewidth=1.8)
        ax2.plot(dm, rt_te, "s--", label="Test |R_t(dm)|", linewidth=1.8)
        ax2.plot(dm, rt_nom, "^:", color="#d62728", label="Nominal Jakes (fd=50 Hz)", linewidth=1.8)
        ax2.set_xticks([0, 1, 2])
        ax2.set_xlabel("Symbol Separation dm")
        ax2.set_ylabel("|R_t(dm)|")
        ax2.set_ylim(0.95, 1.002)
        ax2.set_title(f"{name}: Temporal Autocorrelation")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(fontsize=8)

        key = "tdl_b" if col == 0 else "tdl_d"
        stats[key] = {
            "train_rf_4": float(rf_tr[4]),
            "test_rf_4": float(rf_te[4]),
            "train_rf_24": float(rf_tr[24]),
            "test_rf_24": float(rf_te[24]),
            "train_rt_1": float(rt_tr[1]),
            "test_rt_1": float(rt_te[1]),
            "train_rt_2": float(rt_tr[2]),
            "test_rt_2": float(rt_te[2]),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return stats


def plot_sample_frames(H_b: torch.Tensor, H_d: torch.Tensor, out_path: Path) -> None:
    """Generate reports/figures/gt_sample_frames.png showing clean |H| and noisy r_p at 15 dB."""
    spec = SSBGridSpec(pci=0, grid_mode="pbch_symbols", device="cpu")
    gen = torch.Generator(device="cpu").manual_seed(42)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)
    for col, (name, H) in enumerate([("TDL-B (Test Frame #40,000)", H_b[40000:40001]), ("TDL-D (Test Frame #40,000)", H_d[40000:40001])]):
        _, r_p, _ = spec.transmit_pilots(H, snr_db=15.0, generator=gen)
        h_db = 20.0 * np.log10(np.maximum(H[0].abs().cpu().numpy(), 1e-6))

        ax0 = axes[0, col]
        im0 = ax0.imshow(h_db, aspect="auto", origin="lower", cmap="viridis", vmin=-20, vmax=6)
        # Overlay 144 DM-RS positions
        p_idx = spec.pilot_flat_indices.cpu().numpy()
        p_k = p_idx % 240
        p_m = p_idx // 240
        ax0.scatter(p_m, p_k, c="red", s=6, alpha=0.7, label="144 DM-RS REs")
        ax0.set_xticks([0, 1, 2])
        ax0.set_xticklabels(["Sym 1", "Sym 2", "Sym 3"])
        ax0.set_ylabel("Subcarrier k")
        ax0.set_title(f"{name}: Clean |H[k, m]| (dB)")
        ax0.legend(loc="upper right", fontsize=8)
        fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)

        ax1 = axes[1, col]
        h_p_clean = H[0].transpose(0, 1).reshape(-1)[spec.pilot_flat_indices].abs().cpu().numpy()
        r_p_abs = r_p[0].abs().cpu().numpy()
        ax1.plot(np.arange(144), 20.0 * np.log10(np.maximum(h_p_clean, 1e-6)), label="Clean |h_p| (dB)", linewidth=1.6)
        ax1.plot(np.arange(144), 20.0 * np.log10(np.maximum(r_p_abs, 1e-6)), "--", alpha=0.8, label="Noisy |r_p| @ 15 dB", linewidth=1.2)
        ax1.set_xlabel("Pilot Index l (0..143)")
        ax1.set_ylabel("Magnitude (dB)")
        ax1.set_title(f"{name}: Clean vs Noisy De-rotated Pilots (15 dB)")
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    data_b = load_channel_cache("data/processed/tdl_b_pbch_symbols_44000.pt")
    data_d = load_channel_cache("data/processed/tdl_d_pbch_symbols_44000.pt")
    split_b = split_chronological(data_b, 36000, 4000, 4000)
    split_d = split_chronological(data_d, 36000, 4000, 4000)

    H_b = torch.cat([split_b.train["H"], split_b.val["H"], split_b.test["H"]], dim=0)
    H_d = torch.cat([split_d.train["H"], split_d.val["H"], split_d.test["H"]], dim=0)

    fig_dir = Path("reports/figures")
    p1 = fig_dir / "gt_ssb_grid_layout.png"
    p2 = fig_dir / "gt_tdl_timeline_drift.png"
    p3 = fig_dir / "gt_covariance_and_pdp.png"
    p4 = fig_dir / "gt_sample_frames.png"

    plot_ssb_grid_layout(p1)
    drift_stats = plot_timeline_drift(H_b, H_d, p2)
    corr_stats = plot_covariance_and_pdp(H_b, H_d, p3)
    plot_sample_frames(H_b, H_d, p4)

    for name in ("tdl_b", "tdl_d"):
        ds = drift_stats[name]
        cs = corr_stats[name]
        print(
            f"[{name.upper()}] "
            f"tau_rms_ns(train={ds['train_tau_rms_ns']:.2f}, test={ds['test_tau_rms_ns']:.2f}), "
            f"mean_power(train={ds['train_mean_power']:.4f}, test={ds['test_mean_power']:.4f}), "
            f"|R_f(4)|(train={cs['train_rf_4']:.4f}, test={cs['test_rf_4']:.4f}), "
            f"|R_f(24)|(train={cs['train_rf_24']:.4f}, test={cs['test_rf_24']:.4f}), "
            f"|R_t(1)|(train={cs['train_rt_1']:.6f}, test={cs['test_rt_1']:.6f}), "
            f"|R_t(2)|(train={cs['train_rt_2']:.6f}, test={cs['test_rt_2']:.6f})"
        )


if __name__ == "__main__":
    main()
