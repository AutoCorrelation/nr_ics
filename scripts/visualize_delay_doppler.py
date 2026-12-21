"""Visualize PBCH DM-RS ground-truth and estimated channels in the Delay-Doppler domain.

Transform (following user specification):
    # H_tf: complex channel tensor, shape = (Batch, N_symbols, M_subcarriers)
    H_dd = torch.fft.ifft(torch.fft.fft(H_tf, dim=1), dim=2)
    H_dd_shifted = torch.fft.fftshift(H_dd, dim=1)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.baselines.estimators import (
    LSChannelEstimator,
    OAIFilt8FIREstimator,
    PluginLMMSE2DEstimator,
)
from src.data.dataset import load_channel_cache, split_chronological
from src.standard.ssb import SSBGridSpec


def flat_to_tf(h_flat: torch.Tensor, n_subcarriers: int, n_symbols: int) -> torch.Tensor:
    """Convert column-major flat channel (B, N*M) [k + N*m] -> (B, M, N) = (Batch, N_symbols, M_subcarriers)."""
    # Reshape (B, M, N) directly since flat index is k + N * m
    return h_flat.reshape(h_flat.shape[0], n_symbols, n_subcarriers)


def tf_to_delay_doppler(H_tf: torch.Tensor, shift_doppler: bool = True) -> torch.Tensor:
    """Transform Time-Frequency channel (B, N_symbols, M_subcarriers) to Delay-Doppler domain."""
    # 1. Symbol axis (dim=1) FFT -> Doppler domain
    # 2. Subcarrier axis (dim=2) IFFT -> Delay domain
    H_dd = torch.fft.ifft(torch.fft.fft(H_tf, dim=1), dim=2)
    if shift_doppler:
        H_dd = torch.fft.fftshift(H_dd, dim=1)
    return H_dd


def _to_db(x: np.ndarray, floor_db: float = -40.0) -> np.ndarray:
    mag = np.maximum(np.abs(x), 10.0 ** (floor_db / 20.0))
    return 20.0 * np.log10(mag)


def _ls_2d_linear_interp(h_ls_1d: torch.Tensor, spec: SSBGridSpec) -> torch.Tensor:
    """2D linear interpolation: start from 1D per-symbol freq interp, then time-interpolate
    subcarriers that fall in a symbol's pilot-free gap (e.g. Sym 2 central SSS region)
    using neighboring symbols."""
    B = h_ls_1d.shape[0]
    N = spec.n_subcarriers
    M = spec.n_symbols
    H = flat_to_tf(h_ls_1d, N, M).clone()  # (B, M, N)

    # Identify pilot-free interior gap on each symbol and interpolate along symbol axis
    for m in range(M):
        p_k = spec.pilot_subcarriers_per_symbol[m].tolist()
        if len(p_k) == 0:
            continue
        # Subcarriers where neighboring pilots in this symbol are far apart (e.g. Sym 2 SSS gap)
        gaps: list[tuple[int, int]] = []
        for i in range(len(p_k) - 1):
            if p_k[i + 1] - p_k[i] > 8:  # standard DM-RS spacing is 4; >8 indicates SSS gap
                gaps.append((p_k[i] + 1, p_k[i + 1]))
        if not gaps:
            continue
        if 0 < m < M - 1:
            for k_start, k_end in gaps:
                H[:, m, k_start:k_end] = 0.5 * (H[:, m - 1, k_start:k_end] + H[:, m + 1, k_start:k_end])
    return H.reshape(B, M * N)


def _ls_1d_with_sss(
    h_ls_1d: torch.Tensor,
    H_gt_tf: torch.Tensor,
    spec: SSBGridSpec,
    snr_db: float,
    seed: int,
) -> torch.Tensor:
    """1D per-symbol linear frequency interp, augmented with noisy SSS pilots (k=56..182)
    on Sym 2 (relative symbol m=1 in pbch_symbols, or m=2 in full_ssb)."""
    B = h_ls_1d.shape[0]
    N = spec.n_subcarriers
    M = spec.n_symbols
    H = flat_to_tf(h_ls_1d, N, M).clone()  # (B, M, N)

    sss_sym = 1 if M == 3 else 2
    sss_start, sss_end = 56, 183  # 127 REs (TS 38.211)

    # Noisy de-rotated SSS observations at the same SNR
    h_sss = H_gt_tf[:, sss_sym, sss_start:sss_end]
    r_sss = _add_pilot_noise(h_sss, snr_db=snr_db, seed=seed + 1000)
    H[:, sss_sym, sss_start:sss_end] = r_sss

    # Fill the narrow 8-RE guard bands between DM-RS and SSS (48..55 and 183..191) via linear interp
    p_k = spec.pilot_subcarriers_per_symbol[sss_sym].tolist()
    left_dmrs = [k for k in p_k if k < sss_start]
    right_dmrs = [k for k in p_k if k >= sss_end]
    if left_dmrs:
        k0, k1 = left_dmrs[-1], sss_start
        for k in range(k0 + 1, k1):
            a = float(k - k0) / float(k1 - k0)
            H[:, sss_sym, k] = (1.0 - a) * H[:, sss_sym, k0] + a * H[:, sss_sym, k1]
    if right_dmrs:
        k0, k1 = sss_end - 1, right_dmrs[0]
        for k in range(k0 + 1, k1):
            a = float(k - k0) / float(k1 - k0)
            H[:, sss_sym, k] = (1.0 - a) * H[:, sss_sym, k0] + a * H[:, sss_sym, k1]

    return H.reshape(B, M * N)


def _ls_2d_with_sss(
    h_ls_1d: torch.Tensor,
    H_gt_tf: torch.Tensor,
    spec: SSBGridSpec,
    snr_db: float,
    seed: int,
) -> torch.Tensor:
    """2D weighted average using noisy SSS pilots (k=56..182) on Sym 2 together with
    neighboring Sym 1 and Sym 3 1D-interpolated estimates: (h_sym1 + r_sss + h_sym3) / 3."""
    B = h_ls_1d.shape[0]
    N = spec.n_subcarriers
    M = spec.n_symbols
    H = flat_to_tf(h_ls_1d, N, M).clone()  # (B, M, N)

    sss_sym = 1 if M == 3 else 2
    sss_start, sss_end = 56, 183  # 127 REs (TS 38.211)

    h_sss = H_gt_tf[:, sss_sym, sss_start:sss_end]
    r_sss = _add_pilot_noise(h_sss, snr_db=snr_db, seed=seed + 1000)

    if 0 < sss_sym < M - 1:
        H[:, sss_sym, sss_start:sss_end] = (
            H[:, sss_sym - 1, sss_start:sss_end]
            + r_sss
            + H[:, sss_sym + 1, sss_start:sss_end]
        ) / 3.0
    else:
        H[:, sss_sym, sss_start:sss_end] = r_sss

    # Fill the narrow guard bands (48..55 and 183..191) via linear interp between DM-RS and SSS
    p_k = spec.pilot_subcarriers_per_symbol[sss_sym].tolist()
    left_dmrs = [k for k in p_k if k < sss_start]
    right_dmrs = [k for k in p_k if k >= sss_end]
    if left_dmrs:
        k0, k1 = left_dmrs[-1], sss_start
        for k in range(k0 + 1, k1):
            a = float(k - k0) / float(k1 - k0)
            H[:, sss_sym, k] = (1.0 - a) * H[:, sss_sym, k0] + a * H[:, sss_sym, k1]
    if right_dmrs:
        k0, k1 = sss_end - 1, right_dmrs[0]
        for k in range(k0 + 1, k1):
            a = float(k - k0) / float(k1 - k0)
            H[:, sss_sym, k] = (1.0 - a) * H[:, sss_sym, k0] + a * H[:, sss_sym, k1]

    return H.reshape(B, M * N)


def _time_avg_3sym(h_freq_1d: torch.Tensor, spec: SSBGridSpec) -> torch.Tensor:
    """Separable 2D-LS time-axis LPF: 3-symbol average on DM-RS-bearing edges (k<48, k>=192),
    and 2-symbol average (sym1, sym3) across the Sym 2 central SSS exclusion region."""
    B = h_freq_1d.shape[0]
    N = spec.n_subcarriers
    M = spec.n_symbols
    H = flat_to_tf(h_freq_1d, N, M)  # (B, M, N)
    H_out = H.clone()

    if M == 3:
        # Edges where all 3 PBCH symbols have DM-RS
        edge_avg = (H[:, 0, :] + H[:, 1, :] + H[:, 2, :]) / 3.0
        gap_avg = 0.5 * (H[:, 0, :] + H[:, 2, :])
        mask_edge = torch.zeros(N, dtype=torch.bool)
        mask_edge[:48] = True
        mask_edge[192:] = True
        for m in range(3):
            H_out[:, m, mask_edge] = edge_avg[:, mask_edge]
            H_out[:, m, ~mask_edge] = gap_avg[:, ~mask_edge]
    return H_out.reshape(B, M * N)


def _add_pilot_noise(h_p: torch.Tensor, snr_db: float, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=h_p.device)
    gen.manual_seed(seed)
    sigma2 = 10.0 ** (-snr_db / 10.0)
    std = (sigma2 / 2.0) ** 0.5
    noise_r = torch.randn(h_p.shape, generator=gen, device=h_p.device, dtype=torch.float32)
    noise_i = torch.randn(h_p.shape, generator=gen, device=h_p.device, dtype=torch.float32)
    return h_p + std * torch.complex(noise_r, noise_i)


def plot_delay_doppler_comparison(
    data_path: Path,
    checkpoint_path: Path | None,
    out_path: Path,
    snr_db: float = 10.0,
    sample_idx: int = 0,
    grid_mode: str = "pbch_symbols",
    pci: int = 0,
    seed: int = 42,
    max_delay_bins: int = 48,
) -> Path:
    """Generate 2D Delay-Doppler comparison figure (GT vs LS vs 2D-LMMSE vs A-MMSE)."""
    cache = load_channel_cache(data_path, map_location="cpu")
    splits = split_chronological(cache, num_train=36000, num_val=4000, num_test=4000)
    train_h = splits.train["H"]
    test_h = splits.test["H"]
    # Flatten (B, N, M) -> (B, N*M) in column-major order (k + N*m) if 3D
    if train_h.ndim == 3:
        B_tr, N_h, M_h = train_h.shape
        train_h = train_h.permute(0, 2, 1).reshape(B_tr, N_h * M_h)
    if test_h.ndim == 3:
        B_te, N_h, M_h = test_h.shape
        test_h = test_h.permute(0, 2, 1).reshape(B_te, N_h * M_h)

    spec = SSBGridSpec(pci=pci, grid_mode=grid_mode, device="cpu")
    N = spec.n_subcarriers  # 240
    M = spec.n_symbols      # 3 or 4

    # De-rotated noisy pilots on test split
    h_test_p = test_h[:, spec.pilot_flat_indices]
    r_test_p = _add_pilot_noise(h_test_p, snr_db=snr_db, seed=seed)

    # Estimators
    H_gt_tf = flat_to_tf(test_h, N, M)
    ls_est = LSChannelEstimator(spec)
    h_ls = ls_est.estimate(r_test_p)
    h_ls_tavg = _time_avg_3sym(h_ls, spec)

    oai_est = OAIFilt8FIREstimator(spec)
    h_oai = oai_est.estimate(r_test_p)
    h_oai_tavg = _time_avg_3sym(h_oai, spec)

    lmmse_est = PluginLMMSE2DEstimator().fit(train_h, spec.pilot_flat_indices)
    sigma2 = 10.0 ** (-snr_db / 10.0)
    h_lmmse = lmmse_est.estimate(r_test_p, sigma2=sigma2)

    estimates: list[tuple[str, torch.Tensor]] = [
        ("Ground Truth", test_h),
        ("LS (1D Interp)", h_ls),
        ("LS (1D+3sym avg)", h_ls_tavg),
        ("OAI filt8", h_oai),
        ("OAI filt8+3sym", h_oai_tavg),
        ("2D-LMMSE (Plug-in)", h_lmmse),
    ]

    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "W_ammse" in ckpt:
            W_ammse = ckpt["W_ammse"].to(torch.complex64)
            h_ammse = (W_ammse @ r_test_p.T).T
            estimates.append(("A-MMSE", h_ammse))

    # Convert to Delay-Doppler domain
    H_gt_tf = flat_to_tf(test_h, N, M)
    H_gt_dd = tf_to_delay_doppler(H_gt_tf, shift_doppler=True)

    dd_maps: dict[str, torch.Tensor] = {}
    for name, h_flat in estimates:
        dd_maps[name] = tf_to_delay_doppler(flat_to_tf(h_flat, N, M), shift_doppler=True)

    # Plotting
    n_cols = len(estimates)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.2 * n_cols, 7.0), constrained_layout=True)
    if n_cols == 1:
        axes = axes[:, None]

    # Zoom delay axis [0, max_delay_bins) for readability
    delay_end = min(max_delay_bins, N)
    doppler_ticks = np.arange(M)
    doppler_labels = [str(i - M // 2) for i in range(M)]

    vmin_mag, vmax_mag = -35.0, 0.0
    vmin_err, vmax_err = -40.0, -5.0

    # Row 0: Single sample |H_dd| (dB)
    for c, (name, _) in enumerate(estimates):
        ax = axes[0, c]
        mat = dd_maps[name][sample_idx, :, :delay_end].numpy()
        im = ax.imshow(
            _to_db(mat, floor_db=vmin_mag),
            aspect="auto",
            origin="lower",
            cmap="viridis",
            vmin=vmin_mag,
            vmax=vmax_mag,
            interpolation="nearest",
        )
        ax.set_yticks(doppler_ticks)
        ax.set_yticklabels(doppler_labels)
        ax.set_xlabel("Delay bin (IFFT of subcarrier)")
        if c == 0:
            ax.set_ylabel("Doppler bin (FFTshift of symbol)")
        ax.set_title(f"{name}\n|H_dd| (dB), sample #{sample_idx}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Row 1: Error |H_dd - Ĥ_dd| (dB) averaged over test batch (col 0 shows GT mean power)
    for c, (name, _) in enumerate(estimates):
        ax = axes[1, c]
        if c == 0:
            mean_pwr = (H_gt_dd.abs() ** 2).mean(dim=0)[:, :delay_end].sqrt().numpy()
            im = ax.imshow(
                _to_db(mean_pwr, floor_db=vmin_mag),
                aspect="auto",
                origin="lower",
                cmap="magma",
                vmin=vmin_mag,
                vmax=vmax_mag,
                interpolation="nearest",
            )
            ax.set_title("Mean GT RMS |H_dd| (dB)\n(over test split)")
        else:
            err_rms = ((H_gt_dd - dd_maps[name]).abs() ** 2).mean(dim=0)[:, :delay_end].sqrt().numpy()
            im = ax.imshow(
                _to_db(err_rms, floor_db=vmin_err),
                aspect="auto",
                origin="lower",
                cmap="inferno",
                vmin=vmin_err,
                vmax=vmax_err,
                interpolation="nearest",
            )
            nmse_db = 10.0 * np.log10(
                float(((H_gt_dd - dd_maps[name]).abs() ** 2).sum() / (H_gt_dd.abs() ** 2).sum())
            )
            h_est_flat = estimates[c][1]
            pbch_idx = spec.pbch_flat_indices
            pbch_nmse_db = 10.0 * np.log10(
                float(
                    ((test_h[:, pbch_idx] - h_est_flat[:, pbch_idx]).abs() ** 2).sum()
                    / (test_h[:, pbch_idx].abs() ** 2).sum()
                )
            )
            print(f"  {name:20s} Grid-720 NMSE = {nmse_db:.2f} dB | PBCH-432 NMSE = {pbch_nmse_db:.2f} dB")
            ax.set_title(f"{name} RMS Error (dB)\nGrid={nmse_db:.2f} dB | PBCH={pbch_nmse_db:.2f} dB")
        ax.set_yticks(doppler_ticks)
        ax.set_yticklabels(doppler_labels)
        ax.set_xlabel("Delay bin (IFFT of subcarrier)")
        if c == 0:
            ax.set_ylabel("Doppler bin (FFTshift of symbol)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"PBCH DM-RS Delay-Doppler Domain Visualization ({data_path.stem}, SNR={snr_db:.0f} dB, grid={grid_mode})",
        fontsize=12,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize channels in the Delay-Doppler domain.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/tdl_d_pbch_symbols_44000.pt"),
        help="Path to cached channel .pt file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/ammse_tdl_d_snr10_mse.pt"),
        help="Optional A-MMSE checkpoint containing W_ammse.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/figures/delay_doppler_tdl_d_snr10.png"),
        help="Output PNG path.",
    )
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument("--grid-mode", type=str, default="pbch_symbols")
    parser.add_argument("--pci", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-delay-bins", type=int, default=48)
    args = parser.parse_args()

    out = plot_delay_doppler_comparison(
        data_path=args.data,
        checkpoint_path=args.checkpoint,
        out_path=args.out,
        snr_db=args.snr_db,
        sample_idx=args.sample_idx,
        grid_mode=args.grid_mode,
        pci=args.pci,
        seed=args.seed,
        max_delay_bins=args.max_delay_bins,
    )
    print(f"Saved Delay-Doppler visualization to {out}")


if __name__ == "__main__":
    main()
