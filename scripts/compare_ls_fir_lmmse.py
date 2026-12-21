"""Standalone comparison of LS Linear / Q14 Fixed-Weight FIR / 1D-LMMSE / 2D-LMMSE.

Designed for rapid verification of fixed-weight (Q14) interpolation/FIR ideas on clean,
multi-trajectory fixed-delay-spread 3GPP TDL channels (TDL-B and TDL-D).
No A-MMSE or Oracle LMMSE estimators are included.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sionna.phy
import torch
from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
from sionna.phy.channel.tr38901 import TDL

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.estimators import (
    NominalMismatchedLMMSE2DEstimator,
    PluginLMMSE1DEstimator,
    PluginLMMSE2DEstimator,
)
from src.eval.metrics import evaluate_predictions
from src.standard.ssb import SSBGridSpec, vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything

# ---------------------------------------------------------------------------
# User-editable OAI-style filt8 coefficient table (easy to tweak & re-run)
# ---------------------------------------------------------------------------
# Q14 fixed-point unit scale: 1.0 == 16384, 0.75 == 12288, 0.5 == 8192, 0.25 == 4096
Q14_SCALE = 16384

USER_FILT8_COEFFS: Dict[str, List[float]] = {
    "filt8_l0":  [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # left interpolation
    "filt8_m0":  [0.0, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0],   # middle triangular/linear
    "filt8_r0":  [0.0, 0.5, 1.0, 1.5, 0.0, 0.0, 0.0, 0.0],   # right extrapolation
    "filt8_mm0": [0.0, 0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 0.0],   # shifted middle
    "filt8_mr0": [0.0, 0.0, 0.0, 0.5, 1.0, 0.5, 0.0, -0.5],  # shifted right-extrap complement
}


def quantize_q14(w: torch.Tensor) -> torch.Tensor:
    """Quantize floating-point FIR weights to Q14 fixed-point (1/16384 step)."""
    return torch.round(w * Q14_SCALE) / float(Q14_SCALE)


def generate_multitraj_fixed_ds_tdl(
    tdl_model: str,
    num_trajectories: int,
    frames_per_traj: int,
    delay_spread_s: float,
    speed_kmh: float,
    carrier_frequency_hz: float = 3.5e9,
    scs_hz: float = 30e3,
    grid_mode: str = "pbch_symbols",
    batch_size: int = 200,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate independent multi-trajectory fixed-DS 3GPP TDL SSB channels.

    Returns:
        H: (num_trajectories * frames_per_traj, 240, M) complex64 tensor on CPU.
        traj_id: (num_trajectories * frames_per_traj,) long tensor for zero-leakage split.
    """
    seed_everything(seed)
    sionna.phy.config.seed = int(seed)
    dev = configure_sionna_device(device, precision="single")

    n_subcarriers = 240
    n_ssb_symbols = 4
    speed_mps = speed_kmh * (1000.0 / 3600.0)
    symbol_rate_hz = (scs_hz / 15e3) * 14.0 / 1e-3  # 28000 Hz at 30 kHz SCS

    freqs = subcarrier_frequencies(n_subcarriers, scs_hz, precision="single", device=dev)
    tdl = TDL(
        model=tdl_model,
        delay_spread=delay_spread_s,
        carrier_frequency=carrier_frequency_hz,
        min_speed=speed_mps,
        max_speed=speed_mps,
        num_rx_ant=1,
        num_tx_ant=1,
        precision="single",
        device=dev,
    )

    h_chunks: List[torch.Tensor] = []
    traj_chunks: List[torch.Tensor] = []
    num_time_steps = frames_per_traj * n_ssb_symbols

    with torch.no_grad():
        done = 0
        while done < num_trajectories:
            bs = min(batch_size, num_trajectories - done)
            a, tau = tdl(
                batch_size=bs,
                num_time_steps=num_time_steps,
                sampling_frequency=symbol_rate_hz,
            )
            # [bs, 1, 1, 1, 1, frames*4, 240] -> [bs * frames, 240, 4]
            h_f = cir_to_ofdm_channel(freqs, a, tau, normalize=True)
            h_f = h_f.reshape(bs * frames_per_traj, n_ssb_symbols, n_subcarriers)
            h_f = h_f.transpose(1, 2).contiguous()
            if grid_mode == "pbch_symbols":
                h_f = h_f[:, :, 1:4].contiguous()

            t_ids = torch.arange(done, done + bs, dtype=torch.long).repeat_interleave(frames_per_traj)
            h_chunks.append(h_f.cpu())
            traj_chunks.append(t_ids)
            done += bs

    H = torch.cat(h_chunks, dim=0).to(torch.complex64)
    traj_id = torch.cat(traj_chunks, dim=0)

    # Normalize global mean per-RE power to 1.0
    mean_power = torch.mean(H.real.to(torch.float64) ** 2 + H.imag.to(torch.float64) ** 2)
    if mean_power > 0.0:
        H = (H / math.sqrt(float(mean_power))).to(torch.complex64)
    return H, traj_id


def build_comb4_linear_matrix(
    spec: SSBGridSpec,
    use_q14: bool = False,
    boundary_mode: str = "hold",
) -> torch.Tensor:
    """Build exact comb-4 fixed-weight linear interpolation matrix W in C^{NM x L}.

    Between adjacent DM-RS subcarriers k0 and k1 = k0 + 4:
        k0 + 0: 1.00 * h[k0]                      (Q14: 16384)
        k0 + 1: 0.75 * h[k0] + 0.25 * h[k1]       (Q14: 12288,  4096)
        k0 + 2: 0.50 * h[k0] + 0.50 * h[k1]       (Q14:  8192,  8192)
        k0 + 3: 0.25 * h[k0] + 0.75 * h[k1]       (Q14:  4096, 12288)
    At boundaries (k < p_k[0] or k > p_k[-1]):
        - "hold": copy nearest pilot
        - "extrap": linear extrapolation from nearest two pilots in the same segment
    For Symbol 2 SSS gap (k=48..191), interpolates linearly across the gap between
    k_left <= 47 and k_right >= 192.
    """
    N = spec.n_subcarriers
    M = spec.n_symbols
    L = spec.num_pilots
    W = torch.zeros((N * M, L), dtype=torch.float32)

    col_offset = 0
    for m_rel, p_k_tensor in enumerate(spec.pilot_subcarriers_per_symbol):
        p_k = p_k_tensor.tolist()
        L_m = len(p_k)
        if L_m == 0:
            continue
        p_cols = list(range(col_offset, col_offset + L_m))
        for k in range(N):
            row = k + N * m_rel
            if k < p_k[0]:
                if boundary_mode == "extrap" and L_m >= 2:
                    k0, k1 = p_k[0], p_k[1]
                    alpha = float(k - k0) / float(k1 - k0)  # negative
                    W[row, p_cols[0]] = 1.0 - alpha
                    W[row, p_cols[1]] = alpha
                else:
                    W[row, p_cols[0]] = 1.0
            elif k > p_k[-1]:
                if boundary_mode == "extrap" and L_m >= 2:
                    k0, k1 = p_k[-2], p_k[-1]
                    alpha = float(k - k0) / float(k1 - k0)  # > 1
                    W[row, p_cols[-2]] = 1.0 - alpha
                    W[row, p_cols[-1]] = alpha
                else:
                    W[row, p_cols[-1]] = 1.0
            else:
                for i in range(L_m - 1):
                    k0, k1 = p_k[i], p_k[i + 1]
                    if k0 <= k <= k1:
                        if k == k0:
                            W[row, p_cols[i]] = 1.0
                        elif k == k1:
                            W[row, p_cols[i + 1]] = 1.0
                        else:
                            alpha = float(k - k0) / float(k1 - k0)
                            W[row, p_cols[i]] = 1.0 - alpha
                            W[row, p_cols[i + 1]] = alpha
                        break
        col_offset += L_m

    if use_q14:
        W = quantize_q14(W)
    return W.to(dtype=torch.complex64, device=spec.device)


def build_user_filt8_matrix(
    spec: SSBGridSpec,
    coeffs: Dict[str, List[float]] | None = None,
    use_q14: bool = True,
) -> torch.Tensor:
    """Build fixed-weight FIR matrix W in C^{NM x L} from user's filt8 coefficient table.

    Applies the 8-RE FIR kernels per contiguous DM-RS segment (Sym 1: 60 pilots,
    Sym 2 lower: 12 pilots, Sym 2 upper: 12 pilots, Sym 3: 60 pilots) using the
    exact weight pattern specified in USER_FILT8_COEFFS:
      - filt8_l0:  left edge pilot (anchored at index 0 -> [1.0, 0.5, ...])
      - filt8_m0:  interior pilot (anchored at index 2 -> [0, 0.5, 1.0, 0.5, ...])
      - filt8_r0:  right edge pilot (anchored at index 2 -> [0, 0.5, 1.0, 1.5, ...])
      - filt8_mm0: interior complement (shifted by +2)
      - filt8_mr0: right-edge-1 complement (anchored at index 4 -> [..., 0.5, 1.0, 0.5, 0, -0.5])

    Note: Because the supplied filt8 taps use step 0.5 (comb-2 spacing, 2 REs between
    pilots), each pilot's 0.5-weighted taps are placed at half-interval (+/-2 REs) and
    pilot-center (+/-0 REs) while intermediate odd-offset REs are linearly filled from
    the accumulated even-offset grid (or normalized by row sum when non-zero).
    Modify USER_FILT8_COEFFS at the top of this file to test alternative FIR designs.
    """
    table = USER_FILT8_COEFFS if coeffs is None else coeffs
    f_l0 = torch.tensor(table["filt8_l0"], dtype=torch.float32)
    f_m0 = torch.tensor(table["filt8_m0"], dtype=torch.float32)
    f_r0 = torch.tensor(table["filt8_r0"], dtype=torch.float32)
    f_mm0 = torch.tensor(table["filt8_mm0"], dtype=torch.float32)
    f_mr0 = torch.tensor(table["filt8_mr0"], dtype=torch.float32)

    if use_q14:
        f_l0 = quantize_q14(f_l0)
        f_m0 = quantize_q14(f_m0)
        f_r0 = quantize_q14(f_r0)
        f_mm0 = quantize_q14(f_mm0)
        f_mr0 = quantize_q14(f_mr0)

    N = spec.n_subcarriers
    M = spec.n_symbols
    L = spec.num_pilots
    W = torch.zeros((N * M, L), dtype=torch.float32)

    def _split_contiguous_segments(p_k: List[int]) -> List[List[int]]:
        """Split a symbol's pilot positions into contiguous comb-4 segments."""
        segs: List[List[int]] = []
        cur = [0]
        for idx in range(1, len(p_k)):
            if p_k[idx] - p_k[idx - 1] <= 4:
                cur.append(idx)
            else:
                segs.append(cur)
                cur = [idx]
        segs.append(cur)
        return segs

    col_offset = 0
    for m_rel, p_k_tensor in enumerate(spec.pilot_subcarriers_per_symbol):
        p_k = p_k_tensor.tolist()
        L_m = len(p_k)
        if L_m == 0:
            continue
        segs = _split_contiguous_segments(p_k)
        row_base = N * m_rel

        for seg in segs:
            seg_len = len(seg)
            # Segment covers subcarriers [seg_lo, seg_hi]
            k_first = p_k[seg[0]]
            k_last = p_k[seg[-1]]
            seg_lo = 0 if k_first < 4 else k_first - (k_first % 4)
            seg_hi = N - 1 if k_last >= N - 4 else k_last + (3 - (k_last % 4))

            # Build half-stride (2-RE) accumulator grid for comb-2 filt8 kernels
            W_seg = torch.zeros((N, L), dtype=torch.float32)

            for s_i, local_idx in enumerate(seg):
                col = col_offset + local_idx
                k_p = p_k[local_idx]
                if s_i == 0:
                    kern = f_l0
                    anchor = 0  # index 0 is 1.0
                elif s_i == seg_len - 1:
                    kern = f_r0
                    anchor = 2  # index 2 is 1.0, index 3 is 1.5
                elif s_i == seg_len - 2:
                    kern = f_mr0
                    anchor = 4  # index 4 is 1.0, index 7 is -0.5
                elif s_i % 2 == 0:
                    kern = f_mm0
                    anchor = 4  # index 4 is 1.0
                else:
                    kern = f_m0
                    anchor = 2  # index 2 is 1.0

                for t_idx in range(len(kern)):
                    val = float(kern[t_idx].item())
                    if val == 0.0:
                        continue
                    # Map kernel index step of 1 -> 2 REs (half of comb-4 spacing)
                    k_target = k_p + (t_idx - anchor) * 2
                    if seg_lo <= k_target <= seg_hi:
                        W_seg[k_target, col] += val

            # Normalize populated even-offset rows? No — preserve exact weights for interior
            # midpoints (0.5 + 0.5 = 1.0), and linearly fill odd offsets + boundary REs.
            populated = [k for k in range(seg_lo, seg_hi + 1) if W_seg[k].abs().sum().item() > 0.0]
            for k in range(seg_lo, seg_hi + 1):
                if W_seg[k].abs().sum().item() > 0.0:
                    continue
                if k < populated[0]:
                    W_seg[k] = W_seg[populated[0]]
                elif k > populated[-1]:
                    W_seg[k] = W_seg[populated[-1]]
                else:
                    for j in range(len(populated) - 1):
                        a, b = populated[j], populated[j + 1]
                        if a < k < b:
                            alpha = float(k - a) / float(b - a)
                            W_seg[k] = (1.0 - alpha) * W_seg[a] + alpha * W_seg[b]
                            break

            W[row_base + seg_lo : row_base + seg_hi + 1] = W_seg[seg_lo : seg_hi + 1]

        # Fill SSS gap (k=48..191) on Symbol 2 linearly between k=47 and k=192
        if len(segs) == 2:
            k_l = p_k[segs[0][-1]]
            k_r = p_k[segs[1][0]]
            for k in range(48, 192):
                alpha = float(k - k_l) / float(k_r - k_l)
                W[row_base + k] = (1.0 - alpha) * W[row_base + k_l] + alpha * W[row_base + k_r]

        col_offset += L_m

    if use_q14:
        W = quantize_q14(W)
    return W.to(dtype=torch.complex64, device=spec.device)


def compute_empirical_stats(H_train: torch.Tensor, H_test: torch.Tensor) -> Dict[str, float]:
    """Compute Train vs Test power and frequency/temporal correlation diagnostics."""
    def _stats(H: torch.Tensor) -> Tuple[float, float, float, float]:
        # H: (K, 240, 3)
        pow_m = float(torch.mean(H.real.double() ** 2 + H.imag.double() ** 2).item())
        rf4 = float(torch.mean(H[:, :-4, :] * H[:, 4:, :].conj()).abs().item() / pow_m)
        rf24 = float(torch.mean(H[:, :-24, :] * H[:, 24:, :].conj()).abs().item() / pow_m)
        rt1 = float(torch.mean(H[:, :, :-1] * H[:, :, 1:].conj()).abs().item() / pow_m)
        return pow_m, rf4, rf24, rt1

    tr_p, tr_rf4, tr_rf24, tr_rt1 = _stats(H_train)
    te_p, te_rf4, te_rf24, te_rt1 = _stats(H_test)
    return {
        "train_power": tr_p,
        "test_power": te_p,
        "train_rf4": tr_rf4,
        "test_rf4": te_rf4,
        "train_rf24": tr_rf24,
        "test_rf24": te_rf24,
        "train_rt1": tr_rt1,
        "test_rt1": te_rt1,
    }


def run_comparison_for_scenario(
    tdl_model: str,
    delay_spread_s: float,
    speed_kmh: float,
    num_train_traj: int,
    num_test_traj: int,
    frames_per_traj: int,
    snr_sweep_db: List[float],
    seed: int,
    device: str,
    cache_dir: Path,
    reports_dir: Path,
    fig_dir: Path,
) -> Dict[str, object]:
    """Generate multi-trajectory fixed-DS dataset and compare LS/FIR/1D-LMMSE/2D-LMMSE."""
    tag = f"tdl_{tdl_model.lower()}"
    cache_path = cache_dir / f"{tag}_multitraj_fixedds_{num_train_traj + num_test_traj}t.pt"

    total_traj = num_train_traj + num_test_traj
    if cache_path.exists():
        print(f"[{tag.upper()}] Loading cached dataset: {cache_path}")
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        H_all, traj_id = blob["H"], blob["trajectory_id"]
    else:
        print(
            f"[{tag.upper()}] Generating {total_traj} independent trajectories x "
            f"{frames_per_traj} frames (fixed DS={delay_spread_s*1e9:.0f} ns, speed={speed_kmh:.0f} km/h)..."
        )
        H_all, traj_id = generate_multitraj_fixed_ds_tdl(
            tdl_model=tdl_model,
            num_trajectories=total_traj,
            frames_per_traj=frames_per_traj,
            delay_spread_s=delay_spread_s,
            speed_kmh=speed_kmh,
            seed=seed,
            device=device,
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "H": H_all,
                "trajectory_id": traj_id,
                "meta": {
                    "tdl_model": tdl_model,
                    "num_trajectories": total_traj,
                    "frames_per_traj": frames_per_traj,
                    "delay_spread_s": delay_spread_s,
                    "speed_kmh": speed_kmh,
                    "seed": seed,
                },
            },
            cache_path,
        )
        print(f"[{tag.upper()}] Saved cache: {cache_path} ({H_all.shape})")

    # Strict trajectory-level zero-leakage split
    train_mask = traj_id < num_train_traj
    test_mask = traj_id >= num_train_traj
    assert not torch.any(train_mask & test_mask)
    H_train = H_all[train_mask]
    H_test = H_all[test_mask]

    stats = compute_empirical_stats(H_train, H_test)
    print(
        f"[{tag.upper()}] Stats | pow(tr/te)={stats['train_power']:.4f}/{stats['test_power']:.4f} | "
        f"|R_f(4)|={stats['train_rf4']:.4f}/{stats['test_rf4']:.4f} | "
        f"|R_f(24)|={stats['train_rf24']:.4f}/{stats['test_rf24']:.4f} | "
        f"|R_t(1)|={stats['train_rt1']:.5f}/{stats['test_rt1']:.5f}"
    )

    spec = SSBGridSpec(pci=0, grid_mode="pbch_symbols", device=device)
    H_train_gpu = H_train.to(device=device, dtype=torch.complex64)
    H_test_gpu = H_test.to(device=device, dtype=torch.complex64)
    h_train_vec = vec_grid(H_train_gpu)
    h_test_vec = vec_grid(H_test_gpu)

    # Fixed-weight matrices (no SNR dependence)
    W_ls_float = build_comb4_linear_matrix(spec, use_q14=False, boundary_mode="hold")
    W_ls_q14_hold = build_comb4_linear_matrix(spec, use_q14=True, boundary_mode="hold")
    W_ls_q14_extrap = build_comb4_linear_matrix(spec, use_q14=True, boundary_mode="extrap")
    W_filt8_user_q14 = build_user_filt8_matrix(spec, use_q14=True)

    # LMMSE estimators (classical only; NO Oracle)
    est_1d = PluginLMMSE1DEstimator().fit(H_train_gpu, spec)
    est_nom2d = NominalMismatchedLMMSE2DEstimator(
        spec, scs_hz=30e3, tau_max=2.34e-6, fd_nom=50.0
    )
    est_2d = PluginLMMSE2DEstimator().fit(h_train_vec, spec.pilot_flat_indices)

    methods = [
        "LS Linear (Float, Hold)",
        "LS Linear Q14 (Hold)",
        "LS Linear Q14 (Extrap)",
        "OAI filt8 FIR (User, Q14)",
        "1D-LMMSE",
        "Nominal 2D-LMMSE (2.34us)",
        "Sample 2D-LMMSE",
    ]

    rows: List[Dict[str, object]] = []
    for snr_db in snr_sweep_db:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 500000 + int(round(snr_db * 100)))
        with torch.no_grad():
            _, r_p_test, sigma2 = spec.transmit_pilots(H_test_gpu, snr_db=snr_db, generator=gen)

            preds = {
                "LS Linear (Float, Hold)": r_p_test @ W_ls_float.T,
                "LS Linear Q14 (Hold)": r_p_test @ W_ls_q14_hold.T,
                "LS Linear Q14 (Extrap)": r_p_test @ W_ls_q14_extrap.T,
                "OAI filt8 FIR (User, Q14)": r_p_test @ W_filt8_user_q14.T,
                "1D-LMMSE": est_1d.estimate(r_p_test, sigma2),
                "Nominal 2D-LMMSE (2.34us)": est_nom2d.estimate(r_p_test, sigma2),
                "Sample 2D-LMMSE": est_2d.estimate(r_p_test, sigma2),
            }

            for m_name in methods:
                res = evaluate_predictions(preds[m_name], h_test_vec, spec.pbch_flat_indices)
                rows.append(
                    {
                        "snr_db": float(snr_db),
                        "method": m_name,
                        "nmse_full": res["nmse_full"],
                        "nmse_full_db": res["nmse_full_db"],
                        "nmse_pbch": res["nmse_pbch"],
                        "nmse_pbch_db": res["nmse_pbch_db"],
                    }
                )

    # Save CSV & JSON
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / f"classical_ls_fir_lmmse_{tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["snr_db", "method", "nmse_full", "nmse_full_db", "nmse_pbch", "nmse_pbch_db"],
        )
        writer.writeheader()
        writer.writerows(rows)

    json_path = reports_dir / f"classical_ls_fir_lmmse_{tag}.json"
    payload = {
        "scenario": tag.upper(),
        "delay_spread_s": delay_spread_s,
        "speed_kmh": speed_kmh,
        "num_train_frames": int(H_train.shape[0]),
        "num_test_frames": int(H_test.shape[0]),
        "stats": stats,
        "user_filt8_coeffs": USER_FILT8_COEFFS,
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot 2-panel comparison: Full 720 RE (left) & PBCH 432 RE (right)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / f"classical_ls_fir_lmmse_{tag}.png"

    styles = {
        "LS Linear (Float, Hold)":    {"color": "#1f77b4", "ls": "--", "marker": "o"},
        "LS Linear Q14 (Hold)":       {"color": "#17becf", "ls": ":",  "marker": "s"},
        "LS Linear Q14 (Extrap)":     {"color": "#9467bd", "ls": "-.", "marker": "^"},
        "OAI filt8 FIR (User, Q14)":  {"color": "#d62728", "ls": "-",  "marker": "D"},
        "1D-LMMSE":                   {"color": "#ff7f0e", "ls": "-.", "marker": "v"},
        "Nominal 2D-LMMSE (2.34us)":  {"color": "#2ca02c", "ls": ":",  "marker": "P"},
        "Sample 2D-LMMSE":            {"color": "#111111", "ls": "-",  "marker": "*"},
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    for ax, metric_key, panel_title in [
        (axes[0], "nmse_full_db", f"{tag.upper()} — Full PBCH-Sym Grid (720 RE)"),
        (axes[1], "nmse_pbch_db", f"{tag.upper()} — PBCH Data Only (432 RE)"),
    ]:
        for m_name in methods:
            m_rows = [r for r in rows if r["method"] == m_name]
            xs = [r["snr_db"] for r in m_rows]
            ys = [r[metric_key] for r in m_rows]
            st = styles[m_name]
            ax.plot(
                xs, ys,
                label=m_name,
                color=st["color"],
                linestyle=st["ls"],
                marker=st["marker"],
                linewidth=1.8,
                markersize=5.5,
            )
        ax.set_title(panel_title)
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.set_xticks(snr_sweep_db)
    axes[0].set_ylabel("NMSE (dB)")
    axes[1].legend(fontsize=8.5, loc="best")
    fig.suptitle(
        f"Classical CE Comparison ({tag.upper()}, Multi-Traj Fixed DS={delay_spread_s*1e9:.0f} ns, {speed_kmh:.0f} km/h)",
        fontsize=12.5,
    )
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)

    print(f"[{tag.upper()}] Saved: {csv_path}, {json_path}, {fig_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare LS Linear / Q14 FIR / 1D-LMMSE / 2D-LMMSE.")
    parser.add_argument("--num-train-traj", type=int, default=4000)
    parser.add_argument("--num-test-traj", type=int, default=1000)
    parser.add_argument("--frames-per-traj", type=int, default=2)
    parser.add_argument("--delay-spread-ns", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--models", type=str, nargs="+", default=["B", "C", "D"])
    args = parser.parse_args()

    snr_sweep = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    cache_dir = ROOT / "data" / "processed"
    reports_dir = ROOT / "reports"
    fig_dir = reports_dir / "figures"

    speed_map = {"A": 3.0, "B": 30.0, "C": 30.0, "D": 120.0, "E": 120.0}
    ds_s = args.delay_spread_ns * 1e-9
    for model in [m.upper() for m in args.models]:
        speed = speed_map.get(model, 30.0)
        run_comparison_for_scenario(
            tdl_model=model,
            delay_spread_s=ds_s,
            speed_kmh=speed,
            num_train_traj=args.num_train_traj,
            num_test_traj=args.num_test_traj,
            frames_per_traj=args.frames_per_traj,
            snr_sweep_db=snr_sweep,
            seed=args.seed,
            device=args.device,
            cache_dir=cache_dir,
            reports_dir=reports_dir,
            fig_dir=fig_dir,
        )


if __name__ == "__main__":
    main()
