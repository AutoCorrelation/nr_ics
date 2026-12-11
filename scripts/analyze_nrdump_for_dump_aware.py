"""Comprehensive Read-Only Analysis of USRP B210 NRdump Captures for Dump-Aware Training.

NEVER writes, modifies, or deletes anything inside ``NRdump/``.
Loads all 40 ms captures (2 x 20 ms windows per capture), runs OAI Pre-CE sync,
decodes & re-encodes 3GPP TS 38.212/38.211 PBCH (using 830 known REs: 398 pilots +
432 DD PBCH REs when CRC-24C passes), and measures actual RF & channel parameters:
  1. RX scale (pilot RMS), raw int16 ADC peak/clipping, PAPR, I/Q imbalance, DC leak
  2. Blind & DD-refined residual STO (omega_f, tau_samples) and symbol phase steps
     (dphi_01, dphi_12, dphi_23) + phase linearity check across l=0..3
  3. Relative EPRE / amplitude ratios: PSS (l=0) vs SSS (l=2) vs PBCH/DM-RS (l=1..3)
  4. Frequency selectivity, empirical delay spread (tau_rms_ns) after STO removal
  5. Derotated noise variance & SNR vs naive blind noise variance
  6. 20 ms inter-burst (win 0 vs win 1) channel correlation, scale & phase drift

Outputs summary JSON/CSV/Markdown strictly under ``results/nrdump_analysis/``.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines.ls import estimate_noise_variance_blind
from src.features.pilots import compute_ls_grid
from src.data.nrdump import (
    NUM_WINDOWS,
    WINDOW_20MS_SAMPLES,
    build_sync_config_from_json,
    discover_nrdump_files,
    load_nrdump_capture,
    read_nrdump_iq,
)
from src.eval.metrics import decode_pbch_with_ce
from src.eval.nrdump_dd import _extract_idx_offset, _normalize_operator
from src.features.preprocessing import _estimate_blind_phase_params, _phase_grid
from src.standard.bch import bch_encode, pbch_encode
from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    pbch_dmrs_indices,
    pbch_indices,
    pss_indices,
    pss_sequence,
    sss_indices,
    sss_sequence,
)

DEFAULT_OUT_DIR = Path("results/nrdump_analysis")
N_FFT_STD = 1024
SCS_HZ = 30e3


def _compute_dd_full_known_grid(
    rx_grid: np.ndarray,
    pci: int,
    ssb_index: int,
    l_max: int,
    nv_init: float,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Use LS+interp initial decode to reconstruct all 830 known REs (398 pilot + 432 PBCH)."""
    from src.features.pilots import interpolate_ls_grid

    h_ls, mask_398 = compute_ls_grid(rx_grid, pci, ssb_index, pilot_mode="dmrs_pss_sss")
    h_init = interpolate_ls_grid(h_ls, pci=pci, pilot_mode="dmrs_pss_sss", mask=mask_398)
    dec = decode_pbch_with_ce(
        rx_grid=rx_grid,
        h_est=h_init,
        pci=pci,
        ssb_index=ssb_index,
        noise_var=nv_init,
        l_max=l_max,
        list_size=8,
    )
    if not bool(dec["crc_ok"]):
        return h_ls, mask_398 > 0.5, False, float(dec["evm_percent"])

    idx_offset = _extract_idx_offset(
        rx_grid=rx_grid,
        h_est=h_init,
        pci=pci,
        ssb_index=ssb_index,
        noise_var=nv_init,
        l_max=l_max,
        list_size=8,
    )
    v = (int(ssb_index) % 4) if int(l_max) == 4 else (int(ssb_index) % 8)
    bch_cw = bch_encode(
        mib=dec["mib"],
        sfn=int(dec["sfn_lsb"]),
        hrf=int(dec["hrf"]),
        l_max=int(l_max),
        idx_offset=int(idx_offset),
        pci=int(pci),
    )
    x_pbch = pbch_encode(bch_cw, pci=int(pci), v=v)
    k_pbch, l_pbch = pbch_indices(pci)

    h_obs = h_ls.copy()
    h_obs[k_pbch, l_pbch] = rx_grid[k_pbch, l_pbch] / x_pbch
    known_mask = (mask_398 > 0.5)
    known_mask[k_pbch, l_pbch] = True
    return h_obs, known_mask, True, float(dec["evm_percent"])


def _estimate_delay_spread_and_snr(
    h_obs: np.ndarray,
    known_mask: np.ndarray,
    omega_f: float,
    dphi_t: float,
) -> dict[str, float]:
    """Derotate by (omega_f, dphi_t) and inspect channel smoothness, noise floor, and PDP."""
    derot = np.exp(-1j * _phase_grid(omega_f, dphi_t))
    h_aligned = h_obs * derot

    # On symbols l=1 and l=3, ALL 240 subcarriers are known once DD PBCH is included!
    h_l1 = h_aligned[:, 1]
    h_l3 = h_aligned[:, 3]
    # Note: l=1,3 combined average (assuming low Doppler over 1 symbol = 35.7 us)
    h_avg_13 = 0.5 * (h_l1 + h_l3)
    # Noise power estimate from adjacent symbol difference at identical subcarriers:
    # h_l3 - h_l1 = (n3 - n1) + channel_change => var(diff)/2 estimates complex noise var
    nv_sym_diff = float(0.5 * np.mean(np.abs(h_l3 - h_l1) ** 2))

    # Also compute frequency adjacent difference after derotation on DM-RS / all 240 SC
    # Second-order difference eliminates linear drift and estimates noise well:
    d2 = h_avg_13[2:] - 2.0 * h_avg_13[1:-1] + h_avg_13[:-2]
    # For independent AWGN with variance v_avg = nv/2 on h_avg_13, E[|d2|^2] = 6 * v_avg = 3 * nv
    nv_freq_d2 = float(np.mean(np.abs(d2) ** 2) / 3.0)

    # Smooth channel via Hann-windowed low-pass in delay domain to separate signal vs noise
    sig_plus_noise = float(np.mean(np.abs(h_l1) ** 2))
    nv_clean = min(nv_sym_diff, nv_freq_d2) if nv_freq_d2 > 0 else nv_sym_diff
    sig_pow = max(sig_plus_noise - nv_clean, 1e-12)
    snr_clean_db = 10.0 * math.log10(sig_pow / max(nv_clean, 1e-12))

    # Subcarrier amplitude variation (flatness / frequency selectivity)
    # Use smoothed |h_avg_13| (boxcar 5-SC) to reduce AWGN inflation
    kernel = np.ones(5) / 5.0
    h_smooth = np.convolve(h_avg_13.real, kernel, mode="valid") + 1j * np.convolve(
        h_avg_13.imag, kernel, mode="valid"
    )
    amp_smooth = np.abs(h_smooth)
    amp_cv = float(np.std(amp_smooth) / max(np.mean(amp_smooth), 1e-12))
    edge_vs_center_ratio = float(
        0.5 * (np.mean(amp_smooth[:20]) + np.mean(amp_smooth[-20:]))
        / max(np.mean(amp_smooth[80:160]), 1e-12)
    )

    # Residual phase std (deg) across 240 SC after removing mean phase & linear slope
    mean_ph = np.angle(np.mean(h_smooth))
    ph_res = np.angle(h_smooth * np.exp(-1j * mean_ph))
    phase_res_std_deg = float(np.degrees(np.std(ph_res)))

    # Empirical Delay Spread (tau_rms_ns) from Hann-windowed 240-SC IFFT PDP
    win = np.hanning(SSB_NUM_SUBCARRIERS)
    h_win = h_avg_13 * win
    n_ifft = 1024
    cir = np.fft.ifft(h_win, n=n_ifft)
    pdp = np.abs(cir) ** 2
    # Center delays around 0 in [-n_ifft//2, n_ifft//2)
    pdp_shift = np.fft.fftshift(pdp)
    delays_samp = np.arange(-n_ifft // 2, n_ifft // 2, dtype=np.float64)
    dt_ns = 1e9 / (n_ifft * SCS_HZ)  # ~32.552 ns/sample
    delays_ns = delays_samp * dt_ns
    # Keep delays within [-3000 ns, +3000 ns] and threshold above noise floor (3 * median)
    noise_floor = float(np.median(pdp_shift))
    pdp_excess = np.maximum(pdp_shift - 4.0 * noise_floor, 0.0)
    mask_delay = np.abs(delays_ns) <= 3000.0
    p_sub = pdp_excess[mask_delay]
    d_sub = delays_ns[mask_delay]
    p_sum = float(np.sum(p_sub))
    if p_sum > 0.0:
        tau_mean_ns = float(np.sum(p_sub * d_sub) / p_sum)
        tau_rms_ns = float(np.sqrt(np.sum(p_sub * ((d_sub - tau_mean_ns) ** 2)) / p_sum))
    else:
        tau_mean_ns = 0.0
        tau_rms_ns = 0.0

    # Check DC leakage at center k=120 vs neighbors
    dc_amp_ratio = float(
        np.abs(h_avg_13[120]) / max(0.5 * (np.abs(h_avg_13[118]) + np.abs(h_avg_13[122])), 1e-12)
    )

    return {
        "nv_sym_diff": nv_sym_diff,
        "nv_freq_d2": nv_freq_d2,
        "sig_pow_l13": sig_pow,
        "snr_derot_db": snr_clean_db,
        "amp_cv": amp_cv,
        "edge_vs_center_amp_ratio": edge_vs_center_ratio,
        "phase_res_std_deg": phase_res_std_deg,
        "tau_mean_ns": tau_mean_ns,
        "tau_rms_ns": tau_rms_ns,
        "dc_k120_amp_ratio": dc_amp_ratio,
    }


def main() -> None:
    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs = discover_nrdump_files("NRdump")
    print(f"Discovered {len(pairs)} NRdump 40ms captures (strictly read-only).")

    win_rows: list[dict[str, Any]] = []
    burst_rows: list[dict[str, Any]] = []

    for dat_path, json_path in pairs:
        cap = load_nrdump_capture(dat_path, json_path, dtype=np.complex128)
        sync_cfg = build_sync_config_from_json(cap.json_metadata, use_target_pci=False)
        l_max = int(sync_cfg.Lmax)
        operator = _normalize_operator(cap.operator, dat_path.stem)
        center_freq_ghz = float(cap.json_metadata.get("center_freq_hz", 0.0)) / 1e9

        # Raw IQ time-domain inspection (ADC saturation, I/Q balance, PAPR)
        iq_raw = read_nrdump_iq(dat_path)

        win_h_aligned: list[np.ndarray] = []
        win_scales: list[float] = []
        win_dphis: list[float] = []
        win_taus: list[float] = []

        for win_idx, win in enumerate(cap.windows):
            rx_grid = cap.ssb_grids[win_idx]
            pci = int(win.pci)
            ssb_index = int(win.ssb_index)

            # Time-domain IQ stats for this 20 ms window
            s0 = win_idx * WINDOW_20MS_SAMPLES
            w_iq = iq_raw[s0 : s0 + WINDOW_20MS_SAMPLES]
            iq_peak = float(max(np.max(np.abs(w_iq.real)), np.max(np.abs(w_iq.imag))))
            iq_rms = float(np.sqrt(np.mean(np.abs(w_iq) ** 2)))
            iq_papr_db = float(20.0 * math.log10(max(np.max(np.abs(w_iq)), 1e-12) / max(iq_rms, 1e-12)))
            iq_sat_frac = float(np.mean((np.abs(w_iq.real) >= 0.999) | (np.abs(w_iq.imag) >= 0.999)))
            iq_gain_imb_db = float(
                20.0 * math.log10(max(np.std(w_iq.real), 1e-12) / max(np.std(w_iq.imag), 1e-12))
            )
            iq_corr = float(
                np.corrcoef(w_iq.real, w_iq.imag)[0, 1]
            )

            # Naive blind nv (pre-derotation)
            nv_naive = estimate_noise_variance_blind(rx_grid, pci, ssb_index)

            # Reconstruct 830 known REs via CRC-24C
            h_obs, known_mask, dd_ok, evm_init = _compute_dd_full_known_grid(
                rx_grid, pci=pci, ssb_index=ssb_index, l_max=l_max, nv_init=nv_naive
            )

            # Blind phase params from DM-RS (exact function used by blind_align)
            h_ls_144, _ = compute_ls_grid(rx_grid, pci, ssb_index, pilot_mode="dmrs_only")
            omega_f, dphi_t = _estimate_blind_phase_params(h_ls_144, pci=pci)
            tau_samples = -omega_f * N_FFT_STD / (2.0 * math.pi)
            # Implied residual CFO from dphi_t: t_sym = 1e-3 / 28 = 35.714 us
            t_sym = 1e-3 / 28.0
            cfo_resid_hz = dphi_t / (2.0 * math.pi * t_sym)

            # Scale (RMS on DM-RS 144 and on 398 RE)
            k_d, l_d = pbch_dmrs_indices(pci)
            scale_144 = float(np.sqrt(np.mean(np.abs(h_obs[k_d, l_d]) ** 2)))
            k_p398, l_p398 = np.nonzero(compute_ls_grid(rx_grid, pci, ssb_index, "dmrs_pss_sss")[1] > 0.5)
            scale_398 = float(np.sqrt(np.mean(np.abs(h_obs[k_p398, l_p398]) ** 2)))

            # Exact symbol-by-symbol phase steps using ALL overlapping subcarriers!
            # 1) l=0 -> l=1 on PSS subcarriers k=56..182 (where l=1 is fully known via DD!)
            k_pss, _ = pss_indices()
            k_sss, _ = sss_indices()
            h_derot_f = h_obs * np.exp(-1j * omega_f * np.arange(SSB_NUM_SUBCARRIERS)[:, None])
            dphi_01 = float(np.angle(np.sum(h_derot_f[k_pss, 1] * np.conj(h_derot_f[k_pss, 0]))))
            dphi_12_full = float(np.angle(np.sum(h_derot_f[:, 2] * np.conj(h_derot_f[:, 1]))))
            dphi_23_full = float(np.angle(np.sum(h_derot_f[:, 3] * np.conj(h_derot_f[:, 2]))))
            # Check SSS vs PBCH phase difference inside l=2
            dphi_12_sss = float(np.angle(np.sum(h_derot_f[k_sss, 2] * np.conj(h_derot_f[k_sss, 1]))))
            k_l2_pbch = np.concatenate([np.arange(0, 48), np.arange(192, 240)])
            dphi_12_pbch = float(
                np.angle(np.sum(h_derot_f[k_l2_pbch, 2] * np.conj(h_derot_f[k_l2_pbch, 1])))
            )

            # Relative EPRE / amplitude ratios at matching subcarriers (to avoid frequency selectivity bias!)
            pss_vs_l1_amp = float(
                np.median(np.abs(h_obs[k_pss, 0])) / max(np.median(np.abs(h_obs[k_pss, 1])), 1e-12)
            )
            sss_vs_l1_amp = float(
                np.median(np.abs(h_obs[k_sss, 2])) / max(np.median(np.abs(h_obs[k_sss, 1])), 1e-12)
            )
            l3_vs_l1_amp = float(
                np.median(np.abs(h_obs[:, 3])) / max(np.median(np.abs(h_obs[:, 1])), 1e-12)
            )

            # Detailed delay-spread & derotated SNR stats
            ch_stats = _estimate_delay_spread_and_snr(
                h_obs, known_mask, omega_f=omega_f, dphi_t=dphi_t
            )
            snr_naive_db = 10.0 * math.log10(
                max(scale_144 ** 2 - nv_naive, 1e-12) / max(nv_naive, 1e-12)
            )

            # Store for inter-burst check
            h_aligned_13 = 0.5 * (
                h_obs[:, 1] * np.exp(-1j * (omega_f * np.arange(240) + dphi_t * 1))
                + h_obs[:, 3] * np.exp(-1j * (omega_f * np.arange(240) + dphi_t * 3))
            )
            win_h_aligned.append(h_aligned_13)
            win_scales.append(scale_398)
            win_dphis.append(dphi_t)
            win_taus.append(tau_samples)

            win_rows.append(
                {
                    "operator": operator,
                    "file_id": cap.file_id,
                    "win_idx": win_idx,
                    "freq_ghz": round(center_freq_ghz, 3),
                    "pci": pci,
                    "v_mod4": pci % 4,
                    "ssb_idx": ssb_index,
                    "oai_cfo_hz": float(win.cfo_hz),
                    "dd_ok": dd_ok,
                    "scale_144": scale_144,
                    "scale_398": scale_398,
                    "tau_samples": tau_samples,
                    "omega_f_rad": omega_f,
                    "dphi_t_deg": math.degrees(dphi_t),
                    "dphi_01_deg": math.degrees(dphi_01),
                    "dphi_12_full_deg": math.degrees(dphi_12_full),
                    "dphi_23_full_deg": math.degrees(dphi_23_full),
                    "dphi_12_sss_deg": math.degrees(dphi_12_sss),
                    "dphi_12_pbch_deg": math.degrees(dphi_12_pbch),
                    "cfo_resid_hz": cfo_resid_hz,
                    "pss_l1_amp": pss_vs_l1_amp,
                    "sss_l1_amp": sss_vs_l1_amp,
                    "l3_l1_amp": l3_vs_l1_amp,
                    "snr_naive_db": snr_naive_db,
                    "snr_derot_db": ch_stats["snr_derot_db"],
                    "tau_rms_ns": ch_stats["tau_rms_ns"],
                    "tau_mean_ns": ch_stats["tau_mean_ns"],
                    "amp_cv": ch_stats["amp_cv"],
                    "edge_center_amp": ch_stats["edge_vs_center_amp_ratio"],
                    "phase_res_std_deg": ch_stats["phase_res_std_deg"],
                    "dc_k120_amp": ch_stats["dc_k120_amp_ratio"],
                    "iq_peak": iq_peak,
                    "iq_rms": iq_rms,
                    "iq_papr_db": iq_papr_db,
                    "iq_sat_frac": iq_sat_frac,
                    "iq_gain_imb_db": iq_gain_imb_db,
                    "iq_corr": iq_corr,
                }
            )

        if len(win_h_aligned) == 2:
            h0, h1 = win_h_aligned[0], win_h_aligned[1]
            coh = float(
                np.abs(np.sum(h1 * np.conj(h0)))
                / max(np.linalg.norm(h1) * np.linalg.norm(h0), 1e-12)
            )
            burst_rows.append(
                {
                    "operator": operator,
                    "file_id": cap.file_id,
                    "freq_ghz": round(center_freq_ghz, 3),
                    "scale_ratio_w1_w0": win_scales[1] / max(win_scales[0], 1e-12),
                    "burst_20ms_abs_corr": coh,
                    "delta_dphi_deg": math.degrees(win_dphis[1] - win_dphis[0]),
                    "delta_tau_samples": win_taus[1] - win_taus[0],
                }
            )

    # Save CSVs
    win_csv = DEFAULT_OUT_DIR / "nrdump_26win_rf_profile.csv"
    with win_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(win_rows[0].keys()))
        w.writeheader()
        w.writerows(win_rows)

    burst_csv = DEFAULT_OUT_DIR / "nrdump_13cap_20ms_drift.csv"
    with burst_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(burst_rows[0].keys()))
        w.writeheader()
        w.writerows(burst_rows)

    # Aggregate summary by operator and overall
    summary: dict[str, Any] = {"overall": {}, "by_operator": {}}
    num_keys = [
        k for k in win_rows[0].keys() if isinstance(win_rows[0][k], (int, float)) and k != "win_idx"
    ]

    def _agg(rows_sub: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(rows_sub)}
        for k in num_keys:
            vals = [float(r[k]) for r in rows_sub if math.isfinite(float(r[k]))]
            out[k] = {
                "min": min(vals),
                "median": float(np.median(vals)),
                "mean": float(np.mean(vals)),
                "max": max(vals),
            }
        return out

    summary["overall"] = _agg(win_rows)
    by_op: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in win_rows:
        by_op[r["operator"]].append(r)
    for op, op_rows in sorted(by_op.items()):
        summary["by_operator"][op] = _agg(op_rows)

    summary["inter_burst_20ms"] = {
        "n_captures": len(burst_rows),
        "abs_corr_min": min(r["burst_20ms_abs_corr"] for r in burst_rows),
        "abs_corr_median": float(np.median([r["burst_20ms_abs_corr"] for r in burst_rows])),
        "abs_corr_max": max(r["burst_20ms_abs_corr"] for r in burst_rows),
        "scale_ratio_min": min(r["scale_ratio_w1_w0"] for r in burst_rows),
        "scale_ratio_max": max(r["scale_ratio_w1_w0"] for r in burst_rows),
        "delta_tau_max_abs": max(abs(r["delta_tau_samples"]) for r in burst_rows),
    }

    json_out = DEFAULT_OUT_DIR / "nrdump_rf_summary.json"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print clean tables to stdout
    print("\n=== Per-Window Summary (All 26 Windows) ===")
    for k in [
        "scale_398", "tau_samples", "dphi_t_deg", "dphi_01_deg", "dphi_12_full_deg",
        "dphi_23_full_deg", "pss_l1_amp", "sss_l1_amp", "l3_l1_amp",
        "snr_naive_db", "snr_derot_db", "tau_rms_ns", "amp_cv",
        "edge_center_amp", "phase_res_std_deg", "dc_k120_amp",
        "iq_peak", "iq_papr_db", "iq_sat_frac", "iq_gain_imb_db",
    ]:
        s = summary["overall"][k]
        print(f"  {k:20s}: min={s['min']:8.3f} | med={s['median']:8.3f} | mean={s['mean']:8.3f} | max={s['max']:8.3f}")

    print("\n=== By Operator (Median / Range) ===")
    for op, op_s in summary["by_operator"].items():
        print(
            f"  [{op}] n={op_s['n']} | scale={op_s['scale_398']['min']:.2f}..{op_s['scale_398']['max']:.2f} "
            f"| tau={op_s['tau_samples']['min']:.2f}..{op_s['tau_samples']['max']:.2f} samp "
            f"| dphi01={op_s['dphi_01_deg']['median']:.1f}d, dphi12={op_s['dphi_12_full_deg']['median']:.1f}d, dphi23={op_s['dphi_23_full_deg']['median']:.1f}d "
            f"| pss/l1={op_s['pss_l1_amp']['median']:.3f}, sss/l1={op_s['sss_l1_amp']['median']:.3f} "
            f"| snr_derot={op_s['snr_derot_db']['min']:.1f}..{op_s['snr_derot_db']['max']:.1f} dB "
            f"| tau_rms={op_s['tau_rms_ns']['median']:.1f} ns ({op_s['tau_rms_ns']['min']:.1f}..{op_s['tau_rms_ns']['max']:.1f})"
        )

    print("\n=== Individual 26 Windows ===")
    for r in win_rows:
        print(
            f"  {r['operator']:3s} {r['file_id']:24s} w{r['win_idx']} | "
            f"scale={r['scale_398']:5.2f} tau={r['tau_samples']:+5.2f} | "
            f"dphi(01/12/23)=({r['dphi_01_deg']:+6.1f}/{r['dphi_12_full_deg']:+6.1f}/{r['dphi_23_full_deg']:+6.1f}) | "
            f"pss/l1={r['pss_l1_amp']:.2f} sss/l1={r['sss_l1_amp']:.2f} | "
            f"SNR={r['snr_derot_db']:4.1f}dB (naive {r['snr_naive_db']:4.1f}) | "
            f"DS={r['tau_rms_ns']:5.1f}ns | peak={r['iq_peak']:.3f} sat={r['iq_sat_frac']:.4f}"
        )


if __name__ == "__main__":
    main()
