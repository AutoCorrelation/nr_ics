"""Exact analytical real-valued FLOPs calculator for classical SSB estimators.

Conventions match standard deep-learning FLOP accounting:
- 1 complex multiplication = 6 real FLOPs (4 real mults + 2 real adds)
- 1 complex addition = 2 real FLOPs
- 1 complex multiply-accumulate (MAC) = 8 real FLOPs
- Length-N complex FFT/IFFT = round(5 * N * log2(N)) real FLOPs
- Hermitian N_p x N_p complex Cholesky factorization = round((4 / 3) * N_p^3) real FLOPs
- Complex triangular forward + back substitution = 8 * N_p^2 real FLOPs
"""

from __future__ import annotations

import math
from typing import Any

from src.baselines.ls import PilotMode, _validate_pilot_mode
from src.features.sp_frontend import STAGE_A_FLOPS_BREAKDOWN, STAGE_A_TOTAL_FLOPS
from src.standard.sequences import SSB_NUM_SUBCARRIERS

PILOT_COUNTS: dict[str, int] = {
    "dmrs_only": 144,
    "dmrs_sss": 271,
    "dmrs_pss_sss": 398,
}

SUPPORTED_CLASSICAL_METHODS: tuple[str, ...] = (
    "ls_interp",
    "dft_ce_freq_only",
    "dft_ce",
    "empirical_oracle_lmmse",
    "practical_lmmse",
    "oracle_lmmse",
)


def _ls_interp_breakdown(
    mode: PilotMode,
    n_pilots: int,
    include_sym2_time_bridge: bool = True,
) -> dict[str, int]:
    """Itemize exact real-valued FLOPs for LS + 1D frequency (and optional sym-2 bridge) interp."""
    # Pilot LS division Y / X_p (1 complex mult per pilot RE)
    pilot_ls_flops = 6 * n_pilots

    # Frequency linear interp: 6 real FLOPs (2 sub + 2 mult + 2 add) per interpolated RE.
    # Symbols 1 and 3: 60 DM-RS pilots across 240 subcarriers -> 180 interpolated REs each.
    freq_interp_res = 180 + 180
    time_interp_res = 0
    if mode == "dmrs_only":
        # Symbol 2 PBCH bands: lower (48 - 12 = 36) + upper (48 - 12 = 36).
        # Central SSS + guard gap (144 REs) only needs 0.5 * (H1 + H3) when
        # evaluating full 960 REs or running 240-pt time-bridged DFT-CE on symbol 2.
        freq_interp_res += 36 + 36
        if include_sym2_time_bridge:
            time_interp_res = 144
    else:
        # Symbol 2 has 151 pilots (24 DM-RS + 127 SSS) -> 89 interpolated REs.
        # Symbol 0 in dmrs_pss_sss has contiguous 127 PSS + copied guard bands (0 interp FLOPs).
        freq_interp_res += 240 - 151

    breakdown: dict[str, int] = {
        "pilot_ls_extraction": pilot_ls_flops,
        "freq_linear_interp": 6 * freq_interp_res,
    }
    if time_interp_res > 0:
        breakdown["time_linear_interp"] = 4 * time_interp_res
    return breakdown


def estimate_classical_flops(
    method: str,
    pilot_mode: PilotMode = "dmrs_only",
    n_out: int = 576,
    l_pos: int = 21,
    l_neg: int = 4,
    include_cholesky: bool = True,
) -> dict[str, Any]:
    """Compute exact analytical real-valued FLOPs for a classical SSB estimator.

    Parameters
    ----------
    method : str
        One of ``"ls_interp"``, ``"dft_ce"``, ``"empirical_oracle_lmmse"``,
        ``"practical_lmmse"``, or ``"oracle_lmmse"``.
    pilot_mode : {"dmrs_only", "dmrs_sss", "dmrs_pss_sss"}, default "dmrs_only"
        Pilot configuration determining ``N_p`` (144, 271, or 398).
    n_out : int, default 576
        Number of output REs evaluated (e.g., 576 PBCH+DM-RS or 960 full SSB).
    l_pos : int, default 21
        Positive-delay DFT-CE window taps (used for validation and documentation).
    l_neg : int, default 4
        Negative-delay DFT-CE window taps (used for validation and documentation).
    include_cholesky : bool, default True
        For LMMSE methods, whether to include online ``N_p x N_p`` Hermitian
        Cholesky factorization + triangular solve (``True``) or assume a
        precomputed linear filter matrix ``W_{n_out x N_p}`` (``False``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``method``, ``pilot_mode``, ``n_pilots``,
        ``n_out``, ``total_flops``, ``mflops``, ``breakdown``, and ``notes``.
    """
    if method not in SUPPORTED_CLASSICAL_METHODS:
        raise ValueError(
            f"method must be one of {SUPPORTED_CLASSICAL_METHODS}, got {method!r}"
        )
    mode = _validate_pilot_mode(pilot_mode)
    n_out_int = int(n_out)
    if n_out_int <= 0:
        raise ValueError(f"n_out must be positive, got {n_out_int}")

    l_pos_int = int(l_pos)
    l_neg_int = int(l_neg)
    if not (0 < l_pos_int <= SSB_NUM_SUBCARRIERS):
        raise ValueError(
            f"l_pos must be in (0, {SSB_NUM_SUBCARRIERS}], got {l_pos_int}"
        )
    if not (0 <= l_neg_int < SSB_NUM_SUBCARRIERS):
        raise ValueError(
            f"l_neg must be in [0, {SSB_NUM_SUBCARRIERS}), got {l_neg_int}"
        )
    if l_pos_int + l_neg_int > SSB_NUM_SUBCARRIERS:
        raise ValueError(
            f"l_pos + l_neg must be <= {SSB_NUM_SUBCARRIERS}, "
            f"got {l_pos_int + l_neg_int}"
        )

    n_pilots = PILOT_COUNTS[mode]

    if method == "ls_interp":
        need_bridge = (mode == "dmrs_only") and (n_out_int > 576)
        breakdown = _ls_interp_breakdown(
            mode, n_pilots, include_sym2_time_bridge=need_bridge
        )
        notes = (
            "Pure 1D frequency-axis LS + linear interp on PBCH+DM-RS REs "
            "(pilot LS 6*N_p + 1D freq linear interp 6 FLOPs/RE)."
            if not need_bridge
            else "LS pilot extraction (6*N_p) + 1D frequency linear interp (6 FLOPs/RE) "
            "+ symbol-2 central SSS-gap time bridge (4 FLOPs/RE for full 960-RE grid)."
        )
    elif method == "dft_ce_freq_only":
        if mode == "dmrs_only":
            breakdown = _ls_interp_breakdown(
                mode, n_pilots, include_sym2_time_bridge=False
            )
            fft_240 = round(
                5.0 * SSB_NUM_SUBCARRIERS * math.log2(SSB_NUM_SUBCARRIERS)
            )
            fft_48 = round(5.0 * 48 * math.log2(48))
            breakdown["ifft_240"] = 2 * fft_240
            breakdown["fft_240"] = 2 * fft_240
            breakdown["ifft_48_sym2"] = 2 * fft_48
            breakdown["fft_48_sym2"] = 2 * fft_48
            notes = (
                "Pure 1D frequency-only DFT-CE (zero time-axis interp): "
                "l=1,3 use 2x(240-pt IFFT/FFT) and l=2 outer PBCH bands use "
                "2x(48-pt IFFT/FFT)."
            )
        else:
            # In dmrs_sss / dmrs_pss_sss, symbol 2 has contiguous SSS pilots so 240-pt DFT is already 1D freq-only.
            breakdown = _ls_interp_breakdown(
                mode, n_pilots, include_sym2_time_bridge=False
            )
            n_active_syms = 4 if mode == "dmrs_pss_sss" else 3
            fft_flops_per_sym = round(
                5.0 * SSB_NUM_SUBCARRIERS * math.log2(SSB_NUM_SUBCARRIERS)
            )
            breakdown["ifft_240"] = n_active_syms * fft_flops_per_sym
            breakdown["fft_240"] = n_active_syms * fft_flops_per_sym
            notes = (
                f"Pure 1D frequency-only DFT-CE ({n_active_syms} active symbols x "
                f"240-pt IFFT/FFT, [l_pos={l_pos_int}, l_neg={l_neg_int}])."
            )
    elif method == "dft_ce":
        breakdown = _ls_interp_breakdown(
            mode, n_pilots, include_sym2_time_bridge=(mode == "dmrs_only")
        )
        n_active_syms = 4 if mode == "dmrs_pss_sss" else 3
        fft_flops_per_sym = round(
            5.0 * SSB_NUM_SUBCARRIERS * math.log2(SSB_NUM_SUBCARRIERS)
        )
        breakdown["ifft_240"] = n_active_syms * fft_flops_per_sym
        breakdown["fft_240"] = n_active_syms * fft_flops_per_sym
        notes = (
            f"LS interp (+ sym-2 time bridge in dmrs_only) followed by {n_active_syms} "
            f"active symbols x (240-pt IFFT + 2-sided tap mask [l_pos={l_pos_int}, "
            f"l_neg={l_neg_int}] + 240-pt FFT); tap zero-gating requires 0 arithmetic FLOPs."
        )
    else:
        breakdown = {"pilot_ls_extraction": 6 * n_pilots}
        if method == "practical_lmmse":
            # Blind DM-RS noise variance (60 sym1-3 diffs + 24 sym123 diffs) + signal power
            breakdown["blind_noise_and_power_est"] = (
                60 * (2 + 4) + 24 * (6 + 4) + 84 + 4 * n_pilots
            )
        elif method == "empirical_oracle_lmmse":
            # Genie CFO/STO derotation on N_p pilots (6*N_p) + re-rotation on n_out REs (6*n_out)
            breakdown["genie_phase_alignment"] = 6 * (n_pilots + n_out_int)
        genie_note = (
            " + genie derotation/re-rotation 6*(N_p+n_out)"
            if method == "empirical_oracle_lmmse"
            else ""
        )
        if include_cholesky:
            if method in ("practical_lmmse", "oracle_lmmse"):
                # Separable 2D covariance evaluation on (N_p x N_p) and (n_out x N_p)
                breakdown["separable_covariance_build"] = 10 * (
                    n_pilots * n_pilots + n_out_int * n_pilots
                )
            breakdown["diag_regularization"] = n_pilots
            breakdown["cholesky_factorization"] = round((4.0 / 3.0) * (n_pilots ** 3))
            breakdown["triangular_solve"] = 8 * (n_pilots ** 2)
            breakdown["output_projection"] = 8 * n_out_int * n_pilots
            notes = (
                f"Online Cholesky LMMSE (N_p={n_pilots}, n_out={n_out_int}): "
                "Hermitian Cholesky round((4/3)*N_p^3) + forward/back solve 8*N_p^2 "
                f"+ R_{{out,p}} @ w (8*n_out*N_p){genie_note}."
            )
        else:
            breakdown["precomputed_filter_apply"] = 8 * n_out_int * n_pilots
            notes = (
                f"Precomputed LMMSE filter W_({n_out_int}x{n_pilots}) @ h_ls_p "
                f"(8*n_out*N_p MAC FLOPs{genie_note}; Cholesky excluded via include_cholesky=False)."
            )

    total_flops = int(sum(breakdown.values()))
    return {
        "method": str(method),
        "pilot_mode": str(mode),
        "n_pilots": int(n_pilots),
        "n_out": n_out_int,
        "total_flops": total_flops,
        "mflops": float(total_flops / 1e6),
        "breakdown": breakdown,
        "notes": notes,
    }


def estimate_sp_frontend_flops() -> dict[str, Any]:
    """Return exact analytical real-valued FLOPs for SP-SepMixer Stage A front/post-processing."""
    breakdown = dict(STAGE_A_FLOPS_BREAKDOWN)
    total_flops = int(STAGE_A_TOTAL_FLOPS)
    return {
        "method": "sp_frontend_stage_a",
        "pilot_mode": "dmrs_only",
        "n_pilots": PILOT_COUNTS["dmrs_only"],
        "n_out": 576,
        "total_flops": total_flops,
        "mflops": float(total_flops / 1e6),
        "breakdown": breakdown,
        "notes": (
            "SP-SepMixer Stage A deterministic 144-RE blind SP front-end + output "
            "inverse-phase restoration (Comb-4 LS + rms_only + acyclic sigma_n_pre + "
            "gated phase alignment + 3x 60-pt IFFT / 25-tap v-shift window / 3x 240-pt FFT "
            "+ 4D blind z_sp + Z-score)."
        ),
    }


__all__ = [
    "PILOT_COUNTS",
    "SUPPORTED_CLASSICAL_METHODS",
    "estimate_classical_flops",
    "estimate_sp_frontend_flops",
]
