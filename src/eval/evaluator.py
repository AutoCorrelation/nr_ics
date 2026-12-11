"""Unified synthetic & real NRdump evaluation engine with fair classical baselines.

Evaluates any dictionary of named channel estimators (callable ``(rx_grid, meta) -> h_est``)
alongside classical 3GPP baselines (``LS + 2D Interp``, ``Practical 2D LMMSE``,
``Oracle 2D LMMSE``) on:
1. Synthetic Sionna / custom realizations (NMSE, EVM, Conditional/Overall BLER, MDR).
2. Read-only USRP B210 ``NRdump`` captures (raw evaluation + calibrated AWGN noise-loading
   SNR sweep with full OAI Pre-CE synchronization and PBCH CRC-24C decoding).

Intentionally does NOT import ``src.models.*`` so any PyTorch ``nn.Module`` wrapper or
callable estimator can be plugged in without circular dependencies.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, Union

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.baselines.lmmse import estimate_lmmse_oracle, estimate_lmmse_practical
from src.baselines.ls import (
    PilotMode,
    estimate_ls_interp,
    estimate_noise_variance_blind,
    extract_pilot_ls,
)
from src.data.channel import RealizationSample
from src.data.nrdump import (
    NUM_WINDOWS,
    WINDOW_20MS_SAMPLES,
    build_sync_config_from_json,
    discover_nrdump_files,
    load_nrdump_capture,
    read_nrdump_iq,
)
from src.eval.metrics import (
    decode_pbch_with_ce,
    nmse_full,
    nmse_pbch,
    summarize_bler_mdr,
)
from src.standard.sync import oai_ssb_pre_ce_sync

EstimatorFn = Callable[[np.ndarray, Mapping[str, Any]], np.ndarray]

_EPS: float = 1e-12


def make_classical_estimators(
    pilot_mode: PilotMode = "dmrs_only",
    *,
    nominal_delay_spread_ns: float = 100.0,
    nominal_doppler_hz: float = 5.0,
    include_oracle: bool = True,
) -> dict[str, EstimatorFn]:
    """Create classical channel estimator callables wired to ``src.baselines``.

    Parameters
    ----------
    pilot_mode : {"dmrs_only", "dmrs_pss_sss"}, default "dmrs_only"
        Pilot configuration (144 REs vs. 398 REs).
    nominal_delay_spread_ns : float, default 100.0
        Nominal RMS delay spread used by Practical 2D LMMSE.
    nominal_doppler_hz : float, default 5.0
        Nominal maximum Doppler shift used by Practical 2D LMMSE.
    include_oracle : bool, default True
        Whether to include ``"Oracle 2D LMMSE"``.

    Returns
    -------
    dict[str, EstimatorFn]
        Mapping of estimator display name to ``(rx_grid, meta) -> h_est [240, 4]``.
    """

    def _ls_est(rx_grid: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
        return estimate_ls_interp(
            rx_grid=rx_grid,
            pci=int(meta["pci"]),
            ssb_index=int(meta["ssb_index"]),
            pilot_mode=pilot_mode,
        )

    def _lmmse_practical(rx_grid: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
        nv_est = meta.get("nv_est")
        return estimate_lmmse_practical(
            rx_grid=rx_grid,
            pci=int(meta["pci"]),
            ssb_index=int(meta["ssb_index"]),
            noise_var=None if nv_est is None else float(nv_est),
            pilot_mode=pilot_mode,
            delay_spread_ns=nominal_delay_spread_ns,
            doppler_hz=nominal_doppler_hz,
        )

    def _lmmse_oracle(rx_grid: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
        pci = int(meta["pci"])
        ssb_index = int(meta["ssb_index"])
        ds_ns = float(meta.get("delay_spread_ns", nominal_delay_spread_ns))
        fd_hz = float(meta.get("doppler_hz", nominal_doppler_hz))
        nv_val = meta.get("nv_true")
        if nv_val is None:
            nv_val = meta.get("nv_est")
        if nv_val is None:
            nv_val = estimate_noise_variance_blind(rx_grid, pci, ssb_index)
        return estimate_lmmse_oracle(
            rx_grid=rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            delay_spread_ns=ds_ns,
            doppler_hz=fd_hz,
            noise_var=float(nv_val),
            pilot_mode=pilot_mode,
        )

    estimators: dict[str, EstimatorFn] = {
        "LS + 2D Interp": _ls_est,
        "Practical 2D LMMSE": _lmmse_practical,
    }
    if include_oracle:
        estimators["Oracle 2D LMMSE"] = _lmmse_oracle
    return estimators


def _unpack_synthetic_sample(sample: Union[RealizationSample, Mapping[str, Any]], idx: int) -> dict[str, Any]:
    """Normalize a ``RealizationSample`` or dict sample into a standard evaluation record."""
    if isinstance(sample, RealizationSample):
        rx_arr = np.asarray(sample.rx, dtype=np.complex128)
        h_arr = np.asarray(sample.h_true, dtype=np.complex128)
        rx_bursts = rx_arr if rx_arr.ndim == 3 else None
        rx_grid = rx_arr[-1] if rx_arr.ndim == 3 else rx_arr
        h_true = h_arr[-1] if h_arr.ndim == 3 else h_arr
        p = sample.params
        return {
            "realization_id": int(p.realization_id),
            "channel_model": str(p.channel_model),
            "rx": rx_grid,
            "rx_bursts": rx_bursts,
            "h_true": h_true,
            "pci": int(p.pci),
            "ssb_index": int(p.ssb_index),
            "snr_db": float(p.snr_db),
            "nv_true": float(sample.nv_true),
            "delay_spread_ns": float(p.delay_spread_ns),
            "doppler_hz": float(p.doppler_hz),
            "l_max": 8,
            "mib": None,
            "sync_ok": True,
            "pci_match": True,
        }

    if isinstance(sample, Mapping):
        rx_arr = np.asarray(sample["rx"], dtype=np.complex128)
        h_arr = np.asarray(sample["h_true"], dtype=np.complex128)
        rx_bursts = rx_arr if rx_arr.ndim == 3 else sample.get("rx_bursts")
        rx_grid = rx_arr[-1] if rx_arr.ndim == 3 else rx_arr
        h_true = h_arr[-1] if h_arr.ndim == 3 else h_arr

        sync_ok = bool(sample.get("sync_ok", sample.get("detected", True)))
        pci_match = bool(sample.get("pci_match", sync_ok)) and sync_ok
        return {
            "realization_id": int(sample.get("realization_id", idx)),
            "channel_model": str(sample.get("channel_model", "synthetic")),
            "rx": rx_grid,
            "rx_bursts": rx_bursts,
            "h_true": h_true,
            "pci": int(sample["pci"]),
            "ssb_index": int(sample["ssb_index"]),
            "snr_db": float(sample["snr_db"]),
            "nv_true": float(sample["nv_true"]),
            "delay_spread_ns": float(sample.get("delay_spread_ns", 100.0)),
            "doppler_hz": float(sample.get("doppler_hz", 5.0)),
            "l_max": int(sample.get("l_max", 8)),
            "mib": sample.get("mib"),
            "sync_ok": sync_ok,
            "pci_match": pci_match,
        }

    raise TypeError(
        f"Expected RealizationSample or Mapping, got {type(sample).__name__}"
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _plot_nmse_vs_snr(summary_rows: Sequence[Mapping[str, Any]], out_path: Path) -> None:
    by_est: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in summary_rows:
        snr = float(row["SNR_dB"])
        val = float(row["NMSE_PBCH_dB"])
        if math.isfinite(val):
            by_est[str(row["Estimator"])].append((snr, val))

    fig = Figure(figsize=(8, 5))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    for est_name, pts in by_est.items():
        pts.sort(key=lambda t: t[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker="o", linewidth=1.8, label=est_name)

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("PBCH NMSE (dB)")
    ax.set_title("PBCH Channel Estimation NMSE vs. SNR")
    ax.grid(True, linestyle="--", alpha=0.5)
    if by_est:
        ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_bler_mdr_vs_snr(
    summary_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
    title: str = "PBCH BLER & PSS/SSS MDR vs. SNR",
) -> None:
    by_est: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        by_est[str(row["Estimator"])].append(row)

    fig = Figure(figsize=(9, 5.5))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    mdr_plotted = False
    for est_name, rows in by_est.items():
        rows_sorted = sorted(rows, key=lambda r: float(r["SNR_dB"]))
        xs = [float(r["SNR_dB"]) for r in rows_sorted]
        cond_bler = [float(r["Conditional_BLER_Pct"]) for r in rows_sorted]
        over_bler = [float(r["Overall_BLER_Pct"]) for r in rows_sorted]

        ax.plot(xs, over_bler, marker="o", linewidth=1.8, label=f"{est_name} (Overall BLER)")
        ax.plot(
            xs,
            cond_bler,
            marker="s",
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
            label=f"{est_name} (Cond. BLER)",
        )

        if not mdr_plotted:
            mdr = [float(r["PSS_SSS_MDR_Strict_Pct"]) for r in rows_sorted]
            ax.plot(
                xs,
                mdr,
                marker="^",
                linestyle=":",
                color="black",
                linewidth=1.5,
                label="PSS/SSS MDR (Strict)",
            )
            mdr_plotted = True

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Error / Miss Rate (%)")
    ax.set_ylim(-2.0, 105.0)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.5)
    if by_est:
        ax.legend(fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def evaluate_synthetic(
    samples: Iterable[Union[RealizationSample, Mapping[str, Any]]],
    estimators: Mapping[str, EstimatorFn],
    out_dir: Union[str, Path, None] = None,
    list_size: int = 8,
    eval_bler: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate named channel estimators on synthetic SSB realizations.

    Parameters
    ----------
    samples : Iterable[RealizationSample | Mapping[str, Any]]
        Synthetic SSB realizations.
    estimators : Mapping[str, EstimatorFn]
        Dictionary mapping estimator name to callable ``(rx_grid, meta) -> h_est [240, 4]``.
    out_dir : str | Path | None, optional
        If provided, writes ``eval_synthetic_trials.csv``, ``eval_synthetic_summary.csv``,
        ``nmse_vs_snr.png``, and (when ``eval_bler=True``) ``bler_mdr_vs_snr.png``.
    list_size : int, default 8
        Polar SCL decoder list size for PBCH decoding.
    eval_bler : bool, default True
        When ``False``, skips ``decode_pbch_with_ce`` (Polar SCL) for ~30x faster
        NMSE-only evaluation, recording ``NaN`` for BLER and EVM.

    Returns
    -------
    tuple[list[dict[str, Any]], list[dict[str, Any]]]
        ``(trial_rows, summary_rows)``.
    """
    sample_list = [_unpack_synthetic_sample(s, idx) for idx, s in enumerate(samples)]
    trial_rows: list[dict[str, Any]] = []

    for trial_idx, rec in enumerate(sample_list):
        rx_grid = rec["rx"]
        h_true = rec["h_true"]
        pci = rec["pci"]
        ssb_index = rec["ssb_index"]
        snr_db = rec["snr_db"]
        nv_true = rec["nv_true"]
        l_max = rec["l_max"]
        sync_ok = rec["sync_ok"]
        pci_match = rec["pci_match"]

        nv_blind = estimate_noise_variance_blind(rx_grid, pci, ssb_index)

        base_meta: dict[str, Any] = {
            "pci": pci,
            "ssb_index": ssb_index,
            "snr_db": snr_db,
            "nv_true": nv_true,
            "nv_est": nv_blind,
            "delay_spread_ns": rec["delay_spread_ns"],
            "doppler_hz": rec["doppler_hz"],
            "l_max": l_max,
            "channel_model": rec["channel_model"],
            "realization_id": rec["realization_id"],
            "rx_bursts": rec["rx_bursts"],
        }

        for est_name, est_fn in estimators.items():
            h_est = np.asarray(est_fn(rx_grid, base_meta), dtype=np.complex128)
            pbch_lin, pbch_db = nmse_pbch(h_est, h_true, pci)
            full_lin, full_db = nmse_full(h_est, h_true)

            if eval_bler and sync_ok:
                dec = decode_pbch_with_ce(
                    rx_grid=rx_grid,
                    h_est=h_est,
                    pci=pci,
                    ssb_index=ssb_index,
                    noise_var=nv_true,
                    l_max=l_max,
                    list_size=list_size,
                )
                crc_ok = bool(dec["crc_ok"])
                block_error: int | float = int(dec["block_error"])
                evm_pct = float(dec["evm_percent"])
                sfn_lsb = int(dec["sfn_lsb"])
                hrf = int(dec["hrf"])
            elif not eval_bler:
                crc_ok = False
                block_error = float("nan")
                evm_pct = float("nan")
                sfn_lsb = -1
                hrf = -1
            else:
                crc_ok = False
                block_error = 1
                evm_pct = float("nan")
                sfn_lsb = -1
                hrf = -1

            trial_rows.append(
                {
                    "estimator": est_name,
                    "trial_idx": trial_idx,
                    "realization_id": rec["realization_id"],
                    "channel_model": rec["channel_model"],
                    "snr_db": snr_db,
                    "pci": pci,
                    "ssb_index": ssb_index,
                    "delay_spread_ns": rec["delay_spread_ns"],
                    "doppler_hz": rec["doppler_hz"],
                    "nv_true": nv_true,
                    "detected": sync_ok,
                    "pci_match": pci_match,
                    "nmse_pbch_lin": pbch_lin,
                    "nmse_pbch_db": pbch_db,
                    "nmse_full_lin": full_lin,
                    "nmse_full_db": full_db,
                    "crc_ok": crc_ok,
                    "block_error": block_error,
                    "evm_percent": evm_pct,
                    "sfn_lsb": sfn_lsb,
                    "hrf": hrf,
                }
            )

    # Group per-trial rows by (estimator, rounded SNR_dB)
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in trial_rows:
        snr_key = round(float(row["snr_db"]), 2)
        grouped[(str(row["estimator"]), snr_key)].append(row)

    summary_rows: list[dict[str, Any]] = []
    for (est_name, snr_key) in sorted(grouped.keys(), key=lambda k: (k[0], k[1])):
        grp_rows = grouped[(est_name, snr_key)]
        if eval_bler:
            agg = summarize_bler_mdr(grp_rows)
            summary_rows.append(
                {
                    "Estimator": est_name,
                    "SNR_dB": snr_key,
                    "N_Trials": agg["n_trials"],
                    "N_Detected": agg["n_detected"],
                    "NMSE_PBCH_dB": agg["mean_nmse_pbch_db"],
                    "NMSE_Full_dB": agg["mean_nmse_full_db"],
                    "Conditional_BLER_Pct": agg["conditional_bler_pct"],
                    "Overall_BLER_Pct": agg["overall_bler_pct"],
                    "PSS_SSS_MDR_Strict_Pct": agg["pss_sss_mdr_strict_pct"],
                    "PSS_SSS_MDR_NoDetect_Pct": agg["pss_sss_mdr_nodetect_pct"],
                    "EVM_Pct": agg["mean_evm_pct"],
                }
            )
        else:
            n_trials = len(grp_rows)
            n_detected = sum(1 for r in grp_rows if bool(r.get("detected", True)))
            n_correct_pci = sum(
                1
                for r in grp_rows
                if bool(r.get("detected", True)) and bool(r.get("pci_match", True))
            )
            pbch_dbs = [
                float(r["nmse_pbch_db"])
                for r in grp_rows
                if math.isfinite(float(r["nmse_pbch_db"]))
            ]
            full_dbs = [
                float(r["nmse_full_db"])
                for r in grp_rows
                if math.isfinite(float(r["nmse_full_db"]))
            ]
            summary_rows.append(
                {
                    "Estimator": est_name,
                    "SNR_dB": snr_key,
                    "N_Trials": n_trials,
                    "N_Detected": n_detected,
                    "NMSE_PBCH_dB": float(np.mean(pbch_dbs)) if pbch_dbs else float("nan"),
                    "NMSE_Full_dB": float(np.mean(full_dbs)) if full_dbs else float("nan"),
                    "Conditional_BLER_Pct": float("nan"),
                    "Overall_BLER_Pct": float("nan"),
                    "PSS_SSS_MDR_Strict_Pct": (
                        100.0 * (1.0 - n_correct_pci / n_trials) if n_trials else float("nan")
                    ),
                    "PSS_SSS_MDR_NoDetect_Pct": (
                        100.0 * (1.0 - n_detected / n_trials) if n_trials else float("nan")
                    ),
                    "EVM_Pct": float("nan"),
                }
            )

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        _write_csv(out_path / "eval_synthetic_trials.csv", trial_rows)
        _write_csv(out_path / "eval_synthetic_summary.csv", summary_rows)
        _plot_nmse_vs_snr(summary_rows, out_path / "nmse_vs_snr.png")
        if eval_bler:
            _plot_bler_mdr_vs_snr(summary_rows, out_path / "bler_mdr_vs_snr.png")

    return trial_rows, summary_rows


def evaluate_nrdump(
    nrdump_root: Union[str, Path],
    estimators: Mapping[str, EstimatorFn],
    snr_grid_db: Sequence[float] | None = None,
    repeats: int = 3,
    out_dir: Union[str, Path, None] = None,
    seed: int = 42,
    max_captures: int | None = None,
    list_size: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate channel estimators on real USRP B210 ``NRdump`` captures (strictly Read-Only).

    Evaluates all estimators on the raw captured 20 ms windows, and when ``snr_grid_db``
    is provided, performs a calibrated time-domain AWGN Noise-Loading SNR sweep with
    full OAI Pre-CE synchronization, blind noise variance re-estimation, and PBCH CRC-24C
    decoding to measure real-signal ``Conditional_BLER_Pct``, ``Overall_BLER_Pct``,
    ``PSS_SSS_MDR_Strict_Pct``, and ``EVM_Pct``.

    NEVER writes to or modifies any file inside ``nrdump_root``.

    Returns
    -------
    tuple[list[dict[str, Any]], list[dict[str, Any]]]
        ``(raw_rows, sweep_rows)``.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    pairs = discover_nrdump_files(nrdump_root)
    if max_captures is not None:
        if max_captures < 0:
            raise ValueError(f"max_captures must be >= 0, got {max_captures}")
        pairs = pairs[:max_captures]

    rng = np.random.default_rng(seed)
    raw_rows: list[dict[str, Any]] = []
    sweep_trial_rows: list[dict[str, Any]] = []

    for dat_path, json_path in pairs:
        # Strictly read-only load & sync of K=2 consecutive 20 ms windows
        cap = load_nrdump_capture(dat_path, json_path, dtype=np.complex128)
        sync_cfg = build_sync_config_from_json(cap.json_metadata, use_target_pci=False)
        l_max = int(sync_cfg.Lmax)
        target_pci_raw = cap.json_metadata.get("sync_parameters", {}).get("target_pci")
        target_pci = int(target_pci_raw) if target_pci_raw is not None else None

        # Precompute clean per-window signal power & noise variance for raw eval and sweep
        clean_window_stats: list[tuple[bool, float, float, int]] = []

        for win_idx, win in enumerate(cap.windows):
            rx_grid = cap.ssb_grids[win_idx]
            detected = bool(win.success and win.pci >= 0 and win.ssb_index >= 0)
            pci_match = bool(
                detected and (target_pci is None or int(win.pci) == target_pci)
            )

            if detected:
                nv_clean = estimate_noise_variance_blind(rx_grid, win.pci, win.ssb_index)
                _, _, h_ls_p = extract_pilot_ls(
                    rx_grid, win.pci, win.ssb_index, pilot_mode="dmrs_only"
                )
                raw_pow = float(np.mean(np.abs(h_ls_p) ** 2))
                sig_pow = max(raw_pow - nv_clean, _EPS)
                est_snr_db = float(10.0 * math.log10(sig_pow / max(nv_clean, _EPS)))
                ref_pci = target_pci if target_pci is not None else int(win.pci)
                clean_window_stats.append((True, sig_pow, nv_clean, ref_pci))
            else:
                nv_clean = float("nan")
                est_snr_db = float("nan")
                clean_window_stats.append((False, 0.0, 0.0, target_pci if target_pci is not None else -1))

            for est_name, est_fn in estimators.items():
                if detected:
                    meta: dict[str, Any] = {
                        "pci": int(win.pci),
                        "ssb_index": int(win.ssb_index),
                        "nv_est": nv_clean,
                        "l_max": l_max,
                        "cfo_hz": float(win.cfo_hz),
                        "file_id": cap.file_id,
                        "operator": cap.operator,
                        "window_index": win_idx,
                        "rx_bursts": cap.ssb_grids,
                    }
                    h_est = np.asarray(est_fn(rx_grid, meta), dtype=np.complex128)
                    dec = decode_pbch_with_ce(
                        rx_grid=rx_grid,
                        h_est=h_est,
                        pci=int(win.pci),
                        ssb_index=int(win.ssb_index),
                        noise_var=nv_clean,
                        l_max=l_max,
                        list_size=list_size,
                    )
                    crc_ok = bool(dec["crc_ok"])
                    block_error = int(dec["block_error"])
                    evm_pct = float(dec["evm_percent"])
                    sfn_lsb = int(dec["sfn_lsb"])
                    hrf = int(dec["hrf"])
                else:
                    crc_ok = False
                    block_error = 1
                    evm_pct = float("nan")
                    sfn_lsb = -1
                    hrf = -1

                raw_rows.append(
                    {
                        "estimator": est_name,
                        "file_id": cap.file_id,
                        "operator": cap.operator,
                        "window_index": win_idx,
                        "detected": detected,
                        "pci": int(win.pci),
                        "pci_match": pci_match,
                        "ssb_index": int(win.ssb_index),
                        "est_snr_db": est_snr_db,
                        "nv_est": nv_clean,
                        "crc_ok": crc_ok,
                        "block_error": block_error,
                        "evm_percent": evm_pct,
                        "sfn_lsb": sfn_lsb,
                        "hrf": hrf,
                    }
                )

        # AWGN Noise-Loading SNR Sweep (strictly read-only IQ read)
        if snr_grid_db is not None and len(snr_grid_db) > 0:
            iq = read_nrdump_iq(dat_path)
            for win_idx in range(min(NUM_WINDOWS, len(clean_window_stats))):
                usable, sig_pow, nv_clean, ref_pci = clean_window_stats[win_idx]
                if not usable or sig_pow <= 0.0:
                    continue

                start = win_idx * WINDOW_20MS_SAMPLES
                end = start + WINDOW_20MS_SAMPLES
                win_iq = iq[start:end]

                for target_snr in snr_grid_db:
                    target_snr_f = float(target_snr)
                    # Unitary FFT preserves complex AWGN variance 1:1 between time & RE domains
                    nv_target = sig_pow / (10.0 ** (target_snr_f / 10.0))
                    nv_add = max(nv_target - nv_clean, 0.0)
                    noise_std = math.sqrt(nv_add / 2.0)

                    for rep in range(repeats):
                        if noise_std > 0.0:
                            awgn = noise_std * (
                                rng.standard_normal(win_iq.size)
                                + 1j * rng.standard_normal(win_iq.size)
                            )
                            noisy_iq = win_iq + awgn
                        else:
                            noisy_iq = win_iq

                        sync_out = oai_ssb_pre_ce_sync(
                            noisy_iq, sync_cfg, include_pilots=False
                        )
                        if sync_out.cell_detected and sync_out.best_ssb:
                            noisy_grid_ant = sync_out.extract_ssb_grid(
                                sync_cfg.ssb_start_subcarrier
                            )
                            assert noisy_grid_ant is not None
                            noisy_grid = noisy_grid_ant[0].astype(np.complex128)
                            det_pci = int(sync_out.nid_cell)
                            det_ssb = int(sync_out.best_ssb[0].i_ssb)
                            detected = True
                            pci_match = (ref_pci < 0) or (det_pci == ref_pci)
                            nv_est = estimate_noise_variance_blind(
                                noisy_grid, det_pci, det_ssb
                            )
                        else:
                            noisy_grid = None
                            det_pci = -1
                            det_ssb = -1
                            detected = False
                            pci_match = False
                            nv_est = float("nan")

                        for est_name, est_fn in estimators.items():
                            if detected and noisy_grid is not None:
                                meta_sw: dict[str, Any] = {
                                    "pci": det_pci,
                                    "ssb_index": det_ssb,
                                    "nv_est": nv_est,
                                    "l_max": l_max,
                                    "snr_db": target_snr_f,
                                    "file_id": cap.file_id,
                                    "operator": cap.operator,
                                    "window_index": win_idx,
                                    "repeat": rep,
                                }
                                h_est = np.asarray(
                                    est_fn(noisy_grid, meta_sw), dtype=np.complex128
                                )
                                dec = decode_pbch_with_ce(
                                    rx_grid=noisy_grid,
                                    h_est=h_est,
                                    pci=det_pci,
                                    ssb_index=det_ssb,
                                    noise_var=nv_est,
                                    l_max=l_max,
                                    list_size=list_size,
                                )
                                crc_ok = bool(dec["crc_ok"])
                                block_error = int(dec["block_error"])
                                evm_pct = float(dec["evm_percent"])
                            else:
                                crc_ok = False
                                block_error = 1
                                evm_pct = float("nan")

                            sweep_trial_rows.append(
                                {
                                    "estimator": est_name,
                                    "snr_db": target_snr_f,
                                    "file_id": cap.file_id,
                                    "window_index": win_idx,
                                    "repeat": rep,
                                    "detected": detected,
                                    "pci_match": pci_match,
                                    "crc_ok": crc_ok,
                                    "block_error": block_error,
                                    "evm_percent": evm_pct,
                                }
                            )

    # Summarize sweep trials by (estimator, snr_db)
    sweep_grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in sweep_trial_rows:
        sweep_grouped[(str(row["estimator"]), round(float(row["snr_db"]), 2))].append(row)

    sweep_rows: list[dict[str, Any]] = []
    for (est_name, snr_key) in sorted(sweep_grouped.keys(), key=lambda k: (k[0], k[1])):
        agg = summarize_bler_mdr(sweep_grouped[(est_name, snr_key)])
        sweep_rows.append(
            {
                "Estimator": est_name,
                "SNR_dB": snr_key,
                "N_Trials": agg["n_trials"],
                "N_Detected": agg["n_detected"],
                "Conditional_BLER_Pct": agg["conditional_bler_pct"],
                "Overall_BLER_Pct": agg["overall_bler_pct"],
                "PSS_SSS_MDR_Strict_Pct": agg["pss_sss_mdr_strict_pct"],
                "PSS_SSS_MDR_NoDetect_Pct": agg["pss_sss_mdr_nodetect_pct"],
                "EVM_Pct": agg["mean_evm_pct"],
            }
        )

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        _write_csv(out_path / "eval_nrdump_raw.csv", raw_rows)
        if snr_grid_db is not None and sweep_rows:
            _write_csv(out_path / "eval_nrdump_sweep.csv", sweep_rows)
            _plot_bler_mdr_vs_snr(
                sweep_rows,
                out_path / "nrdump_bler_vs_snr.png",
                title="NRdump AWGN Noise-Loading: PBCH BLER & PSS/SSS MDR vs. SNR",
            )

    return raw_rows, sweep_rows


__all__ = [
    "EstimatorFn",
    "make_classical_estimators",
    "evaluate_synthetic",
    "evaluate_nrdump",
]
