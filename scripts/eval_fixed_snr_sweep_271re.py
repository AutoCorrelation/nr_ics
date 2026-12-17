"""Fixed-SNR 1D Parametric Sensitivity Sweep for 271-RE CDL-C/D SSB Estimators.

Isolates one physical channel/impairment parameter at a time around a fixed
baseline operating point (delay_spread_ns=100.0, ue_speed_kmh=30.0, cfo_hz=0.0,
sto_samples=0.0) at fixed SNRs (default: -6 dB, -8 dB) across CDL-C and CDL-D:
  1. Delay Spread (ns): [50, 100, 150, 200, 300, 400]
  2. UE Speed (km/h):   [0, 3, 15, 30, 60, 100, 150]
  3. Residual CFO (Hz): [-600, -400, -200, 0, 200, 400, 600]
  4. Residual STO (samples): [-8, -6, -4, -2, 0, 2, 4, 6, 8]

Evaluates all 5 DL models in ``configs/benchmark_fair_271re_cdl.json`` alongside
``ls_interp_271``, ``ideal_lmmse_271``, and ``true_channel`` (BLER/EVM only;
``true_channel`` is strictly excluded from NMSE tables and plots per AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_bler_waterfall_271re_cdl import (
    METHOD_STYLE,
    EstimatorBundle271,
    _build_all_method_labels,
    _init_decode_worker,
    _parallel_decode_grids,
    _resolve_repo_path,
    build_model_from_cfg_271,  # noqa: F401 - re-exported per specification
)
from scripts.generate_data import make_3gpp_tx_grid_fn
from scripts.run_3gpp_3p5g_dl_benchmark import _write_csv, _write_json_strict
from scripts.verify_classical_baselines_3gpp import (
    _build_td_generator,
    _get_or_build_oracle_cov,
)
from src.data.td_channel import (
    SionnaTDSSBChannelGenerator,
    TDRealizationParams,
    kmh_to_mps,
    speed_mps_to_doppler_hz,
)
from src.eval.metrics import nmse_pbch_dmrs_576

BASELINE_DELAY_SPREAD_NS: float = 100.0
BASELINE_UE_SPEED_KMH: float = 30.0
BASELINE_CFO_HZ: float = 0.0
BASELINE_STO_SAMPLES: float = 0.0

CHANNEL_MODELS: Tuple[str, str] = ("CDL-C", "CDL-D")

SWEEP_AXES_FULL: Tuple[Tuple[str, List[float]], ...] = (
    ("delay_spread_ns", [50.0, 100.0, 150.0, 200.0, 300.0, 400.0]),
    ("ue_speed_kmh", [0.0, 3.0, 15.0, 30.0, 60.0, 100.0, 150.0]),
    ("cfo_hz", [-600.0, -400.0, -200.0, 0.0, 200.0, 400.0, 600.0]),
    ("sto_samples", [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0]),
)

SWEEP_AXES_SMOKE: Tuple[Tuple[str, List[float]], ...] = (
    ("delay_spread_ns", [50.0, 100.0, 300.0]),
    ("ue_speed_kmh", [0.0, 30.0, 100.0]),
    ("cfo_hz", [-400.0, 0.0, 400.0]),
    ("sto_samples", [-4.0, 0.0, 4.0]),
)

SWEEP_AXIS_META: Dict[str, Tuple[str, str]] = {
    "delay_spread_ns": ("Delay Spread", "Delay Spread [ns]"),
    "ue_speed_kmh": ("UE Speed", "UE Speed [km/h]"),
    "cfo_hz": ("Residual CFO", "Residual CFO [Hz]"),
    "sto_samples": ("Residual STO", "Residual STO [samples]"),
}

CSV_FIELDNAMES: Tuple[str, ...] = (
    "snr_db",
    "sweep_var",
    "sweep_val",
    "method_key",
    "method",
    "n_trials",
    "mean_bler_pct",
    "mean_nmse_576_db",
    "mean_evm_pct",
    "cdl_c_bler_pct",
    "cdl_d_bler_pct",
    "cdl_c_nmse_db",
    "cdl_d_nmse_db",
)


def _sample_isolated_operating_params(
    gen: SionnaTDSSBChannelGenerator,
    channel_model: str,
    delay_spread_ns: float,
    ue_speed_kmh: float,
    snr_db: float,
    cfo_hz: float,
    sto_samples: float,
    realization_id: int,
) -> TDRealizationParams:
    """Construct ``TDRealizationParams`` with randomized PCI/SSB and isolated CFO/STO."""
    p = gen.sample_params(realization_id=int(realization_id), channel_model_override=str(channel_model))
    speed_mps = kmh_to_mps(float(ue_speed_kmh))
    doppler_hz = speed_mps_to_doppler_hz(speed_mps, gen.config.carrier_frequency_hz)
    return TDRealizationParams(
        realization_id=int(realization_id),
        channel_model=str(channel_model),
        snr_db=float(snr_db),
        delay_spread_ns=float(delay_spread_ns),
        ue_speed_kmh=float(ue_speed_kmh),
        ue_speed_mps=float(speed_mps),
        doppler_hz=float(doppler_hz),
        pci=int(p.pci),
        ssb_index=int(p.ssb_index),
        cfo_bs_hz=0.0,
        cfo_ue_hz=0.0,
        cfo_hz=float(cfo_hz),
        sto_samples=float(sto_samples),
    )


def _parse_snr_list(snr_list_str: str) -> List[float]:
    vals = [float(tok.strip()) for tok in snr_list_str.split(",") if tok.strip()]
    if not vals:
        raise ValueError("--snr-list must contain at least one SNR value")
    return vals


def _resolve_point_params(sweep_var: str, sweep_val: float) -> Tuple[float, float, float, float]:
    """Return ``(delay_spread_ns, ue_speed_kmh, cfo_hz, sto_samples)`` with single-var isolation."""
    ds_ns = BASELINE_DELAY_SPREAD_NS
    spd_kmh = BASELINE_UE_SPEED_KMH
    cfo_hz = BASELINE_CFO_HZ
    sto_samples = BASELINE_STO_SAMPLES
    if sweep_var == "delay_spread_ns":
        ds_ns = float(sweep_val)
    elif sweep_var == "ue_speed_kmh":
        spd_kmh = float(sweep_val)
    elif sweep_var == "cfo_hz":
        cfo_hz = float(sweep_val)
    elif sweep_var == "sto_samples":
        sto_samples = float(sweep_val)
    else:
        raise ValueError(f"Unsupported sweep_var: {sweep_var!r}")
    return ds_ns, spd_kmh, cfo_hz, sto_samples


def run_fixed_snr_sweeps(
    bundle: EstimatorBundle271,
    *,
    method_labels: Mapping[str, str],
    snr_list: Sequence[float],
    sweep_axes: Sequence[Tuple[str, Sequence[float]]],
    trials_per_model: int,
    cal_trials: int,
    sweep_seed: int,
    batch_size: int,
    list_size: int,
    num_workers: int,
    device_str: str,
) -> List[Dict[str, Any]]:
    """Run 1D isolated parametric sensitivity sweeps at each fixed SNR."""
    gen = _build_td_generator(seed=int(sweep_seed), device=device_str)
    tx_fn = make_3gpp_tx_grid_fn(seed=int(sweep_seed))
    n_fft, n_cp, fs_hz = gen.config.n_fft, gen.config.n_cp, gen.config.sampling_frequency_hz

    cov_cache: Dict[Tuple[str, float, float], np.ndarray] = {}
    realization_counter = 900_000
    rows: List[Dict[str, Any]] = []

    use_pool = int(num_workers) > 1 and (len(CHANNEL_MODELS) * int(trials_per_model)) >= 512
    pool_ctx = (
        ProcessPoolExecutor(max_workers=int(num_workers), initializer=_init_decode_worker)
        if use_pool
        else nullcontext(None)
    )
    with pool_ctx as decode_pool:
        for snr_db in snr_list:
            for sweep_var, sweep_vals in sweep_axes:
                print(
                    f"  [Sweep] SNR={snr_db:+.1f} dB | var={sweep_var} "
                    f"({len(sweep_vals)} pts x {trials_per_model}/model)..."
                )
                for sweep_val in sweep_vals:
                    ds_ns, spd_kmh, cfo_hz, sto_samples = _resolve_point_params(sweep_var, float(sweep_val))

                    params_all: List[TDRealizationParams] = []
                    oracle_keys: List[Tuple[str, float, float]] = []
                    model_tags: List[str] = []

                    for ch_model in CHANNEL_MODELS:
                        cov_key = (ch_model, float(ds_ns), float(spd_kmh))
                        _get_or_build_oracle_cov(
                            cov_cache,
                            ch_model,
                            ds_ns,
                            spd_kmh,
                            cal_trials,
                            int(sweep_seed),
                            int(batch_size),
                            device_str,
                        )
                        for _ in range(trials_per_model):
                            params_all.append(
                                _sample_isolated_operating_params(
                                    gen=gen,
                                    channel_model=ch_model,
                                    delay_spread_ns=ds_ns,
                                    ue_speed_kmh=spd_kmh,
                                    snr_db=float(snr_db),
                                    cfo_hz=cfo_hz,
                                    sto_samples=sto_samples,
                                    realization_id=realization_counter,
                                )
                            )
                            oracle_keys.append(cov_key)
                            model_tags.append(ch_model)
                            realization_counter += 1

                    samples_all = gen.generate_batch(
                        params_list=params_all,
                        tx_grid_fn=tx_fn,
                        batch_size=int(batch_size),
                        add_noise=True,
                    )

                    n_tot = len(samples_all)
                    rx_grids = [s.rx[0] for s in samples_all]
                    ht_grids = [s.h_true[0] for s in samples_all]
                    pcis = [int(s.params.pci) for s in samples_all]
                    ssb_indices = [int(s.params.ssb_index) for s in samples_all]
                    nv_list = [float(s.nv_true) for s in samples_all]
                    cfo_list = [float(s.params.cfo_hz) for s in samples_all]
                    sto_list = [float(s.params.sto_samples) for s in samples_all]

                    grids_by_mk = bundle.estimate_all_grids(
                        rx_grids,
                        ht_grids,
                        pcis,
                        ssb_indices,
                        nv_list,
                        oracle_covs_by_key=cov_cache,
                        oracle_keys=oracle_keys,
                        cfo_hz=cfo_list,
                        sto_samples=sto_list,
                        n_fft=n_fft,
                        n_cp=n_cp,
                        fs_hz=fs_hz,
                    )

                    mask_c = np.array([m == "CDL-C" for m in model_tags], dtype=bool)
                    mask_d = np.array([m == "CDL-D" for m in model_tags], dtype=bool)

                    for mk, label in method_labels.items():
                        est_grids = grids_by_mk[mk]
                        bler_arr, evm_arr = _parallel_decode_grids(
                            rx_grids,
                            est_grids,
                            pcis,
                            ssb_indices,
                            nv_list,
                            list_size=int(list_size),
                            num_workers=int(num_workers),
                            decode_pool=decode_pool,
                        )
                        is_true = mk == "true_channel"
                        if not is_true:
                            nmse_arr = np.array(
                                [nmse_pbch_dmrs_576(est_grids[i], ht_grids[i])[1] for i in range(n_tot)],
                                dtype=np.float64,
                            )
                            mean_nmse_db: Any = float(np.mean(nmse_arr))
                            cdl_c_nmse_db: Any = float(np.mean(nmse_arr[mask_c]))
                            cdl_d_nmse_db: Any = float(np.mean(nmse_arr[mask_d]))
                        else:
                            mean_nmse_db = ""
                            cdl_c_nmse_db = ""
                            cdl_d_nmse_db = ""

                        rows.append(
                            {
                                "snr_db": float(snr_db),
                                "sweep_var": sweep_var,
                                "sweep_val": float(sweep_val),
                                "method_key": mk,
                                "method": label,
                                "n_trials": n_tot,
                                "mean_bler_pct": 100.0 * float(np.mean(bler_arr)),
                                "mean_nmse_576_db": mean_nmse_db,
                                "mean_evm_pct": float(np.mean(evm_arr)),
                                "cdl_c_bler_pct": 100.0 * float(np.mean(bler_arr[mask_c])),
                                "cdl_d_bler_pct": 100.0 * float(np.mean(bler_arr[mask_d])),
                                "cdl_c_nmse_db": cdl_c_nmse_db,
                                "cdl_d_nmse_db": cdl_d_nmse_db,
                            }
                        )

    return rows


def _plot_sweep_metric_grid(
    out_path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    methods: Mapping[str, str],
    snr_list: Sequence[float],
    sweep_axes: Sequence[Tuple[str, Sequence[float]]],
    metric_key: str,
    ylabel_unit: str,
    suptitle: str,
    ylim: Optional[Tuple[float, float]] = None,
    hline_y: Optional[float] = None,
) -> str:
    """Render and save a 2D (SNR x sweep_var) line-plot grid for one metric."""
    default_style = {"color": "#bcbd22", "marker": "o", "linestyle": "-", "linewidth": 1.8}
    n_rows, n_cols = len(snr_list), len(sweep_axes)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.6 * n_cols, 3.8 * n_rows), dpi=200, squeeze=False
    )
    for r_idx, snr_db in enumerate(snr_list):
        for c_idx, (sweep_var, _) in enumerate(sweep_axes):
            ax = axes[r_idx, c_idx]
            title_var, xlabel_var = SWEEP_AXIS_META[sweep_var]
            sub = [
                row
                for row in rows
                if abs(float(row["snr_db"]) - float(snr_db)) < 1e-6 and row["sweep_var"] == sweep_var
            ]
            for mk, label in methods.items():
                pts = sorted(
                    (row for row in sub if row["method_key"] == mk and row[metric_key] != ""),
                    key=lambda z: float(z["sweep_val"]),
                )
                xs = [float(p["sweep_val"]) for p in pts]
                ys = [float(p[metric_key]) for p in pts]
                ax.plot(xs, ys, label=label, **METHOD_STYLE.get(mk, default_style), markersize=4.0)
            if ylim is not None:
                ax.set_ylim(*ylim)
            if hline_y is not None:
                ax.axhline(hline_y, color="#aaaaaa", linestyle="--", linewidth=0.9)
            if r_idx == 0:
                ax.set_title(title_var, fontsize=11, fontweight="bold")
            if r_idx == n_rows - 1:
                ax.set_xlabel(xlabel_var, fontsize=9.5)
            if c_idx == 0:
                ax.set_ylabel(f"SNR = {snr_db:+.0f} dB\n{ylabel_unit}", fontsize=9.5)
            ax.grid(True, alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.3, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_fixed_snr_sweeps(
    out_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    method_labels: Mapping[str, str],
    snr_list: Sequence[float],
    sweep_axes: Sequence[Tuple[str, Sequence[float]]],
    trials_per_model: int,
) -> Dict[str, str]:
    """Generate 2D grid plots (rows=SNRs, cols=4 sweep variables) for BLER and NMSE."""
    nmse_methods = {mk: lbl for mk, lbl in method_labels.items() if mk != "true_channel"}
    return {
        "plot_fixed_snr_bler_sweeps_png": _plot_sweep_metric_grid(
            out_dir / "plot_fixed_snr_bler_sweeps.png",
            rows,
            methods=method_labels,
            snr_list=snr_list,
            sweep_axes=sweep_axes,
            metric_key="mean_bler_pct",
            ylabel_unit="Conditional BLER [%]",
            suptitle=(
                f"271-RE CDL-C/D Fixed-SNR 1D Sensitivity: PBCH Conditional BLER "
                f"(N={trials_per_model}/model/pt)"
            ),
            ylim=(-2.0, 105.0),
            hline_y=10.0,
        ),
        "plot_fixed_snr_nmse_sweeps_png": _plot_sweep_metric_grid(
            out_dir / "plot_fixed_snr_nmse_sweeps.png",
            rows,
            methods=nmse_methods,
            snr_list=snr_list,
            sweep_axes=sweep_axes,
            metric_key="mean_nmse_576_db",
            ylabel_unit="Mean 576-RE NMSE [dB]",
            suptitle=(
                f"271-RE CDL-C/D Fixed-SNR 1D Sensitivity: 576-RE NMSE "
                f"(N={trials_per_model}/model/pt)"
            ),
        ),
    }


def _append_sweep_table(
    lines: List[str],
    *,
    heading: str,
    rows: Sequence[Mapping[str, Any]],
    methods: Mapping[str, str],
    snr_db: float,
    sweep_var: str,
    sweep_vals: Sequence[float],
    metric_key: str,
    val_fmt: str,
) -> None:
    """Append one Markdown sweep table for a given (SNR, sweep_var, metric)."""
    val_headers = [f"{float(v):g}" for v in sweep_vals]
    lines.extend([
        "",
        heading,
        "| Method | " + " | ".join(val_headers) + " |",
        "| :--- | " + " | ".join("---:" for _ in val_headers) + " |",
    ])
    sub = [
        r
        for r in rows
        if abs(float(r["snr_db"]) - float(snr_db)) < 1e-6 and r["sweep_var"] == sweep_var
    ]
    for mk, label in methods.items():
        cells = []
        for v in sweep_vals:
            hit = [
                r
                for r in sub
                if abs(float(r["sweep_val"]) - float(v)) < 1e-6
                and r["method_key"] == mk
                and r[metric_key] != ""
            ]
            cells.append(val_fmt.format(float(hit[0][metric_key])) if hit else "N/A")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")


def write_fixed_snr_sweep_report(
    out_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    method_labels: Mapping[str, str],
    snr_list: Sequence[float],
    sweep_axes: Sequence[Tuple[str, Sequence[float]]],
    trials_per_model: int,
) -> Path:
    """Write Markdown report summarizing BLER and NMSE across all 1D sweep axes."""
    lines: List[str] = [
        "# 271-RE CDL-C/D Fixed-SNR 1D Parametric Sensitivity Sweep Report",
        "",
        f"- **Baseline operating point**: `delay_spread_ns={BASELINE_DELAY_SPREAD_NS}`, "
        f"`ue_speed_kmh={BASELINE_UE_SPEED_KMH}`, `cfo_hz={BASELINE_CFO_HZ}`, `sto_samples={BASELINE_STO_SAMPLES}`",
        f"- **Trials per point**: {trials_per_model} CDL-C + {trials_per_model} CDL-D = {2 * trials_per_model} total",
        f"- **Fixed SNRs**: {', '.join(f'{s:+.0f} dB' for s in snr_list)}",
        "",
    ]

    nmse_methods = {mk: lbl for mk, lbl in method_labels.items() if mk != "true_channel"}

    for snr_db in snr_list:
        lines.append(f"## SNR = {snr_db:+.0f} dB")
        for sweep_var, sweep_vals in sweep_axes:
            title_var, _ = SWEEP_AXIS_META[sweep_var]
            _append_sweep_table(
                lines,
                heading=f"### {title_var} (`{sweep_var}`) — Conditional BLER (%)",
                rows=rows,
                methods=method_labels,
                snr_db=snr_db,
                sweep_var=sweep_var,
                sweep_vals=sweep_vals,
                metric_key="mean_bler_pct",
                val_fmt="{:.1f}%",
            )
            _append_sweep_table(
                lines,
                heading=f"### {title_var} (`{sweep_var}`) — Mean 576-RE NMSE (dB)",
                rows=rows,
                methods=nmse_methods,
                snr_db=snr_db,
                sweep_var=sweep_var,
                sweep_vals=sweep_vals,
                metric_key="mean_nmse_576_db",
                val_fmt="{:.2f}",
            )

    p = out_dir / "fixed_snr_sweep_report.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Fixed-SNR 1D Parametric Sensitivity Sweep for 271-RE CDL-C/D estimators."
    )
    ap.add_argument("--config", type=str, default="configs/benchmark_fair_271re_cdl.json")
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--snr-list", type=str, default="-6,-8")
    ap.add_argument("--trials-per-model", type=int, default=100)
    ap.add_argument("--cal-trials", type=int, default=128)
    ap.add_argument("--sweep-seed", type=int, default=42)
    ap.add_argument("--list-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--fast-smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config_path = _resolve_repo_path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    ckpt_dir_raw = (
        args.ckpt_dir
        if args.ckpt_dir is not None
        else (cfg.get("smoke_output_dir", cfg["output_dir"]) if args.fast_smoke else cfg["output_dir"])
    )
    ckpt_dir = _resolve_repo_path(ckpt_dir_raw)

    out_dir_raw = (
        args.out_dir
        if args.out_dir is not None
        else (
            "results/fixed_snr_sweep_271re_cdl_smoke"
            if args.fast_smoke
            else "results/fixed_snr_sweep_271re_cdl"
        )
    )
    out_dir = _resolve_repo_path(out_dir_raw)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    snr_list = [-6.0] if args.fast_smoke else _parse_snr_list(args.snr_list)
    sweep_axes = SWEEP_AXES_SMOKE if args.fast_smoke else SWEEP_AXES_FULL
    trials_per_model = min(10, int(args.trials_per_model)) if args.fast_smoke else int(args.trials_per_model)
    cal_trials = min(20, int(args.cal_trials)) if args.fast_smoke else int(args.cal_trials)
    workers = 2 if args.fast_smoke else int(args.num_workers)

    t0 = time.perf_counter()
    print(
        f"[Fixed-SNR 1D Sweep 271-RE CDL] device={device} | snrs={snr_list} | "
        f"trials/model={trials_per_model} | ckpt_dir={ckpt_dir} | out_dir={out_dir}"
    )
    bundle = EstimatorBundle271(device=device, cfg=cfg, ckpt_dir=ckpt_dir)
    method_labels = _build_all_method_labels(bundle.model_cfgs)

    rows = run_fixed_snr_sweeps(
        bundle,
        method_labels=method_labels,
        snr_list=snr_list,
        sweep_axes=sweep_axes,
        trials_per_model=trials_per_model,
        cal_trials=cal_trials,
        sweep_seed=int(args.sweep_seed),
        batch_size=int(args.batch_size),
        list_size=int(args.list_size),
        num_workers=workers,
        device_str="cuda:0" if device.type == "cuda" else "cpu",
    )

    csv_path = out_dir / "fixed_snr_sweep_results.csv"
    _write_csv(csv_path, rows, CSV_FIELDNAMES)

    artifacts = plot_fixed_snr_sweeps(
        out_dir,
        rows,
        method_labels=method_labels,
        snr_list=snr_list,
        sweep_axes=sweep_axes,
        trials_per_model=trials_per_model,
    )
    report_path = write_fixed_snr_sweep_report(
        out_dir,
        rows,
        method_labels=method_labels,
        snr_list=snr_list,
        sweep_axes=sweep_axes,
        trials_per_model=trials_per_model,
    )
    artifacts["fixed_snr_sweep_results_csv"] = str(csv_path)
    artifacts["report_md"] = str(report_path)

    _write_json_strict(
        out_dir / "summary.json",
        {
            "elapsed_s": time.perf_counter() - t0,
            "config": str(config_path),
            "ckpt_dir": str(ckpt_dir),
            "out_dir": str(out_dir),
            "fast_smoke": bool(args.fast_smoke),
            "snr_list": [float(s) for s in snr_list],
            "trials_per_model": trials_per_model,
            "baseline_operating_point": {
                "delay_spread_ns": BASELINE_DELAY_SPREAD_NS,
                "ue_speed_kmh": BASELINE_UE_SPEED_KMH,
                "cfo_hz": BASELINE_CFO_HZ,
                "sto_samples": BASELINE_STO_SAMPLES,
            },
            "sweep_axes": {k: [float(v) for v in vals] for k, vals in sweep_axes},
            "methods": list(method_labels.keys()),
            "artifacts": artifacts,
        },
    )
    print(f"[Done] Elapsed: {time.perf_counter() - t0:.1f}s | Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
