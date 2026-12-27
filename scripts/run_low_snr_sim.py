"""End-to-end CLI for Low-SNR Lightweight Channel Estimation Simulation (v1)."""

from __future__ import annotations

import argparse
import csv
import json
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

from scripts.train_low_snr_lite import train_low_snr_lite_from_config
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.eval.low_snr_sim import (
    BaseChannelEstimator,
    CheckpointMixerEstimator,
    PerFrameOracleRefEstimator,
    PerfectCSIRefEstimator,
    build_classical_estimators,
    resolve_asset_path,
    run_low_snr_benchmark,
)
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything


_STYLE_MAP: dict[str, dict[str, Any]] = {
    "LS + FIR (OAI filt8)": dict(color="#A0A0A0", ls=":", marker="x", ms=5.5, lw=1.6, zorder=2),
    "LS + 2D Linear": dict(color="#6E6E6E", ls=":", marker="+", ms=6.0, lw=1.6, zorder=2),
    "1D-LMMSE": dict(color="#8C564B", ls="--", marker="v", ms=5.0, lw=1.6, zorder=3),
    "Sample 2D-LMMSE (on r_p)": dict(color="#111111", ls="-", marker="o", ms=5.2, lw=2.0, zorder=4),
    "Complex-12x3-Lite-Gated (Low-SNR -8..2 dB)": dict(color="#D62728", ls="-", marker="*", ms=9.0, lw=2.4, zorder=6),
    "Spectral-Delay-12x3 (Unified -8..20 dB)": dict(color="#2CA02C", ls="-.", marker="P", ms=5.8, lw=1.9, zorder=5),
    "PhaseEquiv-Hybrid (Unified -8..20 dB)": dict(color="#1F77B4", ls="-", marker="s", ms=5.2, lw=2.0, zorder=5),
    "Oracle LMMSE (Per-Frame Rank-1) [Lower Bound]": dict(color="#8E44AD", ls="--", marker="D", ms=4.5, lw=1.9, zorder=4),
    "Perfect CSI [Ref]": dict(color="#008B8B", ls=":", marker="^", ms=4.5, lw=1.7, zorder=3),
}


def _short_label(method: str) -> str:
    return (
        method.replace("LS + FIR (OAI filt8)", "OAI filt8")
        .replace("LS + 2D Linear", "LS2D")
        .replace("Sample 2D-LMMSE (on r_p)", "2D-LMMSE")
        .replace("Complex-12x3-Lite-Gated (Low-SNR -8..2 dB)", "Lite-Gated\n(2.52M)")
        .replace("Spectral-Delay-12x3 (Unified -8..20 dB)", "Spectral-Delay\n(8.62M)")
        .replace("PhaseEquiv-Hybrid (Unified -8..20 dB)", "PhaseEquiv\n(28.6M)")
    )


def _save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_summary(
    all_rows: list[dict[str, Any]],
    scenarios: list[str],
    primary_range: tuple[float, float],
    out_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.0,
            "legend.fontsize": 8.0,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), dpi=200)
    sc_titles = {
        "tdl_b_usrp_n78_step1": "TDL-B (NLOS, STO ±4 samp / CFO ±350 Hz)",
        "tdl_d_usrp_n78_step1": "TDL-D (LOS, STO ±4 samp / CFO ±350 Hz)",
    }

    methods_seen: list[str] = []
    for r in all_rows:
        if r["method"] not in methods_seen:
            methods_seen.append(r["method"])

    lo, hi = primary_range
    for col, sc in enumerate(scenarios[:2]):
        ax_nmse = axes[0, col]
        ax_crc = axes[1, col]
        sc_rows = [r for r in all_rows if r["scenario"] == sc]

        ax_nmse.axvspan(lo, hi, color="#FFF3CD", alpha=0.45, zorder=0, label="Primary Target (-6..-2 dB)")
        ax_crc.axvspan(lo, hi, color="#FFF3CD", alpha=0.45, zorder=0)

        for m in methods_seen:
            sub = sorted((r for r in sc_rows if r["method"] == m), key=lambda x: x["snr_db"])
            xs = np.array([r["snr_db"] for r in sub], dtype=float)
            crc_pct = np.array([r["crc_pass_rate"] * 100.0 for r in sub], dtype=float)
            kw = _STYLE_MAP.get(m, dict(lw=1.5))

            if m != "Perfect CSI [Ref]":
                ys = np.array([np.nan if r["nmse_pbch_db"] is None else r["nmse_pbch_db"] for r in sub], dtype=float)
                ax_nmse.plot(xs, ys, label=m, **kw)
            ax_crc.plot(xs, crc_pct, label=m, **kw)

        ax_crc.axhline(99.0, color="#C00020", ls="--", lw=1.2, alpha=0.85, label="99% CRC Pass (BLER ≤ 1%)")

        title_base = sc_titles.get(sc, sc)
        ax_nmse.set_title(f"({'ab'[col]}) {title_base} — PBCH-432 NMSE", fontweight="bold")
        ax_nmse.set_xlabel("SNR (dB)")
        ax_nmse.set_ylabel("PBCH-432 NMSE (dB)  [Lower is Better]")
        ax_nmse.set_xticks([-7, -6, -5, -4, -3, -2, -1, 0, 2])
        ax_nmse.set_xlim(-7.3, 2.3)
        ax_nmse.grid(True, linestyle="--", alpha=0.35)

        ax_crc.set_title(f"({'cd'[col]}) {title_base} — MIB CRC Pass Rate", fontweight="bold")
        ax_crc.set_xlabel("SNR (dB)")
        ax_crc.set_ylabel("MIB CRC Pass Rate (%)  [Single-Burst 20 ms]")
        ax_crc.set_xticks([-7, -6, -5, -4, -3, -2, -1, 0, 2])
        ax_crc.set_xlim(-7.3, 2.3)
        ax_crc.set_ylim(-2.0, 104.0)
        ax_crc.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[1, 0].get_legend_handles_labels()
    # Add target window patch manually from top-left if missing
    h_top, l_top = axes[0, 0].get_legend_handles_labels()
    for h, l in zip(h_top, l_top):
        if "Primary Target" in l and l not in labels:
            handles.insert(0, h)
            labels.insert(0, l)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.008),
        fontsize=8.2,
    )
    fig.suptitle(
        "Low-SNR Lightweight Channel Estimation Benchmark (v1: Single-Burst 20 ms, Primary -6..-2 dB)",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.095, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}", flush=True)


def _plot_pareto(
    all_rows: list[dict[str, Any]],
    complexity_rows: list[dict[str, Any]],
    scenario: str,
    target_snr: float,
    target_max_flops_m: float,
    slot_duration_us: float,
    out_path: Path,
) -> None:
    comp_map = {r["method"]: r for r in complexity_rows}
    sub = {
        r["method"]: r
        for r in all_rows
        if r["scenario"] == scenario and abs(r["snr_db"] - target_snr) < 1e-6
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.0,
        }
    )

    fig, (ax_f, ax_t) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=200)
    oracle_y = sub["Oracle LMMSE (Per-Frame Rank-1) [Lower Bound]"]["nmse_pbch_db"]

    practical = [
        m for m, r in comp_map.items()
        if r["category"] != "reference" and m in sub and sub[m]["nmse_pbch_db"] is not None
    ]

    # Tunable label offsets to avoid overlaps in log-x plots
    offsets_flops: dict[str, tuple[tuple[int, int], str]] = {
        "LS + FIR (OAI filt8)": ((10, 4), "left"),
        "LS + 2D Linear": ((10, -24), "left"),
        "1D-LMMSE": ((-8, 12), "right"),
        "Sample 2D-LMMSE (on r_p)": ((-10, -4), "right"),
        "Complex-12x3-Lite-Gated (Low-SNR -8..2 dB)": ((-4, 34), "center"),
        "Spectral-Delay-12x3 (Unified -8..20 dB)": ((4, 66), "center"),
        "PhaseEquiv-Hybrid (Unified -8..20 dB)": ((2, -32), "right"),
    }
    offsets_lat: dict[str, tuple[tuple[int, int], str]] = {
        "LS + FIR (OAI filt8)": ((10, 4), "left"),
        "LS + 2D Linear": ((10, -24), "left"),
        "1D-LMMSE": ((10, 8), "left"),
        "Sample 2D-LMMSE (on r_p)": ((10, -10), "left"),
        "Complex-12x3-Lite-Gated (Low-SNR -8..2 dB)": ((4, -26), "center"),
        "Spectral-Delay-12x3 (Unified -8..20 dB)": ((-12, 34), "right"),
        "PhaseEquiv-Hybrid (Unified -8..20 dB)": ((-6, 62), "right"),
    }

    ys_prac = [sub[m]["nmse_pbch_db"] for m in practical]
    y_min = min(ys_prac) - 2.9
    y_max = max(ys_prac) + 1.5

    for ax, x_key, x_label, title_suffix, vline_x, vline_lbl, off_map in [
        (
            ax_f,
            "flops_m",
            "End-to-End FLOPs per SSB (MFLOPs, log scale)  [Lower is Better]",
            "FLOPs vs PBCH-432 NMSE",
            target_max_flops_m,
            f"Target Budget ({target_max_flops_m:.0f} MFLOPs)",
            offsets_flops,
        ),
        (
            ax_t,
            "cpu_mean_us",
            "CPU 1T PyTorch Eager Latency / SSB (µs, log)  [Lower is Better]",
            "CPU 1T Latency vs PBCH-432 NMSE",
            slot_duration_us,
            f"1-Slot Budget ({slot_duration_us:.0f} µs)",
            offsets_lat,
        ),
    ]:
        has_x = [m for m in practical if comp_map[m][x_key] is not None and comp_map[m][x_key] > 0]
        for m in has_x:
            x_val = float(comp_map[m][x_key])
            y_val = float(sub[m]["nmse_pbch_db"])
            crc_pct = float(sub[m]["crc_pass_rate"] * 100.0)
            st = _STYLE_MAP.get(m, dict(color="#333333", marker="o"))
            sz = 190 if "Lite-Gated" in m else 105
            if st["marker"] in ("x", "+"):
                ax.scatter([x_val], [y_val], color=st["color"], marker=st["marker"], s=sz, linewidths=1.4, zorder=5)
            else:
                ax.scatter([x_val], [y_val], color=st["color"], marker=st["marker"], s=sz, edgecolors="white", linewidths=0.7, zorder=5)
            (dx, dy), ha = off_map.get(m, ((8, 8), "left"))
            ax.annotate(
                f"{_short_label(m)}\n({y_val:.2f} dB, CRC {crc_pct:.0f}%)",
                xy=(x_val, y_val),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=st["color"] if st["color"] != "#A0A0A0" else "#555555",
                arrowprops=dict(arrowstyle="-", color=st["color"], lw=0.75, alpha=0.7),
                zorder=6,
            )

        ax.axvline(vline_x, color="#C00020", ls="--", lw=1.4, alpha=0.85, label=vline_lbl)
        ax.text(
            0.03,
            0.035,
            f"↓ Per-Frame Rank-1 Oracle [Lower Bound]: {oracle_y:.2f} dB (off-scale below)",
            transform=ax.transAxes,
            fontsize=7.6,
            color="#6C3483",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F5EEF8", ec="#8E44AD", lw=0.8),
        )
        if x_key == "flops_m":
            ax.set_xlim(0.0025, 55.0)
        else:
            ax.set_xlim(9.0, 6200.0)
            ax.text(
                0.97,
                0.86,
                "Note: PyTorch eager overhead dominates\nNN batch=1 CPU timing (C/AVX2 ∝ FLOPs)",
                transform=ax.transAxes,
                fontsize=6.9,
                color="#444444",
                ha="right",
                va="top",
                bbox=dict(boxstyle="round,pad=0.22", fc="#F8F9FA", ec="#CCCCCC", lw=0.7),
            )
        ax.set_xscale("log")
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel(x_label)
        ax.set_ylabel("PBCH-432 NMSE @ -4 dB (dB)  [Lower is Better]")
        ax.set_title(f"{title_suffix} (TDL-B @ {int(target_snr)} dB)", fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.33)
        ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Compute & Real-Time Slot-Budget Tradeoff @ -4 dB (MIB CRC Waterfall Center, End-to-End incl. LS-2D)",
        fontsize=12.4,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Low-SNR Lightweight CE v1 simulation.")
    parser.add_argument("--config", type=Path, default=Path("configs/low_snr_lightweight_ce.json"))
    parser.add_argument("--train-lite", action="store_true", help="Force retraining Complex12x3LiteGated.")
    parser.add_argument("--skip-cpu-bench", action="store_true", help="Skip 1-thread CPU latency benchmarking.")
    args = parser.parse_args()

    cfg_path = args.config if args.config.is_absolute() else (_REPO_ROOT / args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    dev_str = configure_sionna_device(str(cfg.get("device", "cuda:0")))
    dev = torch.device(dev_str)

    scenarios: list[str] = list(cfg["scenarios"])
    data_cfg = cfg["data"]
    n_traj = int(data_cfg["num_trajectories"])
    n_tr = int(data_cfg["train_trajectories"])
    n_va = int(data_cfg["val_trajectories"])
    n_te = int(data_cfg["test_trajectories"])
    grid_mode = str(data_cfg.get("grid_mode", "pbch_symbols"))
    snr_list = [float(x) for x in cfg["snr_db_list"]]
    primary_range = (float(cfg["primary_target_snr_db"][0]), float(cfg["primary_target_snr_db"][1]))

    pbch_cfg = cfg["pbch"]
    rt_cfg = cfg["realtime_budget"]
    slot_us = float(rt_cfg.get("slot_duration_us", 500.0))
    target_max_flops_m = float(rt_cfg.get("target_max_flops_m", 10.0))
    warmup_iters = int(rt_cfg.get("cpu_warmup_iters", 20))
    bench_iters = int(rt_cfg.get("cpu_bench_iters", 100))

    lite_rel_path = Path(str(cfg["lite_model"]["checkpoint_path"]))
    lite_ckpt_path = _REPO_ROOT / lite_rel_path
    if args.train_lite or not lite_ckpt_path.exists():
        print(f"[Sim] Training low-SNR lite checkpoint: {lite_ckpt_path}", flush=True)
        lite_ckpt_path = train_low_snr_lite_from_config(cfg)

    # Load neural checkpoints once (shared across scenarios)
    neural_estimators: list[BaseChannelEstimator] = [
        CheckpointMixerEstimator(
            name="Complex-12x3-Lite-Gated (Low-SNR -8..2 dB)",
            checkpoint_path=lite_ckpt_path,
            category="neural_low_snr",
            grid_mode=grid_mode,
            device=dev,
            batch_size=512,
        )
    ]
    for label, rel_p in cfg.get("saved_checkpoints", {}).items():
        ckpt_p = resolve_asset_path(rel_p, repo_root=_REPO_ROOT)
        neural_estimators.append(
            CheckpointMixerEstimator(
                name=label,
                checkpoint_path=ckpt_p,
                category="neural_saved",
                grid_mode=grid_mode,
                device=dev,
                batch_size=512,
            )
        )

    t0_all = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    window_summaries: dict[str, list[dict[str, Any]]] = {}
    complexity_rows: list[dict[str, Any]] = []

    for sc_idx, sc in enumerate(scenarios):
        print(f"\n==================== {sc} ====================", flush=True)
        ds_path = resolve_asset_path(f"data/processed/{sc}_{n_traj}t_seed{seed}.pt", repo_root=_REPO_ROOT)
        ds = torch.load(ds_path, map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, n_tr, n_va, n_te)
        verify_zero_leakage(sp)

        classical, _, _ = build_classical_estimators(
            sp.train["H"],
            grid_mode=grid_mode,
            sigma2_profile=10.0 ** (4.0 / 10.0),
            device=dev,
        )
        estimators: list[BaseChannelEstimator] = [
            *classical,
            *neural_estimators,
            PerFrameOracleRefEstimator(grid_mode=grid_mode),
            PerfectCSIRefEstimator(),
        ]

        # Profile complexity & CPU 1T latency once (on first scenario)
        if sc_idx == 0:
            sample_rp_cpu = torch.randn((1, 144), dtype=torch.complex64)
            sample_pci_cpu = torch.tensor([0], dtype=torch.long)
            print("[Profile] Measuring FLOPs / Memory / CPU 1-Thread Latency (µs)...", flush=True)
            for est in estimators:
                prof = est.profile_complexity(
                    sample_rp_cpu,
                    sample_pci_cpu,
                    sigma2=10.0 ** (4.0 / 10.0),
                    warmup=warmup_iters,
                    iters=bench_iters,
                    slot_duration_us=slot_us,
                    skip_cpu_bench=args.skip_cpu_bench,
                )
                complexity_rows.append(prof)
                print(
                    f"  {prof['method']:48s} | FLOPs={str(prof['flops_m']):>7s}M "
                    f"| Mem={str(prof['memory_mb']):>6s} MiB | CPU={str(prof['cpu_mean_us']):>7s} µs "
                    f"({str(prof['slot_budget_pct']):>5s}% of slot)",
                    flush=True,
                )

        res = run_low_snr_benchmark(
            estimators=estimators,
            H_test=sp.test["H"],
            pci_test=sp.test["pci"],
            snr_list=snr_list,
            l_max=int(pbch_cfg.get("l_max", 8)),
            list_size=int(pbch_cfg.get("list_size", 8)),
            decode_batch_size=int(pbch_cfg.get("decode_batch_size", 512)),
            num_bursts_combine=int(pbch_cfg.get("num_bursts_combine", 1)),
            ce_error_var_mode=str(pbch_cfg.get("ce_error_var_mode", "nominal")),
            primary_snr_range=primary_range,
            bler_target=float(pbch_cfg.get("bler_target", 0.01)),
            grid_mode=grid_mode,
            device=dev,
            seed=seed,
            scenario_name=sc,
        )
        all_rows.extend(res["rows"])
        window_summaries[sc] = res["primary_window_summary"]

        print(f"\n[Primary Window {primary_range[0]:.0f}..{primary_range[1]:.0f} dB Summary — {sc}]", flush=True)
        for s in res["primary_window_summary"]:
            print(
                f"  {s['method']:48s} | MeanNMSE={str(s['mean_nmse_pbch_db_window']):>7s} dB "
                f"| CRC@-6={str(s['crc_pass_pct_at_neg6']):>6s}% | CRC@-4={str(s['crc_pass_pct_at_neg4']):>6s}% "
                f"| CRC@-2={str(s['crc_pass_pct_at_neg2']):>6s}% | BLER≤1%@={s['min_snr_db_bler_le_1pct']} dB",
                flush=True,
            )

    reports_dir = _REPO_ROOT / "reports"
    fig_dir = reports_dir / "figures"
    _save_csv(all_rows, reports_dir / "low_snr_lightweight_ce_results.csv")
    _save_csv(complexity_rows, reports_dir / "low_snr_lightweight_ce_complexity.csv")

    json_path = reports_dir / "low_snr_lightweight_ce_results.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(
            {
                "config": cfg,
                "elapsed_s": round(time.perf_counter() - t0_all, 2),
                "complexity": complexity_rows,
                "primary_window_summary": window_summaries,
                "rows": all_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Saved] {json_path}", flush=True)

    _plot_summary(all_rows, scenarios, primary_range, fig_dir / "low_snr_lightweight_ce_summary.png")
    if not args.skip_cpu_bench:
        _plot_pareto(
            all_rows,
            complexity_rows,
            scenario=scenarios[0],
            target_snr=-4.0,
            target_max_flops_m=target_max_flops_m,
            slot_duration_us=slot_us,
            out_path=fig_dir / "low_snr_lightweight_ce_pareto.png",
        )
    print(f"\n[Done] Completed in {time.perf_counter() - t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
