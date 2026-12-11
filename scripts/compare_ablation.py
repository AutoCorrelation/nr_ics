"""Ablation aggregator and visualization generator for 5G NR SSB channel estimation.

Recursively discovers ``eval_meta.json`` (and sibling ``eval_synthetic_summary.csv``)
under ``--run-dir`` and produces:
1. ``ablation_summary.csv``: unified DL (2x2 configs x models) + classical baselines table.
2. ``fig_ablation_nmse_2x2.png``: 2x2 NMSE comparison (144 vs 398 RE x single vs multi).
3. ``fig_ablation_bler_mdr.png``: Conditional/Overall BLER & PSS/SSS MDR comparison.
4. ``fig_complexity_vs_nmse.png``: FLOPs & Params vs. NMSE_PBCH_dB scatter plot.
5. ``ablation_report.md``: auto-generated Markdown summary report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SUMMARY_COLUMNS: tuple[str, ...] = (
    "Category",
    "Config",
    "Pilot_Mode",
    "Pilot_REs",
    "Temporal_Mode",
    "Estimator",
    "NMSE_PBCH_dB",
    "NMSE_Full_dB",
    "Conditional_BLER_Pct",
    "Overall_BLER_Pct",
    "PSS_SSS_MDR_Strict_Pct",
    "NRdump_CRC_Pass_Pct",
    "Params",
    "FLOPs",
    "Latency_ms",
)

BASELINE_ORDER: tuple[str, ...] = (
    "LS + 2D Interp",
    "Practical 2D LMMSE",
    "Oracle 2D LMMSE",
)

BASELINE_STYLES: dict[str, dict[str, Any]] = {
    "LS + 2D Interp": {"color": "#d62728", "linestyle": ":", "linewidth": 1.6},
    "Practical 2D LMMSE": {"color": "#ff7f0e", "linestyle": "--", "linewidth": 1.6},
    "Oracle 2D LMMSE": {"color": "#2ca02c", "linestyle": "-.", "linewidth": 1.6},
}

MODEL_COLORS: dict[str, str] = {
    "reesnet": "#1f77b4",
    "yednn": "#9467bd",
    "ce_vit": "#17becf",
}


def _to_float(val: Any) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        out = float(val)
        return out if math.isfinite(out) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _finite_mean(vals: Sequence[float]) -> float:
    clean = [v for v in vals if math.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def _fmt_num(val: Any, decimals: int = 2) -> str:
    f = _to_float(val)
    if not math.isfinite(f):
        return "N/A"
    return f"{f:.{decimals}f}"


def _fmt_int(val: Any) -> str:
    if val is None or val == "":
        return "N/A"
    try:
        f = float(val)
        if not math.isfinite(f):
            return "N/A"
        return f"{int(round(f)):,}"
    except (TypeError, ValueError):
        return "N/A"


def _pilot_res(pilot_mode: str) -> int:
    return 144 if pilot_mode == "dmrs_only" else 398


def discover_eval_runs(run_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Recursively discover ``eval_meta.json`` files under ``run_dir``."""
    out_resolved = out_dir.resolve()
    runs: list[dict[str, Any]] = []

    for meta_path in sorted(run_dir.rglob("eval_meta.json")):
        try:
            meta_path.resolve().relative_to(out_resolved)
            continue
        except ValueError:
            pass

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        synth_csv = meta_path.parent / "eval_synthetic_summary.csv"
        meta["_meta_path"] = str(meta_path)
        meta["_has_synth_csv"] = synth_csv.is_file()
        runs.append(meta)

    return runs


def build_unified_rows(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build unified DL + deduplicated Classical Baseline summary rows."""
    dl_rows: list[dict[str, Any]] = []
    baseline_buckets: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)

    for meta in runs:
        pilot_mode = str(meta.get("pilot_mode", "dmrs_only"))
        temporal_mode = str(meta.get("temporal_mode", "single_ssb"))
        config_name = str(meta.get("config_name", f"{pilot_mode}_{temporal_mode}"))
        model_name = str(meta.get("model_name", "unknown"))

        synth = meta.get("synthetic_aggregate") or {}
        comp = meta.get("complexity") or {}
        nrdump = meta.get("nrdump_raw") or {}

        dl_rows.append(
            {
                "Category": "DL",
                "Config": config_name,
                "Pilot_Mode": pilot_mode,
                "Pilot_REs": _pilot_res(pilot_mode),
                "Temporal_Mode": temporal_mode,
                "Estimator": model_name,
                "NMSE_PBCH_dB": _to_float(synth.get("NMSE_PBCH_dB")),
                "NMSE_Full_dB": _to_float(synth.get("NMSE_Full_dB")),
                "Conditional_BLER_Pct": _to_float(synth.get("Conditional_BLER_Pct")),
                "Overall_BLER_Pct": _to_float(synth.get("Overall_BLER_Pct")),
                "PSS_SSS_MDR_Strict_Pct": _to_float(synth.get("PSS_SSS_MDR_Strict_Pct")),
                "NRdump_CRC_Pass_Pct": _to_float(nrdump.get("CRC_Pass_Pct")),
                "Params": comp.get("params", ""),
                "FLOPs": comp.get("flops", ""),
                "Latency_ms": _to_float(comp.get("latency_ms")),
            }
        )

        baselines = meta.get("classical_baselines") or {}
        for base_name, b_stats in baselines.items():
            if not isinstance(b_stats, Mapping):
                continue
            b_nrdump = b_stats.get("nrdump_raw") or {}
            baseline_buckets[(pilot_mode, str(base_name))].append(
                {
                    "NMSE_PBCH_dB": _to_float(b_stats.get("NMSE_PBCH_dB")),
                    "NMSE_Full_dB": _to_float(b_stats.get("NMSE_Full_dB")),
                    "Conditional_BLER_Pct": _to_float(b_stats.get("Conditional_BLER_Pct")),
                    "Overall_BLER_Pct": _to_float(b_stats.get("Overall_BLER_Pct")),
                    "PSS_SSS_MDR_Strict_Pct": _to_float(
                        b_stats.get("PSS_SSS_MDR_Strict_Pct")
                    ),
                    "NRdump_CRC_Pass_Pct": _to_float(b_nrdump.get("CRC_Pass_Pct")),
                }
            )

    dl_rows.sort(
        key=lambda r: (
            int(r["Pilot_REs"]),
            0 if r["Temporal_Mode"] == "single_ssb" else 1,
            str(r["Config"]),
            str(r["Estimator"]),
        )
    )

    classical_rows: list[dict[str, Any]] = []
    pilot_modes_seen = sorted(
        {pm for pm, _ in baseline_buckets.keys()},
        key=lambda pm: _pilot_res(pm),
    )
    for pm in pilot_modes_seen:
        res_count = _pilot_res(pm)
        present_names = [
            name for name in BASELINE_ORDER if (pm, name) in baseline_buckets
        ]
        extra_names = sorted(
            name
            for (p_key, name) in baseline_buckets.keys()
            if p_key == pm and name not in present_names
        )
        for base_name in present_names + extra_names:
            entries = baseline_buckets[(pm, base_name)]
            classical_rows.append(
                {
                    "Category": "Classical",
                    "Config": f"dmrs{res_count}_baseline",
                    "Pilot_Mode": pm,
                    "Pilot_REs": res_count,
                    "Temporal_Mode": "single_ssb",
                    "Estimator": base_name,
                    "NMSE_PBCH_dB": _finite_mean([e["NMSE_PBCH_dB"] for e in entries]),
                    "NMSE_Full_dB": _finite_mean([e["NMSE_Full_dB"] for e in entries]),
                    "Conditional_BLER_Pct": _finite_mean(
                        [e["Conditional_BLER_Pct"] for e in entries]
                    ),
                    "Overall_BLER_Pct": _finite_mean(
                        [e["Overall_BLER_Pct"] for e in entries]
                    ),
                    "PSS_SSS_MDR_Strict_Pct": _finite_mean(
                        [e["PSS_SSS_MDR_Strict_Pct"] for e in entries]
                    ),
                    "NRdump_CRC_Pass_Pct": _finite_mean(
                        [e["NRdump_CRC_Pass_Pct"] for e in entries]
                    ),
                    "Params": "",
                    "FLOPs": "",
                    "Latency_ms": "",
                }
            )

    return dl_rows + classical_rows


def _write_summary_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SUMMARY_COLUMNS))
        writer.writeheader()
        for row in rows:
            serialized: dict[str, Any] = {}
            for col in SUMMARY_COLUMNS:
                val = row.get(col, "")
                if isinstance(val, float) and not math.isfinite(val):
                    serialized[col] = ""
                else:
                    serialized[col] = val
            writer.writerow(serialized)


def _plot_ablation_nmse_2x2(
    rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    fig = Figure(figsize=(11, 8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, squeeze=False)

    pilot_grid = [("dmrs_only", "144 RE (DM-RS Only)"), ("dmrs_pss_sss", "398 RE (DM-RS + PSS/SSS)")]
    temporal_grid = [("single_ssb", "Single SSB"), ("multi_burst", "Multi-Burst")]

    dl_rows = [r for r in rows if r["Category"] == "DL"]
    base_rows = [r for r in rows if r["Category"] == "Classical"]

    for r_idx, (pm, pm_label) in enumerate(pilot_grid):
        pm_baselines = [b for b in base_rows if b["Pilot_Mode"] == pm]
        for c_idx, (tm, tm_label) in enumerate(temporal_grid):
            ax = axes[r_idx][c_idx]
            cell_dl = [
                r
                for r in dl_rows
                if r["Pilot_Mode"] == pm
                and r["Temporal_Mode"] == tm
                and math.isfinite(_to_float(r["NMSE_PBCH_dB"]))
            ]

            if cell_dl:
                labels = [str(r["Estimator"]) for r in cell_dl]
                vals = [float(r["NMSE_PBCH_dB"]) for r in cell_dl]
                colors = [MODEL_COLORS.get(lbl.lower(), "#4c72b0") for lbl in labels]
                x = np.arange(len(labels))
                bars = ax.bar(x, vals, width=0.55, color=colors, edgecolor="black", alpha=0.88)
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=9)
                for bar, v in zip(bars, vals):
                    y_offset = -0.6 if v < 0 else 0.4
                    va = "top" if v < 0 else "bottom"
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + y_offset,
                        f"{v:.2f}",
                        ha="center",
                        va=va,
                        fontsize=8,
                        fontweight="bold",
                    )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No DL runs",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="gray",
                )
                ax.set_xticks([])

            for b in pm_baselines:
                b_val = _to_float(b["NMSE_PBCH_dB"])
                if not math.isfinite(b_val):
                    continue
                b_name = str(b["Estimator"])
                style = BASELINE_STYLES.get(
                    b_name, {"color": "black", "linestyle": "--", "linewidth": 1.4}
                )
                ax.axhline(
                    b_val,
                    label=f"{b_name} ({b_val:.2f} dB)",
                    **style,
                )

            ax.set_title(f"{pm_label} | {tm_label}", fontsize=10, fontweight="bold")
            ax.set_ylabel("PBCH NMSE (dB)")
            ax.grid(True, axis="y", linestyle="--", alpha=0.45)
            handles, legend_labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(fontsize=7.5, loc="best")

    fig.suptitle(
        "2x2 Ablation: PBCH Channel Estimation NMSE (dB) vs. Classical Baselines",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_ablation_bler_mdr(
    rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    labels: list[str] = []
    cond_bler: list[float] = []
    over_bler: list[float] = []
    mdr_strict: list[float] = []

    for r in rows:
        lbl = (
            f"{r['Config']}\n{r['Estimator']}"
            if r["Category"] == "DL"
            else f"[{r['Pilot_REs']}RE] {r['Estimator']}"
        )
        labels.append(lbl)
        c_val = _to_float(r["Conditional_BLER_Pct"])
        o_val = _to_float(r["Overall_BLER_Pct"])
        m_val = _to_float(r["PSS_SSS_MDR_Strict_Pct"])
        cond_bler.append(c_val if math.isfinite(c_val) else 0.0)
        over_bler.append(o_val if math.isfinite(o_val) else 0.0)
        mdr_strict.append(m_val if math.isfinite(m_val) else 0.0)

    n = len(labels)
    fig = Figure(figsize=(max(9.0, 1.15 * n), 5.5))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    if n > 0:
        x = np.arange(n)
        w = 0.26
        ax.bar(x - w, cond_bler, width=w, label="Conditional BLER (%)", color="#1f77b4")
        ax.bar(x, over_bler, width=w, label="Overall BLER (%)", color="#ff7f0e")
        ax.bar(x + w, mdr_strict, width=w, label="PSS/SSS MDR Strict (%)", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, "No evaluation rows available", ha="center", va="center")

    ax.set_ylabel("Error / Miss Rate (%)")
    ax.set_ylim(0.0, 108.0)
    ax.set_title("Ablation Comparison: Conditional BLER, Overall BLER & PSS/SSS MDR")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_complexity_vs_nmse(
    rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    dl_rows = [
        r
        for r in rows
        if r["Category"] == "DL"
        and math.isfinite(_to_float(r["NMSE_PBCH_dB"]))
        and math.isfinite(_to_float(r["FLOPs"]))
        and math.isfinite(_to_float(r["Params"]))
    ]
    base_rows = [
        r
        for r in rows
        if r["Category"] == "Classical" and math.isfinite(_to_float(r["NMSE_PBCH_dB"]))
    ]

    fig = Figure(figsize=(12, 5))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)

    specs = [
        (axes[0], "FLOPs", 1e6, "Forward FLOPs (M) per SSB"),
        (axes[1], "Params", 1e3, "Parameters (K)"),
    ]

    for ax, col, scale, xlabel in specs:
        if dl_rows:
            for r in dl_rows:
                x_val = float(r[col]) / scale
                y_val = float(r["NMSE_PBCH_dB"])
                m_name = str(r["Estimator"])
                color = MODEL_COLORS.get(m_name.lower(), "#4c72b0")
                marker = "o" if r["Temporal_Mode"] == "single_ssb" else "^"
                ax.scatter(
                    [x_val],
                    [y_val],
                    s=85,
                    color=color,
                    marker=marker,
                    edgecolors="black",
                    zorder=4,
                )
                ax.annotate(
                    f"{m_name}\n({r['Config']})",
                    (x_val, y_val),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=7.5,
                )
        else:
            ax.text(
                0.5,
                0.5,
                "No DL complexity data",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="gray",
            )

        for b in base_rows:
            b_val = float(b["NMSE_PBCH_dB"])
            b_name = str(b["Estimator"])
            style = BASELINE_STYLES.get(
                b_name, {"color": "gray", "linestyle": "--", "linewidth": 1.3}
            )
            ax.axhline(
                b_val,
                label=f"[{b['Pilot_REs']}RE] {b_name} ({b_val:.2f} dB)",
                alpha=0.75,
                **style,
            )

        ax.set_xlabel(xlabel)
        ax.set_ylabel("PBCH NMSE (dB)")
        ax.set_title(f"NMSE vs. {col}")
        ax.grid(True, linestyle="--", alpha=0.45)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=7.5, loc="best")

    fig.suptitle("Model Complexity vs. PBCH Channel Estimation NMSE", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _write_ablation_report(
    out_path: Path,
    run_dir: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    dl_rows = [r for r in rows if r["Category"] == "DL"]
    base_rows = [r for r in rows if r["Category"] == "Classical"]

    valid_dl = [r for r in dl_rows if math.isfinite(_to_float(r["NMSE_PBCH_dB"]))]
    best_nmse = min(valid_dl, key=lambda r: float(r["NMSE_PBCH_dB"])) if valid_dl else None

    lines: list[str] = [
        "# 5G NR SSB Channel Estimation Ablation Report",
        "",
        f"- **Run Directory**: `{run_dir}`",
        f"- **DL Runs Evaluated**: {len(dl_rows)}",
        f"- **Classical Baselines Included**: {len(base_rows)}",
    ]

    if best_nmse is not None:
        lines.append(
            f"- **Best DL Run (PBCH NMSE)**: `{best_nmse['Config']} / {best_nmse['Estimator']}` "
            f"(`{_fmt_num(best_nmse['NMSE_PBCH_dB'])} dB`, "
            f"Overall BLER `{_fmt_num(best_nmse['Overall_BLER_Pct'])}%`, "
            f"Params `{_fmt_int(best_nmse['Params'])}`, "
            f"FLOPs `{_fmt_int(best_nmse['FLOPs'])}`)"
        )

    lines.extend(
        [
            "",
            "## Unified Performance & Complexity Table",
            "",
            "| Category | Config | Pilot REs | Temporal | Estimator | NMSE PBCH (dB) | NMSE Full (dB) | Cond. BLER (%) | Overall BLER (%) | PSS/SSS MDR (%) | NRdump CRC (%) | Params | FLOPs | Latency (ms) |",
            "| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for r in rows:
        lines.append(
            "| {cat} | {cfg} | {re} | {tm} | {est} | {npbch} | {nfull} | {cbler} | {obler} | {mdr} | {crc} | {params} | {flops} | {lat} |".format(
                cat=r["Category"],
                cfg=r["Config"],
                re=r["Pilot_REs"],
                tm=r["Temporal_Mode"],
                est=r["Estimator"],
                npbch=_fmt_num(r["NMSE_PBCH_dB"]),
                nfull=_fmt_num(r["NMSE_Full_dB"]),
                cbler=_fmt_num(r["Conditional_BLER_Pct"]),
                obler=_fmt_num(r["Overall_BLER_Pct"]),
                mdr=_fmt_num(r["PSS_SSS_MDR_Strict_Pct"]),
                crc=_fmt_num(r["NRdump_CRC_Pass_Pct"]),
                params=_fmt_int(r["Params"]),
                flops=_fmt_int(r["FLOPs"]),
                lat=_fmt_num(r["Latency_ms"], decimals=3),
            )
        )

    lines.extend(
        [
            "",
            "## Generated Figures",
            "",
            "- `fig_ablation_nmse_2x2.png` — 2x2 ablation (144 RE vs. 398 RE x single_ssb vs. multi_burst) with classical baselines.",
            "- `fig_ablation_bler_mdr.png` — Conditional BLER, Overall BLER, and PSS/SSS MDR comparison.",
            "- `fig_complexity_vs_nmse.png` — Forward FLOPs and Parameter count vs. PBCH NMSE.",
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate 2x2 ablation evaluation results and generate comparison plots."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Root run directory containing <config_name>/<model_name>/eval_meta.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for ablation summary (default: <run-dir>/ablation_summary).",
    )
    return parser


def run_ablation_comparison(run_dir: Path, out_dir: Path | None = None) -> list[dict[str, Any]]:
    run_path = Path(run_dir)
    if not run_path.exists():
        raise FileNotFoundError(f"Run directory not found: {run_path}")

    target_out = Path(out_dir) if out_dir is not None else (run_path / "ablation_summary")
    target_out.mkdir(parents=True, exist_ok=True)

    runs = discover_eval_runs(run_path, target_out)
    if not runs:
        raise FileNotFoundError(f"No eval_meta.json files found under {run_path}")

    rows = build_unified_rows(runs)
    _write_summary_csv(target_out / "ablation_summary.csv", rows)
    _plot_ablation_nmse_2x2(rows, target_out / "fig_ablation_nmse_2x2.png")
    _plot_ablation_bler_mdr(rows, target_out / "fig_ablation_bler_mdr.png")
    _plot_complexity_vs_nmse(rows, target_out / "fig_complexity_vs_nmse.png")
    _write_ablation_report(target_out / "ablation_report.md", run_path, rows)

    print(
        f"[compare_ablation] Aggregated {len(runs)} DL runs -> {target_out} "
        f"({len(rows)} total rows including classical baselines)"
    )
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_argparser()
    args = parser.parse_args(argv)
    run_ablation_comparison(args.run_dir, args.out_dir)


if __name__ == "__main__":
    main()
