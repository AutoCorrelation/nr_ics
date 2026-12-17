"""Symmetric 271-RE CDL-C/D vs TDL-BCD Comparison Report & Plot.

Compares 271-RE (dmrs_sss) models trained on CDL-C/D vs TDL-BCD across:
1. Synthetic Test 576-RE NMSE side-by-side (CDL-C/D vs TDL-BCD Test_ID & TDL-AE Test_OOD).
2. Real NRdump AWGN noise-loading sweep (-10, -8, -6, -4, -2, 0, 5, 10 dB) and
   raw capture PBCH CRC pass rate & EVM, strictly using Conditional_BLER_Pct and
   EVM_Pct only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_bler_waterfall_271re_cdl import _resolve_repo_path
from scripts.run_3gpp_3p5g_dl_benchmark import _write_csv, _write_json_strict

AWGN_SNR_GRID_DB: Tuple[float, ...] = (-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 5.0, 10.0)

SHARED_DL_ARCHS: Tuple[Tuple[str, str, str], ...] = (
    (
        "olp_271_ls_interp_pci_linear",
        "271RE | ls_interp_pci | rms_only | Linear | out_576",
        "Linear (out_576)",
    ),
    (
        "olp_271_ls_interp_pci_mlp1_lrelu",
        "271RE | ls_interp_pci | rms_only | MLP1(H=512, LeakyReLU) | out_576",
        "MLP1 (H=512, LeakyReLU)",
    ),
    (
        "yednn_271_pci_drop01_lrelu",
        "271RE | ls_interp_pci | rms_only | YeDNN (drop=0.1, LeakyReLU) | out_240x4",
        "YeDNN (drop=0.1, LeakyReLU)",
    ),
    (
        "mlpmixer_271_pci",
        "271RE | ls_interp_pci | rms_only | MLP-Mixer (L=1, C=64) | out_240x4",
        "MLP-Mixer (L=1, C=64)",
    ),
    (
        "vit_blind_271_pci",
        "271RE | ls_interp_pci | rms_only | ViT (Blind, L=1, d=128) | out_240x4",
        "ViT (Blind, L=1, d=128)",
    ),
)

SYNTHETIC_BASELINES: Tuple[Tuple[str, str], ...] = (
    ("ls_interp_271", "LS + 1D Interp (271-RE)"),
    ("ideal_lmmse_271", "Ideal LMMSE (True R_HH, N_0) (271-RE)"),
)

NRDUMP_BASELINES: Tuple[Tuple[str, str, str], ...] = (
    ("ls_2d_271", "LS + 2D Interp (271-RE)", "LS + 2D Interp (271-RE)"),
    ("lmmse_2d_271", "Practical 2D LMMSE (271-RE)", "Practical 2D LMMSE (271-RE)"),
)

ARCH_COLORS: Dict[str, str] = {
    "olp_271_ls_interp_pci_linear": "#9467bd",
    "olp_271_ls_interp_pci_mlp1_lrelu": "#8c564b",
    "yednn_271_pci_drop01_lrelu": "#17becf",
    "mlpmixer_271_pci": "#d62728",
    "vit_blind_271_pci": "#ff7f0e",
    "ls_2d_271": "#7f7f7f",
    "lmmse_2d_271": "#2ca02c",
}

DIFF_CSV_FIELDNAMES: Tuple[str, ...] = (
    "arch_key",
    "estimator",
    "short_label",
    "category",
    "snr_db",
    "n_detected_cdl",
    "n_detected_tdl",
    "cdl_cond_bler_pct",
    "tdl_cond_bler_pct",
    "diff_cond_bler_pct",
    "cdl_evm_pct",
    "tdl_evm_pct",
    "diff_evm_pct",
)


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_synthetic_nmse_map(run_dir: Path, split_kind: str) -> Dict[str, float]:
    """Load ``method_key -> mean_nmse_576_db`` from a fair 271-RE run directory."""
    if split_kind == "cdl":
        csv_path = run_dir / "test_split_summary.csv"
        json_key = "test_split_summary"
    elif split_kind == "tdl_id":
        csv_path = run_dir / "test_id_split_summary.csv"
        json_key = "test_id_split_summary"
    elif split_kind == "tdl_ood":
        csv_path = run_dir / "test_ood_split_summary.csv"
        json_key = "test_ood_split_summary"
    else:
        raise ValueError(f"Unsupported split_kind: {split_kind!r}")

    if csv_path.is_file():
        rows = _read_csv_rows(csv_path)
        return {
            str(r["method_key"]): float(r["mean_nmse_576_db"])
            for r in rows
            if r.get("mean_nmse_576_db", "") != ""
        }

    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        summary = _read_json(summary_path)
        if json_key in summary:
            return {
                str(r["method_key"]): float(r["mean_nmse_576_db"])
                for r in summary[json_key]
                if r.get("mean_nmse_576_db") is not None
            }

    raise FileNotFoundError(
        f"Neither {csv_path} nor {summary_path}[{json_key!r}] found in {run_dir}"
    )


def _load_nrdump_sweep(nrdump_dir: Path) -> Dict[Tuple[str, float], Dict[str, float]]:
    """Load ``(Estimator, SNR_dB) -> {N_Detected, Conditional_BLER_Pct, EVM_Pct}``."""
    rows = _read_csv_rows(nrdump_dir / "nrdump_sweep_cond_bler_evm.csv")
    out: Dict[Tuple[str, float], Dict[str, float]] = {}
    for r in rows:
        est = str(r["Estimator"])
        snr = float(r["SNR_dB"])
        out[(est, snr)] = {
            "n_detected": float(r["N_Detected"]),
            "cond_bler_pct": float(r["Conditional_BLER_Pct"]),
            "evm_pct": float(r["EVM_Pct"]),
        }
    return out


def _load_nrdump_raw_summary(nrdump_dir: Path) -> Dict[str, Dict[str, float]]:
    """Load per-estimator raw capture CRC pass rate and EVM (%) from summary.json or CSV."""
    summary_path = nrdump_dir / "summary.json"
    if summary_path.is_file():
        summary = _read_json(summary_path)
        if "raw_summary" in summary and isinstance(summary["raw_summary"], Mapping):
            out: Dict[str, Dict[str, float]] = {}
            for est, stats in summary["raw_summary"].items():
                out[str(est)] = {
                    "n_windows": float(stats["n_windows"]),
                    "n_detected": float(stats["n_detected"]),
                    "n_crc_pass": float(stats["n_crc_pass"]),
                    "crc_pass_pct": float(stats["crc_pass_pct"]),
                    "mean_evm_pct": float(stats["mean_evm_pct"]),
                }
            return out

    raw_csv = nrdump_dir / "nrdump_raw_crc_evm.csv"
    rows = _read_csv_rows(raw_csv)
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        grouped.setdefault(str(r["estimator"]), []).append(r)

    out = {}
    for est, items in grouped.items():
        n_win = len(items)
        det_items = [x for x in items if str(x["detected"]).lower() == "true"]
        n_det = len(det_items)
        n_crc = sum(1 for x in det_items if str(x["crc_ok"]).lower() == "true")
        evms = [float(x["evm_percent"]) for x in det_items if x.get("evm_percent", "") != ""]
        out[est] = {
            "n_windows": float(n_win),
            "n_detected": float(n_det),
            "n_crc_pass": float(n_crc),
            "crc_pass_pct": (100.0 * n_crc / n_det) if n_det > 0 else float("nan"),
            "mean_evm_pct": float(np.mean(evms)) if evms else float("nan"),
        }
    return out


def build_synthetic_nmse_comparison(cdl_dir: Path, tdl_dir: Path) -> List[Dict[str, Any]]:
    """Build side-by-side synthetic 576-RE NMSE table (CDL-C/D vs TDL-BCD ID & TDL-AE OOD)."""
    cdl_map = _load_synthetic_nmse_map(cdl_dir, "cdl")
    tdl_id_map = _load_synthetic_nmse_map(tdl_dir, "tdl_id")
    tdl_ood_map = _load_synthetic_nmse_map(tdl_dir, "tdl_ood")

    entries: List[Tuple[str, str, str]] = [
        (mk, short_lbl, "dl") for mk, _, short_lbl in SHARED_DL_ARCHS
    ] + [(mk, lbl, "baseline") for mk, lbl in SYNTHETIC_BASELINES]

    rows: List[Dict[str, Any]] = []
    for mk, label, category in entries:
        cdl_val = cdl_map.get(mk)
        tdl_id_val = tdl_id_map.get(mk)
        tdl_ood_val = tdl_ood_map.get(mk)
        rows.append(
            {
                "method_key": mk,
                "label": label,
                "category": category,
                "cdl_test_nmse_576_db": cdl_val,
                "tdl_id_nmse_576_db": tdl_id_val,
                "tdl_ood_nmse_576_db": tdl_ood_val,
                "tdl_id_minus_cdl_db": (
                    (tdl_id_val - cdl_val)
                    if (tdl_id_val is not None and cdl_val is not None)
                    else None
                ),
                "tdl_ood_minus_cdl_db": (
                    (tdl_ood_val - cdl_val)
                    if (tdl_ood_val is not None and cdl_val is not None)
                    else None
                ),
            }
        )
    return rows


def build_nrdump_sweep_diff(
    cdl_nrdump_dir: Path,
    tdl_nrdump_dir: Path,
    snr_grid_db: Sequence[float] = AWGN_SNR_GRID_DB,
) -> List[Dict[str, Any]]:
    """Build per-(estimator, SNR) NRdump Conditional BLER & EVM diff rows."""
    cdl_sweep = _load_nrdump_sweep(cdl_nrdump_dir)
    tdl_sweep = _load_nrdump_sweep(tdl_nrdump_dir)

    all_estimators: List[Tuple[str, str, str, str]] = [
        (mk, est_name, short_lbl, "dl") for mk, est_name, short_lbl in SHARED_DL_ARCHS
    ] + [(mk, est_name, short_lbl, "baseline") for mk, est_name, short_lbl in NRDUMP_BASELINES]

    rows: List[Dict[str, Any]] = []
    for arch_key, est_name, short_lbl, category in all_estimators:
        for snr in snr_grid_db:
            c = cdl_sweep.get((est_name, float(snr)))
            t = tdl_sweep.get((est_name, float(snr)))
            if c is None or t is None:
                continue
            rows.append(
                {
                    "arch_key": arch_key,
                    "estimator": est_name,
                    "short_label": short_lbl,
                    "category": category,
                    "snr_db": float(snr),
                    "n_detected_cdl": int(round(c["n_detected"])),
                    "n_detected_tdl": int(round(t["n_detected"])),
                    "cdl_cond_bler_pct": c["cond_bler_pct"],
                    "tdl_cond_bler_pct": t["cond_bler_pct"],
                    "diff_cond_bler_pct": t["cond_bler_pct"] - c["cond_bler_pct"],
                    "cdl_evm_pct": c["evm_pct"],
                    "tdl_evm_pct": t["evm_pct"],
                    "diff_evm_pct": t["evm_pct"] - c["evm_pct"],
                }
            )
    return rows


def build_nrdump_raw_comparison(
    cdl_nrdump_dir: Path,
    tdl_nrdump_dir: Path,
) -> List[Dict[str, Any]]:
    """Build per-estimator raw capture CRC pass rate & EVM comparison."""
    cdl_raw = _load_nrdump_raw_summary(cdl_nrdump_dir)
    tdl_raw = _load_nrdump_raw_summary(tdl_nrdump_dir)

    all_estimators: List[Tuple[str, str, str, str]] = [
        (mk, est_name, short_lbl, "dl") for mk, est_name, short_lbl in SHARED_DL_ARCHS
    ] + [(mk, est_name, short_lbl, "baseline") for mk, est_name, short_lbl in NRDUMP_BASELINES]

    rows: List[Dict[str, Any]] = []
    for arch_key, est_name, short_lbl, category in all_estimators:
        c = cdl_raw.get(est_name)
        t = tdl_raw.get(est_name)
        if c is None or t is None:
            continue
        rows.append(
            {
                "arch_key": arch_key,
                "estimator": est_name,
                "short_label": short_lbl,
                "category": category,
                "cdl_n_windows": int(round(c["n_windows"])),
                "cdl_n_detected": int(round(c["n_detected"])),
                "cdl_n_crc_pass": int(round(c["n_crc_pass"])),
                "cdl_crc_pass_pct": c["crc_pass_pct"],
                "cdl_mean_evm_pct": c["mean_evm_pct"],
                "tdl_n_windows": int(round(t["n_windows"])),
                "tdl_n_detected": int(round(t["n_detected"])),
                "tdl_n_crc_pass": int(round(t["n_crc_pass"])),
                "tdl_crc_pass_pct": t["crc_pass_pct"],
                "tdl_mean_evm_pct": t["mean_evm_pct"],
                "diff_crc_pass_pct": t["crc_pass_pct"] - c["crc_pass_pct"],
                "diff_mean_evm_pct": t["mean_evm_pct"] - c["mean_evm_pct"],
            }
        )
    return rows


def plot_cdl_vs_tdl_nrdump(
    out_dir: Path,
    diff_rows: Sequence[Mapping[str, Any]],
) -> Path:
    """Plot Conditional BLER (%) and EVM (%) vs SNR for CDL-C/D vs TDL-BCD."""
    fig, (ax_bler, ax_evm) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)

    ordered_keys = [mk for mk, _, _ in SHARED_DL_ARCHS] + [mk for mk, _, _ in NRDUMP_BASELINES]
    for arch_key in ordered_keys:
        pts = sorted(
            (r for r in diff_rows if r["arch_key"] == arch_key),
            key=lambda z: float(z["snr_db"]),
        )
        if not pts:
            continue
        snrs = [float(p["snr_db"]) for p in pts]
        short_lbl = str(pts[0]["short_label"])
        color = ARCH_COLORS.get(arch_key, "#333333")
        is_baseline = pts[0]["category"] == "baseline"

        metric_axes = (
            (ax_bler, "cdl_cond_bler_pct", "tdl_cond_bler_pct"),
            (ax_evm, "cdl_evm_pct", "tdl_evm_pct"),
        )
        for ax, cdl_col, tdl_col in metric_axes:
            if is_baseline:
                ax.plot(
                    snrs,
                    [float(p[cdl_col]) for p in pts],
                    label=short_lbl,
                    color=color,
                    linestyle=":",
                    marker="o",
                    linewidth=1.8,
                    markersize=4.0,
                )
            else:
                ax.plot(
                    snrs,
                    [float(p[cdl_col]) for p in pts],
                    label=f"{short_lbl} [CDL]",
                    color=color,
                    linestyle="-",
                    marker="o",
                    linewidth=1.9,
                    markersize=4.0,
                )
                ax.plot(
                    snrs,
                    [float(p[tdl_col]) for p in pts],
                    label=f"{short_lbl} [TDL]",
                    color=color,
                    linestyle="--",
                    marker="s",
                    linewidth=1.9,
                    markersize=4.0,
                )

    ax_bler.set_title("NRdump AWGN Sweep: Conditional BLER (%)", fontsize=11, fontweight="bold")
    ax_bler.set_xlabel("Added AWGN SNR [dB]")
    ax_bler.set_ylabel("Conditional BLER [%]")
    ax_bler.set_ylim(-2.0, 105.0)
    ax_bler.axhline(10.0, color="#aaaaaa", linestyle="--", linewidth=0.9)
    ax_bler.grid(True, alpha=0.3)

    ax_evm.set_title("NRdump AWGN Sweep: PBCH QPSK EVM (%)", fontsize=11, fontweight="bold")
    ax_evm.set_xlabel("Added AWGN SNR [dB]")
    ax_evm.set_ylabel("EVM [%]")
    ax_evm.grid(True, alpha=0.3)

    handles, labels = ax_bler.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.0, bbox_to_anchor=(0.5, -0.09))
    fig.suptitle(
        "271-RE CDL-C/D vs TDL-BCD on Real NRdump (Conditional BLER & EVM Only)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.10, 1, 0.94])
    p = out_dir / "plot_271re_cdl_vs_tdl_nrdump.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def _fmt_float(val: Optional[float], fmt: str = "{:.2f}") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return fmt.format(float(val))


def _append_nrdump_sweep_table(
    lines: List[str],
    *,
    heading: str,
    ordered_keys: Sequence[str],
    diff_rows: Sequence[Mapping[str, Any]],
    snr_grid_db: Sequence[float],
    cdl_col: str,
    tdl_col: str,
    cell_fmt: str,
) -> None:
    """Append one Markdown table comparing CDL vs TDL NRdump sweep metrics across SNRs."""
    lines.extend([
        "",
        heading,
        "| Estimator | " + " | ".join(f"{s:+.0f} dB (CDL/TDL)" for s in snr_grid_db) + " |",
        "| :--- | " + " | ".join("---:" for _ in snr_grid_db) + " |",
    ])
    for arch_key in ordered_keys:
        pts = [r for r in diff_rows if r["arch_key"] == arch_key]
        if not pts:
            continue
        short_lbl = str(pts[0]["short_label"])
        cells = []
        for s in snr_grid_db:
            hit = [p for p in pts if abs(float(p["snr_db"]) - float(s)) < 1e-6]
            if hit:
                cells.append(cell_fmt.format(float(hit[0][cdl_col]), float(hit[0][tdl_col])))
            else:
                cells.append("N/A")
        lines.append(f"| {short_lbl} | " + " | ".join(cells) + " |")


def write_comparison_report(
    out_dir: Path,
    *,
    synthetic_rows: Sequence[Mapping[str, Any]],
    raw_rows: Sequence[Mapping[str, Any]],
    diff_rows: Sequence[Mapping[str, Any]],
    snr_grid_db: Sequence[float] = AWGN_SNR_GRID_DB,
) -> Path:
    """Write ``cdl_vs_tdl_271re_comparison.md``."""
    lines: List[str] = [
        "# 271-RE CDL-C/D vs TDL-BCD Symmetric Comparison Report",
        "",
        "## 1. Synthetic Test 576-RE NMSE (dB)",
        "| Method | CDL-C/D Test (dB) | TDL-BCD Test_ID (dB) | TDL-AE Test_OOD (dB) | TDL_ID - CDL (dB) | TDL_OOD - CDL (dB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in synthetic_rows:
        lines.append(
            f"| {r['label']} | {_fmt_float(r['cdl_test_nmse_576_db'])} | "
            f"{_fmt_float(r['tdl_id_nmse_576_db'])} | {_fmt_float(r['tdl_ood_nmse_576_db'])} | "
            f"{_fmt_float(r['tdl_id_minus_cdl_db'], '{:+.2f}')} | {_fmt_float(r['tdl_ood_minus_cdl_db'], '{:+.2f}')} |"
        )

    lines.extend([
        "",
        "## 2. NRdump Raw Capture PBCH CRC Pass Rate & EVM",
        "| Estimator | CDL CRC Pass (%) | TDL CRC Pass (%) | Diff CRC (%) | CDL EVM (%) | TDL EVM (%) | Diff EVM (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in raw_rows:
        lines.append(
            f"| {r['short_label']} | {_fmt_float(r['cdl_crc_pass_pct'], '{:.1f}%')} | "
            f"{_fmt_float(r['tdl_crc_pass_pct'], '{:.1f}%')} | {_fmt_float(r['diff_crc_pass_pct'], '{:+.1f}%')} | "
            f"{_fmt_float(r['cdl_mean_evm_pct'])} | {_fmt_float(r['tdl_mean_evm_pct'])} | "
            f"{_fmt_float(r['diff_mean_evm_pct'], '{:+.2f}')} |"
        )

    ordered_keys = [mk for mk, _, _ in SHARED_DL_ARCHS] + [mk for mk, _, _ in NRDUMP_BASELINES]
    _append_nrdump_sweep_table(
        lines,
        heading="## 3. NRdump AWGN Noise-Loading Sweep — Conditional BLER (%)",
        ordered_keys=ordered_keys,
        diff_rows=diff_rows,
        snr_grid_db=snr_grid_db,
        cdl_col="cdl_cond_bler_pct",
        tdl_col="tdl_cond_bler_pct",
        cell_fmt="{:.1f}% / {:.1f}%",
    )
    _append_nrdump_sweep_table(
        lines,
        heading="## 4. NRdump AWGN Noise-Loading Sweep — EVM (%)",
        ordered_keys=ordered_keys,
        diff_rows=diff_rows,
        snr_grid_db=snr_grid_db,
        cdl_col="cdl_evm_pct",
        tdl_col="tdl_evm_pct",
        cell_fmt="{:.2f} / {:.2f}",
    )

    p = out_dir / "cdl_vs_tdl_271re_comparison.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Symmetric 271-RE CDL-C/D vs TDL-BCD Comparison Report & Plot."
    )
    ap.add_argument("--cdl-dir", type=str, default="results/run_20_fair_271re_cdl")
    ap.add_argument("--tdl-dir", type=str, default="results/run_21_fair_271re_tdl")
    ap.add_argument("--cdl-nrdump-dir", type=str, default="results/run_20_nrdump_271re_cdl")
    ap.add_argument("--tdl-nrdump-dir", type=str, default="results/run_21_nrdump_271re_tdl")
    ap.add_argument("--out-dir", type=str, default="results/run_21_nrdump_271re_tdl")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cdl_dir = _resolve_repo_path(args.cdl_dir)
    tdl_dir = _resolve_repo_path(args.tdl_dir)
    cdl_nrdump_dir = _resolve_repo_path(args.cdl_nrdump_dir)
    tdl_nrdump_dir = _resolve_repo_path(args.tdl_nrdump_dir)
    out_dir = _resolve_repo_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    synthetic_rows = build_synthetic_nmse_comparison(cdl_dir, tdl_dir)
    raw_rows = build_nrdump_raw_comparison(cdl_nrdump_dir, tdl_nrdump_dir)
    diff_rows = build_nrdump_sweep_diff(cdl_nrdump_dir, tdl_nrdump_dir, AWGN_SNR_GRID_DB)

    diff_csv_path = out_dir / "cdl_vs_tdl_271re_nrdump_diff.csv"
    _write_csv(diff_csv_path, diff_rows, DIFF_CSV_FIELDNAMES)

    plot_path = plot_cdl_vs_tdl_nrdump(out_dir, diff_rows)
    report_path = write_comparison_report(
        out_dir,
        synthetic_rows=synthetic_rows,
        raw_rows=raw_rows,
        diff_rows=diff_rows,
        snr_grid_db=AWGN_SNR_GRID_DB,
    )

    summary_path = out_dir / "comparison_summary.json"
    _write_json_strict(
        summary_path,
        {
            "cdl_dir": str(cdl_dir),
            "tdl_dir": str(tdl_dir),
            "cdl_nrdump_dir": str(cdl_nrdump_dir),
            "tdl_nrdump_dir": str(tdl_nrdump_dir),
            "out_dir": str(out_dir),
            "snr_grid_db": list(AWGN_SNR_GRID_DB),
            "synthetic_nmse_comparison": synthetic_rows,
            "nrdump_raw_comparison": raw_rows,
            "nrdump_sweep_diff": diff_rows,
            "artifacts": {
                "comparison_md": str(report_path),
                "nrdump_diff_csv": str(diff_csv_path),
                "plot_png": str(plot_path),
                "summary_json": str(summary_path),
            },
        },
    )
    print(f"[Done] Report: {report_path} | Plot: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
