"""271-RE (dmrs_sss) CDL-C/D NRdump AWGN Sweep Evaluation (Conditional BLER & EVM only).

Evaluates the 5 DL models in ``configs/benchmark_fair_271re_cdl.json`` alongside
``271-RE`` classical baselines (``LS + 2D Interp (271-RE)`` and
``Practical 2D LMMSE (271-RE)``) on read-only USRP B210 ``NRdump`` captures.

Reports ONLY ``Conditional_BLER_Pct`` and ``EVM_Pct`` (plus ``SNR_dB`` and
``N_Detected``) across the AWGN noise-loading sweep, along with raw capture
PBCH CRC pass rate and EVM.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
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

from scripts.eval_bler_waterfall_271re_cdl import build_model_from_cfg_271
from scripts.train_kd import resolve_device
from src.eval.evaluator import EstimatorFn, evaluate_nrdump, make_classical_estimators
from src.features.pilots import (
    build_one_layer_input_features,
    ls_interp_pci_flat_to_grid_6ch,
    scatter_pbch_576_to_grid,
)
from src.models.simple_mlp_243 import extract_pbch_576_torch

PILOT_MODE: str = "dmrs_sss"
INPUT_MODE: str = "ls_interp_pci"
NORM_MODE: str = "rms_only"


def _resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (_REPO_ROOT / p)


def build_nrdump_271_dl_estimator(
    ckpt_path: Path,
    model_cfg: Optional[Mapping[str, Any]] = None,
    *,
    device: torch.device,
) -> Tuple[EstimatorFn, Dict[str, Any]]:
    """Load a 271-RE DL checkpoint and return an ``(rx_grid, meta) -> h_est`` callable."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_entry: Dict[str, Any]
    if model_cfg is not None:
        cfg_entry = dict(model_cfg)
    elif "model_cfg" in ckpt and isinstance(ckpt["model_cfg"], Mapping):
        cfg_entry = dict(ckpt["model_cfg"])
    else:
        raise KeyError(
            f"Checkpoint {ckpt_path} does not contain 'model_cfg' and model_cfg was not provided."
        )

    family = str(cfg_entry["model_family"])
    pilot_mode = str(cfg_entry.get("pilot_mode", PILOT_MODE))
    input_mode = str(cfg_entry.get("input_mode", INPUT_MODE))
    norm_mode = str(cfg_entry.get("norm_mode", NORM_MODE))
    out_mode = str(cfg_entry.get("out_mode", "out_576"))

    if pilot_mode != PILOT_MODE:
        raise ValueError(f"Expected pilot_mode={PILOT_MODE!r}, got {pilot_mode!r}")
    if input_mode != INPUT_MODE:
        raise ValueError(f"Expected input_mode={INPUT_MODE!r}, got {input_mode!r}")
    if norm_mode != NORM_MODE:
        raise ValueError(f"Expected norm_mode={NORM_MODE!r}, got {norm_mode!r}")

    model = build_model_from_cfg_271(cfg_entry).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    def _estimate(rx_grid: np.ndarray, est_meta: Mapping[str, Any]) -> np.ndarray:
        pci = int(est_meta["pci"])
        ssb_index = int(est_meta["ssb_index"])
        feat = build_one_layer_input_features(
            rx_grid=np.asarray(rx_grid, dtype=np.complex128),
            pci=pci,
            ssb_index=ssb_index,
            h_true=None,
            pilot_mode=pilot_mode,
            input_mode=input_mode,
            norm_mode=norm_mode,
        )
        scale = float(feat["scale"])
        x_t = torch.from_numpy(feat["x"]).unsqueeze(0).to(device=device, dtype=torch.float32)

        with torch.no_grad():
            if family == "simple_one_layer_mlp":
                pci_t = torch.tensor([pci], dtype=torch.long, device=device)
                pred_576 = model(x_t, pci=pci_t)
            elif family in ("mlp_mixer", "ce_vit", "reesnet"):
                grid_6ch = ls_interp_pci_flat_to_grid_6ch(x_t)
                raw_out = model(grid_6ch)
                pred_576 = extract_pbch_576_torch(raw_out) if out_mode == "out_240x4" else raw_out
            elif family == "yednn":
                in_mode = str(cfg_entry.get("model_kwargs", {}).get("input_mode", "grid"))
                if in_mode == "flat":
                    raw_out = model(x_t)
                else:
                    grid_6ch = ls_interp_pci_flat_to_grid_6ch(x_t)
                    raw_out = model(grid_6ch)
                pred_576 = extract_pbch_576_torch(raw_out) if out_mode == "out_240x4" else raw_out
            else:
                raise ValueError(f"Unsupported model_family: {family!r}")

        pred_np = pred_576[0].detach().cpu().numpy()
        h_576 = (
            pred_np[0, :, 0].astype(np.float64)
            + 1j * pred_np[1, :, 0].astype(np.float64)
        ) * scale
        return scatter_pbch_576_to_grid(h_576).astype(np.complex128, copy=False)

    meta_out = {
        "family": family,
        "pilot_mode": pilot_mode,
        "input_mode": input_mode,
        "norm_mode": norm_mode,
        "out_mode": out_mode,
        "run_name": str(cfg_entry.get("run_name", ckpt_path.parent.name)),
        "method_key": str(cfg_entry.get("method_key", ckpt_path.parent.name)),
        "display_label": str(cfg_entry.get("display_label", ckpt_path.parent.name)),
    }
    return _estimate, meta_out


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def filter_sweep_rows(sweep_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Retain ONLY Estimator, SNR_dB, N_Detected, Conditional_BLER_Pct, EVM_Pct."""
    filtered: List[Dict[str, Any]] = []
    for row in sweep_rows:
        filtered.append(
            {
                "Estimator": str(row["Estimator"]),
                "SNR_dB": float(row["SNR_dB"]),
                "N_Detected": int(row["N_Detected"]),
                "Conditional_BLER_Pct": float(row["Conditional_BLER_Pct"]),
                "EVM_Pct": float(row["EVM_Pct"]),
            }
        )
    return filtered


def filter_raw_rows(raw_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Retain ONLY raw capture CRC & EVM fields."""
    filtered: List[Dict[str, Any]] = []
    for row in raw_rows:
        filtered.append(
            {
                "estimator": str(row["estimator"]),
                "file_id": str(row["file_id"]),
                "operator": str(row["operator"]),
                "window_index": int(row["window_index"]),
                "detected": bool(row["detected"]),
                "pci": int(row["pci"]),
                "ssb_index": int(row["ssb_index"]),
                "est_snr_db": float(row["est_snr_db"]),
                "crc_ok": bool(row["crc_ok"]),
                "block_error": int(row["block_error"]),
                "evm_percent": float(row["evm_percent"]),
            }
        )
    return filtered


def summarize_raw_crc_evm(raw_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute per-estimator raw capture CRC pass rate and mean EVM."""
    by_est: Dict[str, List[Mapping[str, Any]]] = {}
    for row in raw_rows:
        by_est.setdefault(str(row["estimator"]), []).append(row)

    summary: Dict[str, Dict[str, Any]] = {}
    for est, rows in by_est.items():
        det_rows = [r for r in rows if bool(r["detected"])]
        n_det = len(det_rows)
        n_crc = sum(1 for r in det_rows if bool(r["crc_ok"]))
        evm_vals = [float(r["evm_percent"]) for r in det_rows if math.isfinite(float(r["evm_percent"]))]
        summary[est] = {
            "n_windows": len(rows),
            "n_detected": n_det,
            "n_crc_pass": n_crc,
            "crc_pass_pct": (100.0 * n_crc / n_det) if n_det > 0 else float("nan"),
            "mean_evm_pct": float(np.mean(evm_vals)) if evm_vals else float("nan"),
        }
    return summary


def plot_cond_bler_evm_vs_snr(
    sweep_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Create a 2-panel figure of Conditional_BLER_Pct and EVM_Pct vs SNR_dB."""
    by_est: Dict[str, List[Mapping[str, Any]]] = {}
    for row in sweep_rows:
        by_est.setdefault(str(row["Estimator"]), []).append(row)

    palette = [
        ("#7f7f7f", "x", "--"),
        ("#2ca02c", "^", "-."),
        ("#9467bd", "v", "--"),
        ("#8c564b", "P", "-"),
        ("#17becf", "*", "-"),
        ("#d62728", "s", "-"),
        ("#ff7f0e", "D", "-"),
    ]

    fig, (ax_bler, ax_evm) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    for idx, (est_name, est_rows) in enumerate(by_est.items()):
        rows_s = sorted(est_rows, key=lambda r: float(r["SNR_dB"]))
        snrs = [float(r["SNR_dB"]) for r in rows_s]
        blers = [float(r["Conditional_BLER_Pct"]) for r in rows_s]
        evms = [float(r["EVM_Pct"]) for r in rows_s]
        col, mk, ls = palette[idx % len(palette)]
        ax_bler.plot(snrs, blers, label=est_name, color=col, marker=mk, linestyle=ls, linewidth=1.8)
        ax_evm.plot(snrs, evms, label=est_name, color=col, marker=mk, linestyle=ls, linewidth=1.8)

    ax_bler.set_xlabel("Target SNR after AWGN Noise-Loading (dB)")
    ax_bler.set_ylabel("Conditional PBCH BLER (%) [Lower is Better]")
    ax_bler.set_title("NRdump AWGN Sweep: Conditional BLER (271-RE)")
    ax_bler.grid(True, linestyle="--", alpha=0.35)
    ax_bler.legend(fontsize=7.2, loc="best")

    ax_evm.set_xlabel("Target SNR after AWGN Noise-Loading (dB)")
    ax_evm.set_ylabel("PBCH QPSK EVM (%) [Lower is Better]")
    ax_evm.set_title("NRdump AWGN Sweep: PBCH EVM (271-RE)")
    ax_evm.grid(True, linestyle="--", alpha=0.35)
    ax_evm.legend(fontsize=7.2, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def filter_and_save_nrdump_outputs(
    raw_rows: Sequence[Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    config_info: Mapping[str, Any],
    ckpt_meta: Mapping[str, Any],
    elapsed_s: float,
) -> Dict[str, Any]:
    """Filter raw/sweep rows to Conditional BLER & EVM only and write CSV/PNG/JSON/MD."""
    out_dir.mkdir(parents=True, exist_ok=True)
    filtered_sweep = filter_sweep_rows(sweep_rows)
    filtered_raw = filter_raw_rows(raw_rows)
    raw_summary = summarize_raw_crc_evm(filtered_raw)

    sweep_csv = out_dir / "nrdump_sweep_cond_bler_evm.csv"
    raw_csv = out_dir / "nrdump_raw_crc_evm.csv"
    plot_png = out_dir / "nrdump_cond_bler_evm_vs_snr.png"
    summary_json = out_dir / "summary.json"
    report_md = out_dir / "nrdump_271re_report.md"

    _write_csv(
        sweep_csv,
        filtered_sweep,
        ["Estimator", "SNR_dB", "N_Detected", "Conditional_BLER_Pct", "EVM_Pct"],
    )
    _write_csv(
        raw_csv,
        filtered_raw,
        [
            "estimator",
            "file_id",
            "operator",
            "window_index",
            "detected",
            "pci",
            "ssb_index",
            "est_snr_db",
            "crc_ok",
            "block_error",
            "evm_percent",
        ],
    )
    plot_cond_bler_evm_vs_snr(filtered_sweep, plot_png)

    artifacts = {
        "nrdump_sweep_cond_bler_evm_csv": str(sweep_csv),
        "nrdump_raw_crc_evm_csv": str(raw_csv),
        "nrdump_cond_bler_evm_vs_snr_png": str(plot_png),
        "report_md": str(report_md),
    }

    summary_payload = {
        "config": dict(config_info),
        "elapsed_s": float(elapsed_s),
        "models": dict(ckpt_meta),
        "raw_summary": raw_summary,
        "sweep_rows": filtered_sweep,
        "artifacts": artifacts,
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    md_lines: List[str] = [
        "# NRdump 271-RE CDL-C/D AWGN Sweep Report (Conditional BLER & EVM)",
        "",
        f"- **Pilot Tier**: `271-RE` (`{PILOT_MODE}`)",
        f"- **SNR Grid (dB)**: `{config_info.get('snr_grid_db')}`",
        f"- **Repeats**: `{config_info.get('repeats')}` | **Seed**: `{config_info.get('seed')}` | **List Size**: `{config_info.get('list_size')}`",
        f"- **Elapsed**: `{elapsed_s:.1f}s`",
        "",
        "## 1. Raw NRdump Capture CRC Pass Rate & Mean EVM",
        "",
        "| Estimator | Windows | Detected | CRC Pass | CRC Pass (%) | Mean EVM (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for est_name, s in raw_summary.items():
        md_lines.append(
            f"| {est_name} | {s['n_windows']} | {s['n_detected']} | {s['n_crc_pass']} | "
            f"{s['crc_pass_pct']:.1f} | {s['mean_evm_pct']:.2f} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. AWGN Noise-Loading Sweep (Conditional BLER & EVM Only)",
            "",
            "| Estimator | SNR (dB) | N_Detected | Conditional_BLER_Pct | EVM_Pct |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in filtered_sweep:
        md_lines.append(
            f"| {r['Estimator']} | {r['SNR_dB']:.1f} | {int(r['N_Detected'])} | "
            f"{r['Conditional_BLER_Pct']:.2f} | {r['EVM_Pct']:.2f} |"
        )

    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate 271-RE CDL-C/D models on read-only NRdump (Conditional BLER & EVM only)."
    )
    ap.add_argument("--config", type=str, default="configs/benchmark_fair_271re_cdl.json")
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--nrdump-root", type=Path, default=Path("NRdump"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/run_20_nrdump_271re_cdl"))
    ap.add_argument("--snr-grid", type=str, default="-10,-8,-6,-4,-2,0,5,10")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--list-size", type=int, default=8)
    ap.add_argument("--max-captures", type=int, default=None)
    ap.add_argument("--device", type=str, default="auto")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    device = resolve_device(args.device)
    config_path = _resolve_repo_path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    ckpt_dir_raw = args.ckpt_dir if args.ckpt_dir is not None else cfg["output_dir"]
    ckpt_dir = _resolve_repo_path(ckpt_dir_raw)
    snr_grid = [float(x.strip()) for x in args.snr_grid.split(",") if x.strip()]
    out_dir = _resolve_repo_path(args.out_dir)

    classical = make_classical_estimators(
        pilot_mode=PILOT_MODE,
        nominal_delay_spread_ns=100.0,
        nominal_doppler_hz=5.0,
        include_oracle=False,
    )
    estimators: Dict[str, EstimatorFn] = {
        "LS + 2D Interp (271-RE)": classical["LS + 2D Interp"],
        "Practical 2D LMMSE (271-RE)": classical["Practical 2D LMMSE"],
    }

    ckpt_meta: Dict[str, Any] = {}
    for m_cfg in cfg["models"]:
        run_name = str(m_cfg["run_name"])
        ckpt_path = ckpt_dir / run_name / "best.pt"
        fn, meta = build_nrdump_271_dl_estimator(ckpt_path, m_cfg, device=device)
        label = str(m_cfg.get("display_label", run_name))
        estimators[label] = fn
        ckpt_meta[label] = {
            "ckpt_path": str(ckpt_path),
            "meta": meta,
        }

    print(
        f"Running 271-RE CDL-C/D NRdump AWGN sweep on {len(estimators)} estimators "
        f"(device={device}, snr_grid={snr_grid}, repeats={args.repeats}, seed={args.seed})..."
    )

    # Pass out_dir=None so evaluator.py does not emit generic MDR/Overall_BLER files.
    raw_rows, sweep_rows = evaluate_nrdump(
        nrdump_root=_resolve_repo_path(args.nrdump_root),
        estimators=estimators,
        snr_grid_db=snr_grid,
        repeats=args.repeats,
        out_dir=None,
        seed=args.seed,
        max_captures=args.max_captures,
        list_size=args.list_size,
    )

    elapsed_s = time.perf_counter() - t0
    config_info = {
        "config": str(config_path),
        "ckpt_dir": str(ckpt_dir),
        "nrdump_root": str(args.nrdump_root),
        "pilot_mode": PILOT_MODE,
        "snr_grid_db": snr_grid,
        "repeats": int(args.repeats),
        "seed": int(args.seed),
        "list_size": int(args.list_size),
        "max_captures": args.max_captures,
        "device": str(device),
    }
    filter_and_save_nrdump_outputs(
        raw_rows,
        sweep_rows,
        out_dir,
        config_info=config_info,
        ckpt_meta=ckpt_meta,
        elapsed_s=elapsed_s,
    )
    print(f"Saved 271-RE NRdump report & artifacts to {out_dir.resolve()} in {elapsed_s:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
