"""CE-ViT 2D Bilinear Pre-Interpolation Ablation: Shared-Sync NRdump Sweep & Report.

Runs a SINGLE shared-sync Read-Only NRdump AWGN Noise-Loading SNR Sweep
(-10, -5, 0, 5, 10 dB; repeats=3; seed=20261130) comparing 8 estimators on
identical noisy IQ realizations:
  1) CE-ViT 144 RE (zero_filled_3ch)    [results/run_01/dmrs144_single/ce_vit]
  2) CE-ViT 144 RE (interp_2ch)         [results/run_01_cevit_bilinear/dmrs144_single_interp2/ce_vit]
  3) CE-ViT 144 RE (interp_mask_3ch)    [results/run_01_cevit_bilinear/dmrs144_single_interp3/ce_vit]
  4) CE-ViT 398 RE (zero_filled_3ch)    [results/run_01/dmrs398_single/ce_vit]
  5) CE-ViT 398 RE (interp_2ch)         [results/run_01_cevit_bilinear/dmrs398_single_interp2/ce_vit]
  6) CE-ViT 398 RE (interp_mask_3ch)    [results/run_01_cevit_bilinear/dmrs398_single_interp3/ce_vit]
  7) Practical LMMSE (144 RE)
  8) Practical LMMSE (398 RE)

Combines Synthetic Test metrics (from each run's eval_meta.json) with Real
NRdump -5 dB & 0 dB (plus full SNR sweep) into:
  results/run_01_cevit_bilinear/bilinear_ablation_report.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import build_dl_estimator
from src.eval.evaluator import evaluate_nrdump, make_classical_estimators
from src.models.factory import build_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run CE-ViT Bilinear Pre-Interpolation 8-way NRdump sweep and report."
    )
    ap.add_argument(
        "--baseline-run-dir",
        type=Path,
        default=REPO_ROOT / "results" / "run_01",
        help="Path to run_01 baseline directory.",
    )
    ap.add_argument(
        "--ablation-dir",
        type=Path,
        default=REPO_ROOT / "results" / "run_01_cevit_bilinear",
        help="Path to run_01_cevit_bilinear directory.",
    )
    ap.add_argument(
        "--nrdump-root",
        type=Path,
        default=REPO_ROOT / "NRdump",
        help="Read-only path to NRdump directory.",
    )
    ap.add_argument("--snr-grid", type=str, default="-10,-5,0,5,10")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--device", type=str, default="auto")
    return ap.parse_args(argv)


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None:
        return "-"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(f):
        return "-"
    return f"{f:.{digits}f}"


def _fmt_int(val: Any) -> str:
    if val is None:
        return "-"
    try:
        return f"{int(val):,}"
    except (TypeError, ValueError):
        return str(val)


def _load_meta(meta_path: Path) -> dict[str, Any]:
    if not meta_path.is_file():
        raise FileNotFoundError(f"eval_meta.json not found: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _load_dl_entry(
    ckpt_path: Path,
    device: torch.device,
) -> Any:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(
        str(ckpt["model_name"]),
        in_channels=int(ckpt["in_channels"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return build_dl_estimator(
        model=model,
        device=device,
        pilot_mode=str(ckpt.get("pilot_mode", "dmrs_only")),
        temporal_mode=str(ckpt.get("temporal_mode", "single_ssb")),
        norm_mode=str(ckpt.get("norm_mode", "rms_only")),
        include_conjugate_diff=bool(ckpt.get("include_conjugate_diff", False)),
        target_burst_idx=int(ckpt.get("target_burst_idx", -1)),
        in_channels=int(ckpt["in_channels"]),
        input_repr=str(ckpt.get("input_repr", "zero_filled")),
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    snr_grid = [float(x.strip()) for x in args.snr_grid.split(",") if x.strip()]

    base_dir = args.baseline_run_dir
    abl_dir = args.ablation_dir
    sweep_out_dir = abl_dir / "nrdump_snr_sweep"
    sweep_out_dir.mkdir(parents=True, exist_ok=True)

    # Ordered 8-way comparison specs
    dl_specs = [
        (
            "CE-ViT 144 RE (zero_filled_3ch)",
            "144 RE",
            "zero_filled (3ch)",
            base_dir / "dmrs144_single" / "ce_vit",
        ),
        (
            "CE-ViT 144 RE (interp_2ch)",
            "144 RE",
            "interp_2ch (2ch)",
            abl_dir / "dmrs144_single_interp2" / "ce_vit",
        ),
        (
            "CE-ViT 144 RE (interp_mask_3ch)",
            "144 RE",
            "interp_mask_3ch (3ch)",
            abl_dir / "dmrs144_single_interp3" / "ce_vit",
        ),
        (
            "CE-ViT 398 RE (zero_filled_3ch)",
            "398 RE",
            "zero_filled (3ch)",
            base_dir / "dmrs398_single" / "ce_vit",
        ),
        (
            "CE-ViT 398 RE (interp_2ch)",
            "398 RE",
            "interp_2ch (2ch)",
            abl_dir / "dmrs398_single_interp2" / "ce_vit",
        ),
        (
            "CE-ViT 398 RE (interp_mask_3ch)",
            "398 RE",
            "interp_mask_3ch (3ch)",
            abl_dir / "dmrs398_single_interp3" / "ce_vit",
        ),
    ]

    estimators: dict[str, Any] = {}
    synth_records: dict[str, dict[str, Any]] = {}

    for label, pilot_tag, repr_tag, run_path in dl_specs:
        estimators[label] = _load_dl_entry(run_path / "best.pt", device=device)
        meta = _load_meta(run_path / "eval_meta.json")
        agg = meta["synthetic_aggregate"]
        comp = meta["complexity"]
        synth_records[label] = {
            "pilot": pilot_tag,
            "repr": repr_tag,
            "NMSE_PBCH_dB": agg["NMSE_PBCH_dB"],
            "NMSE_Full_dB": agg["NMSE_Full_dB"],
            "Conditional_BLER_Pct": agg["Conditional_BLER_Pct"],
            "Overall_BLER_Pct": agg["Overall_BLER_Pct"],
            "Params": comp["params"],
            "FLOPs": comp["flops"],
        }

    # Classical baselines: Practical LMMSE (144 RE) & (398 RE)
    cls_144 = make_classical_estimators(pilot_mode="dmrs_only", include_oracle=False)
    cls_398 = make_classical_estimators(pilot_mode="dmrs_pss_sss", include_oracle=False)
    estimators["Practical LMMSE (144 RE)"] = cls_144["Practical 2D LMMSE"]
    estimators["Practical LMMSE (398 RE)"] = cls_398["Practical 2D LMMSE"]

    meta_144_base = _load_meta(base_dir / "dmrs144_single" / "ce_vit" / "eval_meta.json")
    meta_398_base = _load_meta(base_dir / "dmrs398_single" / "ce_vit" / "eval_meta.json")
    lmmse_144_agg = meta_144_base["classical_baselines"]["Practical 2D LMMSE"]
    lmmse_398_agg = meta_398_base["classical_baselines"]["Practical 2D LMMSE"]

    synth_records["Practical LMMSE (144 RE)"] = {
        "pilot": "144 RE",
        "repr": "Classical 2D LMMSE",
        "NMSE_PBCH_dB": lmmse_144_agg["NMSE_PBCH_dB"],
        "NMSE_Full_dB": lmmse_144_agg["NMSE_Full_dB"],
        "Conditional_BLER_Pct": lmmse_144_agg["Conditional_BLER_Pct"],
        "Overall_BLER_Pct": lmmse_144_agg["Overall_BLER_Pct"],
        "Params": None,
        "FLOPs": None,
    }
    synth_records["Practical LMMSE (398 RE)"] = {
        "pilot": "398 RE",
        "repr": "Classical 2D LMMSE",
        "NMSE_PBCH_dB": lmmse_398_agg["NMSE_PBCH_dB"],
        "NMSE_Full_dB": lmmse_398_agg["NMSE_Full_dB"],
        "Conditional_BLER_Pct": lmmse_398_agg["Conditional_BLER_Pct"],
        "Overall_BLER_Pct": lmmse_398_agg["Overall_BLER_Pct"],
        "Params": None,
        "FLOPs": None,
    }

    ordered_labels = [
        "CE-ViT 144 RE (zero_filled_3ch)",
        "CE-ViT 144 RE (interp_2ch)",
        "CE-ViT 144 RE (interp_mask_3ch)",
        "Practical LMMSE (144 RE)",
        "CE-ViT 398 RE (zero_filled_3ch)",
        "CE-ViT 398 RE (interp_2ch)",
        "CE-ViT 398 RE (interp_mask_3ch)",
        "Practical LMMSE (398 RE)",
    ]

    print(
        f"Running shared-sync Read-Only NRdump AWGN Noise-Loading sweep for "
        f"{len(estimators)} estimators on {device} | SNR={snr_grid} dB, "
        f"repeats={args.repeats}, seed={args.seed}..."
    )

    raw_rows, sweep_rows = evaluate_nrdump(
        nrdump_root=args.nrdump_root,
        estimators=estimators,
        snr_grid_db=snr_grid,
        repeats=args.repeats,
        out_dir=sweep_out_dir,
        seed=args.seed,
    )

    # Index sweep rows by (estimator, round(snr_db, 1))
    sweep_map: dict[tuple[str, float], dict[str, Any]] = {}
    for row in sweep_rows:
        sweep_map[(str(row["Estimator"]), round(float(row["SNR_dB"]), 1))] = row

    # Aggregate raw NRdump rows by estimator
    raw_summary: dict[str, dict[str, Any]] = {}
    for label in ordered_labels:
        rows_l = [r for r in raw_rows if str(r["estimator"]) == label]
        n_win = len(rows_l)
        det = [r for r in rows_l if bool(r.get("detected", False))]
        n_det = len(det)
        n_pass = sum(1 for r in det if bool(r.get("crc_ok", False)))
        evms = [
            float(r["evm_percent"])
            for r in det
            if r.get("evm_percent") is not None and math.isfinite(float(r["evm_percent"]))
        ]
        raw_summary[label] = {
            "N_Windows": n_win,
            "N_Detected": n_det,
            "CRC_Pass_Pct": 100.0 * n_pass / n_win if n_win else float("nan"),
            "EVM_Pct": float(np.mean(evms)) if evms else float("nan"),
        }

    elapsed_s = time.perf_counter() - t0

    # Build Markdown report
    lines: list[str] = [
        "# CE-ViT 2D Bilinear Pre-Interpolation Ablation Report",
        "",
        "## Experiment Setup",
        "",
        "- **Dataset (Synthetic)**: `results/run_01/dataset_master.h5` (exact same 16,000 / 2,000 / 2,000 zero-leakage split, seed `20261130`, `norm_mode=rms_only`).",
        "- **Real Signal Evaluation**: Shared-sync Read-Only USRP B210 `NRdump` AWGN Noise-Loading SNR Sweep.",
        f"- **NRdump SNR Grid (dB)**: `{snr_grid}` | **Repeats**: `{args.repeats}` | **Seed**: `{args.seed}`.",
        "- **Comparison Scope**: 6 CE-ViT variants (`zero_filled_3ch` vs `interp_2ch` vs `interp_mask_3ch` on `144 RE` and `398 RE`) + `Practical LMMSE (144 RE)` & `Practical LMMSE (398 RE)`.",
        f"- **Sweep Elapsed**: `{elapsed_s:.1f}s`",
        "",
        "## 1. Synthetic Test Set + Complexity Comparison",
        "",
        "| Estimator | Pilot | Input Repr | NMSE_PBCH (dB) | NMSE_Full (dB) | Cond. BLER (%) | Params | FLOPs |",
        "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label in ordered_labels:
        rec = synth_records[label]
        lines.append(
            f"| {label} | {rec['pilot']} | {rec['repr']} | "
            f"{_fmt(rec['NMSE_PBCH_dB'], 2)} | {_fmt(rec['NMSE_Full_dB'], 2)} | "
            f"{_fmt(rec['Conditional_BLER_Pct'], 2)} | "
            f"{_fmt_int(rec['Params'])} | {_fmt_int(rec['FLOPs'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Real NRdump AWGN Noise-Loading: `-5 dB` & `0 dB` Side-by-Side",
            "",
            "| Estimator | -5 dB Cond. BLER (%) | -5 dB Overall BLER (%) | -5 dB Strict MDR (%) | -5 dB EVM (%) | 0 dB Cond. BLER (%) | 0 dB Overall BLER (%) | 0 dB Strict MDR (%) | 0 dB EVM (%) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label in ordered_labels:
        r_m5 = sweep_map.get((label, -5.0), {})
        r_0 = sweep_map.get((label, 0.0), {})
        lines.append(
            f"| {label} | "
            f"{_fmt(r_m5.get('Conditional_BLER_Pct'), 2)} | {_fmt(r_m5.get('Overall_BLER_Pct'), 2)} | "
            f"{_fmt(r_m5.get('PSS_SSS_MDR_Strict_Pct'), 2)} | {_fmt(r_m5.get('EVM_Pct'), 2)} | "
            f"{_fmt(r_0.get('Conditional_BLER_Pct'), 2)} | {_fmt(r_0.get('Overall_BLER_Pct'), 2)} | "
            f"{_fmt(r_0.get('PSS_SSS_MDR_Strict_Pct'), 2)} | {_fmt(r_0.get('EVM_Pct'), 2)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Real NRdump Raw Capture Summary (No Added AWGN)",
            "",
            "| Estimator | N Windows | N Detected | CRC Pass (%) | EVM (%) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for label in ordered_labels:
        rs = raw_summary[label]
        lines.append(
            f"| {label} | {rs['N_Windows']} | {rs['N_Detected']} | "
            f"{_fmt(rs['CRC_Pass_Pct'], 2)} | {_fmt(rs['EVM_Pct'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## 4. Full NRdump AWGN Noise-Loading Sweep (`-10, -5, 0, 5, 10 dB`)",
            "",
            "| Estimator | SNR (dB) | N | Det | Cond. BLER (%) | Overall BLER (%) | Strict MDR (%) | NoDet MDR (%) | EVM (%) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label in ordered_labels:
        for snr_v in snr_grid:
            r = sweep_map.get((label, round(snr_v, 1)))
            if r is None:
                continue
            lines.append(
                f"| {label} | {float(r['SNR_dB']):.1f} | {int(r['N_Trials'])} | {int(r['N_Detected'])} | "
                f"{_fmt(r['Conditional_BLER_Pct'], 2)} | {_fmt(r['Overall_BLER_Pct'], 2)} | "
                f"{_fmt(r['PSS_SSS_MDR_Strict_Pct'], 2)} | {_fmt(r['PSS_SSS_MDR_NoDetect_Pct'], 2)} | "
                f"{_fmt(r['EVM_Pct'], 2)} |"
            )

    report_path = abl_dir / "bilinear_ablation_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved bilinear ablation report -> {report_path.resolve()} ({elapsed_s:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
