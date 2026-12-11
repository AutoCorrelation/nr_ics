"""Shared-sync NRdump AWGN Noise-Loading SNR Sweep across all trained DL models & baselines.

Runs OAI Pre-CE synchronization ONCE per noisy (window, SNR, repeat) realization
and evaluates all 12 trained DL checkpoints + classical LS/LMMSE (144 & 398 RE)
on the exact same noisy IQ captures (Read-Only NRdump, 100% fair comparison).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import build_dl_estimator
from src.eval.evaluator import evaluate_nrdump, make_classical_estimators
from src.models.factory import build_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Shared-sync NRdump AWGN Noise-Loading SNR Sweep.")
    ap.add_argument("--run-dir", type=Path, default=Path("results/run_01"))
    ap.add_argument("--nrdump-root", type=Path, default=REPO_ROOT / "NRdump")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--snr-grid", type=str, default="-10,-5,0,5,10")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--device", type=str, default="auto")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    snr_grid = [float(x.strip()) for x in args.snr_grid.split(",") if x.strip()]
    out_dir = args.out_dir if args.out_dir is not None else (args.run_dir / "nrdump_snr_sweep")
    out_dir.mkdir(parents=True, exist_ok=True)

    estimators: dict[str, Any] = {}

    # 1. Classical baselines (both 144 RE and 398 RE, excluding Oracle since NRdump has no h_true)
    for p_mode, tag in [("dmrs_only", "144"), ("dmrs_pss_sss", "398")]:
        cls_map = make_classical_estimators(pilot_mode=p_mode)
        estimators[f"LS ({tag} RE)"] = cls_map["LS + 2D Interp"]
        estimators[f"Practical LMMSE ({tag} RE)"] = cls_map["Practical 2D LMMSE"]

    # 2. All trained DL checkpoints under run_dir/<config>/<model>/best.pt
    ckpts = sorted(args.run_dir.glob("*/*/best.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No best.pt checkpoints found under {args.run_dir}")

    for ckpt_path in ckpts:
        model_dir = ckpt_path.parent
        cfg_name = model_dir.parent.name
        model_name = model_dir.name
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = build_model(ckpt["model_name"], in_channels=int(ckpt["in_channels"])).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        label = f"{cfg_name}/{model_name}"
        estimators[label] = build_dl_estimator(
            model=model,
            in_channels=int(ckpt["in_channels"]),
            pilot_mode=str(ckpt["pilot_mode"]),
            temporal_mode=str(ckpt["temporal_mode"]),
            norm_mode=str(ckpt.get("norm_mode", "rms_only")),
            include_conjugate_diff=bool(ckpt.get("include_conjugate_diff", False)),
            target_burst_idx=int(ckpt.get("target_burst_idx", -1)),
            device=device,
        )

    print(
        f"Loaded {len(estimators)} estimators ({len(ckpts)} DL + 4 classical) on {device}. "
        f"Running NRdump sweep SNR={snr_grid} dB, repeats={args.repeats}..."
    )

    raw_rows, sweep_rows = evaluate_nrdump(
        nrdump_root=args.nrdump_root,
        estimators=estimators,
        snr_grid_db=snr_grid,
        repeats=args.repeats,
        out_dir=out_dir,
        seed=args.seed,
    )

    # Write concise Markdown summary
    md_lines = [
        "# Real NRdump AWGN Noise-Loading SNR Sweep Report",
        "",
        f"- **Run Directory**: `{args.run_dir}`",
        f"- **SNR Grid (dB)**: `{snr_grid}`",
        f"- **Repeats per Window**: `{args.repeats}`",
        f"- **Estimators Evaluated**: `{len(estimators)}` ({len(ckpts)} DL + 4 Classical)",
        f"- **Elapsed**: `{time.perf_counter() - t0:.1f}s`",
        "",
        "## Sweep Summary (Conditional BLER / Overall BLER / PSS-SSS MDR / EVM)",
        "",
        "| Estimator | SNR (dB) | N | Det | Cond. BLER (%) | Overall BLER (%) | Strict MDR (%) | NoDet MDR (%) | EVM (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sweep_rows:
        md_lines.append(
            f"| {r['Estimator']} | {r['SNR_dB']:.1f} | {int(r['N_Trials'])} | {int(r['N_Detected'])} | "
            f"{r['Conditional_BLER_Pct']:.2f} | {r['Overall_BLER_Pct']:.2f} | "
            f"{r['PSS_SSS_MDR_Strict_Pct']:.2f} | {r['PSS_SSS_MDR_NoDetect_Pct']:.2f} | "
            f"{r['EVM_Pct']:.2f} |"
        )
    report_path = out_dir / "nrdump_sweep_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved NRdump sweep report: {report_path.resolve()} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
