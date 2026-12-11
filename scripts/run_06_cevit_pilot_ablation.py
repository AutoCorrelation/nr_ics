"""Run Experiment 06 Stage 1 Pilot Input Representation Ablation with CE-ViT.

Compares ``zero_filled`` (3ch), ``interp_2ch`` (2ch), and ``interp_mask_3ch`` (3ch)
for ``CE-ViT`` on the exact ``run_06_cdlc_ood/dataset_cdlc.h5`` dataset
(CDL-C, 50~120 ns, 0~100 Hz, 3.55 GHz, Residual CFO +/-150 Hz, Residual STO +/-6 samples,
398 RE, rms_only, 300 epochs).

Reuses the already-trained ``cdlc_ce_vit`` (``zero_filled``) checkpoint when present
and trains ``pilot_ablation_cevit_interp_2ch`` and ``pilot_ablation_cevit_interp_mask_3ch``
with GPU VRAM-resident batching. Evaluates ID Test PBCH NMSE vs. SNR (bounded by
``LS + 2D Interp`` and ``Empirical Oracle LMMSE``; strictly NO Practical 2D LMMSE)
and Read-Only Real ``NRdump`` 26-window PBCH DD-NMSE / EVM / CRC-24C.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import _load_test_samples
from scripts.run_06_cdlc_ood_benchmark import (
    CLS_LS,
    CLS_ORACLE,
    DEFAULT_OUT_DIR,
    NORM_MODE,
    PILOT_MODE,
    PILOT_REPRS,
    PILOT_REPR_LABELS,
    RUN06_SEED,
    ModelRunSpec,
    _aggregate_nmse_by_estimator,
    _build_train_empirical_cov_bank,
    _load_cdlc_cfo_sto_lookup,
    _load_dl_model_and_estimator,
    _make_emp_oracle_estimator,
    _make_ls_estimator,
    _profile_model_both_devices,
    _train_single_model,
)
from scripts.train_kd import build_split_feature_tensors, resolve_device
from src.eval.evaluator import EstimatorFn, evaluate_synthetic
from src.eval.nrdump_dd import evaluate_nrdump_dd_nmse
from src.features.pilots import channels_per_burst_for_input_repr


def _bin_nmse_curve(
    rows: Sequence[Mapping[str, Any]],
    bin_edges: np.ndarray,
    bin_centers: np.ndarray,
) -> tuple[list[float], list[float]]:
    if not rows:
        return [], []
    snrs = np.array([float(r["snr_db"]) for r in rows], dtype=np.float64)
    nmses = np.array([float(r["nmse_pbch_db"]) for r in rows], dtype=np.float64)
    xs: list[float] = []
    ys: list[float] = []
    for b_i in range(len(bin_centers)):
        lo, hi = bin_edges[b_i], bin_edges[b_i + 1]
        mask = (
            (snrs >= lo) & (snrs <= hi)
            if b_i == len(bin_centers) - 1
            else (snrs >= lo) & (snrs < hi)
        )
        valid = mask & np.isfinite(nmses)
        if np.any(valid):
            xs.append(float(bin_centers[b_i]))
            ys.append(float(np.mean(nmses[valid])))
    return xs, ys


def _plot_cevit_pilot_ablation(
    ablation_rows: Sequence[Mapping[str, Any]],
    trials_by_est: Mapping[str, Sequence[Mapping[str, Any]]],
    out_path: Path,
) -> None:
    """3-panel plot: Bounded NMSE vs SNR, Zoomed CE-ViT 3-repr NMSE vs SNR, NRdump DD-NMSE/EVM."""
    colors = {
        "zero_filled": "#EF4444",
        "interp_2ch": "#2563EB",
        "interp_mask_3ch": "#059669",
    }
    markers = {
        "zero_filled": "s",
        "interp_2ch": "^",
        "interp_mask_3ch": "o",
    }

    bin_edges = np.arange(-15.0, 25.1, 5.0)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    fig = Figure(figsize=(18.0, 5.6))
    FigureCanvasAgg(fig)

    # Panel 1: ID Test PBCH NMSE vs SNR with LS Upper & Empirical Oracle Lower Bounds
    ax1 = fig.add_subplot(1, 3, 1)
    ls_x, ls_y = _bin_nmse_curve(trials_by_est.get(CLS_LS, []), bin_edges, bin_centers)
    or_x, or_y = _bin_nmse_curve(trials_by_est.get(CLS_ORACLE, []), bin_edges, bin_centers)
    if ls_x and or_x and len(ls_x) == len(or_x):
        ax1.fill_between(ls_x, or_y, ls_y, color="#E5E7EB", alpha=0.35, zorder=1)
    if ls_x:
        ax1.plot(ls_x, ls_y, linestyle="--", color="#6B7280", linewidth=1.6, label="LS + 2D Interp (Upper)", zorder=2)
    for repr_name in PILOT_REPRS:
        xs, ys = _bin_nmse_curve(trials_by_est.get(repr_name, []), bin_edges, bin_centers)
        if not xs:
            continue
        row_meta = next((r for r in ablation_rows if r["input_repr"] == repr_name), {})
        win_tag = " [WINNER]" if row_meta.get("is_winner") else ""
        mean_db = row_meta.get("id_pbch_nmse_db", float("nan"))
        ax1.plot(
            xs,
            ys,
            color=colors[repr_name],
            marker=markers[repr_name],
            linewidth=2.1,
            markersize=6.0,
            label=f"CE-ViT {PILOT_REPR_LABELS[repr_name]} ({mean_db:.2f} dB){win_tag}",
            zorder=4,
        )
    if or_x:
        ax1.plot(or_x, or_y, linestyle=":", color="#111827", linewidth=2.0, label="Empirical Oracle LMMSE (Lower)", zorder=3)
    ax1.set_title("CE-ViT ID Test: PBCH NMSE vs. SNR (Bounded)", fontsize=11.0, fontweight="bold")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("PBCH NMSE (dB) [Lower is Better]")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel 2: Zoomed CE-ViT 3-repr PBCH NMSE vs SNR (no classical bounds for crisp separation)
    ax2 = fig.add_subplot(1, 3, 2)
    for repr_name in PILOT_REPRS:
        xs, ys = _bin_nmse_curve(trials_by_est.get(repr_name, []), bin_edges, bin_centers)
        if not xs:
            continue
        row_meta = next((r for r in ablation_rows if r["input_repr"] == repr_name), {})
        win_tag = " [WINNER]" if row_meta.get("is_winner") else ""
        ax2.plot(
            xs,
            ys,
            color=colors[repr_name],
            marker=markers[repr_name],
            linewidth=2.3,
            markersize=6.5,
            label=f"{PILOT_REPR_LABELS[repr_name]}{win_tag}",
            zorder=4,
        )
    ax2.set_title("CE-ViT ID Test: Zoomed Pilot Input Comparison", fontsize=11.0, fontweight="bold")
    ax2.set_xlabel("SNR (dB)")
    ax2.set_ylabel("PBCH NMSE (dB) [Lower is Better]")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # Panel 3: Real NRdump 26-Window DD-NMSE & EVM
    ax3 = fig.add_subplot(1, 3, 3)
    x = np.arange(len(PILOT_REPRS), dtype=np.float64)
    width = 0.34
    dd_vals = [
        float(next((r["nrdump_dd_nmse_db"] for r in ablation_rows if r["input_repr"] == rn), float("nan")))
        for rn in PILOT_REPRS
    ]
    evm_vals = [
        float(next((r["nrdump_evm_pct"] for r in ablation_rows if r["input_repr"] == rn), float("nan")))
        for rn in PILOT_REPRS
    ]
    bar_colors = [colors[rn] for rn in PILOT_REPRS]
    b1 = ax3.bar(
        x - width / 2.0,
        [v if math.isfinite(v) else 0.0 for v in dd_vals],
        width=width,
        color=bar_colors,
        alpha=0.88,
        edgecolor="#111827",
        linewidth=0.7,
        label="NRdump DD-NMSE (dB)",
        zorder=3,
    )
    ax3.set_ylabel("NRdump Mean DD-NMSE (dB) [Lower is Better]")
    ax3.set_ylim(min(dd_vals) - 1.5, 0.0)
    ax3.set_xticks(x)
    xlabels = []
    for rn in PILOT_REPRS:
        row_meta = next((r for r in ablation_rows if r["input_repr"] == rn), {})
        xlabels.append(PILOT_REPR_LABELS[rn] + ("\n[WINNER]" if row_meta.get("is_winner") else ""))
    ax3.set_xticklabels(xlabels, fontsize=8.8)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.45, zorder=0)

    ax3_r = ax3.twinx()
    b2 = ax3_r.bar(
        x + width / 2.0,
        [v if math.isfinite(v) else 0.0 for v in evm_vals],
        width=width,
        color="#F59E0B",
        alpha=0.82,
        edgecolor="#92400E",
        linewidth=0.7,
        label="NRdump Mean EVM (%)",
        zorder=3,
    )
    ax3_r.set_ylabel("NRdump Mean EVM (%) [Lower is Better]")
    ax3_r.set_ylim(0.0, max(evm_vals) * 1.18)

    for bar, val in zip(b1, dd_vals):
        if math.isfinite(val):
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                val - 0.15,
                f"{val:.2f}",
                ha="center",
                va="top",
                fontsize=8.2,
                fontweight="bold",
            )
    for bar, val in zip(b2, evm_vals):
        if math.isfinite(val):
            ax3_r.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.6,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.0, framealpha=0.92)
    ax3.set_title("Real NRdump 26-Window: DD-NMSE & EVM", fontsize=11.0, fontweight="bold")

    fig.suptitle(
        "run_06_cdlc_ood Stage 1 (CE-ViT): Pilot Input Representation Ablation (398 RE, rms_only, 300 ep)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1 Pilot Input Representation Ablation for CE-ViT on run_06_cdlc_ood."
    )
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=RUN06_SEED)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--resume", action="store_true", default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.perf_counter()

    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    summary_dir = out_root / "ablation_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    h5_path = out_root / "dataset_cdlc.h5"
    if not h5_path.is_file():
        raise FileNotFoundError(f"Expected Stage 0 dataset at {h5_path}")

    dev = resolve_device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    # Map each pilot_repr to its checkpoint directory (reusing existing cdlc_ce_vit for zero_filled)
    run_dirs: dict[str, Path] = {
        "zero_filled": out_root / "cdlc_ce_vit",
        "interp_2ch": out_root / "pilot_ablation_cevit_interp_2ch",
        "interp_mask_3ch": out_root / "pilot_ablation_cevit_interp_mask_3ch",
    }

    print("=== CE-ViT Stage 1 Pilot Input Representation Ablation (398 RE, rms_only) ===")
    for repr_name in PILOT_REPRS:
        rdir = run_dirs[repr_name]
        spec = ModelRunSpec(
            run_name=rdir.name,
            display_label=f"CE-ViT ({PILOT_REPR_LABELS[repr_name]})",
            short_label=f"CE-ViT {repr_name}",
            model_name="ce_vit",
            input_repr=repr_name,
            model_kwargs=(),
        )
        need_train = not (
            args.resume
            and (rdir / "best.pt").is_file()
            and (rdir / "train_history.csv").is_file()
        )
        feat_cache = None
        if need_train:
            print(f"[Feature Cache] Building '{repr_name}' (398 RE, rms_only) for train/val...")
            feat_cache = {
                "train": build_split_feature_tensors(
                    h5_path=h5_path,
                    split="train",
                    pilot_mode=PILOT_MODE,
                    input_repr=repr_name,
                    norm_mode=NORM_MODE,
                    target_burst_idx=-1,
                ),
                "val": build_split_feature_tensors(
                    h5_path=h5_path,
                    split="val",
                    pilot_mode=PILOT_MODE,
                    input_repr=repr_name,
                    norm_mode=NORM_MODE,
                    target_burst_idx=-1,
                ),
            }
        _train_single_model(
            spec=spec,
            out_dir=rdir,
            h5_path=h5_path,
            feature_cache=feat_cache,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            device=dev,
            resume=args.resume,
        )
        del feat_cache

    # Load all 3 CE-ViT models + Classical Upper/Lower Bounds
    estimators_id: dict[str, EstimatorFn] = {}
    estimators_nrdump: dict[str, EstimatorFn] = {}
    profiles: dict[str, dict[str, Any]] = {}
    loaded_models: list[torch.nn.Module] = []

    for repr_name in PILOT_REPRS:
        ckpt_path = run_dirs[repr_name] / "best.pt"
        model, est_fn, info = _load_dl_model_and_estimator(ckpt_path, dev)
        loaded_models.append(model)
        prof = _profile_model_both_devices(
            model,
            in_channels=channels_per_burst_for_input_repr(repr_name),
            eval_device=dev,
        )
        profiles[repr_name] = {**info, **prof}
        estimators_id[repr_name] = est_fn
        estimators_nrdump[repr_name] = est_fn

    cov_bank_id = _build_train_empirical_cov_bank(h5_path, derotate_cfo_sto=True)
    cfo_sto_lookup = _load_cdlc_cfo_sto_lookup(h5_path)
    estimators_id[CLS_LS] = _make_ls_estimator(PILOT_MODE)
    estimators_id[CLS_ORACLE] = _make_emp_oracle_estimator(
        cov_bank_id, cfo_sto_lookup=cfo_sto_lookup
    )

    print("\n[Eval] Evaluating CE-ViT 3 pilot representations + LS/Oracle on ID Test (N=2000)...")
    id_samples = _load_test_samples(h5_path, None)
    id_trials, _ = evaluate_synthetic(
        samples=id_samples,
        estimators=estimators_id,
        eval_bler=False,
    )
    id_agg = _aggregate_nmse_by_estimator(id_trials)

    trials_by_est: dict[str, list[Mapping[str, Any]]] = {k: [] for k in estimators_id}
    for row in id_trials:
        est_k = str(row["estimator"])
        if est_k in trials_by_est:
            trials_by_est[est_k].append(row)

    print("[Eval] Evaluating CE-ViT 3 pilot representations on Real NRdump 26-Window (DD-NMSE)...")
    dd_res = evaluate_nrdump_dd_nmse(
        estimators=estimators_nrdump,
        nrdump_root=REPO_ROOT / "NRdump",
    )
    dd_summary = dd_res.get("summary", {})

    # Determine winner by lowest ID PBCH NMSE (dB)
    best_repr = min(
        PILOT_REPRS,
        key=lambda rn: float(id_agg[rn]["NMSE_PBCH_dB"]),
    )

    ablation_rows: list[dict[str, Any]] = []
    for repr_name in PILOT_REPRS:
        prof = profiles[repr_name]
        dd_rec = dd_summary.get(repr_name, {})
        ablation_rows.append(
            {
                "model": "ce_vit",
                "input_repr": repr_name,
                "in_channels": channels_per_burst_for_input_repr(repr_name),
                "params": int(prof["params"]),
                "flops": int(prof["flops"]),
                "mflops": float(prof["flops"]) / 1e6,
                "cpu_latency_ms": float(prof["cpu_latency_ms"]),
                "gpu_latency_ms": float(prof["gpu_latency_ms"]),
                "best_epoch": prof.get("best_epoch"),
                "val_pbch_nmse_db": prof.get("best_val_nmse_db"),
                "id_pbch_nmse_db": float(id_agg[repr_name]["NMSE_PBCH_dB"]),
                "id_full_nmse_db": float(id_agg[repr_name]["NMSE_Full_dB"]),
                "nrdump_dd_nmse_db": float(dd_rec.get("mean_dd_nmse_db", float("nan"))),
                "nrdump_evm_pct": float(dd_rec.get("mean_evm_pct", float("nan"))),
                "nrdump_crc_pass": int(dd_rec.get("n_crc_pass", 0)),
                "nrdump_crc_pass_pct": float(dd_rec.get("crc_pass_pct", float("nan"))),
                "is_winner": repr_name == best_repr,
            }
        )

    csv_path = summary_dir / "run06_cevit_pilot_ablation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    fig_path = summary_dir / "fig_run06_cevit_pilot_repr_ablation.png"
    _plot_cevit_pilot_ablation(ablation_rows, trials_by_est, fig_path)

    # Free GPU memory cleanly
    for m in loaded_models:
        del m
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== CE-ViT Stage 1 Pilot Input Representation Summary ===")
    for r in ablation_rows:
        tag = " [WINNER]" if r["is_winner"] else ""
        print(
            f"  {r['input_repr']:16s} | ID PBCH={r['id_pbch_nmse_db']:.2f} dB | "
            f"ID Full={r['id_full_nmse_db']:.2f} dB | NRdump DD-NMSE={r['nrdump_dd_nmse_db']:.2f} dB | "
            f"EVM={r['nrdump_evm_pct']:.2f}% | CRC={r['nrdump_crc_pass']}/26{tag}"
        )
    print(f"Saved CSV  -> {csv_path}")
    print(f"Saved Plot -> {fig_path}")
    print(f"Elapsed: {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
