"""Batch size sweep (bs in {64, 128, 256, 512}) on run_06_cdlc_ood (dataset_cdlc.h5, zero_filled).

Compares ``CE-ViT`` and ``PatchMixer (pos_embed=True)`` across batch sizes
``{64, 128, 256, 512}`` with fixed ``lr=1e-3``, ``AdamW(wd=1e-4)``,
``CosineAnnealingLR(T_max=300, eta_min=1e-6)``, ``398 RE``, ``zero_filled``,
``rms_only``. Reuses the existing ``bs=128`` checkpoints (``cdlc_ce_vit`` and
``cdlc_patch_mixer_posO``) and writes new runs + summary under
``results/run_06_cdlc_ood/batch_size_sweep/``.

Classical bounds: ``LS + 2D Interp`` (Upper) and ``Empirical Oracle LMMSE`` (Lower).
Strictly NO Practical 2D LMMSE.
"""

from __future__ import annotations

import argparse
import csv
import json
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
    RUN06_SEED,
    ModelRunSpec,
    _aggregate_nmse_by_estimator,
    _build_train_empirical_cov_bank,
    _load_cdlc_cfo_sto_lookup,
    _load_dl_model_and_estimator,
    _make_emp_oracle_estimator,
    _make_ls_estimator,
    _train_single_model,
)
from scripts.train_kd import build_split_feature_tensors, resolve_device
from src.eval.evaluator import EstimatorFn, evaluate_synthetic
from src.eval.nrdump_dd import evaluate_nrdump_dd_nmse

BATCH_SIZES: tuple[int, ...] = (64, 128, 256, 512)
INPUT_REPR: str = "zero_filled"


def _read_history_curve(history_csv: Path) -> tuple[list[int], list[float], float]:
    """Return (epochs, val_pbch_nmse_db, total_train_sec) from train_history.csv."""
    epochs: list[int] = []
    vals: list[float] = []
    total_sec = 0.0
    if not history_csv.is_file():
        return epochs, vals, float("nan")
    with history_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            epochs.append(int(row["epoch"]))
            vals.append(float(row["val_pbch_nmse_db"]))
            sec_str = row.get("elapsed_sec") or row.get("elapsed_s") or "0.0"
            try:
                total_sec += float(sec_str)
            except ValueError:
                pass
    return epochs, vals, total_sec


def _plot_batch_size_summary(
    rows: Sequence[Mapping[str, Any]],
    ls_pbch_db: float,
    oracle_pbch_db: float,
    out_path: Path,
) -> None:
    """3-panel plot: ID PBCH NMSE vs BS, Training Time vs BS, Real NRdump DD-NMSE & EVM vs BS."""
    fig = Figure(figsize=(18.0, 5.4))
    FigureCanvasAgg(fig)

    model_styles = {
        "ce_vit": ("CE-ViT (151.6k)", "#1D4ED8", "o"),
        "patch_mixer": ("PatchMixer pos_O (61.0k)", "#DC2626", "s"),
    }
    x_pos = np.arange(len(BATCH_SIZES), dtype=np.float64)
    x_labels = [str(bs) for bs in BATCH_SIZES]

    # Panel 1: ID PBCH NMSE vs Batch Size
    ax1 = fig.add_subplot(1, 3, 1)
    for m_key, (label, color, marker) in model_styles.items():
        ys = [
            float(next(r["id_pbch_nmse_db"] for r in rows if r["model"] == m_key and int(r["batch_size"]) == bs))
            for bs in BATCH_SIZES
        ]
        ax1.plot(x_pos, ys, color=color, marker=marker, linewidth=2.3, markersize=7.0, label=label, zorder=4)
        for xi, yi in zip(x_pos, ys):
            va = "bottom" if m_key == "patch_mixer" else "top"
            dy = 0.06 if m_key == "patch_mixer" else -0.08
            ax1.text(xi, yi + dy, f"{yi:.2f}", ha="center", va=va, fontsize=8.4, color=color, fontweight="bold")
    ax1.axhline(oracle_pbch_db, linestyle=":", color="#111827", linewidth=1.6, label=f"Empirical Oracle ({oracle_pbch_db:.2f} dB)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Batch Size (fixed lr=1e-3, 300 epochs)")
    ax1.set_ylabel("ID Test PBCH NMSE (dB) [Lower is Better]")
    ax1.set_title("ID PBCH NMSE vs. Batch Size", fontsize=11.0, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="best", fontsize=8.3, framealpha=0.92)

    # Panel 2: Training Time (300 epochs) vs Batch Size
    ax2 = fig.add_subplot(1, 3, 2)
    width = 0.34
    for idx, (m_key, (label, color, _)) in enumerate(model_styles.items()):
        ts = [
            float(next(r["train_time_sec"] for r in rows if r["model"] == m_key and int(r["batch_size"]) == bs))
            for bs in BATCH_SIZES
        ]
        offset = -width / 2.0 if idx == 0 else width / 2.0
        bars = ax2.bar(
            x_pos + offset,
            ts,
            width=width,
            color=color,
            alpha=0.86,
            edgecolor="#111827",
            linewidth=0.7,
            label=label,
            zorder=3,
        )
        for b, t_val in zip(bars, ts):
            if math.isfinite(t_val):
                ax2.text(
                    b.get_x() + b.get_width() / 2.0,
                    t_val + 3.0,
                    f"{t_val:.0f}s\n({t_val/300.0:.2f}s/ep)",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel("Batch Size")
    ax2.set_ylabel("Total Training Time for 300 Epochs (sec)")
    ax2.set_title("GPU VRAM-Resident Training Speed vs. Batch Size", fontsize=11.0, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax2.set_ylim(0.0, max(float(r["train_time_sec"]) for r in rows if math.isfinite(float(r["train_time_sec"]))) * 1.22)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Panel 3: Real NRdump 26-Window DD-NMSE & EVM vs Batch Size
    ax3 = fig.add_subplot(1, 3, 3)
    ax3_r = ax3.twinx()
    for m_key, (label, color, marker) in model_styles.items():
        dds = [
            float(next(r["nrdump_dd_nmse_db"] for r in rows if r["model"] == m_key and int(r["batch_size"]) == bs))
            for bs in BATCH_SIZES
        ]
        evms = [
            float(next(r["nrdump_evm_pct"] for r in rows if r["model"] == m_key and int(r["batch_size"]) == bs))
            for bs in BATCH_SIZES
        ]
        ax3.plot(x_pos, dds, color=color, marker=marker, linewidth=2.2, markersize=6.5, label=f"{label} DD-NMSE")
        ax3_r.plot(x_pos, evms, color=color, marker=marker, linestyle="--", linewidth=1.6, markersize=5.5, alpha=0.75, label=f"{label} EVM (%)")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(x_labels)
    ax3.set_xlabel("Batch Size")
    ax3.set_ylabel("NRdump Mean DD-NMSE (dB) [Solid, Lower is Better]")
    ax3_r.set_ylabel("NRdump Mean EVM (%) [Dashed, Lower is Better]")
    ax3.set_title("Real NRdump 26-Window: DD-NMSE & EVM vs. BS", fontsize=11.0, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.45)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="best", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        f"run_06_cdlc_ood Batch Size Sweep (bs in {{64, 128, 256, 512}}, zero_filled, 398 RE, 300 ep; LS={ls_pbch_db:.2f} dB)",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def _plot_batch_size_convergence(
    curves: Mapping[tuple[str, int], tuple[list[int], list[float]]],
    out_path: Path,
) -> None:
    """2-panel Val PBCH NMSE convergence across batch sizes for CE-ViT and PatchMixer."""
    fig = Figure(figsize=(14.5, 5.4))
    FigureCanvasAgg(fig)

    bs_colors = {64: "#DC2626", 128: "#2563EB", 256: "#059669", 512: "#D97706"}
    for p_idx, (m_key, title) in enumerate(
        [("ce_vit", "CE-ViT (zero_filled, 398 RE)"), ("patch_mixer", "PatchMixer pos_O (zero_filled, 398 RE)")],
        1,
    ):
        ax = fig.add_subplot(1, 2, p_idx)
        for bs in BATCH_SIZES:
            eps, vals = curves.get((m_key, bs), ([], []))
            if not eps:
                continue
            best_i = int(np.argmin(vals))
            ax.plot(
                eps,
                vals,
                color=bs_colors[bs],
                linewidth=1.8,
                alpha=0.9,
                label=f"bs={bs} (best ep {eps[best_i]}: {vals[best_i]:.2f} dB)",
            )
            ax.scatter([eps[best_i]], [vals[best_i]], color=bs_colors[bs], s=32, zorder=5)
        ax.set_title(title, fontsize=11.0, fontweight="bold")
        ax.set_xlabel("Training Epoch")
        ax.set_ylabel("Validation PBCH NMSE (dB) [Lower is Better]")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="upper right", fontsize=8.6, framealpha=0.92)

    fig.suptitle(
        "run_06_cdlc_ood Validation PBCH NMSE Convergence by Batch Size (fixed lr=1e-3, CosineAnnealingLR)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch size sweep (64, 128, 256, 512) for CE-ViT & PatchMixer on run_06_cdlc_ood."
    )
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=300)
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
    sweep_root = out_root / "batch_size_sweep"
    summary_dir = sweep_root / "ablation_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    h5_path = out_root / "dataset_cdlc.h5"
    if not h5_path.is_file():
        raise FileNotFoundError(f"Expected Stage 0 dataset at {h5_path}")

    dev = resolve_device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")

    # Map (model_key, bs) -> checkpoint directory (reusing existing bs=128 runs)
    run_dirs: dict[tuple[str, int], Path] = {}
    for bs in BATCH_SIZES:
        if bs == 128:
            run_dirs[("ce_vit", 128)] = out_root / "cdlc_ce_vit"
            run_dirs[("patch_mixer", 128)] = out_root / "cdlc_patch_mixer_posO"
        else:
            run_dirs[("ce_vit", bs)] = sweep_root / f"ce_vit_bs{bs}"
            run_dirs[("patch_mixer", bs)] = sweep_root / f"patch_mixer_posO_bs{bs}"

    # Check if any run needs training before building shared zero_filled feature cache
    any_needed = any(
        not (args.resume and (rdir / "best.pt").is_file() and (rdir / "train_history.csv").is_file())
        for rdir in run_dirs.values()
    )
    shared_feat_cache = None
    if any_needed:
        print(f"[Feature Cache] Precomputing shared '{INPUT_REPR}' (398 RE, rms_only) for train/val once...")
        t_fc = time.perf_counter()
        shared_feat_cache = {
            "train": build_split_feature_tensors(
                h5_path=h5_path,
                split="train",
                pilot_mode=PILOT_MODE,
                input_repr=INPUT_REPR,
                norm_mode=NORM_MODE,
                target_burst_idx=-1,
            ),
            "val": build_split_feature_tensors(
                h5_path=h5_path,
                split="val",
                pilot_mode=PILOT_MODE,
                input_repr=INPUT_REPR,
                norm_mode=NORM_MODE,
                target_burst_idx=-1,
            ),
        }
        print(f"[Feature Cache] Ready in {time.perf_counter() - t_fc:.1f}s")

    print("\n=== Batch Size Sweep Training (bs in {64, 128, 256, 512}, lr=1e-3, 300 epochs) ===")
    for m_key in ("ce_vit", "patch_mixer"):
        m_kwargs: tuple[tuple[str, Any], ...] = (("use_pos_embed", True),) if m_key == "patch_mixer" else ()
        for bs in BATCH_SIZES:
            rdir = run_dirs[(m_key, bs)]
            spec = ModelRunSpec(
                run_name=rdir.name,
                display_label=f"{m_key} (bs={bs})",
                short_label=f"{m_key}_bs{bs}",
                model_name=m_key,
                input_repr=INPUT_REPR,
                model_kwargs=m_kwargs,
            )
            _train_single_model(
                spec=spec,
                out_dir=rdir,
                h5_path=h5_path,
                feature_cache=shared_feat_cache,
                epochs=args.epochs,
                batch_size=bs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                seed=args.seed,
                device=dev,
                resume=args.resume,
            )

    del shared_feat_cache

    # Load all 8 models + LS Upper / Empirical Oracle Lower
    estimators_id: dict[str, EstimatorFn] = {}
    estimators_nrdump: dict[str, EstimatorFn] = {}
    infos: dict[tuple[str, int], dict[str, Any]] = {}
    curves: dict[tuple[str, int], tuple[list[int], list[float]]] = {}
    train_times: dict[tuple[str, int], float] = {}
    loaded_models: list[torch.nn.Module] = []

    for m_key in ("ce_vit", "patch_mixer"):
        for bs in BATCH_SIZES:
            rdir = run_dirs[(m_key, bs)]
            est_key = f"{m_key}_bs{bs}"
            model, est_fn, info = _load_dl_model_and_estimator(rdir / "best.pt", dev)
            loaded_models.append(model)
            infos[(m_key, bs)] = info
            estimators_id[est_key] = est_fn
            estimators_nrdump[est_key] = est_fn

            eps, vals, hist_sec = _read_history_curve(rdir / "train_history.csv")
            curves[(m_key, bs)] = (eps, vals)
            meta_sec = float("nan")
            meta_path = rdir / "run_meta.json"
            if meta_path.is_file():
                try:
                    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
                    if meta_obj.get("train_time_sec") is not None:
                        meta_sec = float(meta_obj["train_time_sec"])
                except Exception:
                    pass
            train_times[(m_key, bs)] = meta_sec if math.isfinite(meta_sec) else hist_sec

    cov_bank_id = _build_train_empirical_cov_bank(h5_path, derotate_cfo_sto=True)
    cfo_sto_lookup = _load_cdlc_cfo_sto_lookup(h5_path)
    estimators_id[CLS_LS] = _make_ls_estimator(PILOT_MODE)
    estimators_id[CLS_ORACLE] = _make_emp_oracle_estimator(
        cov_bank_id, cfo_sto_lookup=cfo_sto_lookup
    )

    print("\n[Eval] Evaluating 8 batch-size models + LS/Oracle on ID Test (N=2000)...")
    id_samples = _load_test_samples(h5_path, None)
    id_trials, _ = evaluate_synthetic(
        samples=id_samples,
        estimators=estimators_id,
        eval_bler=False,
    )
    id_agg = _aggregate_nmse_by_estimator(id_trials)

    print("[Eval] Evaluating 8 batch-size models on Real NRdump 26-Window (DD-NMSE)...")
    dd_res = evaluate_nrdump_dd_nmse(
        estimators=estimators_nrdump,
        nrdump_root=REPO_ROOT / "NRdump",
    )
    dd_summary = dd_res.get("summary", {})

    rows: list[dict[str, Any]] = []
    for m_key in ("ce_vit", "patch_mixer"):
        for bs in BATCH_SIZES:
            est_key = f"{m_key}_bs{bs}"
            info = infos[(m_key, bs)]
            dd_rec = dd_summary.get(est_key, {})
            t_sec = train_times[(m_key, bs)]
            rows.append(
                {
                    "model": m_key,
                    "batch_size": bs,
                    "params": int(info["params"]),
                    "best_epoch": info.get("best_epoch"),
                    "val_pbch_nmse_db": float(info.get("best_val_nmse_db", float("nan"))),
                    "id_pbch_nmse_db": float(id_agg[est_key]["NMSE_PBCH_dB"]),
                    "id_full_nmse_db": float(id_agg[est_key]["NMSE_Full_dB"]),
                    "nrdump_dd_nmse_db": float(dd_rec.get("mean_dd_nmse_db", float("nan"))),
                    "nrdump_evm_pct": float(dd_rec.get("mean_evm_pct", float("nan"))),
                    "nrdump_crc_pass": int(dd_rec.get("n_crc_pass", 0)),
                    "train_time_sec": t_sec,
                    "sec_per_epoch": t_sec / float(args.epochs) if math.isfinite(t_sec) else float("nan"),
                }
            )

    ls_pbch_db = float(id_agg[CLS_LS]["NMSE_PBCH_dB"])
    oracle_pbch_db = float(id_agg[CLS_ORACLE]["NMSE_PBCH_dB"])

    csv_path = summary_dir / "run06_batch_size_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_summary = summary_dir / "fig_run06_batch_size_nmse_and_speed.png"
    _plot_batch_size_summary(rows, ls_pbch_db, oracle_pbch_db, fig_summary)

    fig_conv = summary_dir / "fig_run06_batch_size_convergence.png"
    _plot_batch_size_convergence(curves, fig_conv)

    # Markdown report
    md_lines = [
        "# Experiment 06 Batch Size Sweep Report (`bs in {64, 128, 256, 512}`)",
        "",
        f"- **Dataset**: `results/run_06_cdlc_ood/dataset_cdlc.h5` (`CDL-C`, `50~120 ns`, `0~100 Hz`, `CFO ±150 Hz`, `STO ±6 samples`)",
        f"- **Protocol**: `398 RE`, `zero_filled`, `rms_only`, `300 epochs`, fixed `lr=1e-3`, `AdamW(wd=1e-4)`, `CosineAnnealingLR`",
        f"- **Classical Bounds**: `LS + 2D Interp = {ls_pbch_db:.2f} dB` (Upper) | `Empirical Oracle LMMSE = {oracle_pbch_db:.2f} dB` (Lower)",
        "",
        "| Model | Batch Size | Best Ep | Val PBCH (dB) | **ID PBCH (dB)** | ID Full (dB) | **NRdump DD-NMSE (dB)** | **NRdump EVM (%)** | CRC | Train Time (s) | sec/ep |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['model']}` | {r['batch_size']} | {r['best_epoch']} | {r['val_pbch_nmse_db']:.2f} | "
            f"**{r['id_pbch_nmse_db']:.2f}** | {r['id_full_nmse_db']:.2f} | "
            f"{r['nrdump_dd_nmse_db']:.2f} | {r['nrdump_evm_pct']:.2f} | {r['nrdump_crc_pass']}/26 | "
            f"{r['train_time_sec']:.1f} | {r['sec_per_epoch']:.3f} |"
        )
    md_lines.extend(
        [
            "",
            "## Figures",
            "- `fig_run06_batch_size_nmse_and_speed.png`",
            "- `fig_run06_batch_size_convergence.png`",
        ]
    )
    report_path = summary_dir / "run06_batch_size_sweep_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    for m in loaded_models:
        del m
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== Batch Size Sweep Summary ===")
    for r in rows:
        print(
            f"  {r['model']:11s} bs={r['batch_size']:3d} | ID PBCH={r['id_pbch_nmse_db']:.2f} dB | "
            f"NRdump DD={r['nrdump_dd_nmse_db']:.2f} dB EVM={r['nrdump_evm_pct']:.2f}% | "
            f"time={r['train_time_sec']:.1f}s ({r['sec_per_epoch']:.3f}s/ep)"
        )
    print(f"Saved Report -> {report_path}")
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
