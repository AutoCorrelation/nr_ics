"""Matched 144-RE CDL-C/D vs TDL-BCD real NRdump evaluation benchmark.

Evaluates 3 exact architecture/input-matched 144-RE DL pairs trained on
``CDL-C/D`` vs ``TDL-BCD`` alongside ``144-RE`` classical baselines
(``LS + 2D Interp`` and ``Practical 2D LMMSE``) on read-only USRP B210
``NRdump`` captures:
1. Raw capture PBCH DD-NMSE, EVM, and CRC pass rate via
   :func:`src.eval.nrdump_dd.evaluate_nrdump_dd_nmse`.
2. Shared-sync time-domain AWGN noise-loading SNR sweep via
   :func:`src.eval.evaluator.evaluate_nrdump`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.train_kd import resolve_device
from src.eval.evaluator import EstimatorFn, evaluate_nrdump, make_classical_estimators
from src.eval.nrdump_dd import evaluate_nrdump_dd_nmse
from src.features.pilots import build_one_layer_input_features, scatter_pbch_576_to_grid
from src.models.factory import build_model


@dataclass(frozen=True)
class CheckpointSpec:
    """Specification of a single matched checkpoint entry."""

    key: str
    label: str
    pair_name: str
    train_domain: str
    early_stop_note: str
    ckpt_path: Path


DEFAULT_CHECKPOINT_SPECS: Tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        key="mlpmixer_144_ls_cdl",
        label="MLP-Mixer (ls_interp) [CDL-C/D | run_11]",
        pair_name="Pair 1: MLP-Mixer (L=1, C=64, ls_interp)",
        train_domain="CDL-C/D",
        early_stop_note="CDL Val",
        ckpt_path=Path("results/run_11_3gpp_3p5g_144re/mlp_mixer_l1_s48/best.pt"),
    ),
    CheckpointSpec(
        key="mlpmixer_144_ls_tdl",
        label="MLP-Mixer (ls_interp) [TDL-BCD | run_16]",
        pair_name="Pair 1: MLP-Mixer (L=1, C=64, ls_interp)",
        train_domain="TDL-BCD",
        early_stop_note="TDL-A/E Val (run_16)",
        ckpt_path=Path(
            "results/run_16_one_layer_mlp_tdl_bcd_ae/mlpmixer_144_ls_interp_rms_only/best.pt"
        ),
    ),
    CheckpointSpec(
        key="mlp1_144_raw_pci_cdl",
        label="MLP1 (flat_pilots_pci) [CDL-C/D | run_15]",
        pair_name="Pair 2: MLP1 (H=512, flat_pilots_pci)",
        train_domain="CDL-C/D",
        early_stop_note="CDL Val",
        ckpt_path=Path(
            "results/run_15_one_layer_mlp_cdl/olp_144_flat_pilots_pci_rms_only_mlp1_out_576/best.pt"
        ),
    ),
    CheckpointSpec(
        key="mlp1_144_raw_pci_tdl",
        label="MLP1 (flat_pilots_pci) [TDL-BCD | run_18]",
        pair_name="Pair 2: MLP1 (H=512, flat_pilots_pci)",
        train_domain="TDL-BCD",
        early_stop_note="TDL-BCD Source-Val (run_18)",
        ckpt_path=Path(
            "results/run_18_fair_144re_raw_ls_tdl/olp_144_flat_pilots_pci_mlp1/best.pt"
        ),
    ),
    CheckpointSpec(
        key="mlp1_144_ls_cdl",
        label="MLP1 (ls_interp) [CDL-C/D | run_15]",
        pair_name="Pair 3: MLP1 (H=512, ls_interp)",
        train_domain="CDL-C/D",
        early_stop_note="CDL Val",
        ckpt_path=Path(
            "results/run_15_one_layer_mlp_cdl/olp_144_ls_interp_rms_only_mlp1_out_576/best.pt"
        ),
    ),
    CheckpointSpec(
        key="mlp1_144_ls_tdl",
        label="MLP1 (ls_interp) [TDL-BCD | run_16]",
        pair_name="Pair 3: MLP1 (H=512, ls_interp)",
        train_domain="TDL-BCD",
        early_stop_note="TDL-A/E Val (run_16)",
        ckpt_path=Path(
            "results/run_16_one_layer_mlp_tdl_bcd_ae/olp_144_ls_interp_rms_only_mlp1_out_576/best.pt"
        ),
    ),
)


def _normalize_ckpt_meta(ckpt: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize run_11 and run_15/16/18 checkpoint metadata into a uniform dict."""
    if "model_cfg" in ckpt and isinstance(ckpt["model_cfg"], Mapping):
        cfg = dict(ckpt["model_cfg"])
        return {
            "family": str(cfg["model_family"]),
            "pilot_mode": str(cfg["pilot_mode"]),
            "input_mode": str(cfg["input_mode"]),
            "norm_mode": str(cfg["norm_mode"]),
            "out_mode": str(cfg["out_mode"]),
            "model_kwargs": dict(cfg["model_kwargs"]) if "model_kwargs" in cfg else None,
            "in_features": int(cfg["in_features"]) if "in_features" in cfg else None,
            "arch_mode": str(cfg["arch_mode"]) if "arch_mode" in cfg else None,
            "hidden_dim": int(cfg.get("hidden_dim", 512)),
            "dropout": float(cfg.get("dropout", 0.1)),
        }

    if "model_name" in ckpt and "model_kwargs" in ckpt:
        return {
            "family": str(ckpt["model_name"]),
            "pilot_mode": str(ckpt.get("pilot_mode", "dmrs_only")),
            "input_mode": "ls_interp",
            "norm_mode": str(ckpt.get("norm_mode", "rms_only")),
            "out_mode": "out_576",
            "model_kwargs": dict(ckpt["model_kwargs"]),
            "in_features": None,
            "arch_mode": None,
            "hidden_dim": 512,
            "dropout": 0.0,
        }

    raise KeyError(
        f"Unrecognized checkpoint structure with keys: {sorted(ckpt.keys())}"
    )


def build_nrdump_144_dl_estimator(
    ckpt_path: Path,
    *,
    device: torch.device,
) -> Tuple[EstimatorFn, Dict[str, Any]]:
    """Load a 144-RE DL checkpoint and return an ``(rx_grid, meta) -> h_est`` callable."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    meta = _normalize_ckpt_meta(ckpt)
    family = meta["family"]

    if family == "mlp_mixer":
        kw = dict(meta["model_kwargs"] or {})
        model = build_model("mlp_mixer", **kw).to(device)
    elif family == "simple_one_layer_mlp":
        model = build_model(
            "simple_one_layer_mlp",
            in_features=int(meta["in_features"]),
            arch_mode=str(meta["arch_mode"]),
            out_mode=str(meta["out_mode"]),
            hidden_dim=int(meta["hidden_dim"]),
            dropout=float(meta["dropout"]),
        ).to(device)
    else:
        raise ValueError(f"Unsupported model family for 144-RE NRdump check: {family!r}")

    if meta["norm_mode"] != "rms_only":
        raise ValueError(
            f"Only norm_mode='rms_only' is supported without target phase inversion, got {meta['norm_mode']!r}"
        )
    if meta["out_mode"] != "out_576":
        raise ValueError(
            f"Expected out_mode='out_576', got {meta['out_mode']!r}"
        )

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pilot_mode = meta["pilot_mode"]
    input_mode = meta["input_mode"]
    norm_mode = meta["norm_mode"]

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
            if family == "mlp_mixer":
                kw = meta["model_kwargs"]
                x_in = x_t.view(
                    1, int(kw["in_channels"]), int(kw["grid_freq"]), int(kw["grid_time"])
                )
                pred = model(x_in)
            else:
                pci_t = torch.tensor([pci], dtype=torch.long, device=device)
                pred = model(x_t, pci=pci_t)

        pred_np = pred[0].detach().cpu().numpy()
        h_576 = (
            pred_np[0, :, 0].astype(np.float64)
            + 1j * pred_np[1, :, 0].astype(np.float64)
        ) * scale
        return scatter_pbch_576_to_grid(h_576).astype(np.complex128, copy=False)

    return _estimate, meta


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _compute_paired_dd_comparisons(
    dd_rows: Sequence[Mapping[str, Any]],
    specs: Sequence[CheckpointSpec],
) -> List[Dict[str, Any]]:
    """Compute paired window-level CDL vs TDL deltas from DD-NMSE rows."""
    by_est_win: Dict[Tuple[str, str, str, int, int], Mapping[str, Any]] = {}
    for row in dd_rows:
        win_key = (
            str(row["estimator"]),
            str(row["folder"]),
            str(row["operator"]),
            int(row["window_idx"]),
            int(row["pci"]),
        )
        by_est_win[win_key] = row

    pairs: Dict[str, Dict[str, CheckpointSpec]] = {}
    for sp in specs:
        pairs.setdefault(sp.pair_name, {})[sp.train_domain] = sp

    out: List[Dict[str, Any]] = []
    for pair_name, dom_map in pairs.items():
        cdl_sp = dom_map.get("CDL-C/D")
        tdl_sp = dom_map.get("TDL-BCD")
        if cdl_sp is None or tdl_sp is None:
            continue

        cdl_keys = [k for k in by_est_win if k[0] == cdl_sp.label]
        dd_deltas: List[float] = []
        evm_deltas: List[float] = []
        cdl_wins_dd = 0
        tdl_wins_dd = 0
        n_both_crc = 0

        for _, folder, operator, win_idx, pci in cdl_keys:
            r_cdl = by_est_win.get((cdl_sp.label, folder, operator, win_idx, pci))
            r_tdl = by_est_win.get((tdl_sp.label, folder, operator, win_idx, pci))
            if r_cdl is None or r_tdl is None:
                continue
            if not (r_cdl["crc_ok"] and r_tdl["crc_ok"]):
                continue
            dd_c = float(r_cdl["dd_nmse_db"])
            dd_t = float(r_tdl["dd_nmse_db"])
            evm_c = float(r_cdl["evm_pct"])
            evm_t = float(r_tdl["evm_pct"])
            if math.isfinite(dd_c) and math.isfinite(dd_t):
                n_both_crc += 1
                delta = dd_t - dd_c  # negative means TDL achieved lower DD-NMSE
                dd_deltas.append(delta)
                if dd_t < dd_c:
                    tdl_wins_dd += 1
                elif dd_c < dd_t:
                    cdl_wins_dd += 1
            if math.isfinite(evm_c) and math.isfinite(evm_t):
                evm_deltas.append(evm_t - evm_c)

        out.append(
            {
                "pair_name": pair_name,
                "cdl_label": cdl_sp.label,
                "tdl_label": tdl_sp.label,
                "tdl_early_stop": tdl_sp.early_stop_note,
                "n_paired_windows": n_both_crc,
                "tdl_minus_cdl_dd_nmse_db": (
                    float(np.mean(dd_deltas)) if dd_deltas else float("nan")
                ),
                "median_tdl_minus_cdl_dd_nmse_db": (
                    float(np.median(dd_deltas)) if dd_deltas else float("nan")
                ),
                "tdl_minus_cdl_evm_pct": (
                    float(np.mean(evm_deltas)) if evm_deltas else float("nan")
                ),
                "tdl_wins_dd_nmse": tdl_wins_dd,
                "cdl_wins_dd_nmse": cdl_wins_dd,
            }
        )
    return out


def _compute_sweep_pair_comparisons(
    sweep_rows: Sequence[Mapping[str, Any]],
    specs: Sequence[CheckpointSpec],
) -> List[Dict[str, Any]]:
    """Compute TDL minus CDL sweep metric deltas at each SNR."""
    by_est_snr: Dict[Tuple[str, float], Mapping[str, Any]] = {}
    snr_vals = sorted({float(r["SNR_dB"]) for r in sweep_rows})
    for row in sweep_rows:
        by_est_snr[(str(row["Estimator"]), float(row["SNR_dB"]))] = row

    pairs: Dict[str, Dict[str, CheckpointSpec]] = {}
    for sp in specs:
        pairs.setdefault(sp.pair_name, {})[sp.train_domain] = sp

    out: List[Dict[str, Any]] = []
    for pair_name, dom_map in pairs.items():
        cdl_sp = dom_map.get("CDL-C/D")
        tdl_sp = dom_map.get("TDL-BCD")
        if cdl_sp is None or tdl_sp is None:
            continue
        for snr in snr_vals:
            rc = by_est_snr.get((cdl_sp.label, snr))
            rt = by_est_snr.get((tdl_sp.label, snr))
            if rc is None or rt is None:
                continue
            out.append(
                {
                    "pair_name": pair_name,
                    "SNR_dB": snr,
                    "N_Detected": int(rc["N_Detected"]),
                    "CDL_Cond_BLER_Pct": float(rc["Conditional_BLER_Pct"]),
                    "TDL_Cond_BLER_Pct": float(rt["Conditional_BLER_Pct"]),
                    "TDL_minus_CDL_Cond_BLER_Pct": (
                        float(rt["Conditional_BLER_Pct"])
                        - float(rc["Conditional_BLER_Pct"])
                    ),
                    "CDL_EVM_Pct": float(rc["EVM_Pct"]),
                    "TDL_EVM_Pct": float(rt["EVM_Pct"]),
                    "TDL_minus_CDL_EVM_Pct": float(rt["EVM_Pct"]) - float(rc["EVM_Pct"]),
                }
            )
    return out


def _plot_pair_comparison(
    dd_summary: Mapping[str, Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
    specs: Sequence[CheckpointSpec],
    out_path: Path,
) -> None:
    """Create a 2-panel matched CDL vs TDL NRdump summary figure."""
    fig, (ax_dd, ax_bler) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Panel 1: Raw NRdump DD-NMSE bar chart (baselines + 3 matched pairs)
    pair_names = list(dict.fromkeys(sp.pair_name for sp in specs))
    labels: List[str] = ["LS + 2D Interp", "Practical 2D LMMSE"]
    vals: List[float] = [
        float(dd_summary["LS + 2D Interp"]["mean_dd_nmse_db"]),
        float(dd_summary["Practical 2D LMMSE"]["mean_dd_nmse_db"]),
    ]
    colors: List[str] = ["#7f7f7f", "#2ca02c"]
    for p_name in pair_names:
        for dom, col in (("CDL-C/D", "#1f77b4"), ("TDL-BCD", "#d62728")):
            sp = next(s for s in specs if s.pair_name == p_name and s.train_domain == dom)
            short = p_name.split(":")[1].strip().split("(")[0].strip()
            tag = "raw_pci" if "flat_pilots_pci" in p_name else ("ls_MLP" if "MLP1" in p_name else "Mixer")
            labels.append(f"{tag}\n({dom})")
            vals.append(float(dd_summary[sp.label]["mean_dd_nmse_db"]))
            colors.append(col)

    x_pos = np.arange(len(labels))
    bars = ax_dd.bar(x_pos, vals, color=colors, width=0.65, edgecolor="#222222", linewidth=0.6)
    ax_dd.set_xticks(x_pos)
    ax_dd.set_xticklabels(labels, fontsize=8, rotation=20, ha="right")
    ax_dd.set_ylabel("Mean PBCH DD-NMSE (dB) [Lower is Better]")
    ax_dd.set_title("Raw NRdump DD-NMSE (144-RE Matched Pairs)")
    finite_vals = [v for v in vals if math.isfinite(v)]
    if finite_vals:
        ax_dd.set_ylim(min(finite_vals) - 1.3, max(0.4, max(finite_vals) + 0.5))
    ax_dd.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars, vals):
        if math.isfinite(v):
            ax_dd.text(
                bar.get_x() + bar.get_width() / 2.0,
                v - 0.18 if v < 0 else v + 0.15,
                f"{v:.2f}",
                ha="center",
                va="top" if v < 0 else "bottom",
                fontsize=7.5,
            )

    # Panel 2: AWGN Sweep Conditional BLER curves
    by_est: Dict[str, List[Mapping[str, Any]]] = {}
    for row in sweep_rows:
        by_est.setdefault(str(row["Estimator"]), []).append(row)

    style_map: Dict[str, Tuple[str, str, str]] = {
        "LS + 2D Interp": ("#7f7f7f", "x", "--"),
        "Practical 2D LMMSE": ("#2ca02c", "^", "-."),
        specs[0].label: ("#1f77b4", "o", "-"),
        specs[1].label: ("#d62728", "o", "--"),
        specs[2].label: ("#9467bd", "s", "-"),
        specs[3].label: ("#ff7f0e", "s", "--"),
        specs[4].label: ("#17becf", "D", "-"),
        specs[5].label: ("#8c564b", "D", "--"),
    }

    for est_name, est_rows in by_est.items():
        est_rows_s = sorted(est_rows, key=lambda r: float(r["SNR_dB"]))
        snrs = [float(r["SNR_dB"]) for r in est_rows_s]
        blers = [float(r["Conditional_BLER_Pct"]) for r in est_rows_s]
        col, mk, ls = style_map.get(est_name, ("#000000", ".", "-"))
        ax_bler.plot(snrs, blers, label=est_name, color=col, marker=mk, linestyle=ls, linewidth=1.7)

    ax_bler.set_xlabel("Target SNR after AWGN Noise-Loading (dB)")
    ax_bler.set_ylabel("Conditional PBCH BLER (%) [Lower is Better]")
    ax_bler.set_title("NRdump AWGN Sweep: Conditional PBCH BLER (144-RE)")
    ax_bler.grid(True, linestyle="--", alpha=0.35)
    ax_bler.legend(fontsize=7.0, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate matched 144-RE CDL-C/D vs TDL-BCD models on read-only NRdump."
    )
    ap.add_argument("--nrdump-root", type=Path, default=Path("NRdump"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/run_19_nrdump_cdl_vs_tdl_fast"))
    ap.add_argument("--snr-grid", type=str, default="-10,-5,0,5,10")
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
    snr_grid = [float(x.strip()) for x in args.snr_grid.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    estimators: Dict[str, EstimatorFn] = make_classical_estimators(
        pilot_mode="dmrs_only",
        nominal_delay_spread_ns=100.0,
        nominal_doppler_hz=5.0,
        include_oracle=False,
    )
    ckpt_meta: Dict[str, Any] = {}
    for spec in DEFAULT_CHECKPOINT_SPECS:
        fn, meta = build_nrdump_144_dl_estimator(spec.ckpt_path, device=device)
        estimators[spec.label] = fn
        ckpt_meta[spec.label] = {
            "key": spec.key,
            "pair_name": spec.pair_name,
            "train_domain": spec.train_domain,
            "early_stop_note": spec.early_stop_note,
            "ckpt_path": str(spec.ckpt_path),
            "meta": meta,
        }

    print(
        f"Running 144-RE matched CDL vs TDL NRdump benchmark on {len(estimators)} estimators "
        f"(device={device}, snr_grid={snr_grid}, repeats={args.repeats}, seed={args.seed})..."
    )

    dd_res = evaluate_nrdump_dd_nmse(
        estimators=estimators,
        nrdump_root=args.nrdump_root,
        max_captures=args.max_captures,
        list_size=args.list_size,
    )
    raw_rows, sweep_rows = evaluate_nrdump(
        nrdump_root=args.nrdump_root,
        estimators=estimators,
        snr_grid_db=snr_grid,
        repeats=args.repeats,
        out_dir=out_dir,
        seed=args.seed,
        max_captures=args.max_captures,
        list_size=args.list_size,
    )

    paired_dd = _compute_paired_dd_comparisons(dd_res["rows"], DEFAULT_CHECKPOINT_SPECS)
    paired_sweep = _compute_sweep_pair_comparisons(sweep_rows, DEFAULT_CHECKPOINT_SPECS)

    dd_summary_rows = [
        {"Estimator": k, **v} for k, v in dd_res["summary"].items()
    ]
    dd_op_rows = [
        {"Estimator": est_k, "Operator": op_k, **op_v}
        for est_k, op_map in dd_res["by_operator"].items()
        for op_k, op_v in op_map.items()
    ]
    _write_csv(out_dir / "dd_nmse_rows.csv", dd_res["rows"])
    _write_csv(out_dir / "dd_nmse_summary.csv", dd_summary_rows)
    _write_csv(out_dir / "dd_nmse_by_operator.csv", dd_op_rows)
    _write_csv(out_dir / "paired_dd_nmse_deltas.csv", paired_dd)
    _write_csv(out_dir / "paired_sweep_deltas.csv", paired_sweep)

    _plot_pair_comparison(
        dd_res["summary"],
        sweep_rows,
        DEFAULT_CHECKPOINT_SPECS,
        out_dir / "nrdump_cdl_vs_tdl_pairs.png",
    )

    elapsed_s = time.perf_counter() - t0
    summary_payload = {
        "config": {
            "nrdump_root": str(args.nrdump_root),
            "pilot_mode": "dmrs_only",
            "snr_grid_db": snr_grid,
            "repeats": int(args.repeats),
            "seed": int(args.seed),
            "list_size": int(args.list_size),
            "max_captures": args.max_captures,
            "device": str(device),
            "elapsed_s": float(elapsed_s),
        },
        "models": ckpt_meta,
        "dd_nmse_summary": dd_res["summary"],
        "dd_nmse_by_operator": dd_res["by_operator"],
        "paired_dd_comparisons": paired_dd,
        "paired_sweep_comparisons": paired_sweep,
        "n_raw_rows": len(raw_rows),
        "sweep_rows": sweep_rows,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    md_lines: List[str] = [
        "# NRdump 144-RE Matched CDL-C/D vs TDL-BCD Benchmark",
        "",
        f"- **Pilot Tier**: `144-RE` (`dmrs_only`)",
        f"- **SNR Grid (dB)**: `{snr_grid}`",
        f"- **Repeats**: `{args.repeats}` | **Seed**: `{args.seed}` | **List Size**: `{args.list_size}`",
        f"- **Elapsed**: `{elapsed_s:.1f}s`",
        "",
        "## 1. Raw NRdump PBCH DD-NMSE & EVM Summary",
        "",
        "| Estimator | N | Det | CRC Pass | CRC (%) | Mean DD-NMSE (dB) | Median DD-NMSE (dB) | Mean EVM (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for est_name, s in dd_res["summary"].items():
        md_lines.append(
            f"| {est_name} | {s['n_windows']} | {s['n_detected']} | {s['n_crc_pass']} | "
            f"{s['crc_pass_pct']:.1f} | {s['mean_dd_nmse_db']:.3f} | "
            f"{s['median_dd_nmse_db']:.3f} | {s['mean_evm_pct']:.2f} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Paired Window-Level DD-NMSE Comparison (TDL-BCD minus CDL-C/D)",
            "",
            "| Matched Pair | TDL Early-Stop | Paired CRC Windows | Mean Delta DD-NMSE (dB) | Median Delta (dB) | Mean Delta EVM (%) | TDL Wins / CDL Wins |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for pr in paired_dd:
        md_lines.append(
            f"| {pr['pair_name']} | {pr['tdl_early_stop']} | {pr['n_paired_windows']} | "
            f"{pr['tdl_minus_cdl_dd_nmse_db']:+.3f} | {pr['median_tdl_minus_cdl_dd_nmse_db']:+.3f} | "
            f"{pr['tdl_minus_cdl_evm_pct']:+.3f} | {pr['tdl_wins_dd_nmse']} / {pr['cdl_wins_dd_nmse']} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. AWGN Noise-Loading Sweep Summary",
            "",
            "| Estimator | SNR (dB) | N | Det | Cond. BLER (%) | Overall BLER (%) | Strict MDR (%) | EVM (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in sweep_rows:
        md_lines.append(
            f"| {r['Estimator']} | {r['SNR_dB']:.1f} | {int(r['N_Trials'])} | {int(r['N_Detected'])} | "
            f"{r['Conditional_BLER_Pct']:.2f} | {r['Overall_BLER_Pct']:.2f} | "
            f"{r['PSS_SSS_MDR_Strict_Pct']:.2f} | {r['EVM_Pct']:.2f} |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Matched Pair AWGN Sweep Deltas (TDL-BCD minus CDL-C/D)",
            "",
            "| Matched Pair | SNR (dB) | Det | CDL Cond. BLER (%) | TDL Cond. BLER (%) | Delta BLER (%p) | CDL EVM (%) | TDL EVM (%) | Delta EVM (%p) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pr in paired_sweep:
        md_lines.append(
            f"| {pr['pair_name']} | {pr['SNR_dB']:.1f} | {pr['N_Detected']} | "
            f"{pr['CDL_Cond_BLER_Pct']:.2f} | {pr['TDL_Cond_BLER_Pct']:.2f} | "
            f"{pr['TDL_minus_CDL_Cond_BLER_Pct']:+.2f} | "
            f"{pr['CDL_EVM_Pct']:.2f} | {pr['TDL_EVM_Pct']:.2f} | "
            f"{pr['TDL_minus_CDL_EVM_Pct']:+.2f} |"
        )

    (out_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved report & artifacts to {out_dir.resolve()} in {elapsed_s:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
