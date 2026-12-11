"""Unified evaluation script for trained 5G NR SSB DL channel estimators.

Loads a trained checkpoint (``best.pt``), wraps the model with exact invertible
``src.features`` extraction & restoration, and evaluates it alongside fair
classical baselines (``LS + 2D Interp``, ``Practical 2D LMMSE``,
``Oracle 2D LMMSE``) on:
1. Synthetic HDF5 ``"test"`` split (NMSE, EVM, Conditional/Overall BLER, MDR).
2. Model complexity profiling (exact Params, MACs, FLOPs, per-SSB Latency).
3. Read-Only USRP B210 ``NRdump`` captures (raw + optional AWGN noise-loading
   SNR sweep), unless ``--skip-nrdump`` is set.

Writes ``eval_meta.json`` plus all CSV/PNG artifacts from ``src.eval.evaluator``
into ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import SSBChannelDataset
from src.eval.evaluator import (
    EstimatorFn,
    evaluate_nrdump,
    evaluate_synthetic,
    make_classical_estimators,
)
from src.eval.metrics import profile_model_complexity, summarize_bler_mdr
from src.features.multiburst import build_multiburst_features
from src.features.pilots import channels_per_burst_for_input_repr, validate_input_repr
from src.features.preprocessing import resolve_target_burst_idx, restore
from src.models.factory import build_model
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with ``None`` for valid JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _parse_snr_grid(raw: str | None) -> list[float] | None:
    if raw is None or not raw.strip():
        return None
    return [float(tok.strip()) for tok in raw.split(",") if tok.strip()]


def _infer_num_bursts(
    in_channels: int,
    temporal_mode: str,
    include_conjugate_diff: bool,
    input_repr: str = "zero_filled",
) -> int:
    """Infer expected burst count ``K`` from Early Fusion ``in_channels``."""
    if temporal_mode == "single_ssb":
        return 1
    c_per_burst = channels_per_burst_for_input_repr(input_repr)
    if include_conjugate_diff:
        if in_channels == c_per_burst:
            return 1
        stride = c_per_burst + 2
        if (in_channels + 2) % stride == 0 and (in_channels + 2) // stride >= 2:
            return (in_channels + 2) // stride
        raise ValueError(
            f"Cannot infer multi_burst K from in_channels={in_channels} "
            f"with include_conjugate_diff=True and input_repr={input_repr!r}."
        )
    if in_channels >= c_per_burst and in_channels % c_per_burst == 0:
        return in_channels // c_per_burst
    raise ValueError(
        f"Cannot infer multi_burst K from in_channels={in_channels} "
        f"with include_conjugate_diff=False and input_repr={input_repr!r}."
    )


def _prepare_multiburst_input(
    rx_single: np.ndarray,
    meta: Mapping[str, Any],
    expected_k: int,
    target_burst_idx: int,
) -> np.ndarray:
    """Assemble a ``[expected_k, 240, 4]`` burst stack aligned to ``rx_single``."""
    t_slot = resolve_target_burst_idx(expected_k, target_burst_idx)
    raw_bursts = meta.get("rx_bursts")

    if raw_bursts is not None:
        b_arr = np.asarray(raw_bursts, dtype=np.complex128)
        if b_arr.ndim == 3 and b_arr.shape[1:] == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
            if "window_index" in meta:
                w_idx = int(meta["window_index"])
                if w_idx == t_slot and b_arr.shape[0] == expected_k:
                    return b_arr
                if w_idx == 0 and t_slot == expected_k - 1:
                    # Causal fallback for the earliest window when no prior burst exists
                    return np.repeat(rx_single[None, :, :], expected_k, axis=0)
                if b_arr.shape[0] >= expected_k:
                    bursts = b_arr[:expected_k].copy()
                else:
                    pad = np.repeat(rx_single[None, :, :], expected_k - b_arr.shape[0], axis=0)
                    bursts = np.concatenate([pad, b_arr], axis=0)
                bursts[t_slot] = rx_single
                return bursts

            if b_arr.shape[0] == expected_k:
                return b_arr
            if b_arr.shape[0] > expected_k:
                return b_arr[-expected_k:]
            pad = np.repeat(b_arr[0:1], expected_k - b_arr.shape[0], axis=0)
            return np.concatenate([pad, b_arr], axis=0)

    return np.repeat(rx_single[None, :, :], expected_k, axis=0)


def build_dl_estimator(
    model: torch.nn.Module,
    *,
    device: torch.device,
    pilot_mode: str,
    temporal_mode: str,
    norm_mode: str,
    include_conjugate_diff: bool,
    target_burst_idx: int,
    in_channels: int,
    input_repr: str = "zero_filled",
) -> EstimatorFn:
    """Wrap a PyTorch DL model with exact ``src.features`` extraction & restoration."""
    repr_mode = validate_input_repr(input_repr)
    model.to(device)
    model.eval()
    expected_k = _infer_num_bursts(
        in_channels,
        temporal_mode,
        include_conjugate_diff,
        input_repr=repr_mode,
    )

    def _estimate(rx_grid: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
        pci = int(meta["pci"])
        ssb_index = int(meta["ssb_index"])
        rx_single = np.asarray(rx_grid, dtype=np.complex128)

        if temporal_mode == "single_ssb":
            feat = build_multiburst_features(
                rx_grid=rx_single,
                pci=pci,
                ssb_index=ssb_index,
                h_true=None,
                pilot_mode=pilot_mode,
                norm_mode=norm_mode,
                temporal_mode="single_ssb",
                target_burst_idx=0,
                include_conjugate_diff=False,
                input_repr=repr_mode,
            )
        else:
            bursts = _prepare_multiburst_input(
                rx_single=rx_single,
                meta=meta,
                expected_k=expected_k,
                target_burst_idx=target_burst_idx,
            )
            feat = build_multiburst_features(
                rx_grid=bursts,
                pci=pci,
                ssb_index=ssb_index,
                h_true=None,
                pilot_mode=pilot_mode,
                norm_mode=norm_mode,
                temporal_mode="multi_burst",
                target_burst_idx=target_burst_idx,
                include_conjugate_diff=include_conjugate_diff,
                input_repr=repr_mode,
            )

        x_np = np.ascontiguousarray(feat["concat"], dtype=np.float32)
        if x_np.shape != (in_channels, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS):
            raise ValueError(
                f"Feature tensor shape mismatch: expected "
                f"({in_channels}, {SSB_NUM_SUBCARRIERS}, {SSB_NUM_SYMBOLS}), got {x_np.shape}"
            )

        x_tensor = torch.from_numpy(x_np).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(x_tensor)

        pred_np = pred.squeeze(0).detach().cpu().numpy()
        pred_c = pred_np[0].astype(np.float64) + 1j * pred_np[1].astype(np.float64)
        h_est = np.asarray(restore(pred_c, feat["norm_state"]), dtype=np.complex128)
        return h_est

    return _estimate


def _derive_config_name(
    ckpt: Mapping[str, Any],
    config_override: Mapping[str, Any] | None,
    config_path: Path | None,
    pilot_mode: str,
    temporal_mode: str,
) -> str:
    if config_override is not None:
        for key in ("config_name", "name", "experiment_name"):
            if config_override.get(key):
                return str(config_override[key])
    if config_path is not None:
        return config_path.stem
    ckpt_cfg = ckpt.get("config")
    if isinstance(ckpt_cfg, Mapping):
        for key in ("config_name", "name", "experiment_name"):
            if ckpt_cfg.get(key):
                return str(ckpt_cfg[key])
    pilot_tag = "dmrs144" if pilot_mode == "dmrs_only" else "dmrs398"
    temp_tag = "single" if temporal_mode == "single_ssb" else "multi"
    return f"{pilot_tag}_{temp_tag}"


def _aggregate_synthetic_by_estimator(
    trial_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in trial_rows:
        grouped.setdefault(str(row["estimator"]), []).append(row)

    out: dict[str, dict[str, Any]] = {}
    for est_name, rows in grouped.items():
        agg = summarize_bler_mdr(rows)
        out[est_name] = {
            "N_Trials": int(agg["n_trials"]),
            "N_Detected": int(agg["n_detected"]),
            "NMSE_PBCH_dB": float(agg["mean_nmse_pbch_db"]),
            "NMSE_Full_dB": float(agg["mean_nmse_full_db"]),
            "Conditional_BLER_Pct": float(agg["conditional_bler_pct"]),
            "Overall_BLER_Pct": float(agg["overall_bler_pct"]),
            "PSS_SSS_MDR_Strict_Pct": float(agg["pss_sss_mdr_strict_pct"]),
            "PSS_SSS_MDR_NoDetect_Pct": float(agg["pss_sss_mdr_nodetect_pct"]),
            "EVM_Pct": float(agg["mean_evm_pct"]),
        }
    return out


def _aggregate_nrdump_raw_by_estimator(
    raw_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in raw_rows:
        grouped.setdefault(str(row["estimator"]), []).append(row)

    out: dict[str, dict[str, Any]] = {}
    for est_name, rows in grouped.items():
        n_windows = len(rows)
        det_rows = [r for r in rows if bool(r.get("detected", False))]
        n_detected = len(det_rows)
        n_crc_pass = sum(1 for r in det_rows if bool(r.get("crc_ok", False)))
        crc_pass_pct = (
            100.0 * (n_crc_pass / n_windows) if n_windows > 0 else float("nan")
        )
        crc_pass_cond_pct = (
            100.0 * (n_crc_pass / n_detected) if n_detected > 0 else float("nan")
        )
        evms = [
            float(r["evm_percent"])
            for r in det_rows
            if r.get("evm_percent") is not None and math.isfinite(float(r["evm_percent"]))
        ]
        mean_evm = float(np.mean(evms)) if evms else float("nan")
        out[est_name] = {
            "N_Windows": n_windows,
            "N_Detected": n_detected,
            "N_CRC_Pass": n_crc_pass,
            "CRC_Pass_Pct": crc_pass_pct,
            "CRC_Pass_Conditional_Pct": crc_pass_cond_pct,
            "EVM_Pct": mean_evm,
        }
    return out


def _load_test_samples(
    dataset_path: Path,
    max_test_samples: int | None,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with SSBChannelDataset(
        hdf5_path=dataset_path,
        split="test",
        mode="multi_burst",
        load_in_memory=False,
    ) as ds:
        limit = len(ds) if max_test_samples is None else min(len(ds), int(max_test_samples))
        for idx in range(limit):
            item = ds[idx]
            samples.append(
                {
                    "rx": item["rx"].numpy(),
                    "h_true": item["h_true"].numpy(),
                    "pci": int(item["pci"]),
                    "ssb_index": int(item["ssb_index"]),
                    "snr_db": float(item["snr_db"]),
                    "nv_true": float(item["nv_true"]),
                    "delay_spread_ns": float(item["delay_spread_ns"]),
                    "doppler_hz": float(item["doppler_hz"]),
                    "channel_model": str(item["channel_model"]),
                    "realization_id": int(item["realization_id"]),
                }
            )
    return samples


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained 5G NR SSB DL channel estimator with classical baselines."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained model checkpoint (best.pt).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON config override file.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to master HDF5 dataset containing the 'test' split.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for evaluation artifacts (default: checkpoint parent).",
    )
    parser.add_argument(
        "--nrdump-root",
        type=Path,
        default=Path("NRdump"),
        help="Read-only path to USRP B210 NRdump directory (default: NRdump).",
    )
    parser.add_argument(
        "--skip-nrdump",
        action="store_true",
        help="Skip Read-Only NRdump evaluation.",
    )
    parser.add_argument(
        "--nrdump-snr-grid",
        type=str,
        default=None,
        help="Optional comma-separated AWGN noise-loading SNR grid in dB (e.g. '-5,0,5,10').",
    )
    parser.add_argument(
        "--nrdump-repeats",
        type=int,
        default=2,
        help="Number of AWGN repeats per NRdump window & SNR point (default: 2).",
    )
    parser.add_argument(
        "--max-test-samples",
        type=int,
        default=None,
        help="Optional cap on synthetic test samples evaluated.",
    )
    parser.add_argument(
        "--max-nrdump-captures",
        type=int,
        default=None,
        help="Optional cap on NRdump captures evaluated.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device ('auto', 'cpu', 'cuda', etc.).",
    )
    return parser


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset HDF5 not found: {dataset_path}")

    out_dir = Path(args.out_dir) if args.out_dir is not None else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    config_override: dict[str, Any] | None = None
    if args.config is not None:
        config_override = json.loads(Path(args.config).read_text(encoding="utf-8"))

    device = _resolve_device(args.device)
    ckpt: dict[str, Any] = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_name = str(ckpt["model_name"])
    in_channels = int(ckpt["in_channels"])
    pilot_mode = str(ckpt.get("pilot_mode", "dmrs_only"))
    temporal_mode = str(ckpt.get("temporal_mode", "single_ssb"))
    norm_mode = str(ckpt.get("norm_mode", "rms_only"))
    input_repr = validate_input_repr(str(ckpt.get("input_repr", "zero_filled")))
    include_conjugate_diff = bool(ckpt.get("include_conjugate_diff", True))
    target_burst_idx = int(ckpt.get("target_burst_idx", -1))

    config_name = _derive_config_name(
        ckpt=ckpt,
        config_override=config_override,
        config_path=args.config,
        pilot_mode=pilot_mode,
        temporal_mode=temporal_mode,
    )

    model = build_model(model_name, in_channels=in_channels)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    complexity = profile_model_complexity(
        model=model,
        input_shape=(1, in_channels, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS),
        device=str(device),
    )

    dl_estimator = build_dl_estimator(
        model=model,
        device=device,
        pilot_mode=pilot_mode,
        temporal_mode=temporal_mode,
        norm_mode=norm_mode,
        include_conjugate_diff=include_conjugate_diff,
        target_burst_idx=target_burst_idx,
        in_channels=in_channels,
        input_repr=input_repr,
    )

    classical_estimators = make_classical_estimators(
        pilot_mode=pilot_mode,
        include_oracle=True,
    )
    estimators: dict[str, EstimatorFn] = {
        model_name: dl_estimator,
        **classical_estimators,
    }

    test_samples = _load_test_samples(dataset_path, max_test_samples=args.max_test_samples)
    if not test_samples:
        raise ValueError(f"No samples found in 'test' split of {dataset_path}")

    trial_rows, _summary_rows = evaluate_synthetic(
        samples=test_samples,
        estimators=estimators,
        out_dir=out_dir,
    )
    synth_agg_all = _aggregate_synthetic_by_estimator(trial_rows)
    dl_synth_agg = synth_agg_all[model_name]

    nrdump_raw_all: dict[str, dict[str, Any]] | None = None
    dl_nrdump_raw: dict[str, Any] | None = None
    snr_grid = _parse_snr_grid(args.nrdump_snr_grid)

    if not args.skip_nrdump:
        nrdump_root = Path(args.nrdump_root)
        raw_rows, _sweep_rows = evaluate_nrdump(
            nrdump_root=nrdump_root,
            estimators=estimators,
            snr_grid_db=snr_grid,
            repeats=int(args.nrdump_repeats),
            out_dir=out_dir,
            max_captures=args.max_nrdump_captures,
        )
        nrdump_raw_all = _aggregate_nrdump_raw_by_estimator(raw_rows)
        dl_nrdump_raw = nrdump_raw_all.get(model_name)

    classical_summary: dict[str, dict[str, Any]] = {}
    for base_name in classical_estimators:
        entry: dict[str, Any] = dict(synth_agg_all.get(base_name, {}))
        if nrdump_raw_all is not None and base_name in nrdump_raw_all:
            entry["nrdump_raw"] = nrdump_raw_all[base_name]
        classical_summary[base_name] = entry

    eval_meta: dict[str, Any] = {
        "model_name": model_name,
        "config_name": config_name,
        "pilot_mode": pilot_mode,
        "input_repr": input_repr,
        "temporal_mode": temporal_mode,
        "norm_mode": norm_mode,
        "include_conjugate_diff": include_conjugate_diff,
        "target_burst_idx": target_burst_idx,
        "in_channels": in_channels,
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_nmse_db": ckpt.get("best_val_nmse_db"),
        "checkpoint_path": str(ckpt_path.resolve()),
        "dataset_path": str(dataset_path.resolve()),
        "device": str(device),
        "complexity": complexity,
        "synthetic_aggregate": dl_synth_agg,
        "nrdump_raw": dl_nrdump_raw,
        "classical_baselines": classical_summary,
    }

    meta_path = out_dir / "eval_meta.json"
    meta_path.write_text(
        json.dumps(_sanitize_json(eval_meta), indent=2),
        encoding="utf-8",
    )
    print(
        f"[evaluate] {config_name}/{model_name} | "
        f"NMSE_PBCH={dl_synth_agg['NMSE_PBCH_dB']:.2f} dB | "
        f"Overall_BLER={dl_synth_agg['Overall_BLER_Pct']:.2f}% | "
        f"Params={complexity['params']} | FLOPs={complexity['flops']} | "
        f"Saved -> {meta_path}"
    )
    return eval_meta


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_argparser()
    args = parser.parse_args(argv)
    run_evaluation(args)


if __name__ == "__main__":
    main()
