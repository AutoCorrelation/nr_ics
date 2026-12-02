"""Smoke & integration tests for evaluate.py, compare_ablation.py, and run_all.py."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.channel import RealizationParams, RealizationSample
from src.data.dataset import write_dataset_hdf5
from src.models.factory import build_model
from src.standard.bch import bch_encode, pbch_encode
from src.standard.sequences import build_ssb_grid

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
NRDUMP_ROOT = REPO_ROOT / "NRdump"


def _make_tiny_hdf5(path: Path, num_samples: int = 10) -> Path:
    """Create a tiny valid multi-burst (K=2) 3GPP SSB HDF5 dataset in ``tmp_path``."""
    rng = np.random.default_rng(1234)
    samples: list[RealizationSample] = []

    for rid in range(num_samples):
        pci = int(rid * 17 % 1008)
        ssb_index = int(rid % 8)
        snr_db = float(10.0 if rid % 2 == 0 else 15.0)
        nv_true = float(10.0 ** (-snr_db / 10.0))

        mib = rng.integers(0, 2, size=24, dtype=np.uint8)
        bch_cw = bch_encode(mib=mib, sfn=rid, hrf=0, l_max=8, idx_offset=0, pci=pci)
        pbch_syms = pbch_encode(bch_cw, pci=pci, v=ssb_index % 8)
        tx_grid = build_ssb_grid(pci=pci, i_bar_ssb=ssb_index, pbch_symbols=pbch_syms)

        # Smooth complex channel across K=2 bursts
        h0 = (0.8 + 0.4j) * np.ones((240, 4), dtype=np.complex64)
        h1 = (0.78 + 0.43j) * np.ones((240, 4), dtype=np.complex64)
        h_true = np.stack([h0, h1], axis=0)

        noise_std = np.sqrt(nv_true / 2.0)
        noise = noise_std * (
            rng.standard_normal((2, 240, 4)) + 1j * rng.standard_normal((2, 240, 4))
        )
        rx = (h_true * tx_grid[None, :, :] + noise).astype(np.complex64)

        params = RealizationParams(
            realization_id=rid,
            channel_model="TDL-A",
            snr_db=snr_db,
            delay_spread_ns=100.0,
            doppler_hz=5.0,
            ue_speed_mps=0.43,
            pci=pci,
            ssb_index=ssb_index,
        )
        samples.append(
            RealizationSample(
                rx=rx,
                h_true=h_true,
                tx_grid=tx_grid.astype(np.complex64),
                nv_true=nv_true,
                params=params,
            )
        )

    return write_dataset_hdf5(
        output_path=path,
        samples=samples,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        split_seed=42,
    )


def _save_synthetic_checkpoint(
    ckpt_path: Path,
    *,
    model_name: str,
    in_channels: int,
    config_name: str,
    pilot_mode: str,
    temporal_mode: str,
    include_conjugate_diff: bool,
) -> Path:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model = build_model(model_name, in_channels=in_channels)
    ckpt = {
        "model_state_dict": model.state_dict(),
        "model_name": model_name,
        "in_channels": in_channels,
        "config": {
            "experiment_name": config_name,
            "pilot_mode": pilot_mode,
            "temporal_mode": temporal_mode,
            "in_channels": in_channels,
            "include_conjugate_diff": include_conjugate_diff,
            "norm_mode": "rms_only",
            "target_burst_idx": -1,
        },
        "best_val_nmse_db": -5.0,
        "best_epoch": 1,
        "pilot_mode": pilot_mode,
        "temporal_mode": temporal_mode,
        "norm_mode": "rms_only",
        "include_conjugate_diff": include_conjugate_diff,
        "target_burst_idx": -1,
    }
    torch.save(ckpt, ckpt_path)
    return ckpt_path


def test_evaluate_and_compare_ablation_smoke(tmp_path: Path) -> None:
    """Verify scripts/evaluate.py (single_ssb & multi_burst) and scripts/compare_ablation.py."""
    dataset_path = _make_tiny_hdf5(tmp_path / "tiny_master.h5", num_samples=10)
    run_dir = tmp_path / "run_smoke"

    configs_to_test = [
        ("dmrs144_single", "reesnet", 3, "dmrs_only", "single_ssb", False),
        ("dmrs398_multi", "reesnet", 8, "dmrs_pss_sss", "multi_burst", True),
    ]

    for cfg_name, model_name, in_ch, pilot_mode, temporal_mode, use_diff in configs_to_test:
        exp_dir = run_dir / cfg_name / model_name
        ckpt_path = _save_synthetic_checkpoint(
            exp_dir / "best.pt",
            model_name=model_name,
            in_channels=in_ch,
            config_name=cfg_name,
            pilot_mode=pilot_mode,
            temporal_mode=temporal_mode,
            include_conjugate_diff=use_diff,
        )

        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "evaluate.py"),
            "--checkpoint",
            str(ckpt_path),
            "--dataset",
            str(dataset_path),
            "--out-dir",
            str(exp_dir),
            "--nrdump-root",
            str(NRDUMP_ROOT),
            "--max-nrdump-captures",
            "1",
            "--device",
            "cpu",
        ]
        subprocess.run(cmd, check=True)

        meta_path = exp_dir / "eval_meta.json"
        assert meta_path.is_file() and meta_path.stat().st_size > 0
        assert (exp_dir / "eval_synthetic_summary.csv").is_file()
        assert (exp_dir / "eval_synthetic_trials.csv").is_file()
        assert (exp_dir / "nmse_vs_snr.png").is_file()
        assert (exp_dir / "bler_mdr_vs_snr.png").is_file()
        assert (exp_dir / "eval_nrdump_raw.csv").is_file()

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["model_name"] == model_name
        assert meta["config_name"] == cfg_name
        assert meta["pilot_mode"] == pilot_mode
        assert meta["temporal_mode"] == temporal_mode
        assert meta["in_channels"] == in_ch
        assert meta["complexity"]["params"] > 0
        assert meta["complexity"]["flops"] > 0
        assert "NMSE_PBCH_dB" in meta["synthetic_aggregate"]
        assert "LS + 2D Interp" in meta["classical_baselines"]
        assert "Practical 2D LMMSE" in meta["classical_baselines"]
        assert "Oracle 2D LMMSE" in meta["classical_baselines"]
        assert meta["nrdump_raw"] is not None

    # Run scripts/compare_ablation.py on the populated run_dir
    ablation_dir = run_dir / "ablation_summary"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "compare_ablation.py"),
            "--run-dir",
            str(run_dir),
            "--out-dir",
            str(ablation_dir),
        ],
        check=True,
    )

    expected_outputs = [
        ablation_dir / "ablation_summary.csv",
        ablation_dir / "fig_ablation_nmse_2x2.png",
        ablation_dir / "fig_ablation_bler_mdr.png",
        ablation_dir / "fig_complexity_vs_nmse.png",
        ablation_dir / "ablation_report.md",
    ]
    for path in expected_outputs:
        assert path.is_file(), f"Missing ablation artifact: {path}"
        assert path.stat().st_size > 0, f"Empty ablation artifact: {path}"

    with (ablation_dir / "ablation_summary.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    categories = {r["Category"] for r in rows}
    estimators = {r["Estimator"] for r in rows}
    assert "DL" in categories
    assert "Classical" in categories
    assert "reesnet" in estimators
    assert "LS + 2D Interp" in estimators
    assert "Practical 2D LMMSE" in estimators
    assert "Oracle 2D LMMSE" in estimators


def test_run_all_smoke_pipeline(tmp_path: Path) -> None:
    """Verify full end-to-end scripts/run_all.py --smoke when generate_data & train exist."""
    gen_script = SCRIPTS_DIR / "generate_data.py"
    train_script = SCRIPTS_DIR / "train.py"
    if not (gen_script.is_file() and train_script.is_file()):
        pytest.skip("scripts/generate_data.py or scripts/train.py not present on disk")

    run_name = "smoke_e2e"
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "run_all.py"),
        "--smoke",
        "--results-root",
        str(tmp_path),
        "--run-name",
        run_name,
        "--device",
        "cpu",
    ]
    subprocess.run(cmd, check=True)

    run_dir = tmp_path / run_name
    assert (run_dir / "dataset_master.h5").is_file()

    for cfg_name in ("dmrs144_single", "dmrs398_multi"):
        exp_dir = run_dir / cfg_name / "reesnet"
        assert (exp_dir / "best.pt").is_file()
        assert (exp_dir / "eval_meta.json").is_file()
        assert (exp_dir / "eval_synthetic_summary.csv").is_file()
        assert (exp_dir / "eval_nrdump_raw.csv").is_file()
        assert (exp_dir / "eval_nrdump_sweep.csv").is_file()

    ablation_dir = run_dir / "ablation_summary"
    for fname in (
        "ablation_summary.csv",
        "fig_ablation_nmse_2x2.png",
        "fig_ablation_bler_mdr.png",
        "fig_complexity_vs_nmse.png",
        "ablation_report.md",
    ):
        fpath = ablation_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing/empty {fpath}"
