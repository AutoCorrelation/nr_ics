"""Unit tests for 271-RE CDL-C/D BLER waterfall and NRdump evaluation scripts."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_bler_waterfall_271re_cdl import (
    EstimatorBundle271,
    build_model_from_cfg_271,
    parse_args as parse_bler_args,
)
from scripts.eval_nrdump_271re_cdl import (
    build_nrdump_271_dl_estimator,
    filter_and_save_nrdump_outputs,
    parse_args as parse_nrdump_args,
)


def _load_271_cfg() -> dict:
    cfg_path = _REPO_ROOT / "configs" / "benchmark_fair_271re_cdl.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _create_dummy_checkpoints(tmp_path: Path, cfg: dict) -> Path:
    ckpt_dir = tmp_path / "ckpts"
    torch.manual_seed(42)
    for m_cfg in cfg["models"]:
        run_dir = ckpt_dir / str(m_cfg["run_name"])
        run_dir.mkdir(parents=True, exist_ok=True)
        mdl = build_model_from_cfg_271(m_cfg)
        torch.save(
            {
                "model_state_dict": mdl.state_dict(),
                "model_cfg": m_cfg,
            },
            run_dir / "best.pt",
        )
    return ckpt_dir


def test_build_nrdump_271_dl_estimator_all_models_and_pss_boost_invariance(tmp_path: Path) -> None:
    """All 5 271-RE models produce [240, 4] complex grids and completely ignore l=0 (PSS)."""
    cfg = _load_271_cfg()
    assert len(cfg["models"]) == 5
    ckpt_dir = _create_dummy_checkpoints(tmp_path, cfg)
    device = torch.device("cpu")

    rng = np.random.default_rng(42)
    rx_grid = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(
        np.complex128
    )
    rx_grid_boosted = rx_grid.copy()
    # Apply +3 dB (and arbitrary perturbation) on symbol l=0 (PSS symbol)
    rx_grid_boosted[:, 0] *= np.sqrt(2.0)
    rx_grid_boosted[56:183, 0] += 5.0 - 3.0j

    meta = {"pci": 17, "ssb_index": 2}

    for m_cfg in cfg["models"]:
        ckpt_path = ckpt_dir / str(m_cfg["run_name"]) / "best.pt"
        est_fn, est_meta = build_nrdump_271_dl_estimator(ckpt_path, m_cfg, device=device)
        assert est_meta["pilot_mode"] == "dmrs_sss"
        assert est_meta["input_mode"] == "ls_interp_pci"
        assert est_meta["norm_mode"] == "rms_only"

        h1 = est_fn(rx_grid, meta)
        h2 = est_fn(rx_grid_boosted, meta)

        assert h1.shape == (240, 4)
        assert np.iscomplexobj(h1)
        assert np.all(np.isfinite(h1))
        # Symbol l=0 must have zero influence on 271-RE (dmrs_sss) estimator output
        assert np.max(np.abs(h1 - h2)) == 0.0


def test_estimator_bundle_271_forward_parity_with_nrdump_wrapper(tmp_path: Path) -> None:
    """EstimatorBundle271.estimate_all_grids matches build_nrdump_271_dl_estimator."""
    cfg = _load_271_cfg()
    ckpt_dir = _create_dummy_checkpoints(tmp_path, cfg)
    device = torch.device("cpu")

    bundle = EstimatorBundle271(device=device, cfg=cfg, ckpt_dir=ckpt_dir)

    rng = np.random.default_rng(123)
    n = 3
    rx_grids = [
        (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(np.complex64)
        for _ in range(n)
    ]
    h_true_grids = [
        (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(np.complex64)
        for _ in range(n)
    ]
    pcis = [0, 17, 101]
    ssb_indices = [0, 2, 3]
    noise_vars = [0.1, 0.2, 0.05]
    cov_eye = np.eye(960, dtype=np.complex128)

    bundle_out = bundle.estimate_all_grids(
        rx_grids=rx_grids,
        h_true_grids=h_true_grids,
        pcis=pcis,
        ssb_indices=ssb_indices,
        noise_vars=noise_vars,
        oracle_covs_by_key={"CDL-C": cov_eye},
        oracle_keys=["CDL-C"] * n,
        cfo_hz=[0.0] * n,
        sto_samples=[0.0] * n,
        n_fft=1024,
        n_cp=72,
        fs_hz=30.72e6,
    )

    assert "ls_interp_271" in bundle_out
    assert "ideal_lmmse_271" in bundle_out
    assert "true_channel" in bundle_out

    for m_cfg in cfg["models"]:
        mk = str(m_cfg["method_key"])
        ckpt_path = ckpt_dir / str(m_cfg["run_name"]) / "best.pt"
        est_fn, _ = build_nrdump_271_dl_estimator(ckpt_path, m_cfg, device=device)

        for i in range(n):
            h_bundle = bundle_out[mk][i]
            h_nrdump = est_fn(rx_grids[i], {"pci": pcis[i], "ssb_index": ssb_indices[i]})
            assert h_bundle.shape == (240, 4)
            np.testing.assert_allclose(
                h_bundle.astype(np.complex64),
                h_nrdump.astype(np.complex64),
                rtol=1e-5,
                atol=1e-5,
            )


def test_eval_nrdump_271re_filtered_outputs_exclude_mdr_overall_ddnmse(tmp_path: Path) -> None:
    """Filtered NRdump outputs report Conditional_BLER_Pct & EVM_Pct only (no DD-NMSE/Overall/MDR)."""
    out_dir = tmp_path / "nrdump_out"
    raw_rows = [
        {
            "estimator": "LS + 2D Interp (271-RE)",
            "file_id": "cap_001",
            "operator": "KT",
            "window_index": 0,
            "detected": True,
            "pci": 17,
            "pci_match": True,
            "ssb_index": 0,
            "est_snr_db": 18.5,
            "nv_est": 0.01,
            "crc_ok": True,
            "block_error": 0,
            "evm_percent": 11.2,
            "sfn_lsb": 1,
            "hrf": 0,
        }
    ]
    sweep_rows = [
        {
            "Estimator": "LS + 2D Interp (271-RE)",
            "SNR_dB": -4.0,
            "N_Trials": 12,
            "N_Detected": 10,
            "Conditional_BLER_Pct": 20.0,
            "Overall_BLER_Pct": 33.3,
            "PSS_SSS_MDR_Strict_Pct": 16.7,
            "PSS_SSS_MDR_NoDetect_Pct": 16.7,
            "EVM_Pct": 42.5,
        },
        {
            "Estimator": "LS + 2D Interp (271-RE)",
            "SNR_dB": 0.0,
            "N_Trials": 12,
            "N_Detected": 12,
            "Conditional_BLER_Pct": 0.0,
            "Overall_BLER_Pct": 0.0,
            "PSS_SSS_MDR_Strict_Pct": 0.0,
            "PSS_SSS_MDR_NoDetect_Pct": 0.0,
            "EVM_Pct": 26.1,
        },
    ]

    summary = filter_and_save_nrdump_outputs(
        raw_rows,
        sweep_rows,
        out_dir,
        config_info={"snr_grid_db": [-4.0, 0.0], "repeats": 3, "seed": 42, "list_size": 8},
        ckpt_meta={},
        elapsed_s=1.23,
    )

    assert len(summary["sweep_rows"]) == 2
    for row in summary["sweep_rows"]:
        assert set(row.keys()) == {
            "Estimator",
            "SNR_dB",
            "N_Detected",
            "Conditional_BLER_Pct",
            "EVM_Pct",
        }

    sweep_csv_path = out_dir / "nrdump_sweep_cond_bler_evm.csv"
    with sweep_csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "Estimator",
            "SNR_dB",
            "N_Detected",
            "Conditional_BLER_Pct",
            "EVM_Pct",
        ]

    for artifact_path in (
        out_dir / "summary.json",
        out_dir / "nrdump_sweep_cond_bler_evm.csv",
        out_dir / "nrdump_raw_crc_evm.csv",
        out_dir / "nrdump_271re_report.md",
    ):
        txt = artifact_path.read_text(encoding="utf-8")
        assert "DD-NMSE" not in txt
        assert "dd_nmse" not in txt
        assert "Overall_BLER" not in txt
        assert "PSS_SSS_MDR" not in txt
        assert "MDR" not in txt

    assert (out_dir / "nrdump_cond_bler_evm_vs_snr.png").is_file()


def test_cli_defaults_and_no_nrdump_dd_import() -> None:
    """Verify CLI defaults match Task T5 spec and nrdump_dd is never imported."""
    nrdump_args = parse_nrdump_args([])
    assert nrdump_args.snr_grid == "-10,-8,-6,-4,-2,0,5,10"
    assert nrdump_args.repeats == 3
    assert nrdump_args.seed == 42
    assert nrdump_args.out_dir == Path("results/run_20_nrdump_271re_cdl")

    bler_args = parse_bler_args([])
    assert bler_args.config == "configs/benchmark_fair_271re_cdl.json"
    assert bler_args.trials_per_point == 50
    assert bler_args.cal_trials == 128
    assert bler_args.sweep_seed == 42
    assert bler_args.list_size == 8
    assert bler_args.num_workers == 4
    assert bler_args.batch_size == 32

    script_src = (_REPO_ROOT / "scripts" / "eval_nrdump_271re_cdl.py").read_text(encoding="utf-8")
    assert "nrdump_dd" not in script_src
    assert "evaluate_nrdump_dd_nmse" not in script_src
