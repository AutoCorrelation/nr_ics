"""Unit and fast-smoke tests for the 1-layer MLP benchmark, features, and TDL pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts import generate_dataset_tdl_bcd_ae as tdl_gen
from scripts import run_one_layer_mlp_benchmark as runner
from src.data.dataset import verify_no_data_leakage
from src.eval.metrics import profile_model_complexity
from src.features.pilots import (
    VALID_ONE_LAYER_INPUT_MODES,
    VALID_ONE_LAYER_NORM_MODES,
    build_one_layer_input_features,
    compute_one_layer_preproc_flops,
    extract_pbch_576_from_grid,
)
from src.features.preprocessing import apply_norm
from src.features.sp_frontend import apply_sp_inverse_phase_torch
from src.models.factory import build_model, count_parameters
from src.models.simple_one_layer_mlp import SimpleOneLayerEstimator
from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    build_ssb_grid,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_CONFIG_PATH = REPO_ROOT / "configs" / "benchmark_one_layer_mlp.json"

_OUT_DIMS = {
    "out_576": 1152,
    "out_243_crop": 1944,
    "out_240x4": 1920,
}

_EXPECTED_IN_DIMS = {
    "dmrs_only": {
        "flat_pilots": 288,
        "flat_pilots_pci": 292,
        "ls_interp": 1152,
        "ls_interp_pci": 1156,
        "zf_mask_grid": 2880,
    },
    "dmrs_pss_sss": {
        "flat_pilots": 796,
        "flat_pilots_pci": 800,
        "ls_interp": 1920,
        "ls_interp_pci": 1924,
        "zf_mask_grid": 2880,
    },
}


def _make_smooth_channel(
    seed: int = 42,
    sto_ns: float = 120.0,
    dphi_t: float = 0.08,
    scs_hz: float = 30e3,
    scale: float = 1.0,
) -> np.ndarray:
    """Create a realistic complex128 (240, 4) channel with STO and inter-symbol phase."""
    rng = np.random.default_rng(seed)
    k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]

    delays_s = np.array([0.0, 80e-9, 210e-9])
    amps = (rng.standard_normal(3) + 1j * rng.standard_normal(3)) / np.sqrt(6.0)
    h_base = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)
    for delay_s, amp in zip(delays_s, amps):
        h_base += amp * np.exp(-2j * np.pi * k * scs_hz * delay_s)

    omega_f = -2.0 * np.pi * scs_hz * (sto_ns * 1e-9)
    phase = omega_f * k + dphi_t * l
    return scale * h_base * np.exp(1j * phase)


def test_simple_one_layer_mlp_architectures_and_complexity() -> None:
    """Verify all 6 (arch_mode x out_mode) combos, exact params/FLOPs, and 243->240x4 crop."""
    torch.manual_seed(42)
    d_in = 288
    hidden_dim = 512

    for arch_mode in ("linear", "mlp1"):
        for out_mode, d_out in _OUT_DIMS.items():
            dropout = 0.0 if arch_mode == "linear" else 0.1
            model = build_model(
                "simple_one_layer_mlp",
                in_features=d_in,
                arch_mode=arch_mode,
                out_mode=out_mode,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
            assert isinstance(model, SimpleOneLayerEstimator)

            if arch_mode == "linear":
                expected_params = d_in * d_out + d_out
                expected_macs = d_in * d_out
            else:
                expected_params = d_in * hidden_dim + hidden_dim + hidden_dim * d_out + d_out
                expected_macs = d_in * hidden_dim + hidden_dim * d_out
            expected_flops = 2 * expected_macs

            assert count_parameters(model) == expected_params
            prof = profile_model_complexity(
                model,
                input_shape=(1, d_in),
                device="cpu",
                warmup=1,
                runs=2,
                forward_kwargs={"pci": torch.tensor([0], dtype=torch.long)},
            )
            assert prof["params"] == expected_params
            assert prof["macs"] == expected_macs
            assert prof["flops"] == expected_flops

            model.eval()
            x = torch.randn(4, d_in)
            pcis = torch.tensor([0, 1, 2, 3], dtype=torch.long)
            with torch.no_grad():
                out_576 = model(x, pci=pcis)
            assert out_576.shape == (4, 2, 576, 1)
            assert torch.isfinite(out_576).all()

            if out_mode == "out_243_crop":
                with torch.no_grad():
                    raw_243 = model.forward_raw(x).view(4, 2, 243, 4)
                    cropped_240 = model.forward_grid(x, pci=pcis)
                assert cropped_240.shape == (4, 2, 240, 4)

                for idx, pci_val in enumerate(pcis.tolist()):
                    start = 3 - (pci_val % 4)
                    expected_grid = raw_243[idx, :, start : start + 240, :]
                    assert torch.allclose(cropped_240[idx], expected_grid, atol=1e-7)

                    ref_re = extract_pbch_576_from_grid(cropped_240[idx, 0].numpy())
                    ref_im = extract_pbch_576_from_grid(cropped_240[idx, 1].numpy())
                    ref_576 = np.stack([ref_re, ref_im], axis=0)[..., None]
                    assert np.allclose(out_576[idx].numpy(), ref_576, atol=1e-7)


def test_one_layer_input_features_all_modes_and_invariance() -> None:
    """Verify dims, preserved metadata, gain-scaling invariance, and unitary round-trip."""
    pci = 17  # pci % 4 == 1
    ssb_index = 2
    tx_grid = build_ssb_grid(pci, ssb_index)
    h_true = _make_smooth_channel(seed=42, sto_ns=120.0, dphi_t=0.08, scale=1.2)
    rx_grid = tx_grid * h_true
    rx_scaled = rx_grid * 3.5

    h_true_576 = extract_pbch_576_from_grid(h_true).astype(np.complex128)
    h_true_576_ri = np.stack([h_true_576.real, h_true_576.imag], axis=0)[None, :, :, None]
    h_true_576_t = torch.from_numpy(h_true_576_ri.astype(np.float32))

    for pilot_mode in ("dmrs_only", "dmrs_pss_sss"):
        expected_mask_sum = 144.0 if pilot_mode == "dmrs_only" else 398.0
        for input_mode in VALID_ONE_LAYER_INPUT_MODES:
            expected_dim = _EXPECTED_IN_DIMS[pilot_mode][input_mode]
            for norm_mode in VALID_ONE_LAYER_NORM_MODES:
                feat = build_one_layer_input_features(
                    rx_grid=rx_grid,
                    pci=pci,
                    ssb_index=ssb_index,
                    h_true=h_true,
                    pilot_mode=pilot_mode,
                    input_mode=input_mode,
                    norm_mode=norm_mode,
                )
                x = feat["x"]
                assert isinstance(x, np.ndarray)
                assert x.dtype == np.float32
                assert x.shape == (expected_dim,)
                assert feat["in_features"] == expected_dim
                assert np.isfinite(x).all()

                if input_mode == "flat_pilots_pci" and norm_mode in ("rms_only", "blind_align"):
                    one_hot = x[-4:]
                    expected_oh = np.zeros(4, dtype=np.float32)
                    expected_oh[pci % 4] = 1.0
                    assert np.array_equal(one_hot, expected_oh)
                    assert set(np.unique(one_hot).tolist()).issubset({0.0, 1.0})

                if input_mode == "zf_mask_grid" and norm_mode in ("rms_only", "blind_align"):
                    mask_ch = x.reshape(3, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)[2]
                    assert set(np.unique(mask_ch).tolist()).issubset({0.0, 1.0})
                    assert float(mask_ch.sum()) == expected_mask_sum

                if norm_mode in ("rms_only", "blind_align"):
                    feat_scaled = build_one_layer_input_features(
                        rx_grid=rx_scaled,
                        pci=pci,
                        ssb_index=ssb_index,
                        h_true=h_true,
                        pilot_mode=pilot_mode,
                        input_mode=input_mode,
                        norm_mode=norm_mode,
                    )
                    assert np.allclose(feat_scaled["x"], x, atol=1e-5)
                    assert np.isclose(feat_scaled["scale"], 3.5 * feat["scale"], rtol=1e-6)
                    if norm_mode == "blind_align":
                        assert np.isclose(feat_scaled["omega_f"], feat["omega_f"], atol=1e-6)
                        assert np.isclose(feat_scaled["dphi_t"], feat["dphi_t"], atol=1e-6)

                # Unitary round-trip of p_576_ri + apply_sp_inverse_phase_torch
                scale = float(feat["scale"])
                if norm_mode == "none":
                    h_true_aligned_div_scale = h_true
                else:
                    h_true_aligned_div_scale = apply_norm(h_true, feat["norm_state"])
                h_aligned_576 = extract_pbch_576_from_grid(h_true_aligned_div_scale)
                h_aligned_576_ri = np.stack(
                    [h_aligned_576.real, h_aligned_576.imag], axis=0
                )[None, :, :, None].astype(np.float32)
                p_576_ri_t = torch.from_numpy(feat["p_576_ri"])
                restored = (
                    apply_sp_inverse_phase_torch(
                        torch.from_numpy(h_aligned_576_ri),
                        p_576_ri_t,
                    )
                    * scale
                )
                assert torch.allclose(restored, h_true_576_t, atol=1e-5)


def test_one_layer_preproc_flops_monotonicity() -> None:
    """Verify positive preprocessing FLOPs and expected monotonic ordering."""
    for pilot_mode in ("dmrs_only", "dmrs_pss_sss"):
        for input_mode in VALID_ONE_LAYER_INPUT_MODES:
            totals = {}
            for norm_mode in VALID_ONE_LAYER_NORM_MODES:
                bd = compute_one_layer_preproc_flops(pilot_mode, input_mode, norm_mode)
                assert bd["total_flops"] > 0
                component_sum = (
                    bd["pilot_ls_extraction"]
                    + bd["rms_norm"]
                    + bd["blind_phase_est"]
                    + bd["pilot_derotation"]
                    + bd["freq_linear_interp"]
                    + bd["output_inverse_rotation"]
                )
                assert bd["total_flops"] == component_sum
                assert bd["stage_a_ref_total_flops"] == 49375
                totals[norm_mode] = bd["total_flops"]
            assert totals["none"] < totals["rms_only"] < totals["blind_align"]

        for norm_mode in VALID_ONE_LAYER_NORM_MODES:
            f_flat = compute_one_layer_preproc_flops(pilot_mode, "flat_pilots", norm_mode)
            f_interp = compute_one_layer_preproc_flops(pilot_mode, "ls_interp", norm_mode)
            assert f_flat["total_flops"] < f_interp["total_flops"]

    for input_mode in VALID_ONE_LAYER_INPUT_MODES:
        for norm_mode in VALID_ONE_LAYER_NORM_MODES:
            f_144 = compute_one_layer_preproc_flops("dmrs_only", input_mode, norm_mode)
            f_398 = compute_one_layer_preproc_flops("dmrs_pss_sss", input_mode, norm_mode)
            assert f_144["total_flops"] < f_398["total_flops"]


def test_tdl_dataset_and_runner_fast_smoke(tmp_path: Path) -> None:
    """Validate benchmark config schema and run TDL fast-smoke generation + runner."""
    with BENCHMARK_CONFIG_PATH.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    cdl_models = cfg["part_a_cdl"]["models"]
    tdl_models = cfg["part_b_tdl"]["models"]
    assert len(cdl_models) == 44
    assert len(tdl_models) == 22

    for spec in cdl_models + tdl_models:
        assert spec["pilot_mode"] in ("dmrs_only", "dmrs_pss_sss")
        assert spec["norm_mode"] in VALID_ONE_LAYER_NORM_MODES
        assert spec["out_mode"] in _OUT_DIMS
        if spec["model_family"] == "simple_one_layer_mlp":
            assert spec["arch_mode"] in ("linear", "mlp1")
            assert spec["input_mode"] in (
                *VALID_ONE_LAYER_INPUT_MODES,
                "stage_a_xsp",
                "stage_a_xsp_zsp",
            )
        model = runner._build_model_from_cfg(spec)
        assert count_parameters(model) > 0
        preproc_flops = runner._compute_preproc_flops(spec)
        assert preproc_flops > 0

    # 1) Fast-smoke TDL dataset generation (seed=42)
    ds_dir = tmp_path / "tdl_ds"
    rc = tdl_gen.main(
        [
            "--fast-smoke",
            "--output-dir",
            str(ds_dir),
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    main_h5 = ds_dir / "dataset_tdl_bcd_ae.h5"
    id_h5 = ds_dir / "dataset_tdl_bcd_id_test.h5"
    assert main_h5.is_file()
    assert id_h5.is_file()

    with h5py.File(main_h5, "r") as h5f:
        splits = np.asarray(
            [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in h5f["split"][:]],
            dtype=object,
        )
        real_ids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
        verify_no_data_leakage(real_ids, splits)

    # 2) Fast-smoke 1-layer MLP benchmark runner on generated TDL HDF5s
    smoke_models = [
        tdl_models[0],   # mlp_mixer reference
        tdl_models[3],   # simple_one_layer_mlp linear out_576
        tdl_models[11],  # simple_one_layer_mlp mlp1 blind_align
    ]
    out_dir = tmp_path / "bench_out"
    runner._run_suite(
        suite_name="Test TDL Smoke",
        models_cfg=smoke_models,
        train_cfg=cfg["training"],
        dataset_path=main_h5,
        test_split_name="test",
        oracle_cov_split_for_test="val",
        id_test_dataset_path=id_h5,
        output_dir=out_dir,
        device=torch.device("cpu"),
        epochs=2,
        max_samples=16,
        resume=False,
        fast_smoke=True,
        ref_runs=None,
    )

    assert (out_dir / "test_split_summary.csv").is_file()
    assert (out_dir / "test_id_split_summary.csv").is_file()
    assert (out_dir / "complexity_comparison.csv").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "benchmark_report.md").is_file()
