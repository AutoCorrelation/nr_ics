"""Unit, edge-case, FLOPs, and smoke tests for the 3GPP 3.5 GHz 144-RE DL benchmark."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from scripts.run_3gpp_3p5g_dl_benchmark import (
    DL_MODEL_SPECS,
    compute_train_zscore_stats,
    load_benchmark_config,
    main as benchmark_main,
    parse_args,
    standardize_params,
)
from src.baselines.complexity import estimate_classical_flops
from src.baselines.ls import estimate_ls_interp
from src.eval.metrics import profile_model_complexity
from src.features.pilots import (
    PBCH_DMRS_NUM_RBS,
    PBCH_DMRS_NUM_RE,
    build_pbch_576_ls_1d_interp_features,
    extract_pbch_576_from_grid,
    scatter_pbch_576_to_grid,
)
from src.models.factory import build_model, count_parameters


def test_extract_and_scatter_pbch_576_roundtrip_and_non_pbch_zeroing() -> None:
    """Verify exact 48-RB/576-RE roundtrip and zeroing of all 32 non-PBCH RBs."""
    assert PBCH_DMRS_NUM_RBS == 48
    assert PBCH_DMRS_NUM_RE == 576

    rng = np.random.default_rng(42)
    grid = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(
        np.complex128
    )
    v576 = extract_pbch_576_from_grid(grid)
    assert v576.shape == (576,)
    assert np.array_equal(v576[0:240], grid[:, 1])
    assert np.array_equal(v576[240:288], grid[:48, 2])
    assert np.array_equal(v576[288:336], grid[192:, 2])
    assert np.array_equal(v576[336:576], grid[:, 3])

    restored = scatter_pbch_576_to_grid(v576)
    assert restored.shape == (240, 4)
    assert np.array_equal(restored[:, 1], grid[:, 1])
    assert np.array_equal(restored[:48, 2], grid[:48, 2])
    assert np.array_equal(restored[192:, 2], grid[192:, 2])
    assert np.array_equal(restored[:, 3], grid[:, 3])
    # All 32 non-PBCH RBs (384 REs) must be strictly zero
    assert np.all(restored[:, 0] == 0.0)
    assert np.all(restored[48:192, 2] == 0.0)

    # Batched 4D [B, C, 240, 4] and trailing (576, 1) compatibility
    grid_4d = rng.standard_normal((3, 2, 240, 4)).astype(np.float32)
    ext_4d = extract_pbch_576_from_grid(grid_4d)
    assert ext_4d.shape == (3, 2, 576)
    rest_4d = scatter_pbch_576_to_grid(ext_4d[..., None])
    assert rest_4d.shape == (3, 2, 240, 4)
    assert np.array_equal(extract_pbch_576_from_grid(rest_4d), ext_4d)
    assert np.all(rest_4d[:, :, :, 0] == 0.0)
    assert np.all(rest_4d[:, :, 48:192, 2] == 0.0)

    with pytest.raises(ValueError):
        extract_pbch_576_from_grid(np.zeros((100, 4)))
    with pytest.raises(ValueError):
        scatter_pbch_576_to_grid(np.zeros((500,)))


@pytest.mark.parametrize("v_shift", [0, 1, 2, 3])
def test_pbch_576_ls_1d_interp_matches_baseline_independent_of_non_pbch_and_gain_invariant(
    v_shift: int,
) -> None:
    """Verify exact 1D freq interp match, non-PBCH invariance, RX gain invariance, and zero edge case."""
    rng = np.random.default_rng(200 + v_shift)
    pci = 100 + v_shift
    ssb_index = v_shift * 2 % 8

    rx_grid = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(
        np.complex128
    )
    h_true = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(
        np.complex128
    )

    feat = build_pbch_576_ls_1d_interp_features(
        rx_grid, pci=pci, ssb_index=ssb_index, h_true=h_true, norm_mode="rms_only"
    )
    assert feat["x"].shape == (2, 576, 1)
    assert feat["y"].shape == (2, 576, 1)
    assert feat["x"].dtype == np.float32
    assert feat["y"].dtype == np.float32

    # 1. Exact agreement with classical estimate_ls_interp on all 576 PBCH+DM-RS REs
    h_ls_ref = estimate_ls_interp(rx_grid, pci=pci, ssb_index=ssb_index, pilot_mode="dmrs_only")
    h_ls_ref_576 = extract_pbch_576_from_grid(h_ls_ref)
    assert np.allclose(feat["h_interp_576"], h_ls_ref_576, atol=1e-12, rtol=1e-12)

    x_restored = (feat["x"][0, :, 0] + 1j * feat["x"][1, :, 0]) * feat["scale"]
    assert np.allclose(x_restored, h_ls_ref_576, atol=1e-5, rtol=1e-5)

    # 2. Strict zero dependence on the 32 non-PBCH RBs (l=0 PSS and l=2 center SSS)
    rx_pert = rx_grid.copy()
    rx_pert[:, 0] += 1e6 * (1.0 - 1j)
    rx_pert[48:192, 2] -= 1e6 * (1.0 + 2j)
    feat_pert = build_pbch_576_ls_1d_interp_features(
        rx_pert, pci=pci, ssb_index=ssb_index, h_true=h_true, norm_mode="rms_only"
    )
    assert np.array_equal(feat_pert["x"], feat["x"])
    assert np.array_equal(feat_pert["y"], feat["y"])
    assert feat_pert["scale"] == feat["scale"]

    # 3. Exact RX gain invariance
    for gain in (0.01, 25.0, 1e4):
        feat_g = build_pbch_576_ls_1d_interp_features(
            gain * rx_grid, pci=pci, ssb_index=ssb_index, h_true=gain * h_true, norm_mode="rms_only"
        )
        assert np.isclose(feat_g["scale"], gain * feat["scale"], rtol=1e-12)
        assert np.allclose(feat_g["x"], feat["x"], atol=1e-6, rtol=1e-6)
        assert np.allclose(feat_g["y"], feat["y"], atol=1e-6, rtol=1e-6)

    # 4. Zero-input edge case & invalid args
    if v_shift == 0:
        feat_zero = build_pbch_576_ls_1d_interp_features(
            np.zeros((240, 4), dtype=np.complex128), pci=pci, ssb_index=ssb_index
        )
        assert feat_zero["scale"] == pytest.approx(1e-8)
        assert np.all(np.isfinite(feat_zero["x"]))
        assert feat_zero["y"] is None

        with pytest.raises(ValueError):
            build_pbch_576_ls_1d_interp_features(rx_grid, pci, ssb_index, norm_mode="blind_align")
        with pytest.raises(ValueError):
            build_pbch_576_ls_1d_interp_features(rx_grid, pci, ssb_index, eps=0.0)


def test_48rb_dl_models_exact_params_flops_and_io() -> None:
    """Verify exact Params, NN Linear + Attention QK^T/Attn@V FLOPs, LS preproc FLOPs, and I/O."""
    ls_flops = estimate_classical_flops("ls_interp", pilot_mode="dmrs_only", n_out=576)["total_flops"]
    assert ls_flops == 3_456

    expected = {
        "mlp_mixer_l1_s48": {
            "params": 49_096,
            "macs": 2_506_752,
            "attn_macs": 0,
            "nn_flops": 5_013_504,
            "total_flops": 5_016_960,
        },
        "vit_blind_l1_s48": {
            "params": 144_920,
            "macs": 7_176_192,
            "attn_macs": 589_824,  # 2 * 48 * 48 * 128
            "nn_flops": 14_352_384,
            "total_flops": 14_355_840,
        },
        "ce_vit_token_l1_s48": {
            "params": 146_264,
            "macs": 7_213_344,
            "attn_macs": 589_824,  # 2 * 48 * 48 * 128
            "nn_flops": 14_426_688,
            "total_flops": 14_430_144,
        },
    }

    x = torch.randn(4, 2, 576, 1)
    y_target = torch.randn(4, 2, 576, 1)
    p1 = torch.tensor([[0.0, 0.0, 0.0]] * 4, dtype=torch.float32)
    p2 = torch.tensor([[1.5, -1.0, 2.0]] * 4, dtype=torch.float32)

    for spec in DL_MODEL_SPECS:
        exp = expected[spec.run_name]
        model = build_model(spec.model_name, **spec.model_kwargs)
        assert count_parameters(model) == exp["params"]

        # Exact complexity check via profile_model_complexity (incl. QK^T + Attn@V)
        fwd_kw = {"channel_params": torch.zeros(1, 3)} if spec.use_channel_tokens else None
        prof = profile_model_complexity(
            model,
            input_shape=(1, 2, 576, 1),
            device="cpu",
            warmup=1,
            runs=2,
            forward_kwargs=fwd_kw,
        )
        assert prof["params"] == exp["params"]
        assert prof["macs"] == exp["macs"]
        assert prof["attn_macs"] == exp["attn_macs"]
        assert prof["flops"] == exp["nn_flops"]
        assert prof["attn_flops"] == 2 * exp["attn_macs"]
        assert prof["flops"] + ls_flops == exp["total_flops"]

        # Forward + backward under standard 576-RE MSE
        model.train()
        out = model(x, channel_params=p1) if spec.use_channel_tokens else model(x)
        assert out.shape == (4, 2, 576, 1)
        assert torch.all(torch.isfinite(out))
        loss = F.mse_loss(out, y_target)
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None and torch.all(torch.isfinite(p.grad))

        if spec.use_channel_tokens:
            model.eval()
            with torch.no_grad():
                o1 = model(x, channel_params=p1)
                o2 = model(x, channel_params=p2)
            assert not torch.allclose(o1, o2)


def test_train_only_zscore_standardization_no_leakage() -> None:
    """Verify Train Z-score stats produce zero-mean/unit-std on train and handle constant dims."""
    train_p = np.array(
        [[-10.0, 100.0, 50.0], [0.0, 200.0, 50.0], [10.0, 300.0, 50.0]], dtype=np.float32
    )
    mean, std = compute_train_zscore_stats(train_p)
    assert mean.shape == (3,)
    assert std.shape == (3,)
    assert std[2] == pytest.approx(1e-6)  # constant dim safely floored

    z_train = standardize_params(train_p, mean, std).numpy()
    assert np.allclose(z_train[:, :2].mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(z_train[:, :2].std(axis=0), 1.0, atol=1e-6)
    assert np.all(np.isfinite(z_train))


def _create_tiny_baked_hdf5(path: Path) -> Path:
    """Create a tiny rf_impairments_baked=True HDF5 with disjoint Train/Val/Test splits."""
    rng = np.random.default_rng(77)
    n_train, n_val, n_test = 12, 4, 4
    n_tot = n_train + n_val + n_test
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    models = ["CDL-C" if i % 2 == 0 else "CDL-D" for i in range(n_tot)]

    h_true = (
        rng.standard_normal((n_tot, 1, 240, 4)) + 1j * rng.standard_normal((n_tot, 1, 240, 4))
    ).astype(np.complex64) / math.sqrt(2.0)
    noise = (
        rng.standard_normal((n_tot, 1, 240, 4)) + 1j * rng.standard_normal((n_tot, 1, 240, 4))
    ).astype(np.complex64) * 0.25
    rx = h_true + noise

    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as f:
        f.create_dataset("rx", data=rx)
        f.create_dataset("h_true", data=h_true)
        f.create_dataset("pci", data=np.arange(n_tot, dtype=np.int32) * 3)
        f.create_dataset("ssb_index", data=(np.arange(n_tot, dtype=np.int32) % 8))
        f.create_dataset("snr_db", data=np.linspace(-12.0, 8.0, n_tot, dtype=np.float32))
        f.create_dataset("nv_true", data=np.full(n_tot, 0.125, dtype=np.float32))
        f.create_dataset("delay_spread_ns", data=np.linspace(60.0, 350.0, n_tot, dtype=np.float32))
        f.create_dataset("doppler_hz", data=np.linspace(5.0, 400.0, n_tot, dtype=np.float32))
        f.create_dataset("ue_speed_kmh", data=np.linspace(2.0, 120.0, n_tot, dtype=np.float32))
        f.create_dataset("cfo_hz", data=np.linspace(-200.0, 200.0, n_tot, dtype=np.float32))
        f.create_dataset("sto_samples", data=np.linspace(-6.0, 6.0, n_tot, dtype=np.float32))
        f.create_dataset("channel_model", data=models, dtype=str_dt)
        f.create_dataset("realization_id", data=np.arange(n_tot, dtype=np.int64))
        f.create_dataset("split", data=splits, dtype=str_dt)
        f.attrs["rf_impairments_baked"] = True
        f.attrs["n_fft"] = 1024
        f.attrs["n_cp"] = 72
        f.attrs["fs_hz"] = 30.72e6
        f.attrs["carrier_frequency_hz"] = 3.5e9
    return path


def test_benchmark_script_end_to_end_smoke_and_no_cpu_latency(tmp_path: Path) -> None:
    """Run full train -> eval -> replot smoke cycle and verify artifacts and schema."""
    h5_path = _create_tiny_baked_hdf5(tmp_path / "tiny_3gpp.h5")
    out_dir = tmp_path / "run_smoke"

    rc = benchmark_main(
        [
            "--dataset",
            str(h5_path),
            "--baselines-dir",
            "",
            "--out-dir",
            str(out_dir),
            "--epochs",
            "2",
            "--batch-size",
            "6",
            "--seed",
            "42",
            "--device",
            "cpu",
            "--skip-sweeps",
        ]
    )
    assert rc == 0

    for spec in DL_MODEL_SPECS:
        assert (out_dir / spec.run_name / "best.pt").is_file()
        assert (out_dir / spec.run_name / "history.csv").is_file()
        assert (out_dir / spec.run_name / "train_meta.json").is_file()

    comp_csv = out_dir / "complexity_comparison.csv"
    test_csv = out_dir / "test_split_summary.csv"
    report_md = out_dir / "benchmark_report.md"
    summary_json = out_dir / "summary.json"

    for p in (
        comp_csv,
        test_csv,
        report_md,
        summary_json,
        out_dir / "test_split_breakdowns.json",
        out_dir / "plot_training_curves.png",
        out_dir / "plot_test_split_overview.png",
    ):
        assert p.is_file() and p.stat().st_size > 0

    # Verify CPU ms/SSB is strictly omitted and CPU run uses "" (never "nan") for gpu_ms_per_ssb
    with comp_csv.open("r", encoding="utf-8") as fh:
        comp_rows = list(csv.DictReader(fh))
    assert len(comp_rows) == 5
    for col in comp_rows[0].keys():
        assert "cpu" not in col.lower()
    for row in comp_rows:
        assert row["gpu_ms_per_ssb"] == ""
    report_text = report_md.read_text(encoding="utf-8")
    assert "CPU ms/SSB" not in report_text
    assert "N = 4" in report_text
    assert "N = 2,000" not in report_text

    # Verify strict RFC 8259 JSON validity (no literal NaN / Infinity tokens)
    def _reject_non_finite(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant found: {token}")

    summary = json.loads(summary_json.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    assert len(summary["test_split_summary"]) == 5
    for row in summary["test_split_summary"]:
        assert math.isfinite(float(row["mean_nmse_576_db"]))
        assert row["gpu_ms_per_ssb"] == ""

    # Verify --eval-only and --replot-only paths
    rc_eval = benchmark_main(
        [
            "--dataset",
            str(h5_path),
            "--baselines-dir",
            "",
            "--out-dir",
            str(out_dir),
            "--eval-only",
            "--skip-sweeps",
            "--device",
            "cpu",
        ]
    )
    assert rc_eval == 0
    rc_replot = benchmark_main(["--out-dir", str(out_dir), "--replot-only"])
    assert rc_replot == 0


def test_benchmark_config_json_loading_and_cli_overrides() -> None:
    """Verify --config parses configs/benchmark_3gpp_3p5g_144re.json and CLI overrides cleanly."""
    cfg_path = Path("configs/benchmark_3gpp_3p5g_144re.json")
    assert cfg_path.is_file()
    cfg = load_benchmark_config(cfg_path)
    assert cfg["epochs"] == 300
    assert cfg["batch_size"] == 256
    assert cfg["seed"] == 42
    assert cfg["lr"] == pytest.approx(1e-3)
    assert cfg["weight_decay"] == pytest.approx(1e-4)
    assert cfg["warmup_epochs"] == 10
    assert cfg["eta_min"] == pytest.approx(1e-6)
    assert cfg["grad_clip_norm"] == pytest.approx(1.0)
    assert cfg["model_specs"] == DL_MODEL_SPECS

    args_default = parse_args(["--config", str(cfg_path)])
    assert args_default.epochs == 300
    assert args_default.batch_size == 256
    assert args_default.out_dir == "results/run_11_3gpp_3p5g_144re"
    assert args_default.model_specs == DL_MODEL_SPECS

    args_override = parse_args(
        ["--config", str(cfg_path), "--epochs", "5", "--batch-size", "32", "--baselines-dir", ""]
    )
    assert args_override.epochs == 5
    assert args_override.batch_size == 32
    assert args_override.baselines_dir == ""
    assert args_override.seed == 42
