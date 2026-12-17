"""End-to-end tests for Stage 2 MLP-Mixer GELU vs. LeakyReLU(0.125) training, eval, and diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from scripts import eval_mlpmixer_ablation, train_mlpmixer_ablation
from src.eval.diagnostics import (
    SNR_REGIMES,
    collect_activation_diagnostics,
    model_weight_checksum,
    pbch_linear_nmse_loss,
)
from src.eval.metrics import nmse_pbch
from src.models.base import build_model
import src.models.mlp_mixer  # noqa: F401
from src.utils.device import resolve_device
from src.utils.seed import set_global_seed


def _test_device() -> torch.device:
    return torch.device(resolve_device("auto"))


def test_pbch_linear_nmse_loss_matches_metric_and_grad() -> None:
    dev = _test_device()
    set_global_seed(42)

    model = build_model(
        "mlp_mixer",
        in_channels=3,
        out_channels=2,
        grid_shape=(240, 4),
        patch_size=(12, 1),
        num_layers=4,
        hidden_dim=64,
        tokens_mlp_dim=64,
        channels_mlp_dim=256,
        activation="gelu",
        global_residual=True,
    ).to(dev)

    x = torch.randn((4, 1, 3, 240, 4), device=dev, dtype=torch.float32)
    scale = torch.ones((4, 1, 1, 1), device=dev, dtype=torch.float32)
    h_true = torch.complex(
        torch.randn((4, 1, 240, 4), device=dev, dtype=torch.float32),
        torch.randn((4, 1, 240, 4), device=dev, dtype=torch.float32),
    )
    pci = torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.int64)

    h_est = model.predict_complex(x, scale=scale)
    loss = pbch_linear_nmse_loss(h_est, h_true, pci)
    ref = nmse_pbch(h_est.detach(), h_true, pci)[0].mean()

    assert torch.isfinite(loss)
    assert abs(float(loss.detach().item()) - float(ref.item())) < 1e-5

    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero gradient for {name}"


def test_model_weight_checksum_identical_across_activations() -> None:
    dev = _test_device()
    common_kwargs = dict(
        in_channels=3,
        out_channels=2,
        grid_shape=(240, 4),
        patch_size=(12, 1),
        num_layers=4,
        hidden_dim=64,
        tokens_mlp_dim=64,
        channels_mlp_dim=256,
        negative_slope=0.125,
        dropout=0.0,
        global_residual=True,
    )

    set_global_seed(42)
    m_gelu = build_model("mlp_mixer", activation="gelu", **common_kwargs).to(dev)
    c_gelu = model_weight_checksum(m_gelu)

    set_global_seed(42)
    m_lrelu = build_model("mlp_mixer", activation="leaky_relu", **common_kwargs).to(dev)
    c_lrelu = model_weight_checksum(m_lrelu)

    assert c_gelu == c_lrelu


def test_collect_activation_diagnostics_and_hook_cleanup() -> None:
    dev = _test_device()
    set_global_seed(42)
    slope = 0.125
    model = build_model(
        "mlp_mixer",
        in_channels=3,
        out_channels=2,
        grid_shape=(240, 4),
        patch_size=(12, 1),
        num_layers=4,
        hidden_dim=64,
        tokens_mlp_dim=64,
        channels_mlp_dim=256,
        activation="leaky_relu",
        negative_slope=slope,
        global_residual=True,
    ).to(dev)

    rx_all = torch.complex(
        torch.randn((8, 1, 240, 4), device=dev, dtype=torch.float32),
        torch.randn((8, 1, 240, 4), device=dev, dtype=torch.float32),
    )
    pci_all = torch.arange(8, device=dev, dtype=torch.int64)
    ssb_all = torch.zeros((8,), device=dev, dtype=torch.int64)
    snr_all = torch.tensor([-8.0, -5.0, 0.0, 3.0, 6.0, 10.0, 15.0, 18.0], device=dev, dtype=torch.float32)

    diag = collect_activation_diagnostics(
        model,
        rx_all,
        pci_all,
        ssb_all,
        snr_all,
        pilot_mode="dmrs_only",
        batch_size=4,
    )

    assert len(diag) == 8  # 4 layers * (token_mlp + channel_mlp)
    for i in range(4):
        for sub in ("token_mlp", "channel_mlp"):
            key = f"layer_{i}.{sub}"
            assert key in diag
            for scope in SNR_REGIMES:
                st = diag[key][scope]
                assert st["count"] > 0
                assert math.isfinite(st["pre_mean"])
                assert math.isfinite(st["eff_deriv_abs_mean"])
                assert st["frac_negative_deriv"] == 0.0
                if st["pre_frac_neg"] > 0.0:
                    assert abs(st["neg_energy_retention"] - (slope ** 2)) < 1e-5

    # Verify all forward hooks were removed
    for block in model.blocks:
        assert len(block.token_mlp.act._forward_hooks) == 0
        assert len(block.channel_mlp.act._forward_hooks) == 0


def test_end_to_end_train_and_eval_smoke(tmp_path: Path) -> None:
    train_base_path = tmp_path / "train_base.pt"
    val_path = tmp_path / "val.pt"
    test_path = tmp_path / "test.pt"
    ckpt_dir = tmp_path / "checkpoints"
    out_dir = tmp_path / "reports"

    rc_train = train_mlpmixer_ablation.main(
        [
            "--config",
            "configs/exp_mlpmixer_gelu_vs_leakyrelu.json",
            "--num-train-base",
            "16",
            "--num-val",
            "8",
            "--num-test",
            "8",
            "--epochs",
            "2",
            "--batch-size",
            "8",
            "--pilot-modes",
            "dmrs_only",
            "--train-base-path",
            str(train_base_path),
            "--val-path",
            str(val_path),
            "--test-path",
            str(test_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--force-generate",
        ]
    )
    assert rc_train == 0

    summary_path = ckpt_dir / "training_summary.json"
    assert summary_path.is_file()
    train_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runs = {r["run_name"]: r for r in train_summary["runs"]}
    assert "dmrs_only_gelu" in runs
    assert "dmrs_only_leaky_relu_0p125" in runs
    assert runs["dmrs_only_gelu"]["init_checksum"] == runs["dmrs_only_leaky_relu_0p125"]["init_checksum"]

    for tag in ("gelu", "leaky_relu_0p125"):
        run_d = ckpt_dir / f"dmrs_only_{tag}"
        assert (run_d / "best.pt").is_file()
        assert (run_d / "last.pt").is_file()
        assert (run_d / "history.json").is_file()

    rc_eval = eval_mlpmixer_ablation.main(
        [
            "--config",
            "configs/exp_mlpmixer_gelu_vs_leakyrelu.json",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--test-path",
            str(test_path),
            "--output-dir",
            str(out_dir),
            "--eval-batch-size",
            "8",
            "--pilot-modes",
            "dmrs_only",
            "--skip-nrdump",
        ]
    )
    assert rc_eval == 0

    assert (out_dir / "synthetic_summary.json").is_file()
    assert (out_dir / "synthetic_summary.csv").is_file()
    assert (out_dir / "paired_diff_stats.json").is_file()
    assert (out_dir / "activation_diagnostics.json").is_file()
    assert (out_dir / "activation_diagnostics.csv").is_file()

    fig_dir = out_dir / "figures"
    for fig_name in (
        "synthetic_nmse_bler_vs_snr.png",
        "nmse_gap_stratified.png",
        "training_convergence_and_grads.png",
        "activation_mechanistic_diagnostics.png",
    ):
        fig_p = fig_dir / fig_name
        assert fig_p.is_file() and fig_p.stat().st_size > 0
