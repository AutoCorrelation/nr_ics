"""Unit and integration tests for the fair 144-RE non-interpolated (raw LS) TDL pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.run_fair_398re_tdl_benchmark import (
    _build_model_from_cfg,
    _model_forward_576,
    _reshape_input_for_model,
    profile_model_entry,
)
from src.features.pilots import (
    build_one_layer_input_features,
    compute_one_layer_preproc_flops,
    extract_pbch_576_from_grid,
    flat_pilots_144_pci_to_compact_6ch,
    flat_pilots_144_pci_to_token_grid_6ch,
    to_dmrs_compact_grid,
)
from src.models.ce_vit import CEViT
from src.models.factory import count_parameters
from src.models.mlp_mixer import MLPMixer
from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    build_ssb_grid,
    pbch_dmrs_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "benchmark_fair_144re_raw_ls_tdl.json"

_EXPECTED_PARAM_COUNTS = {
    "reesnet_144_raw_pci": 24114,
    "mlpmixer_144_raw_pci": 48712,
    "vit_blind_144_raw_pci": 144152,
    "olp_144_flat_pilots_pci_linear": 337536,
    "olp_144_flat_pilots_pci_mlp1": 740992,
    "yednn_144_raw_pci_drop00": 534190,
    "yednn_144_raw_pci_drop01": 534190,
}


def _make_smooth_channel(
    seed: int = 42,
    sto_ns: float = 90.0,
    dphi_t: float = 0.05,
    scs_hz: float = 30e3,
    scale: float = 1.0,
) -> np.ndarray:
    """Create a smooth complex128 (240, 4) channel grid."""
    rng = np.random.default_rng(seed)
    k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
    delays_s = np.array([0.0, 60e-9, 180e-9])
    amps = (rng.standard_normal(3) + 1j * rng.standard_normal(3)) / np.sqrt(6.0)
    h_base = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)
    for delay_s, amp in zip(delays_s, amps):
        h_base += amp * np.exp(-2j * np.pi * k * scs_hz * delay_s)
    omega_f = -2.0 * np.pi * scs_hz * (sto_ns * 1e-9)
    return scale * h_base * np.exp(1j * (omega_f * k + dphi_t * l))


def test_flat_pilots_144_pci_adapters_and_compact_equivalence() -> None:
    """Verify 144-RE flat_pilots_pci adapters, shapes, errors, compact & canonical order."""
    # 1D and 2D shape checks
    x_1d = torch.randn(292, dtype=torch.float32)
    x_2d = torch.randn(3, 292, dtype=torch.float32)

    tok_1d = flat_pilots_144_pci_to_token_grid_6ch(x_1d)
    tok_2d = flat_pilots_144_pci_to_token_grid_6ch(x_2d)
    assert tok_1d.shape == (1, 6, 144, 1)
    assert tok_2d.shape == (3, 6, 144, 1)

    cmp_1d = flat_pilots_144_pci_to_compact_6ch(x_1d)
    cmp_2d = flat_pilots_144_pci_to_compact_6ch(x_2d)
    assert cmp_1d.shape == (1, 6, 60, 3)
    assert cmp_2d.shape == (3, 6, 60, 3)

    # Invalid dim / shape ValueError checks
    for fn in (flat_pilots_144_pci_to_token_grid_6ch, flat_pilots_144_pci_to_compact_6ch):
        with pytest.raises(ValueError):
            fn(torch.randn(1, 2, 292))
        with pytest.raises(ValueError):
            fn(torch.tensor(1.0))
        with pytest.raises(ValueError):
            fn(torch.randn(291))
        with pytest.raises(ValueError):
            fn(torch.randn(2, 293))

    # Equivalence with to_dmrs_compact_grid and canonical pbch_dmrs_indices / extract_pbch_576_from_grid
    h_true = _make_smooth_channel(seed=11, scale=2.25)
    for pci in (0, 1, 2, 3, 1007):
        ssb_index = pci % 8
        tx_grid = build_ssb_grid(pci=pci, i_bar_ssb=ssb_index)
        rx_grid = tx_grid * h_true

        feat = build_one_layer_input_features(
            rx_grid=rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_true,
            pilot_mode="dmrs_only",
            input_mode="flat_pilots_pci",
            norm_mode="rms_only",
        )
        x_np = np.asarray(feat["x"], dtype=np.float32)
        assert x_np.shape == (292,)
        scale = float(feat["scale"])
        assert scale > 0.0

        x_t = torch.from_numpy(x_np)
        compact_6ch = flat_pilots_144_pci_to_compact_6ch(x_t)
        token_6ch = flat_pilots_144_pci_to_token_grid_6ch(x_t)

        # Compact channels 0..1 match to_dmrs_compact_grid(h_true / scale, pci) within 1e-6
        h_grid_2ch = np.stack([h_true.real, h_true.imag], axis=0).astype(np.float64)
        expected_compact = to_dmrs_compact_grid(h_grid_2ch / scale, pci=pci)
        np.testing.assert_allclose(
            compact_6ch[0, :2].numpy(),
            expected_compact,
            rtol=1e-6,
            atol=1e-6,
        )

        # Channels 2..5 match one_hot(pci % 4)
        expected_onehot = np.zeros(4, dtype=np.float32)
        expected_onehot[pci % 4] = 1.0
        for ch_tensor, spatial_shape in ((compact_6ch, (60, 3)), (token_6ch, (144, 1))):
            expected_pci = np.broadcast_to(
                expected_onehot[:, None, None], (4, *spatial_shape)
            )
            np.testing.assert_allclose(
                ch_tensor[0, 2:6].numpy(),
                expected_pci,
                rtol=0.0,
                atol=0.0,
            )

        # Verify token_grid_6ch packs all 48 PBCH RBs x 3 DM-RS pilots in exact canonical order
        k_dmrs, l_dmrs = pbch_dmrs_indices(pci)
        h_dmrs_canonical = h_true[k_dmrs, l_dmrs] / scale

        h_576 = extract_pbch_576_from_grid(h_true)
        v = pci % 4
        h_48rb_dmrs = h_576.reshape(48, 12)[:, v::4].reshape(144) / scale

        np.testing.assert_allclose(h_48rb_dmrs.real, h_dmrs_canonical.real, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(h_48rb_dmrs.imag, h_dmrs_canonical.imag, rtol=1e-12, atol=1e-12)

        np.testing.assert_allclose(
            token_6ch[0, 0, :, 0].numpy(),
            h_48rb_dmrs.real.astype(np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            token_6ch[0, 1, :, 0].numpy(),
            h_48rb_dmrs.imag.astype(np.float32),
            rtol=1e-6,
            atol=1e-6,
        )


def test_mlpmixer_and_cevit_asymmetric_144_to_576() -> None:
    """Verify MLPMixer and CEViT asymmetric 144->576 forward/backward, errors, and defaults."""
    x = torch.randn(2, 6, 144, 1, requires_grad=True)

    mixer = MLPMixer(
        in_channels=6,
        grid_freq=144,
        grid_time=1,
        patch_size=(3, 1),
        out_grid_freq=576,
        out_grid_time=1,
        d_model=64,
        num_layers=1,
        token_mlp_dim=128,
        channel_mlp_dim=256,
        dropout=0.0,
    )
    out_mixer = mixer(x)
    assert out_mixer.shape == (2, 2, 576, 1)
    loss_mixer = out_mixer.square().mean()
    loss_mixer.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in mixer.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    x_vit = torch.randn(2, 6, 144, 1, requires_grad=True)
    vit = CEViT(
        in_channels=6,
        grid_freq=144,
        grid_time=1,
        patch_size=(3, 1),
        out_grid_freq=576,
        out_grid_time=1,
        d_model=128,
        num_heads=4,
        num_layers=1,
        mlp_ratio=2.0,
        use_channel_tokens=False,
    )
    out_vit = vit(x_vit)
    assert out_vit.shape == (2, 2, 576, 1)
    loss_vit = out_vit.square().mean()
    loss_vit.backward()
    assert x_vit.grad is not None and torch.isfinite(x_vit.grad).all()
    for p in vit.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Non-divisible out_grid_freq / out_grid_time raises ValueError
    # num_patches_f = 144 // 3 = 48, num_patches_t = 1 // 1 = 1
    with pytest.raises(ValueError):
        MLPMixer(
            in_channels=6,
            grid_freq=144,
            grid_time=1,
            patch_size=(3, 1),
            out_grid_freq=500,
            out_grid_time=1,
        )
    with pytest.raises(ValueError):
        MLPMixer(
            in_channels=6,
            grid_freq=144,
            grid_time=2,
            patch_size=(3, 1),
            out_grid_freq=576,
            out_grid_time=3,
        )
    with pytest.raises(ValueError):
        CEViT(
            in_channels=6,
            grid_freq=144,
            grid_time=1,
            patch_size=(3, 1),
            out_grid_freq=500,
            out_grid_time=1,
        )
    with pytest.raises(ValueError):
        CEViT(
            in_channels=6,
            grid_freq=144,
            grid_time=2,
            patch_size=(3, 1),
            out_grid_freq=576,
            out_grid_time=3,
        )

    # None defaults preserve [B, 2, grid_freq, grid_time] backwards compatibility
    mixer_compat = MLPMixer(in_channels=3, grid_freq=240, grid_time=4, patch_size=(12, 1))
    vit_compat = CEViT(in_channels=3, grid_freq=240, grid_time=4, patch_size=(10, 2))
    x_compat = torch.randn(2, 3, 240, 4)
    assert mixer_compat(x_compat).shape == (2, 2, 240, 4)
    assert vit_compat(x_compat).shape == (2, 2, 240, 4)


def test_fair_144re_raw_ls_tdl_models_params_flops_and_no_interp() -> None:
    """Verify 7-model 144-RE raw LS config, exact param counts, 576-RE forward, FLOPs, and profiler."""
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    models_cfg = cfg["models"]
    assert len(models_cfg) == 7
    run_names = [m["run_name"] for m in models_cfg]
    assert set(run_names) == set(_EXPECTED_PARAM_COUNTS.keys())
    assert all("ExplicitCropMLP" not in str(m.get("model_family", "")) for m in models_cfg)
    assert all(m.get("out_mode") != "out_243_crop" for m in models_cfg)

    preproc = compute_one_layer_preproc_flops(
        pilot_mode="dmrs_only",
        input_mode="flat_pilots_pci",
        norm_mode="rms_only",
    )
    assert preproc["freq_linear_interp"] == 0
    assert preproc["total_flops"] == 1730

    x_flat = torch.randn(2, 292, dtype=torch.float32)
    pci_b = torch.tensor([0, 3], dtype=torch.long)

    for model_cfg in models_cfg:
        run_name = model_cfg["run_name"]
        model = _build_model_from_cfg(model_cfg)
        model.eval()

        assert count_parameters(model) == _EXPECTED_PARAM_COUNTS[run_name]

        xb = _reshape_input_for_model(x_flat, model_cfg)
        with torch.no_grad():
            out_576 = _model_forward_576(model, xb, pci_b, model_cfg)

        assert out_576.shape == (2, 2, 576, 1)
        assert torch.isfinite(out_576).all()

        prof = profile_model_entry(model_cfg, device=torch.device("cpu"), fast_smoke=True)
        assert prof["params"] == _EXPECTED_PARAM_COUNTS[run_name]
        assert prof["preproc_flops"] == 1730
        assert prof["nn_total_flops"] > 0
        assert prof["total_flops"] == prof["nn_total_flops"] + 1730
