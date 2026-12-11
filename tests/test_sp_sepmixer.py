"""Unit and integration tests for Stage B ConvSepSSBNet / SPSepMixer and Stage A."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baselines.complexity import estimate_sp_frontend_flops
from src.eval.metrics import profile_model_complexity
from src.features.pilots import extract_pbch_576_from_grid
from src.features.sp_frontend import (
    STAGE_A_TOTAL_FLOPS,
    SPFrontendConfig,
    apply_sp_inverse_phase_torch,
    apply_sp_zscore,
    compute_sp_zscore_stats,
    extract_sp_frontend_sample,
)
from src.models.factory import SUPPORTED_MODELS, build_model, count_parameters
from src.models.sp_sepmixer import ConvSepSSBBlock, ConvSepSSBNet, SPSepMixer

BASELINE_MLP_MIXER_PARAMS = 49_096
BASELINE_MLP_MIXER_E2E_FLOPS = 5_016_960


@pytest.mark.parametrize(
    ("variant", "d_model", "expected_params", "expected_macs", "expected_nn_flops"),
    [
        ("Tiny", 32, 17_752, 602_176, 1_204_352),
        ("Base", 40, 25_044, 875_904, 1_751_808),
        ("Plus", 48, 33_488, 1_198_912, 2_397_824),
    ],
)
def test_sp_sepmixer_exact_params_flops_and_no_conv1d(
    variant: str,
    d_model: int,
    expected_params: int,
    expected_macs: int,
    expected_nn_flops: int,
) -> None:
    """Verify exact parameter counts, profile_model_complexity FLOPs, and zero nn.Conv1d."""
    stage_a_info = estimate_sp_frontend_flops()
    assert stage_a_info["total_flops"] == STAGE_A_TOTAL_FLOPS == 49_375

    model = ConvSepSSBNet(
        in_channels=5,
        d_model=d_model,
        num_layers=2,
        mlp_ratio=2.0,
        se_reduction=4,
        use_sp_film=True,
        sp_dim=4,
        sp_hidden=16,
        gap_mode="zero_gap",
        se_bias=True,
        residual_skip=True,
    )
    assert SPSepMixer is ConvSepSSBNet
    assert not any(isinstance(m, nn.Conv1d) for m in model.modules()), (
        f"{variant} must not contain nn.Conv1d for profile_model_complexity compatibility"
    )

    n_params = count_parameters(model)
    assert n_params == expected_params
    assert n_params < BASELINE_MLP_MIXER_PARAMS

    prof = profile_model_complexity(
        model,
        input_shape=(1, 5, 576, 1),
        device="cpu",
        warmup=1,
        runs=2,
        forward_kwargs={"z_sp": torch.zeros(1, 4, dtype=torch.float32)},
    )
    assert prof["params"] == expected_params
    assert prof["macs"] == expected_macs
    assert prof["flops"] == expected_nn_flops
    assert prof["attn_macs"] == 0
    assert prof["attn_flops"] == 0

    e2e_flops = int(prof["flops"]) + int(stage_a_info["total_flops"])
    assert e2e_flops < BASELINE_MLP_MIXER_E2E_FLOPS


def test_conv_sep_ssb_block_gap_mask_and_modes() -> None:
    """Verify gap_mask buffer shape/values and zero_gap vs bridge_gap spatial behavior."""
    torch.manual_seed(42)
    block_zero = ConvSepSSBBlock(d_model=40, gap_mode="zero_gap")
    block_bridge = ConvSepSSBBlock(d_model=40, gap_mode="bridge_gap")
    block_bridge.load_state_dict(block_zero.state_dict())

    assert block_zero.gap_mask.shape == (1, 1, 20, 3)
    assert float(block_zero.gap_mask.sum().item()) == 48.0
    assert torch.all(block_zero.gap_mask[:, :, 4:16, 1] == 0.0)
    assert "gap_mask" not in dict(block_zero.named_parameters())

    dil_inputs: list[torch.Tensor] = []
    hook = block_zero.dwconv_dil.register_forward_hook(
        lambda _mod, inp, _out: dil_inputs.append(inp[0].detach().clone())
    )
    x = torch.randn(2, 48, 40, dtype=torch.float32)
    out_zero = block_zero(x)
    hook.remove()

    assert len(dil_inputs) == 1
    assert torch.all(dil_inputs[0][:, :, 4:16, 1] == 0.0)

    out_bridge = block_bridge(x)
    assert out_zero.shape == (2, 48, 40)
    assert out_bridge.shape == (2, 48, 40)
    assert not torch.allclose(out_zero, out_bridge)


def test_sp_film_zero_init_identity_and_full_gradient_flow() -> None:
    """Verify FiLM starts at exact identity and all parameters receive non-zero grads during training."""
    torch.manual_seed(42)
    model = ConvSepSSBNet()
    assert model.sp_mlp is not None
    assert torch.all(model.sp_mlp[-1].weight == 0.0)
    assert torch.all(model.sp_mlp[-1].bias == 0.0)

    x_sp = torch.randn(4, 5, 576, 1, dtype=torch.float32)
    z1 = torch.zeros(4, 4, dtype=torch.float32)
    z2 = torch.tensor([[2.0, -1.5, 0.8, 1.2]] * 4, dtype=torch.float32)
    target = torch.randn(4, 2, 576, 1, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x_sp, z1), model(x_sp, z2))

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    # Step 0: sp_mlp[-1] gets non-zero grad, breaking zero-init symmetry.
    opt.zero_grad()
    loss0 = F.mse_loss(model(x_sp, z2), target)
    loss0.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
    opt.step()

    # Step 1: now sp_mlp[-1] is non-zero, so every trainable param receives non-zero grad
    # and FiLM actively modulates output with respect to z_sp.
    opt.zero_grad()
    loss1 = F.mse_loss(model(x_sp, z2), target)
    loss1.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on step 1 for {name}"

    model.eval()
    with torch.no_grad():
        assert not torch.allclose(model(x_sp, z1), model(x_sp, z2))


@pytest.mark.parametrize(
    ("case_name", "kwargs", "expected_params", "use_z"),
    [
        ("A0", {"in_channels": 2, "use_sp_film": False}, 20_804, False),
        ("A2", {"in_channels": 5, "use_sp_film": False}, 22_244, False),
        ("A3_bridge", {"in_channels": 5, "gap_mode": "bridge_gap"}, 25_044, True),
        ("se_bias_false", {"in_channels": 5, "se_bias": False}, 24_944, True),
        ("no_residual_skip", {"in_channels": 5, "residual_skip": False}, 25_044, True),
    ],
)
def test_ablation_configs_forward_and_backward(
    case_name: str,
    kwargs: dict[str, object],
    expected_params: int,
    use_z: bool,
) -> None:
    """Verify A0, A2, A3, se_bias=False, and residual_skip=False forward/backward."""
    torch.manual_seed(42)
    model = ConvSepSSBNet(**kwargs)  # type: ignore[arg-type]
    assert count_parameters(model) == expected_params

    # Pre-perturb sp_mlp[-1] slightly when FiLM is active so sp_mlp[0] also receives non-zero grad.
    if use_z and model.sp_mlp is not None:
        with torch.no_grad():
            model.sp_mlp[-1].weight.fill_(1e-2)

    in_ch = int(kwargs.get("in_channels", 5))  # type: ignore[arg-type]
    x_sp = torch.randn(3, in_ch, 576, 1, dtype=torch.float32)
    z_sp = torch.randn(3, 4, dtype=torch.float32) if use_z else None
    target = torch.randn(3, 2, 576, 1, dtype=torch.float32)

    out = model(x_sp, z_sp)
    assert out.shape == (3, 2, 576, 1), case_name
    assert torch.isfinite(out).all()

    loss = F.mse_loss(out, target)
    model.zero_grad()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"[{case_name}] Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"[{case_name}] Non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"[{case_name}] Zero grad for {name}"


def test_factory_integration_and_validation() -> None:
    """Verify factory registration and input/config validation errors."""
    assert "sp_sepmixer" in SUPPORTED_MODELS
    assert "conv_sep_ssb" in SUPPORTED_MODELS

    m1 = build_model("sp_sepmixer")
    m2 = build_model("conv_sep_ssb")
    assert isinstance(m1, ConvSepSSBNet)
    assert isinstance(m2, SPSepMixer)
    assert count_parameters(m1) == 25_044
    assert count_parameters(m2) == 25_044

    m_a0 = build_model("sp_sepmixer", in_channels=2, use_sp_film=False)
    assert m_a0(torch.randn(2, 2, 576, 1)).shape == (2, 2, 576, 1)

    with pytest.raises(ValueError, match="gap_mode"):
        ConvSepSSBBlock(d_model=40, gap_mode="invalid")
    with pytest.raises(ValueError, match="d_model"):
        ConvSepSSBBlock(d_model=0)
    with pytest.raises(ValueError, match="se_reduction"):
        ConvSepSSBBlock(d_model=40, se_reduction=0)
    with pytest.raises(ValueError, match="residual_skip"):
        ConvSepSSBNet(in_channels=1, residual_skip=True)

    with pytest.raises(ValueError, match="z_sp"):
        m1(torch.randn(2, 5, 576, 1), None)
    with pytest.raises(ValueError, match="Expected x_sp shape"):
        m1(torch.randn(2, 3, 576, 1), torch.zeros(2, 4))
    with pytest.raises(ValueError, match="Expected z_sp shape"):
        m1(torch.randn(2, 5, 576, 1), torch.zeros(2, 3))


@pytest.mark.parametrize("v_shift", [0, 1, 2, 3])
def test_stage_a_and_b_gain_invariance_and_non_pbch_independence(v_shift: int) -> None:
    """Verify 25x RX gain invariance and strict non-PBCH 32 RB independence end-to-end."""
    rng = np.random.default_rng(42 + v_shift)
    pci = 100 + v_shift
    ssb_index = v_shift % 8

    rx_grid = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(
        np.complex128
    )
    h_true = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(
        np.complex128
    )

    cfg = SPFrontendConfig()
    sp_1x = extract_sp_frontend_sample(rx_grid, pci=pci, ssb_index=ssb_index, cfg=cfg)
    sp_25x = extract_sp_frontend_sample(25.0 * rx_grid, pci=pci, ssb_index=ssb_index, cfg=cfg)

    assert np.isclose(sp_25x["scale"], 25.0 * sp_1x["scale"], rtol=1e-12)
    assert np.allclose(sp_25x["x_sp"], sp_1x["x_sp"], atol=1e-5, rtol=1e-5)
    assert np.allclose(sp_25x["z_sp"], sp_1x["z_sp"], atol=1e-5, rtol=1e-5)
    assert np.allclose(sp_25x["p_576_ri"], sp_1x["p_576_ri"], atol=1e-6, rtol=1e-6)

    torch.manual_seed(42)
    model = build_model("sp_sepmixer")
    model.eval()
    with torch.no_grad():
        h_a_1x = model(
            torch.from_numpy(sp_1x["x_sp"]).unsqueeze(0),
            torch.from_numpy(sp_1x["z_sp"]).unsqueeze(0),
        )
        h_a_25x = model(
            torch.from_numpy(sp_25x["x_sp"]).unsqueeze(0),
            torch.from_numpy(sp_25x["z_sp"]).unsqueeze(0),
        )
        h_norm_1x = apply_sp_inverse_phase_torch(
            h_a_1x, torch.from_numpy(sp_1x["p_576_ri"])
        )
        h_norm_25x = apply_sp_inverse_phase_torch(
            h_a_25x, torch.from_numpy(sp_25x["p_576_ri"])
        )
    assert torch.allclose(h_norm_1x, h_norm_25x, atol=1e-5, rtol=1e-5)

    # Strict 0.0 change under massive perturbation of all 32 non-PBCH RBs (l=0 PSS & l=2 SSS/guard)
    rx_pert = rx_grid.copy()
    rx_pert[:, 0] += 1e4 * (1.0 - 1j)
    rx_pert[48:192, 2] -= 1e4 * (1.0 + 2j)
    sp_pert = extract_sp_frontend_sample(rx_pert, pci=pci, ssb_index=ssb_index, cfg=cfg)

    assert sp_pert["scale"] == sp_1x["scale"]
    assert np.array_equal(sp_pert["x_sp"], sp_1x["x_sp"])
    assert np.array_equal(sp_pert["z_sp"], sp_1x["z_sp"])
    assert np.array_equal(sp_pert["p_576"], sp_1x["p_576"])
    assert np.array_equal(sp_pert["p_576_ri"], sp_1x["p_576_ri"])

    with torch.no_grad():
        h_a_pert = model(
            torch.from_numpy(sp_pert["x_sp"]).unsqueeze(0),
            torch.from_numpy(sp_pert["z_sp"]).unsqueeze(0),
        )
        h_norm_pert = apply_sp_inverse_phase_torch(
            h_a_pert, torch.from_numpy(sp_pert["p_576_ri"])
        )
    assert torch.equal(h_a_pert, h_a_1x)
    assert torch.equal(h_norm_pert, h_norm_1x)

    # Verify target extraction helper compatibility
    y_576 = extract_pbch_576_from_grid(h_true) / sp_1x["scale"]
    assert y_576.shape == (576,)


def test_stage_a_unitary_inverse_phase_mse_equivalence_and_zscore_e2e() -> None:
    """Verify exact ||apply_sp_inverse_phase_torch(h_a, p) - y_norm||^2 == ||h_a - y_a||^2."""
    torch.manual_seed(42)
    bsz = 4
    h_a = torch.randn(bsz, 2, 576, 1, dtype=torch.float32)
    y_a = torch.randn(bsz, 2, 576, 1, dtype=torch.float32)
    angles = torch.rand(bsz, 1, 576, 1, dtype=torch.float32) * (2.0 * np.pi)
    p_576_ri = torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)

    h_norm = apply_sp_inverse_phase_torch(h_a, p_576_ri)
    y_norm = apply_sp_inverse_phase_torch(y_a, p_576_ri)

    mse_norm = F.mse_loss(h_norm, y_norm)
    mse_aligned = F.mse_loss(h_a, y_a)
    assert torch.isclose(mse_norm, mse_aligned, atol=1e-6, rtol=1e-6)

    # End-to-end Stage A z-score + Stage B + inverse phase backward check
    rng = np.random.default_rng(42)
    x_list = []
    z_list = []
    p_list = []
    y_list = []
    for idx in range(bsz):
        rx = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(
            np.complex128
        )
        ht = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(
            np.complex128
        )
        sp = extract_sp_frontend_sample(rx, pci=idx, ssb_index=idx % 8)
        y_576 = extract_pbch_576_from_grid(ht) / sp["scale"]
        y_ri = np.stack([y_576.real, y_576.imag], axis=0)[:, :, None].astype(np.float32)
        x_list.append(sp["x_sp"])
        z_list.append(sp["z_sp"])
        p_list.append(sp["p_576_ri"])
        y_list.append(y_ri)

    z_arr = np.stack(z_list, axis=0)
    mean, std = compute_sp_zscore_stats(z_arr)
    z_tilde = apply_sp_zscore(z_arr, mean, std)

    model = build_model("sp_sepmixer")
    x_t = torch.from_numpy(np.stack(x_list, axis=0))
    z_t = torch.from_numpy(z_tilde)
    p_t = torch.from_numpy(np.stack(p_list, axis=0))
    y_t = torch.from_numpy(np.stack(y_list, axis=0))

    h_aligned = model(x_t, z_t)
    h_hat_norm = apply_sp_inverse_phase_torch(h_aligned, p_t)
    loss = F.mse_loss(h_hat_norm, y_t)
    loss.backward()
    assert torch.isfinite(loss)
    assert sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None) > 0.0


@pytest.mark.parametrize(
    ("variant", "d_model", "num_layers", "expected_params", "expected_nn_flops"),
    [
        ("v2-L1", 48, 1, 22_452, 1_541_504),
        ("v2-L2", 40, 2, 29_060, 1_999_104),
        ("v2-L1-Wide", 64, 1, 33_704, 2_449_024),
    ],
)
def test_sp_sepmixer_v2_exact_params_flops_and_no_conv1d(
    variant: str,
    d_model: int,
    num_layers: int,
    expected_params: int,
    expected_nn_flops: int,
) -> None:
    """Verify exact SP-SepMixer v2 parameter counts, NN FLOPs, E2E FLOPs, and zero nn.Conv1d."""
    stage_a_info = estimate_sp_frontend_flops()
    assert stage_a_info["total_flops"] == STAGE_A_TOTAL_FLOPS == 49_375

    model = ConvSepSSBNet(
        in_channels=5,
        d_model=d_model,
        num_layers=num_layers,
        mlp_ratio=2.0,
        se_reduction=4,
        use_sp_film=True,
        sp_dim=4,
        sp_hidden=16,
        gap_mode="bridge_gap",
        se_bias=True,
        residual_skip=True,
        global_token_rank=16,
        use_shrink_gate=True,
    )
    assert not any(isinstance(m, nn.Conv1d) for m in model.modules()), (
        f"{variant} must not contain nn.Conv1d for profile_model_complexity compatibility"
    )

    n_params = count_parameters(model)
    assert n_params == expected_params
    assert n_params < BASELINE_MLP_MIXER_PARAMS

    prof = profile_model_complexity(
        model,
        input_shape=(1, 5, 576, 1),
        device="cpu",
        warmup=1,
        runs=2,
        forward_kwargs={"z_sp": torch.zeros(1, 4, dtype=torch.float32)},
    )
    assert prof["params"] == expected_params
    assert prof["flops"] == expected_nn_flops
    assert prof["macs"] * 2 == expected_nn_flops
    assert prof["attn_macs"] == 0
    assert prof["attn_flops"] == 0

    e2e_flops = int(prof["flops"]) + int(stage_a_info["total_flops"])
    assert e2e_flops < 5_017_000
    assert e2e_flops < BASELINE_MLP_MIXER_E2E_FLOPS


def test_sp_sepmixer_v2_shrink_gate_init_phase_and_gradients() -> None:
    """Verify shrink gate init (sigmoid(1.5)), I/Q phase preservation, validation, and grads."""
    torch.manual_seed(42)
    with pytest.raises(ValueError, match="global_token_rank"):
        ConvSepSSBBlock(d_model=40, global_token_rank=-1)
    with pytest.raises(ValueError, match="global_token_rank"):
        ConvSepSSBNet(global_token_rank=-1)
    with pytest.raises(ValueError, match="use_sp_film=True"):
        ConvSepSSBNet(use_sp_film=False, use_shrink_gate=True)
    with pytest.raises(ValueError, match="residual_skip=True"):
        ConvSepSSBNet(residual_skip=False, use_shrink_gate=True)

    model = ConvSepSSBNet(
        in_channels=5,
        d_model=40,
        num_layers=2,
        gap_mode="bridge_gap",
        global_token_rank=16,
        use_shrink_gate=True,
    )
    assert model.shrink_gate_head is not None
    assert torch.all(model.shrink_gate_head.weight == 0.0)
    assert torch.allclose(model.shrink_gate_head.bias, torch.full((48,), 1.5))
    for blk in model.blocks:
        assert blk.global_token_mlp is not None

    x_sp = torch.randn(3, 5, 576, 1, dtype=torch.float32)
    z_sp = torch.randn(3, 4, dtype=torch.float32)
    target = torch.randn(3, 2, 576, 1, dtype=torch.float32)

    # Zero output_proj temporarily to isolate g_576 * x_sp[:, 0:2] and verify exact
    # sigmoid(1.5) scaling and identical real I/Q scaling (phase preservation).
    saved_out_w = model.output_proj.weight.detach().clone()
    saved_out_b = model.output_proj.bias.detach().clone()
    with torch.no_grad():
        model.output_proj.weight.zero_()
        model.output_proj.bias.zero_()
        out_init = model(x_sp, z_sp)
        expected_gate = float(torch.sigmoid(torch.tensor(1.5)).item())
        assert torch.allclose(out_init, expected_gate * x_sp[:, 0:2], atol=1e-6, rtol=1e-6)

        # Even with non-zero shrink_gate_head weights, I and Q share the exact per-RB scalar gate,
        # preserving complex phase of H_DFT (out[:, 1] / out[:, 0] == x_sp[:, 1] / x_sp[:, 0]).
        model.shrink_gate_head.weight.normal_(std=0.25)
        out_nonuniform = model(x_sp, z_sp)
        ratio_i = out_nonuniform[:, 0] / x_sp[:, 0]
        ratio_q = out_nonuniform[:, 1] / x_sp[:, 1]
        assert torch.allclose(ratio_i, ratio_q, atol=1e-5, rtol=1e-5)
        # Constant within each 12-subcarrier RB
        ratio_rb = ratio_i.view(3, 48, 12)
        assert torch.allclose(ratio_rb, ratio_rb[:, :, :1].expand_as(ratio_rb), atol=1e-6)

        # Restore initial weights/biases for gradient check
        model.output_proj.weight.copy_(saved_out_w)
        model.output_proj.bias.copy_(saved_out_b)
        model.shrink_gate_head.weight.zero_()
        model.shrink_gate_head.bias.fill_(1.5)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    # Step 0 breaks zero-init on sp_mlp[-1] and shrink_gate_head.weight
    opt.zero_grad()
    F.mse_loss(model(x_sp, z_sp), target).backward()
    for blk_idx, blk in enumerate(model.blocks):
        assert blk.global_token_mlp is not None
        for p_idx, p in enumerate(blk.global_token_mlp.parameters()):
            assert p.grad is not None
            assert p.grad.abs().sum().item() > 0.0, (
                f"Zero grad on step 0 for block {blk_idx} global_token_mlp[{p_idx}]"
            )
    assert model.shrink_gate_head.weight.grad is not None
    assert model.shrink_gate_head.bias.grad is not None
    assert model.shrink_gate_head.weight.grad.abs().sum().item() > 0.0
    assert model.shrink_gate_head.bias.grad.abs().sum().item() > 0.0
    opt.step()

    # Step 1: all parameters (including sp_mlp[0], global_token_mlp, shrink_gate_head) have >0 grad
    opt.zero_grad()
    F.mse_loss(model(x_sp, z_sp), target).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on step 1 for {name}"


@pytest.mark.parametrize("v_shift", [0, 1, 2, 3])
def test_sp_sepmixer_v2_gain_invariance_and_non_pbch_independence(v_shift: int) -> None:
    """Verify 25x RX gain invariance and non-PBCH 32 RB independence for SP-SepMixer v2."""
    rng = np.random.default_rng(142 + v_shift)
    pci = 200 + v_shift
    ssb_index = v_shift % 8

    rx_grid = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))).astype(
        np.complex128
    )
    cfg = SPFrontendConfig()
    sp_1x = extract_sp_frontend_sample(rx_grid, pci=pci, ssb_index=ssb_index, cfg=cfg)
    sp_25x = extract_sp_frontend_sample(25.0 * rx_grid, pci=pci, ssb_index=ssb_index, cfg=cfg)

    torch.manual_seed(42)
    model = build_model(
        "sp_sepmixer",
        d_model=40,
        num_layers=2,
        gap_mode="bridge_gap",
        global_token_rank=16,
        use_shrink_gate=True,
    )
    assert model.shrink_gate_head is not None
    with torch.no_grad():
        model.shrink_gate_head.weight.normal_(std=0.05)
    model.eval()

    with torch.no_grad():
        h_a_1x = model(
            torch.from_numpy(sp_1x["x_sp"]).unsqueeze(0),
            torch.from_numpy(sp_1x["z_sp"]).unsqueeze(0),
        )
        h_a_25x = model(
            torch.from_numpy(sp_25x["x_sp"]).unsqueeze(0),
            torch.from_numpy(sp_25x["z_sp"]).unsqueeze(0),
        )
        h_norm_1x = apply_sp_inverse_phase_torch(
            h_a_1x, torch.from_numpy(sp_1x["p_576_ri"])
        )
        h_norm_25x = apply_sp_inverse_phase_torch(
            h_a_25x, torch.from_numpy(sp_25x["p_576_ri"])
        )
    assert torch.allclose(h_norm_1x, h_norm_25x, atol=1e-5, rtol=1e-5)

    rx_pert = rx_grid.copy()
    rx_pert[:, 0] += 1e4 * (1.0 - 1j)
    rx_pert[48:192, 2] -= 1e4 * (1.0 + 2j)
    sp_pert = extract_sp_frontend_sample(rx_pert, pci=pci, ssb_index=ssb_index, cfg=cfg)
    with torch.no_grad():
        h_a_pert = model(
            torch.from_numpy(sp_pert["x_sp"]).unsqueeze(0),
            torch.from_numpy(sp_pert["z_sp"]).unsqueeze(0),
        )
        h_norm_pert = apply_sp_inverse_phase_torch(
            h_a_pert, torch.from_numpy(sp_pert["p_576_ri"])
        )
    assert torch.equal(h_a_pert, h_a_1x)
    assert torch.equal(h_norm_pert, h_norm_1x)


def test_run12_v1_checkpoint_loads_cleanly_strict() -> None:
    """Verify existing run_12 v1 checkpoint loads into default ConvSepSSBNet with strict=True."""
    ckpt_path = Path("results/run_12_sp_sepmixer_144re/a3_sp_sepmixer_bridge/best.pt")
    if not ckpt_path.exists():
        pytest.skip(f"Checkpoint not present at {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ConvSepSSBNet(d_model=40, num_layers=2, gap_mode="bridge_gap")
    incompatible = model.load_state_dict(ckpt["model_state_dict"], strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
