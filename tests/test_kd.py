"""Unit tests for Knowledge Distillation (KD) students, losses, CE-ViT feature hook, and factory."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.features.pilots import get_pilot_indices
from src.models.ce_vit import CEViT
from src.models.factory import SUPPORTED_MODELS, build_model, count_parameters
from src.models.kd_loss import CombinedKDLoss, FeatureKDLoss, ResponseKDLoss
from src.models.kd_students import (
    CompactYeDNNStudent,
    FlatResMLPStudent,
    PatchMixerDNNStudent,
)

TEACHER_CKPT_PATH = Path("results/run_02/dmrs398_single_interp3/ce_vit/best.pt")
# PCIs covering all four 3GPP PBCH DM-RS frequency shifts v = PCI mod 4 in {0, 1, 2, 3}
PCIS_ALL_V_SHIFTS = (0, 1, 2, 3)


def _make_realistic_batch(
    pilot_mode: str,
    pcis: tuple[int, ...] = PCIS_ALL_V_SHIFTS,
    seed: int = 123,
) -> torch.Tensor:
    """Build a realistic ``[B, 3, 240, 4]`` input batch with 3GPP pilot masks."""
    gen = torch.Generator().manual_seed(seed)
    bsz = len(pcis)
    x = torch.randn(bsz, 3, 240, 4, generator=gen, dtype=torch.float32)
    x[:, 2].zero_()
    for b, pci in enumerate(pcis):
        k, l = get_pilot_indices(pci, pilot_mode=pilot_mode)
        x[b, 2, k, l] = 1.0
    return x


def test_ce_vit_forward_with_features_matches_forward() -> None:
    """Verify CEViT.forward_with_features matches forward() bit-identically and returns [B, 48, 128] tokens."""
    torch.manual_seed(7)
    teacher = CEViT(in_channels=3)
    teacher.eval()

    x = _make_realistic_batch("dmrs_pss_sss")
    with torch.no_grad():
        h_fwd = teacher(x)
        h_hook, tokens = teacher.forward_with_features(x)

    assert h_hook.shape == (4, 2, 240, 4)
    assert tokens.shape == (4, 48, 128)
    assert torch.equal(h_fwd, h_hook)
    assert torch.isfinite(tokens).all()


def test_ce_vit_loads_existing_teacher_checkpoint() -> None:
    """Verify existing CE-ViT checkpoint loads with zero state_dict changes."""
    if not TEACHER_CKPT_PATH.is_file():
        pytest.skip(f"Teacher checkpoint not found at {TEACHER_CKPT_PATH}")

    ckpt = torch.load(TEACHER_CKPT_PATH, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    else:
        state_dict = ckpt

    teacher = CEViT(in_channels=3)
    incompatible = teacher.load_state_dict(state_dict, strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    assert count_parameters(teacher) == 151_592

    teacher.eval()
    x = _make_realistic_batch("dmrs_pss_sss")
    with torch.no_grad():
        h_fwd = teacher(x)
        h_hook, tokens = teacher.forward_with_features(x)

    assert torch.equal(h_fwd, h_hook)
    assert tokens.shape == (4, 48, 128)
    assert torch.isfinite(h_hook).all()
    assert torch.isfinite(tokens).all()


@pytest.mark.parametrize(
    "pilot_mode,num_pilots",
    [("dmrs_pss_sss", 398), ("dmrs_only", 144)],
)
@pytest.mark.parametrize(
    "student_name",
    ["flat_resmlp", "patch_mixer", "compact_yednn"],
)
def test_student_models_forward_backward_both_pilot_modes(
    student_name: str,
    pilot_mode: str,
    num_pilots: int,
) -> None:
    """Verify all 3 Students on realistic 398-RE and 144-RE masks across v in {0, 1, 2, 3}."""
    torch.manual_seed(42)
    kwargs = {"num_pilots": num_pilots} if student_name == "flat_resmlp" else {}
    model = build_model(student_name, in_channels=3, **kwargs)
    n_params = count_parameters(model)
    print(f"\n[{student_name}] pilot_mode={pilot_mode} ({num_pilots} RE) -> params={n_params:,}")
    assert n_params > 0

    x = _make_realistic_batch(pilot_mode, pcis=PCIS_ALL_V_SHIFTS)
    target = torch.randn(4, 2, 240, 4, dtype=torch.float32)

    if student_name == "patch_mixer":
        pred, feat_proj = model.forward_with_features(x)
        loss = torch.nn.functional.mse_loss(pred, target) + 0.1 * feat_proj.pow(2).mean()
    else:
        pred = model(x)
        loss = torch.nn.functional.mse_loss(pred, target)

    assert pred.shape == (4, 2, 240, 4)
    assert pred.dtype == torch.float32
    assert torch.isfinite(pred).all()

    model.zero_grad()
    loss.backward()

    total_grad_norm = 0.0
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
            total_grad_norm += param.grad.abs().sum().item()
    assert total_grad_norm > 0.0


def test_student_parameter_counts_vs_teacher() -> None:
    """Verify and report parameter counts of all 3 Students vs CE-ViT Teacher."""
    teacher = build_model("ce_vit", in_channels=3)
    patch_mixer = build_model("patch_mixer", in_channels=3)
    flat_398 = build_model("flat_resmlp", in_channels=3, num_pilots=398)
    flat_144 = build_model("flat_resmlp", in_channels=3, num_pilots=144)
    compact_ye = build_model("compact_yednn", in_channels=3)

    p_teacher = count_parameters(teacher)
    p_mixer = count_parameters(patch_mixer)
    p_flat_398 = count_parameters(flat_398)
    p_flat_144 = count_parameters(flat_144)
    p_compact_ye = count_parameters(compact_ye)

    print(
        f"\nParameter Counts:\n"
        f"  CE-ViT Teacher:            {p_teacher:>10,}\n"
        f"  PatchMixerDNNStudent:      {p_mixer:>10,}\n"
        f"  FlatResMLPStudent (398RE): {p_flat_398:>10,}\n"
        f"  FlatResMLPStudent (144RE): {p_flat_144:>10,}\n"
        f"  CompactYeDNNStudent:       {p_compact_ye:>10,}"
    )

    assert p_teacher == 151_592
    assert p_mixer < p_teacher


@pytest.mark.parametrize(
    "pilot_mode,num_pilots",
    [("dmrs_pss_sss", 398), ("dmrs_only", 144)],
)
def test_flat_resmlp_ignores_non_pilot_res_and_supports_flat_2d(
    pilot_mode: str,
    num_pilots: int,
) -> None:
    """Verify FlatResMLPStudent ignores non-pilot RE values and supports direct 2D flat input."""
    torch.manual_seed(99)
    model = FlatResMLPStudent(in_channels=3, num_pilots=num_pilots)
    model.eval()

    x = _make_realistic_batch(pilot_mode, pcis=PCIS_ALL_V_SHIFTS)
    x_perturbed = x.clone()
    non_pilot_mask = x[:, 2] <= 0.5
    # Aggressively corrupt all non-pilot Re and Im entries
    x_perturbed[:, 0][non_pilot_mask] = 999.0
    x_perturbed[:, 1][non_pilot_mask] = -999.0

    with torch.no_grad():
        out_orig = model(x)
        out_pert = model(x_perturbed)

    assert torch.equal(out_orig, out_pert)

    # Also verify direct flat 2D input [B, 2 * num_pilots]
    x_flat = torch.randn(4, 2 * num_pilots, dtype=torch.float32)
    with torch.no_grad():
        out_flat = model(x_flat)
    assert out_flat.shape == (4, 2, 240, 4)
    assert torch.isfinite(out_flat).all()


def test_patch_mixer_features_match_ce_vit_token_shape() -> None:
    """Verify PatchMixerDNNStudent.forward_with_features returns [B, 48, 128] matching CEViT."""
    torch.manual_seed(5)
    teacher = CEViT(in_channels=3)
    student = PatchMixerDNNStudent(in_channels=3)
    teacher.eval()
    student.eval()

    x = _make_realistic_batch("dmrs_pss_sss")
    with torch.no_grad():
        h_t, f_t = teacher.forward_with_features(x)
        h_s, f_s_proj = student.forward_with_features(x)
        h_s_fwd = student(x)

    assert h_s.shape == h_t.shape == (4, 2, 240, 4)
    assert f_s_proj.shape == f_t.shape == (4, 48, 128)
    assert torch.equal(h_s, h_s_fwd)


def test_kd_losses_exact_values_and_teacher_detach() -> None:
    """Verify exact numerical values of ResponseKDLoss, FeatureKDLoss, CombinedKDLoss and Teacher detach."""
    h_s = torch.ones(2, 2, 240, 4, requires_grad=True)
    h_true = torch.zeros(2, 2, 240, 4)
    # MSE(h_s, h_true) = 1.0
    h_t = torch.full((2, 2, 240, 4), 3.0, requires_grad=True)
    # MSE(h_s, h_t) = (1 - 3)^2 = 4.0

    # 1. ResponseKDLoss with alpha = 0.25 -> 0.75 * 1.0 + 0.25 * 4.0 = 1.75
    resp_loss_fn = ResponseKDLoss(alpha=0.25)
    loss_resp_total, metrics_resp = resp_loss_fn(h_s, h_true, h_t)
    assert torch.isclose(loss_resp_total, torch.tensor(1.75))
    assert metrics_resp["loss_gt"] == pytest.approx(1.0)
    assert metrics_resp["loss_resp"] == pytest.approx(4.0)
    assert metrics_resp["loss_total"] == pytest.approx(1.75)

    loss_resp_total.backward()
    assert h_s.grad is not None and h_s.grad.abs().sum().item() > 0.0
    assert h_t.grad is None, "Teacher h_t must be detached (no gradient flow)"

    # 2. ResponseKDLoss with alpha = 0.0 or h_t = None -> pure supervised MSE
    h_s.grad = None
    loss_gt_only, metrics_gt = ResponseKDLoss(alpha=0.0)(h_s, h_true, h_t)
    assert torch.isclose(loss_gt_only, torch.tensor(1.0))
    assert metrics_gt["loss_resp"] == 0.0

    loss_no_teacher, metrics_no_t = ResponseKDLoss(alpha=0.5)(h_s, h_true, None)
    assert torch.isclose(loss_no_teacher, torch.tensor(1.0))
    assert metrics_no_t["loss_resp"] == 0.0

    # 3. FeatureKDLoss -> MSE(f_s_proj, f_t) = (2 - 5)^2 = 9.0
    f_s_proj = torch.full((2, 48, 128), 2.0, requires_grad=True)
    f_t = torch.full((2, 48, 128), 5.0, requires_grad=True)
    feat_loss_fn = FeatureKDLoss()
    loss_feat = feat_loss_fn(f_s_proj, f_t)
    assert torch.isclose(loss_feat, torch.tensor(9.0))

    loss_feat.backward()
    assert f_s_proj.grad is not None and f_s_proj.grad.abs().sum().item() > 0.0
    assert f_t.grad is None, "Teacher f_t must be detached (no gradient flow)"

    # 4. CombinedKDLoss(alpha=0.25, beta=0.5) -> 1.75 + 0.5 * 9.0 = 6.25
    h_s.grad = None
    f_s_proj.grad = None
    comb_loss_fn = CombinedKDLoss(alpha=0.25, beta=0.5)
    loss_comb, metrics_comb = comb_loss_fn(h_s, h_true, h_t, f_s_proj, f_t)
    assert torch.isclose(loss_comb, torch.tensor(6.25))
    assert metrics_comb["loss_gt"] == pytest.approx(1.0)
    assert metrics_comb["loss_resp"] == pytest.approx(4.0)
    assert metrics_comb["loss_feat"] == pytest.approx(9.0)
    assert metrics_comb["loss_total"] == pytest.approx(6.25)

    loss_comb.backward()
    assert h_s.grad is not None and f_s_proj.grad is not None
    assert h_t.grad is None and f_t.grad is None

    # 5. Validation errors
    with pytest.raises(ValueError, match="alpha"):
        ResponseKDLoss(alpha=-0.1)
    with pytest.raises(ValueError, match="alpha"):
        ResponseKDLoss(alpha=1.1)
    with pytest.raises(ValueError, match="beta"):
        CombinedKDLoss(alpha=0.5, beta=-0.1)
    with pytest.raises(ValueError, match="Feature shape mismatch"):
        FeatureKDLoss()(torch.zeros(2, 48, 64), torch.zeros(2, 48, 128))


def test_factory_registers_all_kd_students() -> None:
    """Verify build_model and SUPPORTED_MODELS include all 3 KD Student models."""
    for name in ("flat_resmlp", "patch_mixer", "compact_yednn"):
        assert name in SUPPORTED_MODELS

    assert isinstance(build_model("flat_resmlp", in_channels=3), FlatResMLPStudent)
    assert isinstance(build_model("patch_mixer", in_channels=3), PatchMixerDNNStudent)
    assert isinstance(build_model("compact_yednn", in_channels=3), CompactYeDNNStudent)
