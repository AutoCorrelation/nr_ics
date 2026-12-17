"""Unit tests for pilot_mode='dmrs_sss' (271 REs) in unified 1-layer feature builders."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.baselines.complexity import estimate_classical_flops
from src.features.pilots import (
    DMRS_SSS_NUM_PILOTS,
    VALID_ONE_LAYER_INPUT_MODES,
    VALID_ONE_LAYER_NORM_MODES,
    build_one_layer_input_features,
    compute_ls_grid,
    compute_one_layer_preproc_flops,
    interpolate_ls_grid,
    ls_interp_pci_flat_to_grid_6ch,
)
from src.features.preprocessing import apply_norm, estimate_norm_state
from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    build_ssb_grid,
    pss_indices,
)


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


_EXPECTED_DIMS: dict[str, int] = {
    "flat_pilots": 2 * DMRS_SSS_NUM_PILOTS,  # 542
    "flat_pilots_pci": 2 * DMRS_SSS_NUM_PILOTS + 4,  # 546
    "ls_interp": 2 * SSB_NUM_SUBCARRIERS * SSB_NUM_SYMBOLS,  # 1920
    "ls_interp_pci": 2 * SSB_NUM_SUBCARRIERS * SSB_NUM_SYMBOLS + 4,  # 1924
    "zf_mask_grid": 3 * SSB_NUM_SUBCARRIERS * SSB_NUM_SYMBOLS,  # 2880
}


@pytest.mark.parametrize("input_mode", VALID_ONE_LAYER_INPUT_MODES)
@pytest.mark.parametrize("norm_mode", VALID_ONE_LAYER_NORM_MODES)
def test_dmrs_sss_one_layer_shapes_and_metadata(
    input_mode: str, norm_mode: str
) -> None:
    """Verify dmrs_sss feature shapes, target shapes, and PCI mod 4 one-hot."""
    h_true = _make_smooth_channel(seed=11, scale=1.7)
    pci = 17  # 17 % 4 == 1
    ssb_index = 3
    rx_grid = build_ssb_grid(pci=pci, i_bar_ssb=ssb_index) * h_true

    feat = build_one_layer_input_features(
        rx_grid=rx_grid,
        pci=pci,
        ssb_index=ssb_index,
        h_true=h_true,
        pilot_mode="dmrs_sss",
        input_mode=input_mode,
        norm_mode=norm_mode,
    )

    x = feat["x"]
    assert isinstance(x, np.ndarray)
    assert x.dtype == np.float32
    assert x.shape == (_EXPECTED_DIMS[input_mode],)
    assert feat["in_features"] == _EXPECTED_DIMS[input_mode]

    y = feat["y"]
    assert isinstance(y, np.ndarray)
    assert y.shape == (2, 576, 1)
    assert feat["p_576_ri"].shape == (2, 576, 1)

    if input_mode in ("flat_pilots_pci", "ls_interp_pci"):
        expected_onehot = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_array_equal(x[-4:], expected_onehot)


def test_dmrs_sss_invalid_pilot_mode_raises() -> None:
    """Unsupported pilot_mode still raises ValueError."""
    h_true = _make_smooth_channel(seed=3)
    rx_grid = build_ssb_grid(pci=0, i_bar_ssb=0) * h_true
    with pytest.raises(ValueError, match="Unsupported pilot_mode"):
        build_one_layer_input_features(
            rx_grid=rx_grid,
            pci=0,
            ssb_index=0,
            pilot_mode="invalid_mode",
        )


@pytest.mark.parametrize("norm_mode", VALID_ONE_LAYER_NORM_MODES)
def test_dmrs_sss_ls_interp_pci_parity_and_6ch_reshape(norm_mode: str) -> None:
    """Verify ls_interp_pci matches interpolate_ls_grid(..., pilot_mode='dmrs_sss') and 6ch reshape."""
    h_true = _make_smooth_channel(seed=23, scale=2.5)
    for pci in (0, 1, 2, 3, 1007):
        ssb_index = pci % 8
        rx_grid = build_ssb_grid(pci=pci, i_bar_ssb=ssb_index) * h_true

        feat = build_one_layer_input_features(
            rx_grid=rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_true,
            pilot_mode="dmrs_sss",
            input_mode="ls_interp_pci",
            norm_mode=norm_mode,
        )
        x = feat["x"]
        assert x.shape == (1924,)

        h_ls_grid, _ = compute_ls_grid(
            rx_grid, pci=pci, ssb_index=ssb_index, pilot_mode="dmrs_sss"
        )
        if norm_mode == "none":
            h_ls_proc = h_ls_grid
        elif norm_mode == "rms_only":
            h_ls_proc = h_ls_grid / feat["scale"]
        else:
            ns = estimate_norm_state(
                h_ls_grid, pci=pci, pilot_mode="dmrs_sss", norm_mode="blind_align"
            )
            h_ls_proc = apply_norm(h_ls_grid, ns)

        h_interp_ref = interpolate_ls_grid(h_ls_proc, pci=pci, pilot_mode="dmrs_sss")
        expected_2ch = np.stack(
            [h_interp_ref.real, h_interp_ref.imag], axis=0
        ).astype(np.float32)

        actual_2ch = x[:1920].reshape(2, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
        np.testing.assert_allclose(actual_2ch, expected_2ch, atol=1e-6, rtol=1e-6)

        # Symbol 0 has no pilots in dmrs_sss and must be copied from symbol 1.
        np.testing.assert_array_equal(actual_2ch[:, :, 0], actual_2ch[:, :, 1])

        # Verify ls_interp_pci_flat_to_grid_6ch for 1D and batched 2D inputs.
        x_t = torch.from_numpy(x)
        g6_1d = ls_interp_pci_flat_to_grid_6ch(x_t)
        assert g6_1d.shape == (1, 6, 240, 4)
        np.testing.assert_allclose(g6_1d[0, :2].numpy(), expected_2ch, atol=1e-6)
        expected_onehot = np.zeros(4, dtype=np.float32)
        expected_onehot[pci % 4] = 1.0
        for ch_idx in range(4):
            assert torch.all(g6_1d[0, 2 + ch_idx] == float(expected_onehot[ch_idx]))

        x_batch = torch.stack([x_t, x_t], dim=0)
        g6_2d = ls_interp_pci_flat_to_grid_6ch(x_batch)
        assert g6_2d.shape == (2, 6, 240, 4)
        assert torch.equal(g6_2d[0], g6_1d[0])
        assert torch.equal(g6_2d[1], g6_1d[0])


@pytest.mark.parametrize("input_mode", VALID_ONE_LAYER_INPUT_MODES)
@pytest.mark.parametrize("norm_mode", VALID_ONE_LAYER_NORM_MODES)
def test_dmrs_sss_invariant_to_pss_power_boost(
    input_mode: str, norm_mode: str
) -> None:
    """Boosting symbol 0 PSS by 10x must leave dmrs_sss outputs bit-for-bit identical."""
    h_true = _make_smooth_channel(seed=37, scale=1.3)
    pci = 42
    ssb_index = 5
    rx_grid = build_ssb_grid(pci=pci, i_bar_ssb=ssb_index) * h_true

    rx_grid_boosted = rx_grid.copy()
    k_pss, l_pss = pss_indices()
    rx_grid_boosted[k_pss, l_pss] *= 10.0

    feat_base = build_one_layer_input_features(
        rx_grid=rx_grid,
        pci=pci,
        ssb_index=ssb_index,
        h_true=h_true,
        pilot_mode="dmrs_sss",
        input_mode=input_mode,
        norm_mode=norm_mode,
    )
    feat_boost = build_one_layer_input_features(
        rx_grid=rx_grid_boosted,
        pci=pci,
        ssb_index=ssb_index,
        h_true=h_true,
        pilot_mode="dmrs_sss",
        input_mode=input_mode,
        norm_mode=norm_mode,
    )

    np.testing.assert_array_equal(feat_base["x"], feat_boost["x"])
    np.testing.assert_array_equal(feat_base["y"], feat_boost["y"])
    np.testing.assert_array_equal(feat_base["p_576_ri"], feat_boost["p_576_ri"])
    assert feat_base["scale"] == feat_boost["scale"]
    assert feat_base["omega_f"] == feat_boost["omega_f"]
    assert feat_base["dphi_t"] == feat_boost["dphi_t"]


def test_dmrs_sss_preproc_flops_consistency_with_complexity() -> None:
    """Verify compute_one_layer_preproc_flops matches src/baselines/complexity.py."""
    classical = estimate_classical_flops("ls_interp", pilot_mode="dmrs_sss")
    classical_bd = classical["breakdown"]

    flops_none = compute_one_layer_preproc_flops("dmrs_sss", "ls_interp", "none")
    assert flops_none["pilot_ls_extraction"] == 6 * 271
    assert flops_none["pilot_ls_extraction"] == classical_bd["pilot_ls_extraction"]
    assert flops_none["freq_linear_interp"] == 2694
    assert flops_none["freq_linear_interp"] == classical_bd["freq_linear_interp"]
    assert flops_none["rms_norm"] == 0
    assert flops_none["blind_phase_est"] == 0
    assert flops_none["pilot_derotation"] == 0
    assert flops_none["output_inverse_rotation"] == 0
    assert flops_none["total_flops"] == 6 * 271 + 2694

    flops_rms = compute_one_layer_preproc_flops("dmrs_sss", "ls_interp_pci", "rms_only")
    assert flops_rms["pilot_ls_extraction"] == 6 * 271
    assert flops_rms["rms_norm"] == 6 * 271 + 2
    assert flops_rms["freq_linear_interp"] == 2694
    assert flops_rms["total_flops"] == (6 * 271) + (6 * 271 + 2) + 2694

    flops_ba = compute_one_layer_preproc_flops("dmrs_sss", "flat_pilots_pci", "blind_align")
    assert flops_ba["pilot_ls_extraction"] == 6 * 271
    assert flops_ba["rms_norm"] == 6 * 271 + 2
    assert flops_ba["blind_phase_est"] == (140 + 48) * 8
    assert flops_ba["pilot_derotation"] == 6 * 271
    assert flops_ba["freq_linear_interp"] == 0
    assert flops_ba["output_inverse_rotation"] == 6 * 576


@pytest.mark.parametrize("input_mode", VALID_ONE_LAYER_INPUT_MODES)
def test_dmrs_sss_rms_only_scale_equivariance(input_mode: str) -> None:
    """Scaling rx_grid by alpha > 0 scales 'scale' by alpha and leaves 'x' invariant."""
    h_true = _make_smooth_channel(seed=51, scale=1.0)
    pci = 9
    ssb_index = 2
    rx_grid = build_ssb_grid(pci=pci, i_bar_ssb=ssb_index) * h_true
    alpha = 7.5

    feat_1 = build_one_layer_input_features(
        rx_grid=rx_grid,
        pci=pci,
        ssb_index=ssb_index,
        h_true=h_true,
        pilot_mode="dmrs_sss",
        input_mode=input_mode,
        norm_mode="rms_only",
    )
    feat_alpha = build_one_layer_input_features(
        rx_grid=alpha * rx_grid,
        pci=pci,
        ssb_index=ssb_index,
        h_true=alpha * h_true,
        pilot_mode="dmrs_sss",
        input_mode=input_mode,
        norm_mode="rms_only",
    )

    assert feat_alpha["scale"] == pytest.approx(alpha * feat_1["scale"], rel=1e-12)
    np.testing.assert_allclose(feat_alpha["x"], feat_1["x"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(feat_alpha["y"], feat_1["y"], atol=1e-6, rtol=1e-6)
