"""Unit tests for src/features (pilots, preprocessing, multiburst) and default JSON config."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.baselines.ls import estimate_ls_interp
from src.features import multiburst
from src.features.multiburst import (
    build_multiburst_features,
    complex_grid_to_two_channel,
    compute_conjugate_product,
    to_concat_view,
    to_sequence_view,
)
from src.features.pilots import (
    DMRS_ONLY_NUM_PILOTS,
    DMRS_PSS_SSS_NUM_PILOTS,
    build_pilot_grid_tensor,
    build_pilot_mask,
    compute_ls_grid,
    to_dmrs_compact_grid,
    to_flat_vector,
)
from src.features.preprocessing import (
    NormState,
    estimate_norm_state,
    normalize,
    resolve_target_burst_idx,
    restore,
)
from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    build_ssb_grid,
    pbch_dmrs_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "features_baselines_default.json"


def _make_smooth_channel(
    seed: int = 0,
    sto_ns: float = 0.0,
    dphi_t: float = 0.0,
    scs_hz: float = 30e3,
    scale: float = 1.0,
) -> np.ndarray:
    """Create a realistic complex128 (240, 4) channel with optional STO and inter-symbol rotation."""
    rng = np.random.default_rng(seed)
    k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
    l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]

    # Smooth multipath-like base response (3 taps within CP)
    delays_s = np.array([0.0, 80e-9, 210e-9])
    amps = (rng.standard_normal(3) + 1j * rng.standard_normal(3)) / np.sqrt(6.0)
    h_base = np.zeros((SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.complex128)
    for delay_s, amp in zip(delays_s, amps):
        h_base += amp * np.exp(-2j * np.pi * k * scs_hz * delay_s)

    # Apply STO (linear frequency slope) and inter-symbol phase step
    omega_f = -2.0 * np.pi * scs_hz * (sto_ns * 1e-9)
    phase = omega_f * k + dphi_t * l
    return scale * h_base * np.exp(1j * phase)


class TestPilotsAndAdapters:
    @pytest.mark.parametrize("v", [0, 1, 2, 3])
    def test_pilot_mask_exact_counts_across_all_v(self, v: int) -> None:
        pci = 40 + v
        mask_144 = build_pilot_mask(pci, pilot_mode="dmrs_only")
        mask_398 = build_pilot_mask(pci, pilot_mode="dmrs_pss_sss")

        assert mask_144.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
        assert mask_398.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
        assert mask_144.dtype == np.float32
        assert mask_398.dtype == np.float32

        assert int(mask_144.sum()) == DMRS_ONLY_NUM_PILOTS == 144
        assert int(mask_398.sum()) == DMRS_PSS_SSS_NUM_PILOTS == 398
        assert set(np.unique(mask_144).tolist()).issubset({0.0, 1.0})
        assert set(np.unique(mask_398).tolist()).issubset({0.0, 1.0})
        # dmrs_only is a strict subset of dmrs_pss_sss
        assert np.all(mask_398[mask_144 == 1.0] == 1.0)

    @pytest.mark.parametrize("pilot_mode,expected_count", [("dmrs_only", 144), ("dmrs_pss_sss", 398)])
    def test_ls_zero_filled_grid_tensor_and_exact_noiseless_recovery(
        self,
        pilot_mode: str,
        expected_count: int,
    ) -> None:
        pci = 123
        ssb_index = 5
        tx_grid = build_ssb_grid(pci, ssb_index)
        h_true = _make_smooth_channel(seed=7, scale=1.7)
        rx_grid = h_true * tx_grid

        tensor = build_pilot_grid_tensor(rx_grid, pci, ssb_index, pilot_mode=pilot_mode)
        assert tensor.shape == (3, 240, 4)
        assert tensor.dtype == np.float32

        mask = tensor[2]
        assert int(mask.sum()) == expected_count

        h_ls_complex = tensor[0] + 1j * tensor[1]
        # Exact recovery at pilot REs
        np.testing.assert_allclose(
            h_ls_complex[mask == 1.0],
            h_true[mask == 1.0].astype(np.complex64),
            rtol=1e-5,
            atol=1e-5,
        )
        # Strictly zero at non-pilot REs
        assert np.all(tensor[0][mask == 0.0] == 0.0)
        assert np.all(tensor[1][mask == 0.0] == 0.0)

    @pytest.mark.parametrize("v", [0, 1, 2, 3])
    def test_flat_vector_and_compact_dmrs_adapters(self, v: int) -> None:
        pci = 200 + v
        ssb_index = 2
        tx_grid = build_ssb_grid(pci, ssb_index)
        h_true = _make_smooth_channel(seed=11 + v)
        rx_grid = h_true * tx_grid

        feat_144 = build_pilot_grid_tensor(rx_grid, pci, ssb_index, pilot_mode="dmrs_only")
        feat_398 = build_pilot_grid_tensor(rx_grid, pci, ssb_index, pilot_mode="dmrs_pss_sss")

        vec_144 = to_flat_vector(feat_144, pci=pci, pilot_mode="dmrs_only")
        vec_398 = to_flat_vector(feat_398, pci=pci, pilot_mode="dmrs_pss_sss")
        assert vec_144.shape == (288,)
        assert vec_398.shape == (796,)
        assert vec_144.dtype == np.float32
        assert vec_398.dtype == np.float32

        # Batched flat vector adapter
        vec_144_b = to_flat_vector(np.stack([feat_144, feat_144], axis=0), pci=pci, pilot_mode="dmrs_only")
        assert vec_144_b.shape == (2, 288)
        np.testing.assert_allclose(vec_144_b[0], vec_144)

        # Compact DM-RS grid adapter for ReEsNet: [2, 60, 3]
        compact = to_dmrs_compact_grid(feat_144, pci=pci)
        assert compact.shape == (2, 60, 3)
        assert compact.dtype == np.float32

        # Middle SSS gap on symbol l=2 (t_idx=1, f_idx=12..47) must be zero-filled
        assert np.all(compact[:, 12:48, 1] == 0.0)

        # Verify all 144 DM-RS REs match H_true
        k_dmrs, l_dmrs = pbch_dmrs_indices(pci)
        f_idx = (k_dmrs - v) // 4
        t_idx = l_dmrs - 1
        compact_c = compact[0, f_idx, t_idx] + 1j * compact[1, f_idx, t_idx]
        np.testing.assert_allclose(
            compact_c,
            h_true[k_dmrs, l_dmrs].astype(np.complex64),
            rtol=1e-5,
            atol=1e-5,
        )

        # Batched compact grid adapter
        compact_b = to_dmrs_compact_grid(np.stack([feat_144, feat_144], axis=0), pci=pci)
        assert compact_b.shape == (2, 2, 60, 3)
        np.testing.assert_allclose(compact_b[0], compact)


class TestPreprocessingInvertibility:
    @pytest.mark.parametrize("norm_mode", ["rms_only", "blind_align"])
    @pytest.mark.parametrize(
        "sto_ns,dphi_t,scale",
        [
            (0.0, 0.0, 1.0),
            (150.0, 0.0, 3.5),
            (0.0, 0.45, 0.25),
            (-180.0, -0.62, 2.4),
        ],
    )
    def test_single_burst_exact_invertibility(
        self,
        norm_mode: str,
        sto_ns: float,
        dphi_t: float,
        scale: float,
    ) -> None:
        pci = 517
        h_grid = _make_smooth_channel(seed=21, sto_ns=sto_ns, dphi_t=dphi_t, scale=scale)

        h_norm, state = normalize(h_grid, pci=pci, pilot_mode="dmrs_only", norm_mode=norm_mode)
        h_restored = restore(h_norm, state)

        assert isinstance(state, NormState)
        assert state.norm_mode == norm_mode
        np.testing.assert_allclose(h_restored, h_grid, rtol=1e-5, atol=1e-5)

        # Also verify 2-channel float32 (Re, Im) restore and torch.Tensor restore
        h_norm_ri = complex_grid_to_two_channel(h_norm)
        h_restored_ri = restore(h_norm_ri, state)
        h_grid_ri = complex_grid_to_two_channel(h_grid)
        np.testing.assert_allclose(h_restored_ri, h_grid_ri, rtol=1e-5, atol=1e-5)

        h_norm_t = torch.from_numpy(h_norm.astype(np.complex64))
        h_restored_t = restore(h_norm_t, state)
        assert isinstance(h_restored_t, torch.Tensor)
        np.testing.assert_allclose(
            h_restored_t.numpy(),
            h_grid.astype(np.complex64),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_blind_align_recovers_pure_sto_and_inter_symbol_phase(self) -> None:
        pci = 33
        scs_hz = 30e3
        sto_ns = 120.0
        true_omega_f = -2.0 * np.pi * scs_hz * (sto_ns * 1e-9)
        true_dphi_t = 0.37
        true_amp = 2.5

        k = np.arange(SSB_NUM_SUBCARRIERS, dtype=np.float64)[:, None]
        l = np.arange(SSB_NUM_SYMBOLS, dtype=np.float64)[None, :]
        h_pure = true_amp * np.exp(1j * (true_omega_f * k + true_dphi_t * l + 0.8))

        h_norm, state = normalize(h_pure, pci=pci, norm_mode="blind_align")
        assert np.isclose(state.scale, true_amp, atol=1e-6)
        assert np.isclose(state.omega_f, true_omega_f, atol=1e-6)
        assert np.isclose(state.dphi_t, true_dphi_t, atol=1e-6)

        # After derotation + scaling, grid should have constant phase and unit magnitude
        np.testing.assert_allclose(np.abs(h_norm), 1.0, atol=1e-6)
        np.testing.assert_allclose(h_norm, np.exp(1j * 0.8), atol=1e-5)

        h_restored = restore(h_norm, state)
        np.testing.assert_allclose(h_restored, h_pure, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("norm_mode", ["rms_only", "blind_align"])
    def test_multiburst_shared_norm_state_preserves_interburst_evolution(
        self,
        norm_mode: str,
    ) -> None:
        pci = 77
        k_bursts = 4
        base = _make_smooth_channel(seed=99, sto_ns=90.0, dphi_t=0.25, scale=1.8)
        burst_gains = [0.6, 0.85, 1.15, 1.5]
        burst_phases = [0.0, 0.7, 1.5, 2.4]
        h_bursts = np.stack(
            [g * np.exp(1j * p) * base for g, p in zip(burst_gains, burst_phases)],
            axis=0,
        )

        h_norm, state = normalize(
            h_bursts,
            pci=pci,
            pilot_mode="dmrs_only",
            norm_mode=norm_mode,
            target_burst_idx=-1,
        )
        assert state.target_burst_idx == k_bursts - 1

        # Exact invertibility across all K bursts
        h_restored = restore(h_norm, state)
        np.testing.assert_allclose(h_restored, h_bursts, rtol=1e-5, atol=1e-5)

        # NormState must match estimating strictly on burst K - 1
        ref_state = estimate_norm_state(
            h_bursts[k_bursts - 1],
            pci=pci,
            pilot_mode="dmrs_only",
            norm_mode=norm_mode,
        )
        assert np.isclose(state.scale, ref_state.scale, atol=1e-12)
        assert np.isclose(state.omega_f, ref_state.omega_f, atol=1e-12)
        assert np.isclose(state.dphi_t, ref_state.dphi_t, atol=1e-12)

        # Inter-burst relative amplitude & phase strictly preserved
        for k in range(1, k_bursts):
            orig_ratio = h_bursts[k] / h_bursts[k - 1]
            norm_ratio = h_norm[k] / h_norm[k - 1]
            np.testing.assert_allclose(norm_ratio, orig_ratio, rtol=1e-5, atol=1e-5)


class TestMultiBurstFeatures:
    def test_sequence_and_concat_view_shapes(self) -> None:
        pci = 314
        ssb_index = 3
        k_bursts = 3
        tx_grid = build_ssb_grid(pci, ssb_index)

        h_true = np.stack(
            [_make_smooth_channel(seed=30 + k, sto_ns=50.0, dphi_t=0.1) for k in range(k_bursts)],
            axis=0,
        )
        rx_grid = h_true * tx_grid[None, :, :]

        out_no_diff = build_multiburst_features(
            rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_true,
            pilot_mode="dmrs_only",
            norm_mode="rms_only",
            temporal_mode="multi_burst",
            target_burst_idx=-1,
            include_conjugate_diff=False,
        )
        assert out_no_diff["sequence"].shape == (k_bursts, 3, 240, 4)
        assert out_no_diff["concat"].shape == (3 * k_bursts, 240, 4)
        assert out_no_diff["target"].shape == (2, 240, 4)
        assert out_no_diff["target_burst_idx"] == k_bursts - 1

        out_with_diff = build_multiburst_features(
            rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_true,
            pilot_mode="dmrs_pss_sss",
            norm_mode="blind_align",
            temporal_mode="multi_burst",
            target_burst_idx=-1,
            include_conjugate_diff=True,
        )
        assert out_with_diff["sequence"].shape == (k_bursts, 5, 240, 4)
        assert out_with_diff["concat"].shape == (3 * k_bursts + 2 * (k_bursts - 1), 240, 4)
        assert out_with_diff["target"].shape == (2, 240, 4)
        assert out_with_diff["target_norm"].shape == (2, 240, 4)
        # Initial burst k=0 has zero differential channels in sequence view
        assert np.all(out_with_diff["sequence"][0, 3:5] == 0.0)

    def test_conjugate_product_continuity_across_pi_without_np_angle(self) -> None:
        # Ensure multiburst module never calls np.angle() / angle() in code
        tree = ast.parse(inspect.getsource(multiburst))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "angle", "multiburst must not call .angle()"
                elif isinstance(node.func, ast.Name):
                    assert node.func.id != "angle", "multiburst must not call angle()"

        pci = 15
        mask = build_pilot_mask(pci, pilot_mode="dmrs_only")
        base = _make_smooth_channel(seed=55, scale=1.4) * mask

        # Sweep inter-burst phase step smoothly across +pi / -pi boundary
        dphis = np.linspace(np.pi - 0.15, np.pi + 0.15, 31)
        re_vals = []
        im_vals = []
        for dphi in dphis:
            h_bursts = np.stack([base, base * np.exp(1j * dphi)], axis=0)
            p_diff = compute_conjugate_product(h_bursts, mask, eps=1e-12)
            assert p_diff.shape == (1, 240, 4)
            # Non-pilot REs must remain strictly 0
            assert np.all(p_diff[0][mask == 0.0] == 0.0)
            # Pilot REs must equal exp(j * dphi) smoothly
            pilot_p = p_diff[0][mask == 1.0]
            np.testing.assert_allclose(np.real(pilot_p), np.cos(dphi), atol=1e-5)
            np.testing.assert_allclose(np.imag(pilot_p), np.sin(dphi), atol=1e-5)
            re_vals.append(float(np.mean(np.real(pilot_p))))
            im_vals.append(float(np.mean(np.imag(pilot_p))))

        # Verify smooth step-to-step continuity across +/-pi (no 2*pi jump)
        max_re_jump = float(np.max(np.abs(np.diff(re_vals))))
        max_im_jump = float(np.max(np.abs(np.diff(im_vals))))
        assert max_re_jump < 0.02
        assert max_im_jump < 0.02

    def test_single_ssb_and_multi_burst_identical_target_at_k_minus_1(self) -> None:
        pci = 402
        ssb_index = 6
        k_bursts = 3
        tx_grid = build_ssb_grid(pci, ssb_index)

        h_true = np.stack(
            [_make_smooth_channel(seed=70 + k, sto_ns=-60.0, dphi_t=0.2) for k in range(k_bursts)],
            axis=0,
        )
        rx_grid = h_true * tx_grid[None, :, :]

        out_multi = build_multiburst_features(
            rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_true,
            pilot_mode="dmrs_only",
            norm_mode="blind_align",
            temporal_mode="multi_burst",
            target_burst_idx=-1,
            include_conjugate_diff=True,
        )
        out_single_from_k = build_multiburst_features(
            rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_true,
            pilot_mode="dmrs_only",
            norm_mode="blind_align",
            temporal_mode="single_ssb",
            target_burst_idx=-1,
        )
        out_single_2d = build_multiburst_features(
            rx_grid[k_bursts - 1],
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_true[k_bursts - 1],
            pilot_mode="dmrs_only",
            norm_mode="blind_align",
            temporal_mode="single_ssb",
        )

        assert out_multi["target_burst_idx"] == k_bursts - 1
        assert out_single_from_k["target_burst_idx"] == k_bursts - 1
        assert out_single_2d["concat"].shape == (3, 240, 4)
        assert out_single_2d["sequence"].shape == (1, 3, 240, 4)

        # Targets and normalized targets must be strictly identical across single_ssb & multi_burst
        np.testing.assert_allclose(out_multi["target"], out_single_from_k["target"], atol=1e-7)
        np.testing.assert_allclose(out_multi["target"], out_single_2d["target"], atol=1e-7)
        np.testing.assert_allclose(
            out_multi["target_norm"], out_single_from_k["target_norm"], atol=1e-6
        )
        np.testing.assert_allclose(
            out_multi["target_norm"], out_single_2d["target_norm"], atol=1e-6
        )

        # Restoring target_norm with norm_state recovers exact raw target
        restored_target = restore(out_multi["target_norm"], out_multi["norm_state"])
        np.testing.assert_allclose(restored_target, out_multi["target"], rtol=1e-5, atol=1e-5)

    def test_resolve_target_burst_idx_bounds(self) -> None:
        assert resolve_target_burst_idx(4, -1) == 3
        assert resolve_target_burst_idx(4, 0) == 0
        with pytest.raises(IndexError):
            resolve_target_burst_idx(4, 4)
        with pytest.raises(IndexError):
            resolve_target_burst_idx(4, -5)


class TestDefaultConfig:
    def test_features_baselines_default_json(self) -> None:
        assert DEFAULT_CONFIG_PATH.exists()
        cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        feat = cfg["features"]
        lmmse = cfg["baselines"]["lmmse"]

        assert feat["pilot_mode"] == "dmrs_only"
        assert feat["norm_mode"] == "rms_only"
        assert feat["temporal_mode"] == "single_ssb"
        assert feat["target_burst_idx"] == -1
        assert feat["include_conjugate_diff"] is True

        assert lmmse["delay_spread_ns"] == 100.0
        assert lmmse["doppler_hz"] == 5.0


class TestBilinearPreInterpolationInputRepr:
    @pytest.mark.parametrize("pilot_mode,expected_count", [("dmrs_only", 144), ("dmrs_pss_sss", 398)])
    @pytest.mark.parametrize("input_repr,expected_ch", [("interp_2ch", 2), ("interp_mask_3ch", 3)])
    def test_shapes_and_exact_match_with_ls_baseline(
        self,
        pilot_mode: str,
        expected_count: int,
        input_repr: str,
        expected_ch: int,
    ) -> None:
        pci = 157
        ssb_index = 4
        tx_grid = build_ssb_grid(pci, ssb_index)
        h_true = _make_smooth_channel(seed=101, sto_ns=45.0, dphi_t=0.05, scale=1.9)
        rx_grid = h_true * tx_grid

        tensor = build_pilot_grid_tensor(
            rx_grid,
            pci,
            ssb_index,
            pilot_mode=pilot_mode,
            input_repr=input_repr,
        )
        assert tensor.shape == (expected_ch, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
        assert tensor.dtype == np.float32

        ref_interp = estimate_ls_interp(rx_grid, pci=pci, ssb_index=ssb_index, pilot_mode=pilot_mode)
        got_interp = tensor[0] + 1j * tensor[1]
        np.testing.assert_allclose(got_interp, ref_interp.astype(np.complex64), rtol=1e-5, atol=1e-5)

        mask = build_pilot_mask(pci, pilot_mode=pilot_mode)
        # Exact recovery at all pilot REs
        np.testing.assert_allclose(
            got_interp[mask == 1.0],
            h_true[mask == 1.0].astype(np.complex64),
            rtol=1e-5,
            atol=1e-5,
        )
        if input_repr == "interp_mask_3ch":
            assert int(tensor[2].sum()) == expected_count
            np.testing.assert_array_equal(tensor[2], mask)

    @pytest.mark.parametrize("pilot_mode", ["dmrs_only", "dmrs_pss_sss"])
    @pytest.mark.parametrize("input_repr", ["interp_2ch", "interp_mask_3ch"])
    def test_noiseless_flat_channel_exact_full_grid_recovery(
        self,
        pilot_mode: str,
        input_repr: str,
    ) -> None:
        pci = 89
        ssb_index = 1
        tx_grid = build_ssb_grid(pci, ssb_index)
        h_const = np.full(
            (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS),
            0.75 - 0.6j,
            dtype=np.complex128,
        )
        rx_grid = h_const * tx_grid

        feat = build_multiburst_features(
            rx_grid=rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_const,
            pilot_mode=pilot_mode,
            norm_mode="rms_only",
            temporal_mode="single_ssb",
            include_conjugate_diff=False,
            input_repr=input_repr,
        )
        expected_ch = 2 if input_repr == "interp_2ch" else 3
        assert feat["concat"].shape == (expected_ch, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
        assert feat["sequence"].shape == (1, expected_ch, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)

        # Normalized interpolated input must exactly equal normalized ground truth everywhere
        np.testing.assert_allclose(feat["concat"][:2], feat["target_norm"], rtol=1e-5, atol=1e-5)
        # Restoring with norm_state recovers exact unnormalized constant channel
        restored = restore(feat["concat"][:2], feat["norm_state"])
        np.testing.assert_allclose(restored, feat["target"], rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("pilot_mode", ["dmrs_only", "dmrs_pss_sss"])
    @pytest.mark.parametrize("input_repr", ["interp_2ch", "interp_mask_3ch"])
    def test_gain_invariant_invertibility(
        self,
        pilot_mode: str,
        input_repr: str,
    ) -> None:
        pci = 311
        ssb_index = 7
        tx_grid = build_ssb_grid(pci, ssb_index)
        h_base = _make_smooth_channel(seed=202, sto_ns=60.0, dphi_t=0.08, scale=1.0)
        gain = 17.5

        feat_1 = build_multiburst_features(
            rx_grid=h_base * tx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_base,
            pilot_mode=pilot_mode,
            norm_mode="rms_only",
            temporal_mode="single_ssb",
            include_conjugate_diff=False,
            input_repr=input_repr,
        )
        feat_g = build_multiburst_features(
            rx_grid=(gain * h_base) * tx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=gain * h_base,
            pilot_mode=pilot_mode,
            norm_mode="rms_only",
            temporal_mode="single_ssb",
            include_conjugate_diff=False,
            input_repr=input_repr,
        )

        # Normalized interpolated input features must be strictly gain-invariant
        np.testing.assert_allclose(feat_g["concat"], feat_1["concat"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(feat_g["target_norm"], feat_1["target_norm"], rtol=1e-5, atol=1e-5)

        # Restoring normalized target recovers exact scaled ground truth
        restored_g = restore(feat_g["target_norm"], feat_g["norm_state"])
        np.testing.assert_allclose(restored_g, feat_g["target"], rtol=1e-5, atol=1e-5)

        # Restoring interpolated input equals gain * restored_1 everywhere
        interp_restored_1 = restore(feat_1["concat"][:2], feat_1["norm_state"])
        interp_restored_g = restore(feat_g["concat"][:2], feat_g["norm_state"])
        np.testing.assert_allclose(interp_restored_g, gain * interp_restored_1, rtol=1e-5, atol=1e-5)
