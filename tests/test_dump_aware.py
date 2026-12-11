"""Unit tests for PatchMixer use_pos_embed and RF Dump-Aware impairment utilities."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.channel import RealizationParams, RealizationSample
from src.features.dump_aware import (
    DUMP_LIKE_DPHI_CHOICES,
    adc_clip_grid,
    apply_dump_aware_impairments,
    build_dump_like_samples,
)
from src.features.pilots import compute_ls_grid, get_pilot_indices_and_symbols
from src.features.preprocessing import normalize, restore
from src.models.factory import build_model, count_parameters
from src.models.kd_students import PatchMixerDNNStudent

RUN03_PATCH_MIXER_CKPT = Path("results/run_03/sp398_patch_mixer_resfeakd/best.pt")
RUN04_PATCH_MIXER_CKPT = Path("results/run_04_ep300/sp398_patch_mixer_resfeakd/best.pt")


def _time_domain_peak_iq(grid_240x4: np.ndarray, n_fft: int = 1024) -> float:
    """Compute peak |I| / |Q| time-domain sample amplitude for a [240, 4] SSB grid."""
    start = (n_fft - 240) // 2
    spec = np.zeros((4, n_fft), dtype=np.complex128)
    spec[:, start : start + 240] = grid_240x4.astype(np.complex128).T
    x_td = np.fft.ifft(spec, axis=1, norm="ortho")
    return float(max(np.max(np.abs(x_td.real)), np.max(np.abs(x_td.imag))))


def _make_clean_ssb_tx_grid(pci: int, ssb_index: int) -> np.ndarray:
    """Build a unit-power SSB TX grid with exact 3GPP DM-RS, PSS, and SSS pilots."""
    tx = np.ones((240, 4), dtype=np.complex128)
    k, l, x_p = get_pilot_indices_and_symbols(pci, ssb_index, pilot_mode="dmrs_pss_sss")
    tx[k, l] = x_p
    return tx


def _make_clean_realization_samples(
    n_samples: int = 6,
    num_bursts: int = 2,
    seed: int = 77,
) -> list[RealizationSample]:
    """Create deterministic synthetic RealizationSample records for testing."""
    rng = np.random.default_rng(seed)
    samples: list[RealizationSample] = []
    for i in range(n_samples):
        pci = (17 * i + 5) % 1008
        ssb_idx = i % 8
        snr_db = float(-5.0 + 5.0 * i)
        nv_true = float(10.0 ** (-snr_db / 10.0))
        tx = _make_clean_ssb_tx_grid(pci, ssb_idx).astype(np.complex64)
        h_re = rng.normal(0.0, 1.0 / math.sqrt(2.0), size=(num_bursts, 240, 4))
        h_im = rng.normal(0.0, 1.0 / math.sqrt(2.0), size=(num_bursts, 240, 4))
        h_true = (h_re + 1j * h_im).astype(np.complex64)
        n_std = math.sqrt(nv_true / 2.0)
        noise = (
            rng.normal(0.0, n_std, size=(num_bursts, 240, 4))
            + 1j * rng.normal(0.0, n_std, size=(num_bursts, 240, 4))
        ).astype(np.complex64)
        rx = (h_true * tx[None, :, :] + noise).astype(np.complex64)
        params = RealizationParams(
            realization_id=1000 + i,
            channel_model="TDL-C" if i % 2 == 0 else "CDL-B",
            snr_db=snr_db,
            delay_spread_ns=100.0 + 25.0 * i,
            doppler_hz=10.0 * i,
            ue_speed_mps=1.5 * i,
            pci=pci,
            ssb_index=ssb_idx,
        )
        samples.append(
            RealizationSample(
                rx=rx,
                h_true=h_true,
                tx_grid=tx,
                nv_true=nv_true,
                params=params,
            )
        )
    return samples


# ---------------------------------------------------------------------------
# 1. PatchMixerDNNStudent use_pos_embed tests
# ---------------------------------------------------------------------------


def test_patch_mixer_use_pos_embed_true_vs_false_params_and_io() -> None:
    """Verify exact parameter counts (60,968 vs 57,896), shapes, and gradients."""
    torch.manual_seed(123)
    m_with_pos = PatchMixerDNNStudent(in_channels=3, use_pos_embed=True)
    m_no_pos = PatchMixerDNNStudent(in_channels=3, use_pos_embed=False)

    assert m_with_pos.use_pos_embed is True
    assert m_with_pos.pos_embed is not None
    assert "pos_embed" in m_with_pos.state_dict()
    assert count_parameters(m_with_pos) == 60_968

    assert m_no_pos.use_pos_embed is False
    assert m_no_pos.pos_embed is None
    assert "pos_embed" not in m_no_pos.state_dict()
    assert count_parameters(m_no_pos) == 57_896

    bsz = 4
    x = torch.randn(bsz, 3, 240, 4, dtype=torch.float32)
    target = torch.randn(bsz, 2, 240, 4, dtype=torch.float32)

    for model in (m_with_pos, m_no_pos):
        h_fwd = model(x)
        h_est, feat = model.forward_with_features(x)
        assert h_fwd.shape == (bsz, 2, 240, 4)
        assert h_est.shape == (bsz, 2, 240, 4)
        assert feat.shape == (bsz, 48, 128)
        assert torch.allclose(h_fwd, h_est)
        assert torch.isfinite(h_est).all()
        assert torch.isfinite(feat).all()

        loss = torch.nn.functional.mse_loss(h_est, target) + 0.1 * feat.pow(2).mean()
        model.zero_grad()
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
            assert param.grad.abs().sum().item() > 0.0


def test_build_model_patch_mixer_use_pos_embed_false() -> None:
    """Verify build_model('patch_mixer', in_channels=3, use_pos_embed=False)."""
    torch.manual_seed(7)
    model = build_model("patch_mixer", in_channels=3, use_pos_embed=False)
    assert isinstance(model, PatchMixerDNNStudent)
    assert model.use_pos_embed is False
    assert model.pos_embed is None
    assert count_parameters(model) == 57_896

    x = torch.randn(2, 3, 240, 4, dtype=torch.float32)
    h_est, feat = model.forward_with_features(x)
    assert h_est.shape == (2, 2, 240, 4)
    assert feat.shape == (2, 48, 128)
    assert torch.isfinite(h_est).all()
    assert torch.isfinite(feat).all()


@pytest.mark.parametrize(
    "ckpt_path",
    [RUN03_PATCH_MIXER_CKPT, RUN04_PATCH_MIXER_CKPT],
    ids=["run_03", "run_04_ep300"],
)
def test_patch_mixer_default_loads_existing_checkpoints_strictly(ckpt_path: Path) -> None:
    """Verify default PatchMixerDNNStudent(use_pos_embed=True) loads legacy checkpoints."""
    if not ckpt_path.is_file():
        pytest.skip(f"Checkpoint not found at {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = (
        ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        if isinstance(ckpt, dict)
        else ckpt
    )
    model = PatchMixerDNNStudent(in_channels=3)
    incompatible = model.load_state_dict(state_dict, strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    assert count_parameters(model) == 60_968


# ---------------------------------------------------------------------------
# 2. adc_clip_grid tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(240, 4), (3, 240, 4)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_adc_clip_grid_zero_is_identity_and_positive_clips_peak(
    shape: tuple[int, ...],
    dtype: np.dtype,
) -> None:
    """Verify clip_ratio<=0 is identity copy and positive clip reduces time-domain peak."""
    rng = np.random.default_rng(42)
    grid = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)

    # Zero and negative clip_ratio must return an identical copy
    for ratio in (0.0, -0.05):
        out_zero = adc_clip_grid(grid, clip_ratio=ratio)
        assert out_zero is not grid
        assert out_zero.shape == grid.shape
        assert out_zero.dtype == grid.dtype
        np.testing.assert_array_equal(out_zero, grid)

    # Positive clip_ratio reduces peak time-domain I/Q amplitude and stays finite
    out_clip = adc_clip_grid(grid, clip_ratio=0.03)
    assert out_clip.shape == grid.shape
    assert out_clip.dtype == grid.dtype
    assert np.all(np.isfinite(out_clip))
    assert not np.allclose(out_clip, grid)

    if grid.ndim == 2:
        peak_before = _time_domain_peak_iq(grid)
        peak_after = _time_domain_peak_iq(out_clip)
        assert peak_after < peak_before
    else:
        for b in range(grid.shape[0]):
            assert _time_domain_peak_iq(out_clip[b]) < _time_domain_peak_iq(grid[b])


def test_adc_clip_grid_validation() -> None:
    """Verify error handling for invalid shapes, clip_ratio, and n_fft."""
    valid = np.ones((240, 4), dtype=np.complex64)
    with pytest.raises(ValueError, match="rx_grid"):
        adc_clip_grid(np.ones((120, 4), dtype=np.complex64), clip_ratio=0.01)
    with pytest.raises(ValueError, match="clip_ratio"):
        adc_clip_grid(valid, clip_ratio=1.0)
    with pytest.raises(ValueError, match="n_fft"):
        adc_clip_grid(valid, clip_ratio=0.01, n_fft=128)


# ---------------------------------------------------------------------------
# 3. apply_dump_aware_impairments + blind_align recovery tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dphi", [-math.pi / 4.0, 3.0 * math.pi / 4.0, -math.pi + 0.05])
@pytest.mark.parametrize("tau", [-5.0, 5.0])
@pytest.mark.parametrize("snr_db", [None, 35.0], ids=["noiseless", "high_snr_35dB"])
def test_dump_aware_impairments_recovered_by_blind_align(
    dphi: float,
    tau: float,
    snr_db: float | None,
) -> None:
    """Verify blind_align cleanly recovers injected (g=37.0, tau, dphi) across regimes."""
    pci = 42
    ssb_index = 3
    gain = 37.0
    theta = 0.73

    tx_grid = _make_clean_ssb_tx_grid(pci, ssb_index)
    h_true = np.ones((240, 4), dtype=np.complex128)
    rng = np.random.default_rng(2026)

    if snr_db is None:
        rx_clean = h_true * tx_grid
    else:
        nv = 10.0 ** (-snr_db / 10.0)
        std = math.sqrt(nv / 2.0)
        noise = rng.normal(0.0, std, size=(240, 4)) + 1j * rng.normal(
            0.0, std, size=(240, 4)
        )
        rx_clean = h_true * tx_grid + noise

    rx_imp, h_imp, info = apply_dump_aware_impairments(
        rx_clean,
        h_true,
        rng=rng,
        mode="test_dump_like",
        gain=gain,
        theta_rad=theta,
        dphi_rad=dphi,
        tau_samples=tau,
        clip_ratio=0.0,
    )

    assert rx_imp.shape == (240, 4)
    assert h_imp.shape == (240, 4)
    assert info["gain"] == pytest.approx(gain)
    assert info["dphi_rad"] == pytest.approx(dphi)
    assert info["tau_samples"] == pytest.approx(tau)
    assert info["clip_ratio"] == 0.0

    h_ls_grid, _ = compute_ls_grid(
        rx_imp, pci=pci, ssb_index=ssb_index, pilot_mode="dmrs_pss_sss"
    )
    h_norm, state = normalize(
        h_ls_grid,
        pci=pci,
        pilot_mode="dmrs_pss_sss",
        norm_mode="blind_align",
    )

    tau_est = -state.omega_f * 1024.0 / (2.0 * math.pi)

    if snr_db is None:
        assert state.scale == pytest.approx(gain, rel=1e-6)
        assert tau_est == pytest.approx(tau, abs=1e-6)
        assert state.dphi_t == pytest.approx(dphi, abs=1e-6)
        # After blind_align, only global phase exp(1j * theta) remains at pilot REs
        k_p, l_p = get_pilot_indices_and_symbols(
            pci, ssb_index, pilot_mode="dmrs_pss_sss"
        )[:2]
        expected_aligned = np.exp(1j * theta)
        np.testing.assert_allclose(h_norm[k_p, l_p], expected_aligned, atol=1e-6)
    else:
        assert state.scale == pytest.approx(gain, rel=2e-2)
        assert tau_est == pytest.approx(tau, abs=0.15)
        assert state.dphi_t == pytest.approx(dphi, abs=0.05)

    # Exact invertibility of normalize -> restore
    h_restored = restore(h_norm, state)
    np.testing.assert_allclose(h_restored, h_ls_grid, atol=1e-10, rtol=1e-10)


def test_apply_dump_aware_impairments_modes_and_multiburst_consistency() -> None:
    """Verify sampling ranges for train/test_dump_like and consistent multi-burst factor."""
    rng = np.random.default_rng(1234)
    rx = np.ones((2, 240, 4), dtype=np.complex64)
    h_true = np.ones((2, 240, 4), dtype=np.complex64)

    # Check train mode bounds across many draws
    train_clips = 0
    for _ in range(100):
        rx_i, h_i, info = apply_dump_aware_impairments(rx, h_true, rng=rng, mode="train")
        assert rx_i.shape == (2, 240, 4) and rx_i.dtype == np.complex64
        assert h_i.shape == (2, 240, 4) and h_i.dtype == np.complex64
        assert 1.0 <= info["gain"] <= 68.82 + 1e-9
        assert -math.pi <= info["theta_rad"] <= math.pi
        assert -12.0 <= info["tau_samples"] <= 12.0
        # Same linear impairment across bursts on h_true
        np.testing.assert_allclose(h_i[0], h_i[1], rtol=1e-6, atol=1e-6)
        if info["clip_ratio"] > 0.0:
            train_clips += 1
            assert 5e-4 <= info["clip_ratio"] <= 3e-2 + 1e-12
            # h_imp must remain purely linear (exact magnitude = gain) even under clipping
            np.testing.assert_allclose(np.abs(h_i), info["gain"], rtol=1e-5, atol=1e-5)
    assert 5 <= train_clips <= 50

    # Check test_dump_like mode bounds across many draws
    dphi_seen: set[float] = set()
    for _ in range(100):
        rx_i, h_i, info = apply_dump_aware_impairments(
            rx, h_true, rng=rng, mode="test_dump_like"
        )
        assert any(math.isclose(info["dphi_rad"], c, abs_tol=1e-12) for c in DUMP_LIKE_DPHI_CHOICES)
        dphi_seen.add(round(info["dphi_rad"], 6))
        assert 2.0 <= info["gain"] <= 55.0 + 1e-9
        assert -5.0 <= info["tau_samples"] <= 5.0
        np.testing.assert_allclose(h_i[0], h_i[1], rtol=1e-6, atol=1e-6)
    assert len(dphi_seen) == 4

    with pytest.raises(ValueError, match="Unsupported mode"):
        apply_dump_aware_impairments(rx, h_true, rng=rng, mode="invalid")


# ---------------------------------------------------------------------------
# 4. build_dump_like_samples tests
# ---------------------------------------------------------------------------


def test_build_dump_like_samples_determinism_preservation_and_nv_scaling() -> None:
    """Verify determinism, shapes, metadata preservation, and exact g^2 noise scaling."""
    clean = _make_clean_realization_samples(n_samples=8, num_bursts=2, seed=99)
    orig_rx_snapshots = [s.rx.copy() for s in clean]
    orig_h_snapshots = [s.h_true.copy() for s in clean]
    orig_nv = [s.nv_true for s in clean]

    dump_a = build_dump_like_samples(clean, seed=20261205)
    dump_b = build_dump_like_samples(clean, seed=20261205)
    dump_c = build_dump_like_samples(clean, seed=20261206)

    assert len(dump_a) == len(clean)
    assert len(dump_b) == len(clean)

    # Verify inputs were NOT mutated
    for i, s in enumerate(clean):
        np.testing.assert_array_equal(s.rx, orig_rx_snapshots[i])
        np.testing.assert_array_equal(s.h_true, orig_h_snapshots[i])
        assert s.nv_true == orig_nv[i]

    # Verify determinism and exact g^2 scaling of nv_true
    any_diff_seed = False
    for s_clean, s_a, s_b, s_c in zip(clean, dump_a, dump_b, dump_c):
        assert isinstance(s_a, RealizationSample)
        assert s_a.rx.shape == s_clean.rx.shape == (2, 240, 4)
        assert s_a.h_true.shape == s_clean.h_true.shape == (2, 240, 4)
        assert s_a.rx.dtype == s_clean.rx.dtype
        assert s_a.h_true.dtype == s_clean.h_true.dtype

        # Determinism with identical seed
        np.testing.assert_array_equal(s_a.rx, s_b.rx)
        np.testing.assert_array_equal(s_a.h_true, s_b.h_true)
        assert s_a.nv_true == s_b.nv_true

        if not np.allclose(s_a.h_true, s_c.h_true):
            any_diff_seed = True

        # Metadata preservation
        assert s_a.params == s_clean.params
        assert s_a.params.realization_id == s_clean.params.realization_id
        assert s_a.params.pci == s_clean.params.pci
        assert s_a.params.ssb_index == s_clean.params.ssb_index
        assert s_a.params.snr_db == s_clean.params.snr_db
        assert s_a.params.delay_spread_ns == s_clean.params.delay_spread_ns
        assert s_a.params.doppler_hz == s_clean.params.doppler_hz
        assert s_a.params.channel_model == s_clean.params.channel_model
        np.testing.assert_array_equal(s_a.tx_grid, s_clean.tx_grid)

        # Recover exact linear gain from h_true ratio and confirm nv_true scaled by g^2
        rms_clean = float(np.sqrt(np.mean(np.abs(s_clean.h_true.astype(np.complex128)) ** 2)))
        rms_dump = float(np.sqrt(np.mean(np.abs(s_a.h_true.astype(np.complex128)) ** 2)))
        gain_recovered = rms_dump / rms_clean
        assert 2.0 - 1e-4 <= gain_recovered <= 55.0 + 1e-4
        assert s_a.nv_true == pytest.approx(s_clean.nv_true * (gain_recovered ** 2), rel=1e-5)

    assert any_diff_seed


def test_build_dump_like_samples_mapping_preserves_extra_fields_and_scales_nv_est() -> None:
    """Verify dict-based samples scale both nv_true and nv_est by g^2 and keep extra fields."""
    clean_objs = _make_clean_realization_samples(n_samples=3, num_bursts=2, seed=11)
    dict_samples = [
        {
            "rx": s.rx,
            "h_true": s.h_true,
            "tx_grid": s.tx_grid,
            "nv_true": s.nv_true,
            "nv_est": s.nv_true * 1.15,
            "realization_id": s.params.realization_id,
            "pci": s.params.pci,
            "ssb_index": s.params.ssb_index,
            "snr_db": s.params.snr_db,
            "delay_spread_ns": s.params.delay_spread_ns,
            "doppler_hz": s.params.doppler_hz,
            "channel_profile": s.params.channel_model,
            "payload_bits": np.array([1, 0, 1, 1], dtype=np.int8),
        }
        for s in clean_objs
    ]

    dump_dicts = build_dump_like_samples(dict_samples, seed=20261205)
    assert len(dump_dicts) == len(dict_samples)

    for src_d, dst_d in zip(dict_samples, dump_dicts):
        assert dst_d["realization_id"] == src_d["realization_id"]
        assert dst_d["pci"] == src_d["pci"]
        assert dst_d["ssb_index"] == src_d["ssb_index"]
        assert dst_d["channel_profile"] == src_d["channel_profile"]
        np.testing.assert_array_equal(dst_d["payload_bits"], src_d["payload_bits"])
        np.testing.assert_array_equal(dst_d["tx_grid"], src_d["tx_grid"])

        rms_clean = float(np.sqrt(np.mean(np.abs(src_d["h_true"].astype(np.complex128)) ** 2)))
        rms_dump = float(np.sqrt(np.mean(np.abs(dst_d["h_true"].astype(np.complex128)) ** 2)))
        g_sq = (rms_dump / rms_clean) ** 2
        assert dst_d["nv_true"] == pytest.approx(src_d["nv_true"] * g_sq, rel=1e-5)
        assert dst_d["nv_est"] == pytest.approx(src_d["nv_est"] * g_sq, rel=1e-5)
