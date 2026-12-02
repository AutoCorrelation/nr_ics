"""Unit tests for the unified evaluation engine (src/eval/metrics.py & evaluator.py)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.baselines.ls import estimate_ls_interp
from src.data.channel import ChannelConfig, RealizationParams, SionnaSSBChannelGenerator
from src.data.nrdump import discover_nrdump_files
from src.eval.evaluator import (
    evaluate_nrdump,
    evaluate_synthetic,
    make_classical_estimators,
)
from src.eval.metrics import (
    decode_pbch_with_ce,
    nmse_full,
    nmse_pbch,
    pbch_evm_percent,
    profile_model_complexity,
    summarize_bler_mdr,
)
from src.standard.bch import bch_encode, pbch_encode
from src.standard.sequences import build_ssb_grid, pbch_indices

REPO_ROOT = Path(__file__).resolve().parents[1]
NRDUMP_ROOT = REPO_ROOT / "NRdump"


def _file_fingerprint(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest(), stat.st_size, stat.st_mtime_ns


def test_nmse_pbch_and_full() -> None:
    """Verify linear and dB NMSE on 432 PBCH REs and full 960 SSB REs."""
    rng = np.random.default_rng(123)
    h_true = (rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))) / np.sqrt(2.0)
    pci = 42

    # Exact match
    lin_p, db_p = nmse_pbch(h_true, h_true, pci)
    lin_f, db_f = nmse_full(h_true, h_true)
    assert lin_p == pytest.approx(0.0, abs=1e-12)
    assert lin_f == pytest.approx(0.0, abs=1e-12)
    assert db_p <= -119.0
    assert db_f <= -119.0

    # Uniform 10% amplitude error -> NMSE = 0.01 (-20 dB)
    h_est = 1.1 * h_true
    lin_p, db_p = nmse_pbch(h_est, h_true, pci)
    lin_f, db_f = nmse_full(h_est, h_true)
    assert lin_p == pytest.approx(0.01, rel=1e-6)
    assert db_p == pytest.approx(-20.0, abs=1e-4)
    assert lin_f == pytest.approx(0.01, rel=1e-6)
    assert db_f == pytest.approx(-20.0, abs=1e-4)

    # Error placed ONLY outside PBCH REs should leave nmse_pbch == 0 while nmse_full > 0
    h_outside = h_true.copy()
    k_pbch, l_pbch = pbch_indices(pci)
    mask_pbch = np.zeros((240, 4), dtype=bool)
    mask_pbch[k_pbch, l_pbch] = True
    h_outside[~mask_pbch] += 1.0
    lin_p2, _ = nmse_pbch(h_outside, h_true, pci)
    lin_f2, _ = nmse_full(h_outside, h_true)
    assert lin_p2 == pytest.approx(0.0, abs=1e-12)
    assert lin_f2 > 0.1


def test_pbch_evm_percent() -> None:
    """Verify QPSK EVM % for ideal and perturbed constellations."""
    ideal = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128) / np.sqrt(2.0)
    assert pbch_evm_percent(ideal) == pytest.approx(0.0, abs=1e-12)

    # 10% radial perturbation -> 10% EVM
    perturbed = 1.1 * ideal
    assert pbch_evm_percent(perturbed) == pytest.approx(10.0, rel=1e-6)


def test_decode_pbch_with_ce_roundtrip() -> None:
    """Verify MMSE equalization + Polar SCL decoding recovers exact MIB & CRC-24C."""
    rng = np.random.default_rng(7)
    pci = 508
    ssb_index = 3
    sfn = 123
    hrf = 1
    mib = rng.integers(0, 2, size=24, dtype=np.uint8)

    bch_cw = bch_encode(mib=mib, sfn=sfn, hrf=hrf, l_max=8, idx_offset=0, pci=pci)
    pbch_syms = pbch_encode(bch_cw, pci=pci, v=ssb_index % 8)
    tx_grid = build_ssb_grid(pci=pci, i_bar_ssb=ssb_index, pbch_symbols=pbch_syms)

    # Smooth fading channel + high-SNR AWGN
    h_true = (0.8 + 0.6j) * np.ones((240, 4), dtype=np.complex128)
    nv = 1e-3
    noise = np.sqrt(nv / 2.0) * (
        rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))
    )
    rx_grid = h_true * tx_grid + noise

    res = decode_pbch_with_ce(
        rx_grid=rx_grid,
        h_est=h_true,
        pci=pci,
        ssb_index=ssb_index,
        noise_var=nv,
        l_max=8,
        list_size=8,
    )
    assert res["crc_ok"] is True
    assert res["block_error"] == 0
    assert res["evm_percent"] < 10.0
    assert np.array_equal(res["mib"], mib)
    assert res["sfn_lsb"] == (sfn & 0xF)
    assert res["hrf"] == hrf


def test_summarize_bler_mdr() -> None:
    """Verify MDR, Conditional/Overall BLER invariants, and n_detected == 0 NaN handling."""
    # Case 1: Zero detections -> conditional_bler_pct must be NaN, overall_bler == 100%
    none_detected = [
        {"detected": False, "pci_match": False, "block_error": 1, "nmse_pbch_db": -5.0, "nmse_full_db": -4.0},
        {"detected": False, "pci_match": False, "block_error": 1, "nmse_pbch_db": -3.0, "nmse_full_db": -2.0},
    ]
    agg0 = summarize_bler_mdr(none_detected)
    assert agg0["n_trials"] == 2
    assert agg0["n_detected"] == 0
    assert agg0["n_correct_pci"] == 0
    assert math.isnan(float(agg0["conditional_bler_pct"]))
    assert agg0["overall_bler_pct"] == pytest.approx(100.0)
    assert agg0["pss_sss_mdr_strict_pct"] == pytest.approx(100.0)
    assert agg0["pss_sss_mdr_nodetect_pct"] == pytest.approx(100.0)

    # Case 2: Mixed records (4 trials: 3 detected, 2 correct PCI, 2 CRC pass)
    mixed = [
        {"detected": True, "pci_match": True, "block_error": 0, "nmse_pbch_db": -15.0, "nmse_full_db": -14.0, "evm_percent": 8.0},
        {"detected": True, "pci_match": True, "block_error": 0, "nmse_pbch_db": -13.0, "nmse_full_db": -12.0, "evm_percent": 10.0},
        {"detected": True, "pci_match": False, "block_error": 1, "nmse_pbch_db": -5.0, "nmse_full_db": -4.0, "evm_percent": 40.0},
        {"detected": False, "pci_match": False, "block_error": 1, "nmse_pbch_db": -1.0, "nmse_full_db": -1.0, "evm_percent": float("nan")},
    ]
    agg = summarize_bler_mdr(mixed)
    assert agg["n_trials"] == 4
    assert agg["n_detected"] == 3
    assert agg["n_correct_pci"] == 2
    assert agg["pss_sss_mdr_strict_pct"] == pytest.approx(50.0)
    assert agg["pss_sss_mdr_nodetect_pct"] == pytest.approx(25.0)
    assert agg["conditional_bler_pct"] == pytest.approx(100.0 / 3.0)
    assert agg["overall_bler_pct"] == pytest.approx(50.0)
    assert agg["overall_bler_pct"] >= agg["conditional_bler_pct"]
    assert agg["mean_nmse_pbch_db"] == pytest.approx(-8.5)
    assert agg["mean_evm_pct"] == pytest.approx((8.0 + 10.0 + 40.0) / 3.0)


class _DummyHybridModel(nn.Module):
    """Small dummy PyTorch model exercising Conv2d, ConvTranspose2d, Linear, and MHA."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 8, kernel_size=3, padding=1)
        self.deconv = nn.ConvTranspose2d(8, 4, kernel_size=1)
        self.attn = nn.MultiheadAttention(embed_dim=16, num_heads=2, batch_first=True)
        self.fc = nn.Linear(16, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv(x))
        h = self.deconv(h)  # (B, 4, H, W)
        # Reshape spatial tokens to (B, H, 4*W) = (B, 240, 16) for W=4
        b, c, height, width = h.shape
        tokens = h.permute(0, 2, 1, 3).reshape(b, height, c * width)
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return self.fc(attn_out)


def test_profile_model_complexity() -> None:
    """Verify exact param count, positive MACs, flops == 2 * macs, and non-negative latency."""
    model = _DummyHybridModel()
    expected_params = sum(p.numel() for p in model.parameters())

    stats = profile_model_complexity(
        model=model,
        input_shape=(1, 2, 240, 4),
        device="cpu",
        warmup=1,
        runs=3,
    )
    assert stats["params"] == expected_params
    assert stats["params"] > 0
    assert stats["macs"] > 0
    assert stats["flops"] == 2 * stats["macs"]
    assert stats["latency_ms"] >= 0.0


def test_evaluate_synthetic_with_sionna_and_classical_baselines(tmp_path: Path) -> None:
    """Evaluate classical baselines + dummy DL callable on Sionna realizations and verify outputs."""
    cfg = ChannelConfig(
        models=("TDL-A", "TDL-C"),
        num_bursts=1,
        snr_db_range=(15.0, 15.0),
        delay_spread_ns_range=(30.0, 100.0),
        doppler_hz_range=(0.0, 10.0),
        seed=101,
    )
    gen = SionnaSSBChannelGenerator(cfg)
    rng = np.random.default_rng(101)
    mib = rng.integers(0, 2, size=24, dtype=np.uint8)

    def _make_3gpp_tx(params: RealizationParams) -> np.ndarray:
        bch_cw = bch_encode(mib=mib, sfn=10, hrf=0, l_max=8, idx_offset=0, pci=params.pci)
        pbch_syms = pbch_encode(bch_cw, pci=params.pci, v=params.ssb_index % 8)
        return build_ssb_grid(
            pci=params.pci, i_bar_ssb=params.ssb_index, pbch_symbols=pbch_syms
        ).astype(np.complex64)

    samples = gen.generate_batch(num_realizations=3, tx_grid_fn=_make_3gpp_tx)

    estimators = make_classical_estimators(pilot_mode="dmrs_only")
    # Add a dummy DL callable (wraps LS + slight smoothing) without importing src.models
    estimators["Dummy DL"] = lambda rx_grid, meta: estimate_ls_interp(
        rx_grid, int(meta["pci"]), int(meta["ssb_index"]), pilot_mode="dmrs_only"
    )

    trial_rows, summary_rows = evaluate_synthetic(
        samples=samples,
        estimators=estimators,
        out_dir=tmp_path,
        list_size=8,
    )

    assert len(trial_rows) == 3 * len(estimators)
    assert len(summary_rows) == len(estimators)

    for row in summary_rows:
        assert math.isfinite(float(row["NMSE_PBCH_dB"]))
        assert math.isfinite(float(row["NMSE_Full_dB"]))
        assert 0.0 <= float(row["Conditional_BLER_Pct"]) <= 100.0
        assert 0.0 <= float(row["Overall_BLER_Pct"]) <= 100.0
        assert float(row["Overall_BLER_Pct"]) >= float(row["Conditional_BLER_Pct"])

    assert (tmp_path / "eval_synthetic_trials.csv").is_file()
    assert (tmp_path / "eval_synthetic_summary.csv").is_file()
    assert (tmp_path / "nmse_vs_snr.png").is_file()
    assert (tmp_path / "bler_mdr_vs_snr.png").is_file()
    assert (tmp_path / "nmse_vs_snr.png").stat().st_size > 0
    assert (tmp_path / "bler_mdr_vs_snr.png").stat().st_size > 0


def test_evaluate_nrdump_smoke_readonly(tmp_path: Path) -> None:
    """Smoke test evaluate_nrdump on 1 NRdump capture, verifying read-only safety & outputs."""
    pairs = discover_nrdump_files(NRDUMP_ROOT)
    assert len(pairs) >= 1, f"No NRdump files found under {NRDUMP_ROOT}"

    first_dat, first_json = pairs[0]
    dat_before = _file_fingerprint(first_dat)
    json_before = _file_fingerprint(first_json)

    estimators = make_classical_estimators(pilot_mode="dmrs_only", include_oracle=False)

    raw_rows, sweep_rows = evaluate_nrdump(
        nrdump_root=NRDUMP_ROOT,
        estimators=estimators,
        snr_grid_db=[0.0, 10.0],
        repeats=1,
        out_dir=tmp_path,
        seed=42,
        max_captures=1,
    )

    # 1 capture * 2 windows * 2 estimators = 4 raw rows
    assert len(raw_rows) == 2 * len(estimators)
    for row in raw_rows:
        assert isinstance(row["crc_ok"], bool)
        if row["detected"]:
            assert math.isfinite(float(row["evm_percent"]))
            assert float(row["evm_percent"]) >= 0.0

    # 2 SNR points * 2 estimators = 4 sweep summary rows
    assert len(sweep_rows) == 2 * len(estimators)
    for row in sweep_rows:
        assert 0.0 <= float(row["Overall_BLER_Pct"]) <= 100.0
        assert 0.0 <= float(row["PSS_SSS_MDR_Strict_Pct"]) <= 100.0
        cond = float(row["Conditional_BLER_Pct"])
        if not math.isnan(cond):
            assert float(row["Overall_BLER_Pct"]) >= cond - 1e-9

    assert (tmp_path / "eval_nrdump_raw.csv").is_file()
    assert (tmp_path / "eval_nrdump_sweep.csv").is_file()
    assert (tmp_path / "nrdump_bler_vs_snr.png").is_file()
    assert (tmp_path / "nrdump_bler_vs_snr.png").stat().st_size > 0

    # Strictly read-only verification: NRdump files are 100% untouched
    assert _file_fingerprint(first_dat) == dat_before
    assert _file_fingerprint(first_json) == json_before
