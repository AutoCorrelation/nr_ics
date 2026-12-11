"""Unit tests for run_06_cdlc_ood core utilities (CFO/STO helper & NRdump DD-NMSE)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.eval.evaluator import make_classical_estimators
from src.eval.metrics import decode_pbch_with_ce
from src.eval.nrdump_dd import compute_pbch_dd_nmse_db, evaluate_nrdump_dd_nmse
from src.features.dump_aware import apply_residual_cfo_sto
from src.standard.bch import bch_encode, pbch_encode
from src.standard.sequences import build_ssb_grid


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", [(240, 4), (2, 240, 4)])
def test_apply_residual_cfo_sto_phase_identity_and_snr(
    dtype: type[np.complexfloating], shape: tuple[int, ...]
) -> None:
    """Verify exact phase shift, zero-impairment identity, dtype, and SNR preservation."""
    rng = np.random.default_rng(2026)
    tx = (
        (rng.choice([-1.0, 1.0], size=(240, 4)) + 1j * rng.choice([-1.0, 1.0], size=(240, 4)))
        / math.sqrt(2.0)
    )
    h_true = (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ) / math.sqrt(2.0)
    noise = 0.05 * (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ) / math.sqrt(2.0)
    tx_bcast = tx[None, :, :] if len(shape) == 3 else tx
    rx_grid = (h_true * tx_bcast + noise).astype(dtype)
    h_true = h_true.astype(dtype)

    # Zero CFO/STO must be exact identity
    rx_id, h_id = apply_residual_cfo_sto(rx_grid, h_true, cfo_hz=0.0, sto_samples=0.0)
    assert rx_id.dtype == rx_grid.dtype
    assert h_id.dtype == h_true.dtype
    np.testing.assert_allclose(rx_id, rx_grid, atol=1e-7)
    np.testing.assert_allclose(h_id, h_true, atol=1e-7)

    # Non-zero CFO/STO
    cfo_hz = 1250.0
    sto_samples = -3.25
    scs_hz = 30e3
    n_fft = 1024
    rx_imp, h_imp = apply_residual_cfo_sto(
        rx_grid, h_true, cfo_hz=cfo_hz, sto_samples=sto_samples, scs_hz=scs_hz, n_fft=n_fft
    )
    assert rx_imp.dtype == rx_grid.dtype
    assert h_imp.dtype == h_true.dtype
    assert rx_imp.shape == shape
    assert h_imp.shape == shape

    t_sym = 1e-3 / (14.0 * (scs_hz / 15e3))
    k = np.arange(240, dtype=np.float64)[:, None]
    l = np.arange(4, dtype=np.float64)[None, :]
    expected_factor = np.exp(
        1j * (2.0 * np.pi * cfo_hz * t_sym * l - 2.0 * np.pi * sto_samples / float(n_fft) * k)
    )
    if len(shape) == 3:
        expected_factor = expected_factor[None, :, :]

    tol = 1e-5 if dtype == np.complex64 else 1e-12
    np.testing.assert_allclose(rx_imp, rx_grid * expected_factor, rtol=tol, atol=tol)
    np.testing.assert_allclose(h_imp, h_true * expected_factor, rtol=tol, atol=tol)

    # SNR preservation: |rx_imp - h_imp * tx| == |rx_grid - h_true * tx|
    err_before = np.abs(rx_grid - h_true * tx_bcast)
    err_after = np.abs(rx_imp - h_imp * tx_bcast)
    np.testing.assert_allclose(err_after, err_before, rtol=tol, atol=tol)


def test_apply_residual_cfo_sto_validation() -> None:
    """Verify input validation errors in apply_residual_cfo_sto."""
    g = np.zeros((240, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match="shape"):
        apply_residual_cfo_sto(np.zeros((10, 4), dtype=np.complex128), g, 0.0, 0.0)
    with pytest.raises(ValueError, match="must match"):
        apply_residual_cfo_sto(g, np.zeros((2, 240, 4), dtype=np.complex128), 0.0, 0.0)
    with pytest.raises(ValueError, match="scs_hz"):
        apply_residual_cfo_sto(g, g, 0.0, 0.0, scs_hz=0.0)
    with pytest.raises(ValueError, match="n_fft"):
        apply_residual_cfo_sto(g, g, 0.0, 0.0, n_fft=128)


@pytest.mark.parametrize("l_max,idx_offset", [(8, 0), (8, 16), (4, 0)])
def test_compute_pbch_dd_nmse_db_noiseless_3gpp_exact(l_max: int, idx_offset: int) -> None:
    """Verify bit-exact 3GPP PBCH re-encoding yields DD-NMSE < -90 dB on noiseless grid."""
    rng = np.random.default_rng(101 + idx_offset)
    pci = 718
    ssb_index = 1 if l_max == 8 else 2
    sfn = 345
    hrf = 1
    mib = rng.integers(0, 2, size=24, dtype=np.uint8)
    v = (ssb_index % 4) if l_max == 4 else (ssb_index % 8)

    bch_cw = bch_encode(
        mib=mib, sfn=sfn, hrf=hrf, l_max=l_max, idx_offset=idx_offset, pci=pci
    )
    x_pbch = pbch_encode(bch_cw, pci=pci, v=v)
    tx_grid = build_ssb_grid(pci=pci, i_bar_ssb=v, pbch_symbols=x_pbch)

    h_true = (
        rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))
    ) / math.sqrt(2.0)
    rx_grid = h_true * tx_grid

    dec = decode_pbch_with_ce(
        rx_grid=rx_grid,
        h_est=h_true,
        pci=pci,
        ssb_index=ssb_index,
        noise_var=1e-6,
        l_max=l_max,
        list_size=8,
    )
    assert dec["crc_ok"] is True

    dd_db = compute_pbch_dd_nmse_db(
        rx_grid=rx_grid,
        h_est=h_true,
        pci=pci,
        ssb_index=ssb_index,
        mib_bits=dec["mib"],
        sfn=int(dec["sfn_lsb"]),
        hrf=int(dec["hrf"]),
        l_max=l_max,
        idx_offset=idx_offset,
    )
    assert dd_db < -90.0


def test_evaluate_nrdump_dd_nmse_real_smoke() -> None:
    """Verify Read-Only NRdump DD-NMSE evaluator on 1 real 40 ms capture."""
    nrdump_root = Path("NRdump")
    if not nrdump_root.is_dir():
        pytest.skip("NRdump directory not present")

    estimators = make_classical_estimators(pilot_mode="dmrs_only", include_oracle=False)
    res = evaluate_nrdump_dd_nmse(
        estimators=estimators,
        nrdump_root=nrdump_root,
        max_captures=1,
    )

    assert set(res.keys()) == {"summary", "by_operator", "rows"}
    assert len(res["rows"]) == 2 * len(estimators)

    ls_sum = res["summary"]["LS + 2D Interp"]
    assert ls_sum["n_windows"] == 2
    assert ls_sum["n_detected"] == 2
    assert ls_sum["n_crc_pass"] == 2
    assert ls_sum["crc_pass_pct"] == pytest.approx(100.0)
    assert math.isfinite(ls_sum["mean_evm_pct"])
    assert ls_sum["mean_dd_nmse_db"] < -0.5

    lmmse_sum = res["summary"]["Practical 2D LMMSE"]
    assert lmmse_sum["n_windows"] == 2
    assert lmmse_sum["n_crc_pass"] == 2
    assert math.isfinite(lmmse_sum["mean_evm_pct"])
    assert lmmse_sum["mean_dd_nmse_db"] < -1.0

    # Operator normalization check
    ops = set(res["by_operator"]["LS + 2D Interp"].keys())
    assert ops.issubset({"LGU", "SKT", "KT"})
    assert len(ops) == 1
