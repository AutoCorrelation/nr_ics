"""Unit and smoke tests for Low-SNR Lightweight CE v1 simulation environment."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.utils.flop_counter import FlopCounterMode

from src.eval.low_snr_sim import (
    PerFrameOracleRefEstimator,
    PerfectCSIRefEstimator,
    build_classical_estimators,
    run_low_snr_benchmark,
)
from src.models.lightweight_ce import Complex12x3LiteGated, estimate_lightweight_model_flops
from src.standard.ssb import unvec_grid


def test_complex_12x3_lite_gated_shape_params_and_finite() -> None:
    torch.manual_seed(42)
    model = Complex12x3LiteGated()
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 50_000 <= n_params <= 60_000, f"Unexpected param count: {n_params}"

    base = torch.randn(4, 240, 3, dtype=torch.complex64)
    rp = torch.randn(4, 144, dtype=torch.complex64)
    with torch.no_grad():
        out = model(base, rp)
    assert out.shape == (4, 720), f"Unexpected shape: {tuple(out.shape)}"
    assert out.dtype == torch.complex64, f"Unexpected dtype: {out.dtype}"
    assert torch.isfinite(out.real).all() and torch.isfinite(out.imag).all()

    est_flops = estimate_lightweight_model_flops(model)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            _ = model(base[:1], rp[:1])
    mac_flops = int(fc.get_total_flops())
    assert 2_400_000 <= mac_flops <= 2_600_000, f"Unexpected FlopCounterMode FLOPs: {mac_flops}"
    assert mac_flops <= est_flops <= 2_700_000, f"Analytical {est_flops} vs MAC {mac_flops}"
    print(f"[PASS] shape/params/finite: params={n_params:,}, mac_flops={mac_flops:,}, est_flops={est_flops:,}")


def test_complex_12x3_lite_gated_exact_rms_scale_equivariance() -> None:
    torch.manual_seed(42)
    model = Complex12x3LiteGated(rms_scale_equivariant=True, use_gated_phase_derot=True)
    model.eval()
    base = torch.randn(4, 240, 3, dtype=torch.complex64)
    rp = torch.randn(4, 144, dtype=torch.complex64)
    with torch.no_grad():
        ref = model(base, rp)
        for scale in (0.05, 7.3):
            out_s = model(base * scale, rp * scale)
            err = (out_s - ref * scale).abs().max().item()
            rel_err = err / (ref.abs().max().item() * scale + 1e-12)
            assert err < 1e-4 or rel_err < 1e-4, f"Scale {scale}: max_err={err}, rel_err={rel_err}"
    print("[PASS] exact RMS scale-equivariance (scales 0.05 and 7.3)")


def test_complex_12x3_lite_gated_confidence_gate_behavior() -> None:
    torch.manual_seed(42)
    model = Complex12x3LiteGated(use_gated_phase_derot=True)
    model.eval()
    # Coherent pilot with constant STO slope -> high correlation
    k = torch.arange(144, dtype=torch.float32)
    clean_rp = torch.polar(torch.ones(8, 144), 0.1 * k[None, :]).to(torch.complex64)
    # Independent random noise -> low correlation
    noisy_rp = torch.randn(8, 144, dtype=torch.complex64)

    s_clean = model.compute_gate_stats(clean_rp)
    s_noisy = model.compute_gate_stats(noisy_rp)
    for k_name in ("mean_gf", "mean_gt"):
        assert 0.0 < s_clean[k_name] < 1.0, f"Gate out of (0,1): {s_clean}"
        assert 0.0 < s_noisy[k_name] < 1.0, f"Gate out of (0,1): {s_noisy}"
    assert s_clean["mean_gf"] > s_noisy["mean_gf"], f"Expected gf clean > noisy: {s_clean} vs {s_noisy}"
    assert s_clean["mean_gt"] > s_noisy["mean_gt"], f"Expected gt clean > noisy: {s_clean} vs {s_noisy}"
    print(f"[PASS] confidence gate behavior: clean={s_clean}, noisy={s_noisy}")


def test_low_snr_sim_v1_smoke_and_v2_hooks() -> None:
    torch.manual_seed(42)
    dev = "cpu"
    H_tr = torch.randn(32, 240, 3, dtype=torch.complex64)
    H_te = torch.randn(16, 240, 3, dtype=torch.complex64)
    pci_te = torch.arange(16, dtype=torch.long) % 4

    classical, _, _ = build_classical_estimators(H_tr, grid_mode="pbch_symbols", device=dev)
    estimators = classical + [PerFrameOracleRefEstimator(), PerfectCSIRefEstimator()]

    # Profile complexity on CPU (batch_size=1)
    rp_1 = torch.randn(1, 144, dtype=torch.complex64)
    pci_1 = torch.tensor([0], dtype=torch.long)
    prof = estimators[0].profile_complexity(rp_1, pci_1, sigma2=1.0, warmup=2, iters=5)
    assert prof["cpu_mean_us"] is not None and prof["cpu_mean_us"] > 0.0
    assert prof["slot_budget_pct"] is not None and prof["slot_budget_pct"] >= 0.0

    # Smoke test v1 single-burst evaluation
    res = run_low_snr_benchmark(
        estimators=estimators,
        H_test=H_te,
        pci_test=pci_te,
        snr_list=[-6.0, -4.0],
        decode_batch_size=16,
        device=dev,
        seed=42,
        scenario_name="synthetic_smoke",
    )
    assert len(res["rows"]) == len(estimators) * 2
    assert len(res["primary_window_summary"]) == len(estimators)
    expected_keys = {
        "scenario", "snr_db", "method", "category", "nmse_pbch_db",
        "nmse_full_db", "crc_pass_rate", "bler", "mib_exact_match",
        "evm_pct", "n_errors", "n_trials",
    }
    assert expected_keys.issubset(res["rows"][0].keys())

    # Verify v2 extension hooks explicitly raise NotImplementedError
    for kwargs in ({"num_bursts_combine": 4}, {"ce_error_var_mode": "re_calibrated"}):
        raised = False
        try:
            run_low_snr_benchmark(
                estimators=estimators[:1],
                H_test=H_te,
                pci_test=pci_te,
                snr_list=[-4.0],
                decode_batch_size=16,
                device=dev,
                **kwargs,
            )
        except NotImplementedError:
            raised = True
        assert raised, f"Expected NotImplementedError for {kwargs}"

    # Verify unvec_grid consistency for reference sanity
    assert unvec_grid(torch.zeros(2, 720, dtype=torch.complex64), 240, 3).shape == (2, 240, 3)
    print(f"[PASS] v1 smoke & v2 hooks (OAI filt8 CPU mean={prof['cpu_mean_us']:.2f} us)")


def main() -> None:
    test_complex_12x3_lite_gated_shape_params_and_finite()
    test_complex_12x3_lite_gated_exact_rms_scale_equivariance()
    test_complex_12x3_lite_gated_confidence_gate_behavior()
    test_low_snr_sim_v1_smoke_and_v2_hooks()
    print("\nALL LOW-SNR SIM TESTS PASSED")


if __name__ == "__main__":
    main()
