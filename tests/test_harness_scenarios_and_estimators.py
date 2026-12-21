"""Unit and integration tests for reusable scenario presets, impairments, and classical estimators."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.baselines import (
    Q14_SCALE,
    Empirical2DLMMSELowerBound,
    LSChannelEstimator,
    MultiShiftEstimatorWrapper,
    OAIFilt8FIREstimator,
    OracleLMMSEEstimator,
)
from src.data import (
    apply_sto_cfo_impairments,
    generate_scenario_dataset,
    get_scenario_config,
    list_scenarios,
    sample_stratified_pci,
    split_by_trajectory,
    verify_zero_leakage,
)
from src.eval import evaluate_scenario_estimators, generate_noisy_pilots_multi_pci
from src.standard.ssb import SSBGridSpec, vec_grid
from src.utils.config import load_config


def test_scenario_presets_and_json_configs() -> None:
    names = list_scenarios()
    assert "tdl_b_urban" in names
    assert "tdl_d_highspeed" in names

    b_cfg = get_scenario_config("tdl_b_urban")
    assert b_cfg.tdl_model == "B"
    assert b_cfg.delay_spread_range_s == (100e-9, 300e-9)
    assert b_cfg.speed_range_kmh == (5.0, 40.0)
    assert b_cfg.sto_max_samples == 6.0
    assert b_cfg.sto_n_fft == 512
    assert b_cfg.cfo_max_deg_per_sym == 25.0

    d_cfg = get_scenario_config("tdl_d_highspeed")
    assert d_cfg.tdl_model == "D"
    assert d_cfg.delay_spread_range_s == (30e-9, 100e-9)
    assert d_cfg.speed_range_kmh == (120.0, 300.0)

    root = Path(__file__).resolve().parents[1]
    cfg_b_json = load_config(root / "configs" / "scenario_tdl_b_urban.json")
    cfg_d_json = load_config(root / "configs" / "scenario_tdl_d_highspeed.json")
    assert cfg_b_json["scenario"] == "tdl_b_urban"
    assert cfg_d_json["scenario"] == "tdl_d_highspeed"


def test_stratified_pci_sampling_exact_balance() -> None:
    pcis = sample_stratified_pci(400, seed=42)
    pcis_repeat = sample_stratified_pci(400, seed=42)
    assert torch.equal(pcis, pcis_repeat)
    assert int(pcis.min().item()) >= 0
    assert int(pcis.max().item()) <= 1007
    shifts = pcis % 4
    for v in range(4):
        assert int((shifts == v).sum().item()) == 100


def test_sto_cfo_impairments_exact_phase_and_unit_modulus() -> None:
    H = torch.ones((2, 240, 3), dtype=torch.complex64)
    # Zero impairments -> exact identity
    H_zero = apply_sto_cfo_impairments(H, sto_samples=0.0, cfo_deg_per_sym=0.0, n_fft=512)
    assert torch.allclose(H_zero, H, atol=1e-6)

    sto = torch.tensor([4.0, -3.5], dtype=torch.float32)
    cfo = torch.tensor([15.0, -20.0], dtype=torch.float32)
    H_imp = apply_sto_cfo_impairments(
        H, sto_samples=sto, cfo_deg_per_sym=cfo, symbol_indices=(1, 2, 3), n_fft=512
    )
    # Unit modulus preserved everywhere
    assert torch.allclose(H_imp.abs(), torch.ones_like(H_imp.real), atol=1e-6)

    # Check subcarrier phase step (k -> k+1) and symbol phase step (m -> m+1)
    for b in range(2):
        freq_ratio = H_imp[b, 1:, 0] * H_imp[b, :-1, 0].conj()
        expected_freq = torch.exp(torch.tensor(-1j * 2.0 * math.pi * float(sto[b]) / 512.0))
        assert torch.allclose(freq_ratio, expected_freq.expand_as(freq_ratio), atol=1e-5)

        time_ratio = H_imp[b, 0, 1:] * H_imp[b, 0, :-1].conj()
        expected_time = torch.exp(torch.tensor(1j * float(cfo[b]) * math.pi / 180.0))
        assert torch.allclose(time_ratio, expected_time.expand_as(time_ratio), atol=1e-5)


@pytest.mark.parametrize("grid_mode", ["pbch_symbols", "full_ssb"])
def test_ls_and_oai_fir_estimators_all_pci_shifts(grid_mode: str) -> None:
    for v in range(4):
        spec = SSBGridSpec(pci=v, grid_mode=grid_mode, device="cpu")
        ls_hold = LSChannelEstimator(spec, boundary_mode="hold", use_q14=True)
        ls_extrap = LSChannelEstimator(spec, boundary_mode="extrap", use_q14=True)
        fir = OAIFilt8FIREstimator(spec, use_q14=True)

        # Verify Q14 quantization on FIR weights
        scaled = fir.W_fir.real * float(Q14_SCALE)
        assert torch.allclose(scaled, torch.round(scaled), atol=1e-4)

        # Constant channel must be reconstructed cleanly on PBCH REs (and full grid)
        H = torch.ones((4, spec.n_subcarriers, spec.n_symbols), dtype=torch.complex64) * (0.8 - 1.2j)
        H_vec = vec_grid(H)
        r_p = H_vec[:, spec.pilot_flat_indices]

        for est in (ls_hold, ls_extrap, fir):
            h_hat = est.estimate(r_p)
            assert h_hat.shape == H_vec.shape
            assert h_hat.dtype == torch.complex64
            assert torch.allclose(h_hat[:, spec.pbch_flat_indices], H_vec[:, spec.pbch_flat_indices], atol=1e-3)


def test_empirical_2d_lmmse_matches_oracle_and_handles_mixed_pci() -> None:
    torch.manual_seed(42)
    B = 64
    H = (torch.randn(B, 240, 3) + 1j * torch.randn(B, 240, 3)).to(torch.complex64) / math.sqrt(2.0)
    H_vec = vec_grid(H)
    sigma2 = 0.1

    emp = Empirical2DLMMSELowerBound(grid_mode="pbch_symbols").fit(H_vec)
    assert emp.is_oracle_reference is True

    # Fixed PCI=2 must match OracleLMMSEEstimator.estimate_test_population_oracle exactly
    spec2 = SSBGridSpec(pci=2, grid_mode="pbch_symbols", device="cpu")
    r_p_2 = H_vec[:, spec2.pilot_flat_indices]
    pred_emp = emp.estimate(r_p_2, sigma2=sigma2, pci=2)
    pred_oracle = OracleLMMSEEstimator.estimate_test_population_oracle(
        H_vec, r_p_2, spec2.pilot_flat_indices, sigma2=sigma2
    )
    assert torch.allclose(pred_emp, pred_oracle, atol=1e-5)

    # Mixed stratified PCI batch
    pci = sample_stratified_pci(B, seed=42)
    r_p_mix, _, _ = generate_noisy_pilots_multi_pci(H, pci=pci, snr_db=10.0, seed=42, device="cpu")
    pred_mix = emp.estimate(r_p_mix, sigma2=sigma2, pci=pci)
    assert pred_mix.shape == H_vec.shape

    # MultiShiftEstimatorWrapper matches per-v direct estimation bit-for-bit
    fir_multi = MultiShiftEstimatorWrapper(
        lambda s: OAIFilt8FIREstimator(s, use_q14=True),
        grid_mode="pbch_symbols",
        device="cpu",
    )
    pred_fir_mix = fir_multi.estimate(r_p_mix, pci=pci)
    for v in range(4):
        mask = (pci % 4) == v
        direct = OAIFilt8FIREstimator(SSBGridSpec(pci=v, grid_mode="pbch_symbols")).estimate(r_p_mix[mask])
        assert torch.allclose(pred_fir_mix[mask], direct, atol=1e-6)


@pytest.mark.parametrize("scenario_name", ["tdl_b_urban", "tdl_d_highspeed"])
def test_scenario_generation_split_and_estimator_harness(scenario_name: str) -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    data = generate_scenario_dataset(
        scenario=scenario_name,
        num_trajectories=80,
        frames_per_traj=2,
        apply_impairments=True,
        stratify_pci=True,
        num_param_buckets=4,
        seed=42,
        device=dev,
    )
    assert data["H"].shape == (160, 240, 3)
    assert data["H_clean"].shape == (160, 240, 3)
    assert data["pci"].shape == (160,)
    assert abs(float(torch.mean(data["H"].abs() ** 2).item()) - 1.0) < 1e-3

    cfg = get_scenario_config(scenario_name)
    assert float(data["delay_spread_s"].min().item()) >= cfg.delay_spread_range_s[0] - 1e-12
    assert float(data["delay_spread_s"].max().item()) <= cfg.delay_spread_range_s[1] + 1e-12
    assert float(data["speed_kmh"].min().item()) >= cfg.speed_range_kmh[0] - 1e-5
    assert float(data["speed_kmh"].max().item()) <= cfg.speed_range_kmh[1] + 1e-5
    assert float(data["sto_samples"].abs().max().item()) <= cfg.sto_max_samples + 1e-6
    assert float(data["cfo_deg_per_sym"].abs().max().item()) <= cfg.cfo_max_deg_per_sym + 1e-6

    split = split_by_trajectory(data, num_train_traj=50, num_val_traj=10, num_test_traj=20)
    assert verify_zero_leakage(split) is True
    assert split.train["H"].shape[0] == 100
    assert split.val["H"].shape[0] == 20
    assert split.test["H"].shape[0] == 40
    assert split.test["pci"].shape[0] == 40

    # Ensure trajectories are strictly disjoint across splits
    tr_t = set(split.train["trajectory_id"].tolist())
    va_t = set(split.val["trajectory_id"].tolist())
    te_t = set(split.test["trajectory_id"].tolist())
    assert tr_t.isdisjoint(va_t) and tr_t.isdisjoint(te_t) and va_t.isdisjoint(te_t)

    # Evaluate reusable estimator suite on test split
    rows = evaluate_scenario_estimators(
        H_test=split.test["H"],
        pci_test=split.test["pci"],
        snr_list=[0.0, 15.0],
        grid_mode="pbch_symbols",
        device=dev,
        seed=42,
    )
    by_key = {(r["snr_db"], r["method"]): r for r in rows}
    for snr in (0.0, 15.0):
        ls_db = by_key[(snr, "LS + 1D Linear")]["nmse_pbch_db"]
        fir_db = by_key[(snr, "LS + FIR (OAI filt8)")]["nmse_pbch_db"]
        lmmse_db = by_key[(snr, "Empirical 2D-LMMSE [Lower Bound]")]["nmse_pbch_db"]
        assert lmmse_db < ls_db
        assert lmmse_db < fir_db
