from __future__ import annotations

import math

import pytest
import torch

from src.baselines.estimators import (
    LSChannelEstimator,
    NominalMismatchedLMMSE2DEstimator,
    OracleLMMSEEstimator,
    PluginLMMSE1DEstimator,
    PluginLMMSE2DEstimator,
)
from src.data.dataset import (
    ChronologicalSplit,
    SSBChannelDataset,
    load_channel_cache,
    save_channel_cache,
    split_chronological,
    verify_zero_leakage,
)
from src.data.tdl_generator import generate_tdl_ssb_sequence
from src.standard.ssb import SSBGridSpec, vec_grid


def _nmse(h_hat: torch.Tensor, h_true: torch.Tensor) -> float:
    err = torch.sum((h_hat - h_true).abs() ** 2, dim=-1)
    ref = torch.sum(h_true.abs() ** 2, dim=-1)
    return float(torch.mean(err / ref).item())


def test_tdl_generator_shapes_power_and_determinism() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    d1 = generate_tdl_ssb_sequence(
        tdl_model="B",
        num_frames=64,
        grid_mode="pbch_symbols",
        nonstationary_drift=True,
        chunk_frames=16,
        seed=42,
        device=dev,
    )
    d2 = generate_tdl_ssb_sequence(
        tdl_model="B",
        num_frames=64,
        grid_mode="pbch_symbols",
        nonstationary_drift=True,
        chunk_frames=16,
        seed=42,
        device=dev,
    )
    assert d1["H"].shape == (64, 240, 3)
    assert d1["H"].dtype == torch.complex64
    assert d1["H"].device.type == "cpu"
    assert torch.equal(d1["time_index"], torch.arange(64))
    assert torch.equal(d1["trajectory_id"], torch.zeros(64, dtype=torch.long))
    assert torch.allclose(d1["H"], d2["H"])

    mean_power = float(torch.mean(d1["H"].abs() ** 2).item())
    assert abs(mean_power - 1.0) < 1e-4

    d_full = generate_tdl_ssb_sequence(
        tdl_model="D",
        num_frames=32,
        grid_mode="full_ssb",
        nonstationary_drift=False,
        chunk_frames=16,
        seed=42,
        device=dev,
    )
    assert d_full["H"].shape == (32, 240, 4)
    assert d_full["H"].dtype == torch.complex64


def test_chronological_split_zero_leakage_and_cache(tmp_path) -> None:
    data = {
        "H": torch.randn(100, 240, 3, dtype=torch.complex64),
        "time_index": torch.arange(100, dtype=torch.long),
        "trajectory_id": torch.zeros(100, dtype=torch.long),
    }
    split = split_chronological(data, num_train=70, num_val=15, num_test=15)
    assert verify_zero_leakage(split) is True
    assert split.train["H"].shape[0] == 70
    assert split.val["time_index"][0].item() == 70
    assert split.test["time_index"][0].item() == 85

    # Overlap between train and val must raise ValueError
    bad_overlap = ChronologicalSplit(
        train={
            "H": data["H"][:10],
            "time_index": torch.arange(10),
            "trajectory_id": torch.zeros(10, dtype=torch.long),
        },
        val={
            "H": data["H"][5:15],
            "time_index": torch.arange(5, 15),
            "trajectory_id": torch.zeros(10, dtype=torch.long),
        },
        test={
            "H": data["H"][15:25],
            "time_index": torch.arange(15, 25),
            "trajectory_id": torch.zeros(10, dtype=torch.long),
        },
    )
    with pytest.raises(ValueError, match="Data leakage"):
        verify_zero_leakage(bad_overlap)

    # Non-chronological ordering (val earlier than train) must raise ValueError
    bad_order = ChronologicalSplit(
        train={
            "H": data["H"][20:30],
            "time_index": torch.arange(20, 30),
            "trajectory_id": torch.zeros(10, dtype=torch.long),
        },
        val={
            "H": data["H"][0:10],
            "time_index": torch.arange(0, 10),
            "trajectory_id": torch.zeros(10, dtype=torch.long),
        },
        test={
            "H": data["H"][30:40],
            "time_index": torch.arange(30, 40),
            "trajectory_id": torch.zeros(10, dtype=torch.long),
        },
    )
    with pytest.raises(ValueError, match="Data leakage"):
        verify_zero_leakage(bad_order)

    # Dataset and cache round-trip
    ds = SSBChannelDataset(split.train)
    assert len(ds) == 70
    item = ds[0]
    assert item["H"].shape == (240, 3)

    cache_file = tmp_path / "tdl_cache.pt"
    save_channel_cache(cache_file, data)
    loaded = load_channel_cache(cache_file)
    assert torch.equal(loaded["H"], data["H"])


def test_ls_and_full_ssb_shapes() -> None:
    for mode in ("pbch_symbols", "full_ssb"):
        spec = SSBGridSpec(pci=0, grid_mode=mode, device="cpu")
        ls = LSChannelEstimator(spec)
        assert ls.W_ls.shape == (spec.n_subcarriers * spec.n_symbols, 144)

        # Constant channel across all REs -> noiseless LS interpolation must be exact
        B = 4
        H = torch.ones((B, spec.n_subcarriers, spec.n_symbols), dtype=torch.complex64) * (1.5 - 0.5j)
        H_vec = vec_grid(H)
        r_p = H_vec[:, spec.pilot_flat_indices]
        h_hat = ls.estimate(r_p)
        assert h_hat.shape == (B, spec.n_subcarriers * spec.n_symbols)
        assert h_hat.dtype == torch.complex64
        assert torch.allclose(h_hat, H_vec, atol=1e-5)


def test_baselines_nmse_hierarchy_on_tdl() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    data = generate_tdl_ssb_sequence(
        tdl_model="B",
        num_frames=800,
        delay_spread_s=100e-9,
        speed_kmh=30.0,
        grid_mode="pbch_symbols",
        nonstationary_drift=False,
        chunk_frames=400,
        seed=42,
        device=dev,
    )
    split = split_chronological(data, num_train=600, num_val=100, num_test=100)
    spec = SSBGridSpec(pci=0, grid_mode="pbch_symbols", device="cpu")

    H_train_grid = split.train["H"]
    H_test_grid = split.test["H"]
    H_train_vec = vec_grid(H_train_grid)
    H_test_vec = vec_grid(H_test_grid)

    gen = torch.Generator(device="cpu").manual_seed(42)
    _, r_p_test, sigma2 = spec.transmit_pilots(H_test_grid, snr_db=15.0, generator=gen)

    ls_est = LSChannelEstimator(spec)
    plugin_2d = PluginLMMSE2DEstimator().fit(H_train_vec, spec.pilot_flat_indices)
    nominal_2d = NominalMismatchedLMMSE2DEstimator(spec)
    plugin_1d = PluginLMMSE1DEstimator().fit(H_train_grid, spec)

    h_ls = ls_est.estimate(r_p_test)
    h_1d = plugin_1d.estimate(r_p_test, sigma2)
    h_nom = nominal_2d.estimate(r_p_test, sigma2)
    h_2d = plugin_2d.estimate(r_p_test, sigma2)
    h_pop_oracle = OracleLMMSEEstimator.estimate_test_population_oracle(
        H_test_vec, r_p_test, spec.pilot_flat_indices, sigma2
    )
    h_frame_oracle = OracleLMMSEEstimator.estimate_per_frame_oracle(
        H_test_vec, r_p_test, spec.pilot_flat_indices, sigma2
    )

    assert OracleLMMSEEstimator.is_oracle_reference is True
    for h_hat in (h_ls, h_1d, h_nom, h_2d, h_pop_oracle, h_frame_oracle):
        assert h_hat.shape == H_test_vec.shape
        assert h_hat.dtype == torch.complex64

    nmse_ls = _nmse(h_ls, H_test_vec)
    nmse_1d = _nmse(h_1d, H_test_vec)
    nmse_nom = _nmse(h_nom, H_test_vec)
    nmse_2d = _nmse(h_2d, H_test_vec)
    nmse_pop = _nmse(h_pop_oracle, H_test_vec)
    nmse_frame = _nmse(h_frame_oracle, H_test_vec)

    assert nmse_frame <= nmse_pop <= nmse_2d + 1e-4
    assert nmse_2d < nmse_ls
    assert nmse_1d < nmse_ls
    assert nmse_nom < nmse_ls


def test_per_frame_rank1_oracle_exact_matrix_and_multi_pci() -> None:
    """Verify Eq. (44) rank-1 matrix equivalence and Eq. (45) analytical NMSE across multi-PCI."""
    torch.manual_seed(42)
    B, N, M = 16, 240, 3
    H_grid = torch.complex(torch.randn(B, N, M), torch.randn(B, N, M)) / math.sqrt(2.0)
    H_vec = vec_grid(H_grid)
    pci = torch.tensor([0, 1, 2, 3] * (B // 4), dtype=torch.long)
    sigma2 = 0.25

    r_p = torch.empty((B, 144), dtype=torch.complex64)
    expected = torch.empty_like(H_vec)
    gen = torch.Generator(device="cpu").manual_seed(123)
    for t in range(B):
        v = int(pci[t].item()) % 4
        spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device="cpu")
        p_idx = spec.pilot_flat_indices
        h_t = H_vec[t].to(torch.complex128)
        hp_t = h_t[p_idx]
        z_t = torch.complex(
            torch.randn(144, generator=gen, dtype=torch.float64),
            torch.randn(144, generator=gen, dtype=torch.float64),
        ) * math.sqrt(sigma2 / 2.0)
        rp_t = hp_t + z_t
        r_p[t] = rp_t.to(torch.complex64)

        # Explicit full matrix solve: W*(t) = h(t) h_p(t)^H (h_p(t) h_p(t)^H + sigma2 I)^{-1}
        Sigma_yy = torch.outer(hp_t, hp_t.conj()) + sigma2 * torch.eye(144, dtype=torch.complex128)
        W_star = torch.linalg.solve(Sigma_yy.T, torch.outer(h_t, hp_t.conj()).T).T
        expected[t] = (W_star @ rp_t).to(torch.complex64)

    pred = OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(
        H_vec, r_p, pci=pci, sigma2=sigma2, grid_mode="pbch_symbols"
    )
    assert torch.allclose(pred, expected, atol=1e-5, rtol=1e-5)

    # Verify Eq. (45) analytical bound closely matches Monte Carlo average over many noise draws
    theory = OracleLMMSEEstimator.theoretical_per_frame_oracle_nmse_multi_pci(
        H_vec, pci=pci, sigma2=sigma2, grid_mode="pbch_symbols"
    )
    mc_num = 0.0
    mc_den = float(torch.sum(H_vec.abs().pow(2)).item())
    n_mc = 400
    for _ in range(n_mc):
        r_p_mc = torch.empty((B, 144), dtype=torch.complex64)
        for v in range(4):
            idx = torch.nonzero(pci % 4 == v, as_tuple=False).squeeze(-1)
            spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device="cpu")
            hp_v = H_vec[idx][:, spec.pilot_flat_indices]
            z_v = torch.complex(
                torch.randn(hp_v.shape, generator=gen),
                torch.randn(hp_v.shape, generator=gen),
            ) * math.sqrt(sigma2 / 2.0)
            r_p_mc[idx] = hp_v + z_v
        pred_mc = OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(
            H_vec, r_p_mc, pci=pci, sigma2=sigma2, grid_mode="pbch_symbols"
        )
        mc_num += float(torch.sum((pred_mc - H_vec).abs().pow(2)).item())
    mc_nmse = (mc_num / n_mc) / mc_den
    assert abs(mc_nmse - theory["nmse_full"]) / theory["nmse_full"] < 0.03
