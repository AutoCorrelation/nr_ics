"""Unit and integration tests for the fair 398-RE TDL benchmark & BLER pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from src.standard.bch import bch_encode, bch_polar_decode_batch, pbch_encode
from src.eval.metrics import decode_pbch_batch_with_ce, decode_pbch_with_ce
from src.features.pilots import (
    build_one_layer_input_features,
    compute_one_layer_preproc_flops,
    extract_pbch_576_from_grid,
    get_pilot_indices,
    ls_interp_pci_flat_to_grid_6ch,
    scatter_pbch_576_to_grid,
)
from src.models.factory import build_model, count_parameters
from src.models.simple_mlp_243 import extract_pbch_576_torch
from src.models.yednn import YeDNN
from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    build_ssb_grid,
    pbch_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "benchmark_fair_398re_tdl.json"

SOURCE_VAL_H5 = (
    REPO_ROOT
    / "results"
    / "dataset_tdl_bcd_source_val"
    / "dataset_tdl_bcd_source_val.h5"
)
COV_CAL_H5 = (
    REPO_ROOT
    / "results"
    / "dataset_tdl_bcd_source_val"
    / "dataset_tdl_ae_cov_cal.h5"
)
ID_TEST_H5 = (
    REPO_ROOT
    / "results"
    / "dataset_tdl_bcd_ae"
    / "dataset_tdl_bcd_id_test.h5"
)

_EXPECTED_PARAM_COUNTS = {
    "reesnet_398_pci": 24370,
    "mlpmixer_398_pci": 60392,
    "vit_blind_398_pci": 155160,
    "olp_398_ls_interp_pci_linear": 2217600,
    "olp_398_ls_interp_pci_mlp1": 1576576,
    "yednn_398_pci_drop00": 1350190,
    "yednn_398_pci_drop01": 1350190,
}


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


def _decode_str_array(arr: np.ndarray) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]


def test_ls_interp_pci_features_flops_and_grid_6ch() -> None:
    """Verify ls_interp_pci dims, untouched PCI one-hot, FLOPs, and 6ch reshape."""
    h_true = _make_smooth_channel(seed=7, scale=2.5)
    for pci in (0, 1, 2, 3, 1007):
        ssb_index = pci % 8
        tx_grid = build_ssb_grid(pci=pci, i_bar_ssb=ssb_index)
        rx_grid = tx_grid * h_true

        feat_398_none = build_one_layer_input_features(
            rx_grid=rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_true,
            pilot_mode="dmrs_pss_sss",
            input_mode="ls_interp_pci",
            norm_mode="none",
        )
        feat_398_rms = build_one_layer_input_features(
            rx_grid=rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_true,
            pilot_mode="dmrs_pss_sss",
            input_mode="ls_interp_pci",
            norm_mode="rms_only",
        )
        feat_144_rms = build_one_layer_input_features(
            rx_grid=rx_grid,
            pci=pci,
            ssb_index=ssb_index,
            h_true=h_true,
            pilot_mode="dmrs_only",
            input_mode="ls_interp_pci",
            norm_mode="rms_only",
        )

        x_398_none = np.asarray(feat_398_none["x"], dtype=np.float32)
        x_398_rms = np.asarray(feat_398_rms["x"], dtype=np.float32)
        x_144_rms = np.asarray(feat_144_rms["x"], dtype=np.float32)

        assert feat_398_rms["in_features"] == 1924
        assert x_398_rms.shape == (1924,)
        assert feat_144_rms["in_features"] == 1156
        assert x_144_rms.shape == (1156,)

        expected_one_hot = np.zeros(4, dtype=np.float32)
        expected_one_hot[pci % 4] = 1.0
        np.testing.assert_array_equal(x_398_none[-4:], expected_one_hot)
        np.testing.assert_array_equal(x_398_rms[-4:], expected_one_hot)
        np.testing.assert_array_equal(x_144_rms[-4:], expected_one_hot)

        scale = float(feat_398_rms["scale"])
        assert scale > 0.0
        np.testing.assert_allclose(
            x_398_rms[:1920],
            x_398_none[:1920] / scale,
            rtol=1e-5,
            atol=1e-6,
        )

    flops_info = compute_one_layer_preproc_flops(
        pilot_mode="dmrs_pss_sss",
        input_mode="ls_interp_pci",
        norm_mode="rms_only",
    )
    assert flops_info["total_flops"] == 7472

    # 2D batch reconstruction [B, 1924] -> [B, 6, 240, 4]
    rng = np.random.default_rng(42)
    batch_x = torch.from_numpy(rng.standard_normal((3, 1924)).astype(np.float32))
    grid_6ch = ls_interp_pci_flat_to_grid_6ch(batch_x, grid_freq=240, grid_time=4)
    assert grid_6ch.shape == (3, 6, 240, 4)
    torch.testing.assert_close(
        grid_6ch[:, :2, :, :],
        batch_x[:, :1920].reshape(3, 2, 240, 4),
    )
    expected_pci_planes = (
        batch_x[:, 1920:].unsqueeze(-1).unsqueeze(-1).expand(3, 4, 240, 4)
    )
    torch.testing.assert_close(grid_6ch[:, 2:, :, :], expected_pci_planes)

    # 1D input [1924] -> [1, 6, 240, 4]
    grid_1d = ls_interp_pci_flat_to_grid_6ch(batch_x[0], grid_freq=240, grid_time=4)
    assert grid_1d.shape == (1, 6, 240, 4)
    torch.testing.assert_close(grid_1d[0], grid_6ch[0])

    # Error validation
    with pytest.raises(ValueError, match="1D or 2D"):
        ls_interp_pci_flat_to_grid_6ch(torch.zeros((2, 2, 1924)))
    with pytest.raises(ValueError, match="Expected last dimension 1924"):
        ls_interp_pci_flat_to_grid_6ch(torch.zeros((2, 1156)), grid_freq=240, grid_time=4)
    with pytest.raises(ValueError, match="positive"):
        ls_interp_pci_flat_to_grid_6ch(batch_x, grid_freq=0, grid_time=4)


def test_fair_398re_tdl_models_forward_and_param_counts() -> None:
    """Verify all 7 config models build, forward cleanly to [B, 2, 576, 1], and match param counts."""
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    models_cfg = cfg["models"]
    assert len(models_cfg) == 7
    assert {m["run_name"] for m in models_cfg} == set(_EXPECTED_PARAM_COUNTS)

    torch.manual_seed(42)
    batch_size = 2
    x_flat = torch.randn(batch_size, 1924, dtype=torch.float32)
    x_flat[:, 1920:] = 0.0
    x_flat[0, 1920 + 1] = 1.0
    x_flat[1, 1920 + 3] = 1.0
    x_grid = ls_interp_pci_flat_to_grid_6ch(x_flat, grid_freq=240, grid_time=4)
    pci_b = torch.tensor([1, 3], dtype=torch.long)

    for m_cfg in models_cfg:
        run_name = m_cfg["run_name"]
        family = m_cfg["model_family"]
        if family == "simple_one_layer_mlp":
            model = build_model(
                "simple_one_layer_mlp",
                in_features=int(m_cfg["in_features"]),
                arch_mode=str(m_cfg["arch_mode"]),
                out_mode=str(m_cfg["out_mode"]),
                hidden_dim=int(m_cfg["hidden_dim"]),
                dropout=float(m_cfg["dropout"]),
            )
            model.eval()
            with torch.no_grad():
                out = model(x_flat, pci=pci_b)
        elif family == "yednn" and m_cfg["model_kwargs"].get("input_mode") == "flat":
            model = build_model(family, **m_cfg["model_kwargs"])
            model.eval()
            with torch.no_grad():
                out_grid = model(x_flat)
                assert out_grid.shape == (batch_size, 2, 240, 4)
                out = extract_pbch_576_torch(out_grid)
        else:
            model = build_model(family, **m_cfg["model_kwargs"])
            model.eval()
            with torch.no_grad():
                out_grid = model(x_grid)
                assert out_grid.shape == (batch_size, 2, 240, 4)
                out = extract_pbch_576_torch(out_grid)

        assert out.shape == (batch_size, 2, 576, 1), f"{run_name}: got {tuple(out.shape)}"
        assert torch.isfinite(out).all(), f"{run_name}: non-finite outputs"
        assert count_parameters(model) == _EXPECTED_PARAM_COUNTS[run_name]


def test_yednn_flat_dropout_and_state_dict() -> None:
    """Verify YeDNN flat 1924-dim param count, dropout=0.0 state_dict keys, outputs, and validation."""
    m0 = YeDNN(input_mode="flat", in_features=1924, dropout=0.0)
    m1 = YeDNN(input_mode="flat", in_features=1924, dropout=0.1)

    assert count_parameters(m0) == 1_350_190
    assert count_parameters(m1) == 1_350_190
    expected_keys = [
        "mlp.0.weight",
        "mlp.0.bias",
        "mlp.2.weight",
        "mlp.2.bias",
        "mlp.4.weight",
        "mlp.4.bias",
        "mlp.6.weight",
        "mlp.6.bias",
    ]
    assert list(m0.state_dict().keys()) == expected_keys
    assert len(m0.mlp) == 7
    assert len(m1.mlp) == 10

    torch.manual_seed(42)
    x = torch.randn(4, 1924, dtype=torch.float32)
    for model in (m0, m1):
        model.eval()
        with torch.no_grad():
            out = extract_pbch_576_torch(model(x))
        assert out.shape == (4, 2, 576, 1)
        assert torch.isfinite(out).all()

    for bad_dropout in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="dropout"):
            YeDNN(input_mode="flat", in_features=1924, dropout=bad_dropout)


def test_source_val_and_ood_zero_data_leakage() -> None:
    """Verify Source-Val TDL-B/C/D vs OOD TDL-A/E contract and pairwise disjoint realization_ids."""
    for path in (SOURCE_VAL_H5, COV_CAL_H5, ID_TEST_H5):
        assert path.exists(), f"Missing dataset file: {path}"

    split_models: dict[str, set[str]] = {}
    split_rids: dict[str, set[int]] = {}

    with h5py.File(SOURCE_VAL_H5, "r") as f:
        splits = np.asarray(_decode_str_array(f["split"][:]))
        c_models = np.asarray(_decode_str_array(f["channel_model"][:]))
        rids = np.asarray(f["realization_id"][:], dtype=np.int64)

        for sp_name, key_name in (("train", "train"), ("val", "val"), ("test", "test_ood")):
            mask = splits == sp_name
            assert np.any(mask), f"Empty split {sp_name!r} in {SOURCE_VAL_H5}"
            split_models[key_name] = set(c_models[mask].tolist())
            split_rids[key_name] = set(rids[mask].tolist())

    with h5py.File(COV_CAL_H5, "r") as f:
        c_models = _decode_str_array(f["channel_model"][:])
        rids = np.asarray(f["realization_id"][:], dtype=np.int64)
        assert len(rids) > 0
        split_models["cov_cal"] = set(c_models)
        split_rids["cov_cal"] = set(rids.tolist())

    with h5py.File(ID_TEST_H5, "r") as f:
        splits = np.asarray(_decode_str_array(f["split"][:]))
        c_models = np.asarray(_decode_str_array(f["channel_model"][:]))
        rids = np.asarray(f["realization_id"][:], dtype=np.int64)
        mask = splits == "test"
        assert np.any(mask)
        split_models["id_test"] = set(c_models[mask].tolist())
        split_rids["id_test"] = set(rids[mask].tolist())

    assert split_models["train"] == {"TDL-B", "TDL-C", "TDL-D"}
    assert split_models["val"] == {"TDL-B", "TDL-C", "TDL-D"}
    assert split_models["id_test"] == {"TDL-B", "TDL-C", "TDL-D"}
    assert split_models["test_ood"] == {"TDL-A", "TDL-E"}
    assert split_models["cov_cal"] == {"TDL-A", "TDL-E"}

    names = list(split_rids.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = split_rids[a] & split_rids[b]
            assert not overlap, f"Data leakage between {a} and {b}: {len(overlap)} shared realization_ids"


def test_scatter_pbch_576_to_grid_and_decode_pbch_smoke() -> None:
    """Verify scatter_pbch_576_to_grid preserves all 432 PBCH + 144 DM-RS REs for decode_pbch_with_ce."""
    pci = 42
    ssb_index = 2
    rng = np.random.default_rng(42)
    mib = rng.integers(0, 2, size=24, dtype=np.uint8)
    bch_cw = bch_encode(mib=mib, sfn=123, hrf=0, l_max=8, idx_offset=0, pci=pci)
    pbch_syms = pbch_encode(bch_cw, pci=pci, v=ssb_index % 8)
    tx_grid = build_ssb_grid(pci=pci, i_bar_ssb=ssb_index, pbch_symbols=pbch_syms)
    h_true = _make_smooth_channel(seed=99, scale=1.0)
    rx_grid = tx_grid * h_true

    h_576 = extract_pbch_576_from_grid(h_true)
    assert h_576.shape == (576,)
    h_scattered = scatter_pbch_576_to_grid(h_576)
    assert h_scattered.shape == (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)

    k_pbch, l_pbch = pbch_indices(pci)
    k_dmrs, l_dmrs = get_pilot_indices(pci=pci, pilot_mode="dmrs_only")
    assert len(k_pbch) == 432
    assert len(k_dmrs) == 144

    np.testing.assert_array_equal(h_scattered[k_pbch, l_pbch], h_true[k_pbch, l_pbch])
    np.testing.assert_array_equal(h_scattered[k_dmrs, l_dmrs], h_true[k_dmrs, l_dmrs])
    np.testing.assert_array_equal(h_scattered[:, 0], 0.0)
    np.testing.assert_array_equal(h_scattered[48:192, 2], 0.0)

    dec = decode_pbch_with_ce(
        rx_grid=rx_grid,
        h_est=h_scattered,
        pci=pci,
        ssb_index=ssb_index,
        noise_var=1e-4,
        list_size=8,
    )
    assert dec["crc_ok"] is True
    assert dec["block_error"] == 0
    assert np.isfinite(dec["evm_percent"])


def test_batched_polar_scl_decode_matches_single_sample() -> None:
    """Verify decode_pbch_batch_with_ce matches decode_pbch_with_ce and handles empty batches."""
    rng = np.random.default_rng(42)
    snrs_db = (-10.0, -6.0, -2.0, 4.0)
    n_samples = 32

    rx_grids: list[np.ndarray] = []
    h_est_grids: list[np.ndarray] = []
    pcis: list[int] = []
    ssb_indices: list[int] = []
    noise_vars: list[float] = []
    single_block_errors = np.empty(n_samples, dtype=np.int64)
    single_evms = np.empty(n_samples, dtype=np.float64)

    for i in range(n_samples):
        snr_db = snrs_db[i % len(snrs_db)]
        pci = int((i * 33) % 1008)
        ssb_index = int(i % 8)
        mib = rng.integers(0, 2, size=24, dtype=np.uint8)
        bch_cw = bch_encode(mib=mib, sfn=100 + i, hrf=i % 2, l_max=8, idx_offset=0, pci=pci)
        pbch_syms = pbch_encode(bch_cw, pci=pci, v=ssb_index % 8)
        tx_grid = build_ssb_grid(pci=pci, i_bar_ssb=ssb_index, pbch_symbols=pbch_syms)
        h_true = _make_smooth_channel(seed=200 + i, scale=1.0)
        noise_var = float(10.0 ** (-snr_db / 10.0))
        noise = np.sqrt(noise_var / 2.0) * (
            rng.standard_normal(tx_grid.shape) + 1j * rng.standard_normal(tx_grid.shape)
        )
        rx_grid = tx_grid * h_true + noise

        dec = decode_pbch_with_ce(
            rx_grid=rx_grid,
            h_est=h_true,
            pci=pci,
            ssb_index=ssb_index,
            noise_var=noise_var,
            l_max=8,
            list_size=8,
        )
        rx_grids.append(rx_grid)
        h_est_grids.append(h_true)
        pcis.append(pci)
        ssb_indices.append(ssb_index)
        noise_vars.append(noise_var)
        single_block_errors[i] = int(dec["block_error"])
        single_evms[i] = float(dec["evm_percent"])

    batch_block_errors, batch_evms = decode_pbch_batch_with_ce(
        rx_grids=rx_grids,
        h_est_grids=h_est_grids,
        pcis=pcis,
        ssb_indices=ssb_indices,
        noise_vars=noise_vars,
        l_max=8,
        list_size=8,
        batch_size=10,
    )
    np.testing.assert_array_equal(batch_block_errors, single_block_errors)
    np.testing.assert_allclose(batch_evms, single_evms, rtol=0.0, atol=1e-6)

    # Empty-batch edge cases
    a_hats_empty, crc_oks_empty = bch_polar_decode_batch(np.empty((0, 864), dtype=np.float64))
    assert a_hats_empty.shape == (0, 32)
    assert a_hats_empty.dtype == np.uint8
    assert crc_oks_empty.shape == (0,)
    assert crc_oks_empty.dtype == bool

    be_empty, evm_empty = decode_pbch_batch_with_ce([], [], [], [], [])
    assert be_empty.shape == (0,)
    assert be_empty.dtype == np.int64
    assert evm_empty.shape == (0,)
    assert evm_empty.dtype == np.float64
