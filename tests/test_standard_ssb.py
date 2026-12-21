"""Unit tests for utils, configs, and 3GPP TS 38.211 SSB/PBCH DM-RS specs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.standard.ssb import (
    SSBGridSpec,
    generate_gold_sequence,
    generate_pbch_dmrs,
    generate_pss,
    generate_sss,
    unvec_grid,
    vec_grid,
)
from src.utils.config import load_config, save_config
from src.utils.device import configure_sionna_device, resolve_device
from src.utils.logging import get_logger
from src.utils.seed import seed_everything


def test_seed_everything_reproducibility() -> None:
    assert seed_everything(123) == 123
    a = torch.randn(4)
    b = np.random.rand(4)
    seed_everything(123)
    assert torch.allclose(a, torch.randn(4))
    assert np.allclose(b, np.random.rand(4))


def test_resolve_and_configure_device() -> None:
    resolved = resolve_device(None)
    assert resolved != "cuda"
    if torch.cuda.is_available():
        assert resolved == "cuda:0"
        assert resolve_device("cuda") == "cuda:0"
    else:
        assert resolved == "cpu"

    assert resolve_device("cpu") == "cpu"
    sionna_dev = configure_sionna_device(None, precision="single")
    assert sionna_dev == resolved


def test_config_roundtrip_and_repo_configs(tmp_path: Path) -> None:
    cfg_path = tmp_path / "nested" / "test.json"
    sample = {"seed": 42, "nested": {"x": 1.5}}
    save_config(sample, cfg_path)
    assert load_config(cfg_path) == sample

    for name in (
        "tdl_3p5g_1t1r_ammse.json",
        "tdl_b_3p5g_1t1r.json",
        "tdl_d_3p5g_1t1r.json",
    ):
        cfg = load_config(Path("configs") / name)
        assert cfg["seed"] == 42
        assert cfg["grid_mode"] == "pbch_symbols"
        assert cfg["model"]["num_heads_1"] == 60
        assert cfg["model"]["num_heads_2"] == 3


def test_get_logger() -> None:
    logger = get_logger("nr_ics.test")
    assert logger.name == "nr_ics.test"
    assert len(logger.handlers) >= 1


def test_vec_and_unvec_grid_column_major() -> None:
    N, M = 240, 3
    H = torch.arange(N * M, dtype=torch.float32).reshape(N, M)
    H_c = torch.complex(H, -H)
    v = vec_grid(H_c)
    assert v.shape == (N * M,)
    for k in (0, 57, 239):
        for m_rel in range(M):
            assert torch.equal(v[k + N * m_rel], H_c[k, m_rel])

    H_rec = unvec_grid(v, N, M)
    assert torch.equal(H_rec, H_c)

    # Batched roundtrip
    B = 5
    H_batch = torch.randn(B, N, M, dtype=torch.complex64)
    assert torch.equal(unvec_grid(vec_grid(H_batch), N, M), H_batch)


def test_sequences_pss_sss_dmrs() -> None:
    gold = generate_gold_sequence(c_init=0, length=64)
    assert gold.shape == (64,)
    assert set(np.unique(gold)).issubset({0, 1})

    for n_id_2 in (0, 1, 2):
        pss = generate_pss(n_id_2)
        assert pss.shape == (127,)
        assert pss.dtype == torch.complex64
        assert torch.allclose(pss.imag, torch.zeros(127))
        assert torch.all(torch.isin(pss.real, torch.tensor([-1.0, 1.0])))

    sss0 = generate_sss(0)
    sss1 = generate_sss(1)
    assert sss0.shape == (127,)
    assert sss0.dtype == torch.complex64
    assert torch.allclose(sss0.imag, torch.zeros(127))
    assert not torch.equal(sss0, sss1)

    dmrs0 = generate_pbch_dmrs(pci=0, i_ssb=0, n_hf=0)
    dmrs1 = generate_pbch_dmrs(pci=1, i_ssb=0, n_hf=0)
    assert dmrs0.shape == (144,)
    assert dmrs0.dtype == torch.complex64
    assert torch.allclose(dmrs0.abs(), torch.ones(144), atol=1e-6)
    assert not torch.equal(dmrs0, dmrs1)


@pytest.mark.parametrize("pci", [0, 1, 2, 3, 42, 1007])
@pytest.mark.parametrize("grid_mode", ["pbch_symbols", "full_ssb"])
def test_ssb_grid_spec_layout(pci: int, grid_mode: str) -> None:
    spec = SSBGridSpec(pci=pci, grid_mode=grid_mode, device="cpu")
    assert spec.v == pci % 4
    assert spec.num_pilots == 144
    assert spec.num_pbch == 432
    assert spec.n_subcarriers == 240

    if grid_mode == "pbch_symbols":
        assert spec.n_symbols == 3
        assert spec.symbol_indices == [1, 2, 3]
        assert spec.nm == 720
        assert [len(t) for t in spec.pilot_subcarriers_per_symbol] == [60, 24, 60]
    else:
        assert spec.n_symbols == 4
        assert spec.symbol_indices == [0, 1, 2, 3]
        assert spec.nm == 960
        assert [len(t) for t in spec.pilot_subcarriers_per_symbol] == [0, 60, 24, 60]

    assert spec.pilot_flat_indices.shape == (144,)
    assert spec.pbch_flat_indices.shape == (432,)
    assert torch.all(spec.pilot_flat_indices[1:] > spec.pilot_flat_indices[:-1])
    assert torch.all(spec.pbch_flat_indices[1:] > spec.pbch_flat_indices[:-1])

    # Pilots and PBCH REs must be completely disjoint
    pilot_set = set(spec.pilot_flat_indices.tolist())
    pbch_set = set(spec.pbch_flat_indices.tolist())
    assert pilot_set.isdisjoint(pbch_set)

    # Check symbol 2 SSS/guard exclusion (k in 48..191 must have neither pilot nor PBCH)
    m_rel_sym2 = spec.symbol_indices.index(2)
    sym2_offset = 240 * m_rel_sym2
    for k in range(48, 192):
        idx = k + sym2_offset
        assert idx not in pilot_set
        assert idx not in pbch_set


def test_extract_derotate_and_transmit_pilots(ssb_pbch_spec: SSBGridSpec) -> None:
    B = 16
    H = torch.randn(B, 240, 3, dtype=torch.complex64)
    h_p = ssb_pbch_spec.extract_pilots(H)
    assert h_p.shape == (B, 144)

    # Noiseless check at very high SNR (100 dB)
    gen = torch.Generator().manual_seed(42)
    y_p, r_p, sigma2 = ssb_pbch_spec.transmit_pilots(H, snr_db=20.0, generator=gen)
    assert pytest.approx(sigma2, rel=1e-6) == 0.01
    assert y_p.shape == (B, 144)
    assert r_p.shape == (B, 144)
    assert torch.allclose(ssb_pbch_spec.derotate_pilots(y_p), r_p)

    # Empirical noise variance check across many samples
    H_large = torch.zeros(2000, 240, 3, dtype=torch.complex64)
    _, r_noise, sigma2_10 = ssb_pbch_spec.transmit_pilots(H_large, snr_db=10.0, generator=gen)
    assert pytest.approx(sigma2_10, rel=1e-6) == 0.1
    emp_var = (r_noise.abs() ** 2).mean().item()
    assert abs(emp_var - sigma2_10) < 0.01
