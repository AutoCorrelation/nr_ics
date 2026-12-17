"""Tests for GPU PyTorch OAI Pre-CE SSB sync and strictly read-only NRdump loader."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import pytest
import torch

from src.data.nrdump import (
    EXPECTED_40MS_SAMPLES,
    NUM_WINDOWS,
    WINDOW_20MS_SAMPLES,
    discover_nrdump_files,
    load_nrdump_capture,
    load_nrdump_dataset,
)
from src.standard.bch import bch_payload_generate, generate_ssb_tx_grid_batch, pbch_decode
from src.standard.sequences import pbch_dmrs_sequence, ssb_re_indices
from src.standard.sync import (
    OAISyncConfig,
    compensate_freq_offset,
    oai_ssb_pre_ce_sync,
)
from src.utils.device import resolve_device
from src.utils.seed import set_global_seed


def _require_cuda_or_skip() -> str:
    dev = resolve_device("auto")
    if not dev.startswith("cuda"):
        pytest.skip("CUDA GPU is not available in this environment.")
    return dev


def _ls_ce_and_decode_pbch(
    grid_240x4: torch.Tensor,
    pci: int,
    ssb_index: int,
    l_max: int = 8,
    n_hf: int = 0,
) -> bool:
    """Perform simple 1D frequency-interpolated LS CE on PBCH DM-RS and decode PBCH."""
    dev = grid_240x4.device
    idx = ssb_re_indices(pci=pci, device=dev)
    k_d, l_d = idx["dmrs"]
    k_p, l_p = idx["pbch"]

    dmrs_tx = pbch_dmrs_sequence(pci=pci, ssb_index=ssb_index, l_max=l_max, n_hf=n_hf, device=dev)
    h_dmrs = grid_240x4[k_d, l_d] * torch.conj(dmrs_tx)

    h_pbch = torch.empty(len(k_p), device=dev, dtype=torch.complex64)
    for sym in (1, 2, 3):
        m_d = l_d == sym
        m_p = l_p == sym
        kd_s = k_d[m_d].float()
        hd_s = h_dmrs[m_d]
        kp_s = k_p[m_p].float()
        dist = (kp_s.unsqueeze(1) - kd_s.unsqueeze(0)).abs()
        vals, idxs = torch.topk(dist, k=min(3, len(kd_s)), dim=1, largest=False)
        wts = 1.0 / (vals + 0.5)
        wts = wts / wts.sum(dim=1, keepdim=True)
        h_pbch[m_p] = (hd_s[idxs] * wts).sum(dim=1)

    pbch_eq = grid_240x4[k_p, l_p] / (h_pbch + 1e-12)
    pbch_eq = pbch_eq / (pbch_eq.abs().mean() + 1e-12)
    res = pbch_decode(
        pbch_eq,
        pci=pci,
        ssb_index=ssb_index,
        l_max=l_max,
        noise_var=0.05,
        device=dev,
    )
    return bool(res.crc_ok)


def _synthesize_case_c_waveform(
    pci: int,
    ssb_index: int,
    cfg: OAISyncConfig,
    ssb_time_offset: int,
    cfo_hz: float,
    total_samples: int,
    device: str,
) -> torch.Tensor:
    """Synthesize a clean Case C time-domain waveform with CP, timing offset, and CFO."""
    mib_bits = torch.randint(0, 2, (24,), device=device, dtype=torch.int64)
    payload = bch_payload_generate(
        mib_bits=mib_bits,
        sfn=42,
        ssb_index=ssb_index,
        l_max=cfg.Lmax,
    )
    tx_grid = generate_ssb_tx_grid_batch(
        payload.unsqueeze(0),
        pci=pci,
        ssb_index=ssb_index,
        l_max=cfg.Lmax,
        n_hf=0,
        device=device,
    )[0]  # [240, 4]

    rx = torch.zeros(total_samples, device=device, dtype=torch.complex64)
    k_idx = (
        cfg.first_carrier_offset
        + cfg.ssb_start_subcarrier
        + torch.arange(240, device=device, dtype=torch.int64)
    ) % cfg.N_FFT
    sym_stride = cfg.N_FFT + cfg.nb_prefix_samples

    for sym in range(4):
        spec = torch.zeros(cfg.N_FFT, device=device, dtype=torch.complex64)
        spec[k_idx] = tx_grid[:, sym]
        td = torch.fft.ifft(spec) * math.sqrt(cfg.N_FFT)
        cp = td[-cfg.nb_prefix_samples :]
        ofdm_sym = torch.cat([cp, td], dim=0)
        start = ssb_time_offset - cfg.nb_prefix_samples + sym * sym_stride
        rx[start : start + len(ofdm_sym)] = ofdm_sym

    # Apply positive CFO (+cfo_hz) to be recovered by sync
    if cfo_hz != 0.0:
        rx = compensate_freq_offset(rx, -cfo_hz, cfg.sampling_rate)
    return rx


def _snapshot_nrdump_stats(nrdump_root: Path) -> Dict[Path, Tuple[int, int]]:
    return {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(nrdump_root.rglob("*"))
        if p.is_file()
    }


def test_sync_has_zero_scipy_dependency() -> None:
    # Specifically verify sync.py and nrdump.py do not import scipy
    sync_src = Path("src/standard/sync.py").read_text(encoding="utf-8")
    nrdump_src = Path("src/data/nrdump.py").read_text(encoding="utf-8")
    assert "scipy" not in sync_src
    assert "scipy" not in nrdump_src


def test_synthetic_case_c_sync_and_pbch_decode_on_gpu() -> None:
    set_global_seed(42)
    dev = _require_cuda_or_skip()

    cfg = OAISyncConfig(
        mu=1,
        N_RB_DL=51,
        ssb_start_subcarrier=210,
        Lmax=8,
    )
    true_pci = 325
    true_ssb_idx = 3
    true_offset = 12345
    true_cfo_hz = -3450.0

    rx = _synthesize_case_c_waveform(
        pci=true_pci,
        ssb_index=true_ssb_idx,
        cfg=cfg,
        ssb_time_offset=true_offset,
        cfo_hz=true_cfo_hz,
        total_samples=WINDOW_20MS_SAMPLES,
        device=dev,
    )

    out = oai_ssb_pre_ce_sync(rx, cfg=cfg, include_pilots=True, device=dev)
    assert out.cell_detected is True
    assert out.nid_cell == true_pci
    assert out.nid2 == true_pci % 3
    assert out.nid1 == true_pci // 3
    assert out.ssb_index == true_ssb_idx
    assert abs(out.ssb_time_offset - true_offset) <= 2
    assert abs(out.freq_offset_hz - true_cfo_hz) < 150.0
    assert out.rxdataF_ssb.device.type == "cuda"
    assert out.rxdataF_ssb.shape == (4, 1, cfg.N_FFT)

    grid = out.extract_ssb_grid(cfg.ssb_start_subcarrier)
    assert grid.shape == (1, 240, 4)
    assert grid.device.type == "cuda"
    assert _ls_ce_and_decode_pbch(grid[0], pci=out.nid_cell, ssb_index=out.ssb_index, l_max=cfg.Lmax)


def test_nrdump_discovery_and_readonly_guarantee() -> None:
    nrdump_root = Path("NRdump")
    pairs = discover_nrdump_files(nrdump_root)
    assert len(pairs) == 13

    folders = {dat.parent.name for dat, _ in pairs}
    assert folders == {
        "dump_00",
        "field_dump_01",
        "field_dump_02b1",
        "field_dump_02parking",
        "field_dump_02stairs",
    }
    for dat, js in pairs:
        assert dat.stat().st_size == 4 * EXPECTED_40MS_SAMPLES
        assert js.is_file()


def test_nrdump_full_dataset_gpu_sync_and_pbch_decode() -> None:
    set_global_seed(42)
    dev = _require_cuda_or_skip()
    nrdump_root = Path("NRdump")
    before_stats = _snapshot_nrdump_stats(nrdump_root)

    captures = load_nrdump_dataset(nrdump_root, device=dev, use_target_pci=False)
    assert len(captures) == 13

    total_windows = 0
    crc_pass_count = 0
    for cap in captures:
        assert cap.split == "holdout_test"
        assert cap.ssb_grids.shape == (NUM_WINDOWS, 1, 240, 4)
        assert cap.ssb_grids.device.type == "cuda"
        assert len(cap.windows) == NUM_WINDOWS

        for w in cap.windows:
            total_windows += 1
            assert w.cell_detected is True
            assert w.pss_peak_metric >= cap.sync_config.pss_threshold
            assert w.sss_metric >= cap.sync_config.sss_metric_floor

            if _ls_ce_and_decode_pbch(
                cap.ssb_grids[w.window_index, 0],
                pci=w.nid_cell,
                ssb_index=w.ssb_index,
                l_max=cap.sync_config.Lmax,
                n_hf=w.n_hf,
            ):
                crc_pass_count += 1

    assert total_windows == 26
    assert crc_pass_count == 26

    # Verify target_pci mode matches target_pci on single-cell & multi-cell captures
    target_cap = load_nrdump_capture(
        Path("NRdump/field_dump_01/kt_40ms.dat"),
        device=dev,
        use_target_pci=True,
    )
    assert all(w.nid_cell == target_cap.target_pci for w in target_cap.windows)

    after_stats = _snapshot_nrdump_stats(nrdump_root)
    assert before_stats == after_stats
