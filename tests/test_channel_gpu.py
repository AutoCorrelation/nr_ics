"""GPU tests for Sionna 2.2.1 5G NR SSB channel generation (OFDM & Time domains)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.data.channel import (
    ChannelConfig,
    SUPPORTED_CHANNEL_MODELS,
    SionnaSSBChannelGenerator,
)


def _active_nmse_db(rx: torch.Tensor, h_true: torch.Tensor, tx_grid: torch.Tensor) -> float:
    """Compute normalized MSE [dB] between rx and h_true * tx_grid over active REs."""
    mask = tx_grid.abs() > 1e-6
    mask_exp = mask.unsqueeze(2).expand_as(rx)
    pred = h_true * tx_grid.unsqueeze(2)
    err = (rx[mask_exp] - pred[mask_exp]).abs().square().mean()
    sig = pred[mask_exp].abs().square().mean().clamp_min(1e-12)
    return float((10.0 * torch.log10(err / sig)).item())


@pytest.mark.parametrize("model_name", SUPPORTED_CHANNEL_MODELS)
def test_all_channel_models_ofdm_cuda(compute_device: str, model_name: str) -> None:
    cfg = ChannelConfig(
        domain="ofdm",
        channel_models=(model_name,),
        num_rx_ant=1,
        num_bursts=1,
        snr_db_range=(20.0, 20.0),
        device=compute_device,
    )
    batch = SionnaSSBChannelGenerator(cfg).generate_batch(2)
    assert batch.rx.shape == (2, 1, 1, 240, 4)
    assert batch.h_true.shape == (2, 1, 1, 240, 4)
    assert batch.tx_grid.shape == (2, 1, 240, 4)
    assert batch.rx.dtype == torch.complex64
    assert batch.h_true.dtype == torch.complex64
    assert str(batch.device) == compute_device
    assert not torch.isnan(batch.rx.real).any()
    assert not torch.isnan(batch.h_true.real).any()
    assert _active_nmse_db(batch.rx, batch.h_true, batch.tx_grid) < -15.0


@pytest.mark.parametrize("domain", ["ofdm", "time"])
@pytest.mark.parametrize("num_rx_ant", [1, 4])
@pytest.mark.parametrize("num_bursts", [1, 2])
def test_domains_antennas_and_bursts(
    compute_device: str,
    domain: str,
    num_rx_ant: int,
    num_bursts: int,
) -> None:
    cfg = ChannelConfig(
        domain=domain,
        channel_models=("TDL-C", "CDL-C", "UMi"),
        num_rx_ant=num_rx_ant,
        num_bursts=num_bursts,
        snr_db_range=(25.0, 25.0),
        delay_spread_ns_range=(50.0, 150.0),
        ue_speed_kmh_range=(3.0, 30.0),
        cfo_hz_range=(-100.0, 100.0),
        sto_samples_range=(-1.5, 1.5),
        device=compute_device,
    )
    batch = SionnaSSBChannelGenerator(cfg).generate_batch(3)
    assert batch.rx.shape == (3, num_bursts, num_rx_ant, 240, 4)
    assert batch.h_true.shape == (3, num_bursts, num_rx_ant, 240, 4)
    assert batch.tx_grid.shape == (3, num_bursts, 240, 4)
    assert batch.nv_true.shape == (3,)
    assert str(batch.device) == compute_device
    assert torch.isfinite(batch.rx.real).all() and torch.isfinite(batch.rx.imag).all()
    assert torch.isfinite(batch.h_true.real).all() and torch.isfinite(batch.h_true.imag).all()
    nmse_db = _active_nmse_db(batch.rx, batch.h_true, batch.tx_grid)
    assert nmse_db < -12.0


def test_time_domain_cp_isi_and_cfo_ici(compute_device: str) -> None:
    """Verify time-domain large STO/DS and large CFO induce real physical ISI/ICI."""
    # Clean low-DS, zero-impairment baseline
    cfg_clean = ChannelConfig(
        domain="time",
        channel_models=("TDL-A",),
        delay_spread_ns_range=(20.0, 20.0),
        ue_speed_kmh_range=(0.0, 0.0),
        snr_db_range=(40.0, 40.0),
        cfo_hz_range=(0.0, 0.0),
        sto_samples_range=(0.0, 0.0),
        device=compute_device,
    )
    b_clean = SionnaSSBChannelGenerator(cfg_clean).generate_batch(2)
    nmse_clean = _active_nmse_db(b_clean.rx, b_clean.h_true, b_clean.tx_grid)

    # Large CFO (1500 Hz -> 5% SCS) + late STO outside CP (+85 samples) -> real ICI + ISI
    cfg_imp = ChannelConfig(
        domain="time",
        channel_models=("TDL-A",),
        delay_spread_ns_range=(20.0, 20.0),
        ue_speed_kmh_range=(0.0, 0.0),
        snr_db_range=(40.0, 40.0),
        cfo_hz_range=(1500.0, 1500.0),
        sto_samples_range=(85.0, 85.0),
        device=compute_device,
    )
    b_imp = SionnaSSBChannelGenerator(cfg_imp).generate_batch(2)
    nmse_imp = _active_nmse_db(b_imp.rx, b_imp.h_true, b_imp.tx_grid)

    assert nmse_clean < -25.0
    assert nmse_imp > nmse_clean + 10.0


def test_band_7g_and_configs_load(compute_device: str, repo_root: Path) -> None:
    for name in ("phy_3p5g_1t1r.json", "phy_3p5g_1t4r.json", "phy_7g_1t4r.json", "eval_nrdump.json"):
        cfg_path = repo_root / "configs" / name
        assert cfg_path.is_file(), f"Missing config {cfg_path}"
        cfg = ChannelConfig.from_json(cfg_path)
        cfg.device = compute_device
        batch = SionnaSSBChannelGenerator(cfg).generate_batch(2)
        assert batch.rx.shape[0] == 2
        assert batch.rx.shape[2] == cfg.num_rx_ant
        assert str(batch.device) == compute_device
