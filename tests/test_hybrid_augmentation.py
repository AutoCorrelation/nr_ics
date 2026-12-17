"""Unit tests for the GPU-native Hybrid Time-Domain Channel Bank + Online Augmentation pipeline."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from src.data.channel import ChannelConfig, SionnaSSBChannelGenerator
from src.data.dataset import (
    SPLIT_OFFSETS,
    SPLIT_SEED_OFFSETS,
    SSBCachedDataset,
    verify_no_data_leakage,
)
from src.data.hybrid_augmentation import (
    HybridTimeDomainTrainDataset,
    TimeDomainOnlineAugmenter,
    _make_3gpp_ssb_tx_grid_fn,
    apply_time_domain_online_augmentation,
    generate_fixed_eval_split,
    generate_time_domain_base_bank,
)
from src.utils.device import resolve_device
from src.utils.seed import set_global_seed


def _base_test_config(**overrides) -> ChannelConfig:
    cfg_dict = {
        "carrier_frequency_hz": 3.5e9,
        "subcarrier_spacing_hz": 30e3,
        "n_fft": 1024,
        "n_cp": 72,
        "sampling_frequency_hz": 30.72e6,
        "num_tx_ant": 1,
        "num_rx_ant": 1,
        "num_bursts": 1,
        "domain": "time",
        "channel_models": ["TDL-A", "TDL-C"],
        "stratified_models": True,
        "snr_db_range": [-10.0, 20.0],
        "delay_spread_ns_range": [10.0, 300.0],
        "delay_spread_sampling": "log_uniform",
        "ue_speed_kmh_range": [0.0, 60.0],
        "cfo_hz_range": [-500.0, 500.0],
        "sto_samples_range": [-4.0, 4.0],
        "positive_late_fft_window": True,
        "seed": 42,
        "device": "auto",
    }
    cfg_dict.update(overrides)
    return ChannelConfig.from_dict(cfg_dict)


def test_exact_physics_equivalence() -> None:
    """Online augmentation must match SionnaSSBChannelGenerator._run_time_domain to 1e-5."""
    cfg = _base_test_config(snr_db_range=(300.0, 300.0), rx_gain_db_range=(0.0, 0.0))
    bank = generate_time_domain_base_bank(
        cfg,
        num_realizations=4,
        batch_size=4,
        seed=42,
        device="auto",
    )

    gen = SionnaSSBChannelGenerator(cfg)
    dev = gen.device
    batch_seed = 42 + SPLIT_SEED_OFFSETS["train"]
    start_rid = SPLIT_OFFSETS["train"]
    set_global_seed(batch_seed)
    g = torch.Generator(device=dev)
    g.manual_seed(batch_seed)

    params = gen._sample_parameters(4, start_rid, g)
    tx_grid_fn = _make_3gpp_ssb_tx_grid_fn(l_max=8, n_hf=0, seed=42)
    tx_grid_4d = tx_grid_fn(4, 1, params["pci"], params["ssb_index"], dev)

    cfo_hz = torch.tensor([-400.0, 150.0, -50.0, 450.0], dtype=torch.float32, device=dev)
    sto_samples = torch.tensor([-3.4, -0.6, 1.25, 3.7], dtype=torch.float32, device=dev)
    snr_db = torch.full((4,), 300.0, dtype=torch.float32, device=dev)

    params["cfo_hz"] = cfo_hz
    params["sto_samples"] = sto_samples
    params["snr_db"] = snr_db
    params["rx_gain_lin"] = torch.ones((4,), dtype=torch.float32, device=dev)

    with torch.no_grad():
        rx_ref, h_ref, _, _ = gen._run_time_domain(params, tx_grid_4d, 4, g)

    y_td_clean = bank["y_td_clean"].to(dev)
    h_clean = bank["h_clean"].to(dev)
    rx_aug, h_aug, nv_aug = apply_time_domain_online_augmentation(
        y_td_clean,
        h_clean,
        meta=bank["meta"],
        snr_db=snr_db,
        cfo_hz=cfo_hz,
        sto_samples=sto_samples,
        phase0_rad=torch.zeros((4,), dtype=torch.float32, device=dev),
        noise_td=torch.zeros_like(y_td_clean),
    )

    assert torch.allclose(rx_aug, rx_ref[:, 0], rtol=1e-5, atol=1e-5)
    assert torch.allclose(h_aug, h_ref[:, 0], rtol=1e-5, atol=1e-5)
    assert torch.allclose(nv_aug, torch.pow(10.0, -snr_db / 10.0), rtol=1e-6, atol=1e-35)


def test_high_snr_fidelity_and_global_phase_symmetry() -> None:
    """At 40 dB SNR, cfo=0, sto=0, low DS -> NMSE < -25 dB and phase0 symmetry holds."""
    cfg = _base_test_config(
        channel_models=["TDL-A"],
        delay_spread_ns_range=(10.0, 10.0),
        ue_speed_kmh_range=(0.0, 0.0),
    )
    bank = generate_time_domain_base_bank(
        cfg,
        num_realizations=4,
        batch_size=4,
        seed=123,
        device="auto",
    )

    dev = torch.device(resolve_device("auto"))
    y_td_clean = bank["y_td_clean"].to(dev)
    h_clean = bank["h_clean"].to(dev)
    tx_grid = bank["tx_grid"].to(dev).unsqueeze(1)  # [B, 1, 240, 4]

    zeros = torch.zeros((4,), dtype=torch.float32, device=dev)
    snr_40 = torch.full((4,), 40.0, dtype=torch.float32, device=dev)
    g = torch.Generator(device=dev)
    g.manual_seed(777)

    rx, h_true, _ = apply_time_domain_online_augmentation(
        y_td_clean,
        h_clean,
        meta=bank["meta"],
        snr_db=snr_40,
        cfo_hz=zeros,
        sto_samples=zeros,
        phase0_rad=zeros,
        generator=g,
    )

    y_ideal = h_true * tx_grid
    err_pow = (rx - y_ideal).abs().square().sum()
    sig_pow = y_ideal.abs().square().sum()
    nmse_db = 10.0 * math.log10(float((err_pow / sig_pow).item()))
    assert nmse_db < -25.0, f"Expected NMSE < -25 dB at 40 dB SNR, got {nmse_db:.2f} dB"

    # Global phase symmetry: phase0 rotates both rx and h_true identically
    phase0 = torch.tensor([0.3, 1.7, -2.1, 3.0], dtype=torch.float32, device=dev)
    zero_noise = torch.zeros_like(y_td_clean)
    rx_0, h_0, _ = apply_time_domain_online_augmentation(
        y_td_clean,
        h_clean,
        meta=bank["meta"],
        snr_db=snr_40,
        cfo_hz=zeros,
        sto_samples=zeros,
        phase0_rad=zeros,
        noise_td=zero_noise,
    )
    rx_p, h_p, _ = apply_time_domain_online_augmentation(
        y_td_clean,
        h_clean,
        meta=bank["meta"],
        snr_db=snr_40,
        cfo_hz=zeros,
        sto_samples=zeros,
        phase0_rad=phase0,
        noise_td=zero_noise,
    )

    res_0 = (rx_0 - h_0 * tx_grid).abs()
    res_p = (rx_p - h_p * tx_grid).abs()
    assert torch.allclose(res_0, res_p, rtol=1e-5, atol=1e-5)


def test_zero_data_leakage_across_splits(tmp_path: Path) -> None:
    """train_base, val, and test caches must have zero ID/group overlap and load via SSBCachedDataset."""
    cfg = _base_test_config()
    train_path = tmp_path / "train_base.pt"
    val_path = tmp_path / "val.pt"
    test_path = tmp_path / "test.pt"

    train_bank = generate_time_domain_base_bank(
        cfg,
        num_realizations=8,
        batch_size=4,
        output_path=train_path,
        seed=42,
        device="auto",
    )
    val_payload = generate_fixed_eval_split(
        cfg,
        split="val",
        num_realizations=8,
        batch_size=4,
        output_path=val_path,
        seed=42,
        device="auto",
    )
    test_payload = generate_fixed_eval_split(
        cfg,
        split="test",
        num_realizations=8,
        batch_size=4,
        output_path=test_path,
        seed=42,
        device="auto",
    )

    assert train_path.exists()
    assert val_path.exists()
    assert test_path.exists()

    train_groups = [str(int(r)) for r in train_bank["realization_id"].tolist()]
    assert verify_no_data_leakage(
        train_bank["realization_id"],
        val_payload["realization_id"],
        test_payload["realization_id"],
        train_groups=train_groups,
        val_groups=val_payload["frame_group_id"],
        test_groups=test_payload["frame_group_id"],
    )

    val_ds = SSBCachedDataset(val_path, split="val", device="auto")
    test_ds = SSBCachedDataset(test_path, split="test", device="auto")
    assert len(val_ds) == 8
    assert len(test_ds) == 8
    assert val_ds.rx.shape == (8, 1, 1, 240, 4)
    assert test_ds.h_true.shape == (8, 1, 1, 240, 4)


def test_bit_exact_determinism() -> None:
    """Same (epoch, seed) must yield bit-exact identical batches; different epochs must differ."""
    cfg = _base_test_config()
    bank = generate_time_domain_base_bank(
        cfg,
        num_realizations=8,
        batch_size=4,
        seed=42,
        device="auto",
    )
    ds = HybridTimeDomainTrainDataset(bank, device="auto")
    aug = TimeDomainOnlineAugmenter.from_channel_config(cfg, bank["meta"], enable_random_phase=True)

    batches_a = list(ds.iter_augmented_batches(batch_size=4, augmenter=aug, epoch=3, seed=42))
    batches_b = list(ds.iter_augmented_batches(batch_size=4, augmenter=aug, epoch=3, seed=42))
    batches_e4 = list(ds.iter_augmented_batches(batch_size=4, augmenter=aug, epoch=4, seed=42))

    assert len(batches_a) == 2
    assert len(batches_b) == 2
    assert len(batches_e4) == 2

    for ba, bb in zip(batches_a, batches_b):
        for key in ("rx", "h_true", "nv_true", "pci", "snr_db", "cfo_hz", "sto_samples", "phase0_rad"):
            assert torch.equal(ba[key], bb[key]), f"Mismatch in {key} for identical epoch/seed"

    any_diff = any(
        not torch.equal(ba[key], be[key])
        for ba, be in zip(batches_a, batches_e4)
        for key in ("rx", "snr_db", "cfo_hz", "sto_samples", "phase0_rad")
    )
    assert any_diff, "Expected epoch=3 and epoch=4 to produce distinct augmentations"


def test_vectorized_3gpp_tx_grid_bit_exact() -> None:
    """Vectorized mixed-PCI SSB TX grid builder must match per-PCI generate_ssb_tx_grid_batch."""
    from src.data.hybrid_augmentation import _generate_3gpp_ssb_tx_grids_vectorized
    from src.standard.bch import bch_payload_generate, generate_ssb_tx_grid_batch
    from src.utils.device import resolve_device

    dev = torch.device(resolve_device("auto"))
    g = torch.Generator(device=dev).manual_seed(42)
    for l_max, n_hf in ((8, 0), (4, 1)):
        pci = torch.randint(0, 1008, (12,), device=dev, dtype=torch.int64, generator=g)
        ssb = torch.randint(0, l_max, (12,), device=dev, dtype=torch.int64, generator=g)
        mib = torch.randint(0, 2, (12, 24), device=dev, dtype=torch.int64, generator=g)
        sfn = torch.randint(0, 1024, (12,), device=dev, dtype=torch.int64, generator=g)
        payload = bch_payload_generate(mib, sfn=sfn, n_hf=n_hf, ssb_index=ssb, l_max=l_max)

        vec = _generate_3gpp_ssb_tx_grids_vectorized(
            payload, pci, ssb, l_max=l_max, n_hf=n_hf, device=dev
        )
        ref = torch.stack(
            [
                generate_ssb_tx_grid_batch(
                    payload[i : i + 1],
                    pci=int(pci[i].item()),
                    ssb_index=ssb[i : i + 1],
                    l_max=l_max,
                    n_hf=n_hf,
                    device=dev,
                )[0]
                for i in range(12)
            ],
            dim=0,
        )
        assert torch.allclose(vec, ref, atol=1e-6, rtol=1e-6)
