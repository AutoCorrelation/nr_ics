"""Tests for zero-leakage splitting, GPU streaming isolation, and .pt/.h5 cache round-trips."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.data.channel import ChannelConfig, SionnaSSBChannelGenerator
from src.data.dataset import (
    SSBCachedDataset,
    SionnaStreamingDataset,
    assign_splits,
    assign_stratified_splits,
    export_dataset_cache,
    split_realization_ids,
    verify_no_data_leakage,
)


def test_split_helpers_and_leakage_detection() -> None:
    ids = [10, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    labels = ["TDL-A", "TDL-A", "TDL-B", "TDL-C", "TDL-A", "TDL-B", "TDL-C", "TDL-A", "TDL-B", "TDL-C", "TDL-A"]
    sp_map = split_realization_ids(ids, seed=42)
    verify_no_data_leakage(sp_map["train"], sp_map["val"], sp_map["test"])

    assigned = assign_splits(ids, seed=42)
    # Identical ID (10) must stay in the exact same split
    assert assigned[0] == assigned[1]

    strat = assign_stratified_splits(ids, labels, seed=42)
    assert strat[0] == strat[1]
    tr = [i for i, s in zip(ids, strat) if s == "train"]
    va = [i for i, s in zip(ids, strat) if s == "val"]
    te = [i for i, s in zip(ids, strat) if s == "test"]
    verify_no_data_leakage(tr, va, te, train_groups=tr, val_groups=va, test_groups=te)

    # Deliberate leakage must raise ValueError
    with pytest.raises(ValueError, match="Data leakage"):
        verify_no_data_leakage([1, 2], [2, 3], [4, 5])

    with pytest.raises(ValueError, match="frame_group_id"):
        verify_no_data_leakage(
            [1, 2],
            [3, 4],
            [5, 6],
            train_groups=["g1", "g2"],
            val_groups=["g2", "g3"],
            test_groups=["g4", "g5"],
        )


def test_streaming_dataset_split_isolation(compute_device: str) -> None:
    cfg = ChannelConfig(
        domain="ofdm",
        channel_models=("TDL-A", "TDL-C"),
        num_rx_ant=1,
        num_bursts=1,
        device=compute_device,
    )
    ds_tr = SionnaStreamingDataset(cfg, split="train", batch_size=4, num_batches=2, mode="single_ssb")
    ds_va = SionnaStreamingDataset(cfg, split="val", batch_size=4, num_batches=2, mode="single_ssb")
    ds_te = SionnaStreamingDataset(cfg, split="test", batch_size=4, num_batches=2, mode="single_ssb")

    tr_ids = torch.cat([b.realization_id for b in ds_tr])
    va_ids = torch.cat([b.realization_id for b in ds_va])
    te_ids = torch.cat([b.realization_id for b in ds_te])
    verify_no_data_leakage(tr_ids, va_ids, te_ids)

    # Determinism check for identical split
    ds_tr_again = SionnaStreamingDataset(cfg, split="train", batch_size=4, num_batches=1, mode="single_ssb")
    b1 = ds_tr_again.next_batch()
    ds_tr.reset()
    b0 = ds_tr.next_batch()
    assert torch.allclose(b0.rx, b1.rx)
    assert torch.equal(b0.realization_id, b1.realization_id)


@pytest.mark.parametrize("ext", [".pt", ".h5"])
@pytest.mark.parametrize("num_bursts,mode", [(1, "single_ssb"), (2, "multi_burst")])
def test_cache_export_and_load_zero_leakage(
    tmp_path: Path,
    compute_device: str,
    ext: str,
    num_bursts: int,
    mode: str,
) -> None:
    cfg = ChannelConfig(
        domain="ofdm",
        channel_models=("TDL-A", "CDL-C", "UMi"),
        num_rx_ant=4 if num_bursts == 2 else 1,
        num_bursts=num_bursts,
        device=compute_device,
    )
    gen = SionnaSSBChannelGenerator(cfg)
    batches = [gen.generate_batch(6, start_realization_id=i * 6, seed=42 + i) for i in range(2)]

    cache_path = tmp_path / f"ssb_cache_{mode}{ext}"
    export_dataset_cache(cache_path, batches, seed=42)
    assert cache_path.is_file()

    ds_tr = SSBCachedDataset(cache_path, split="train", mode=mode, device=compute_device)
    ds_va = SSBCachedDataset(cache_path, split="val", mode=mode, device=compute_device)
    ds_te = SSBCachedDataset(cache_path, split="test", mode=mode, device=compute_device)

    assert len(ds_tr) > 0 and len(ds_va) > 0 and len(ds_te) > 0
    assert len(ds_tr) + len(ds_va) + len(ds_te) == 12
    assert str(ds_tr.rx.device) == compute_device
    assert ds_tr.rx.shape[1] == num_bursts

    verify_no_data_leakage(
        ds_tr.realization_id,
        ds_va.realization_id,
        ds_te.realization_id,
        train_groups=ds_tr.frame_group_id,
        val_groups=ds_va.frame_group_id,
        test_groups=ds_te.frame_group_id,
    )

    batch_out = next(iter(ds_tr.iter_batches(batch_size=4, shuffle=True, seed=42)))
    assert batch_out.rx.shape[1] == num_bursts
    assert str(batch_out.device) == compute_device
