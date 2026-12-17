"""On-the-fly GPU streaming and cached (.pt / .h5) datasets with zero-leakage splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import torch

from src.data.channel import (
    ChannelConfig,
    SSBChannelBatch,
    SionnaSSBChannelGenerator,
)
from src.utils.device import resolve_device
from src.utils.seed import DEFAULT_SEED

VALID_SPLITS = ("train", "val", "test")
SPLIT_OFFSETS: Dict[str, int] = {
    "train": 0,
    "val": 1_000_000_000,
    "test": 2_000_000_000,
}
SPLIT_SEED_OFFSETS: Dict[str, int] = {
    "train": 0,
    "val": 100_000,
    "test": 200_000,
}


def _to_int_list(ids: Union[torch.Tensor, np.ndarray, Sequence[int]]) -> List[int]:
    if isinstance(ids, torch.Tensor):
        return [int(x) for x in ids.detach().cpu().tolist()]
    if isinstance(ids, np.ndarray):
        return [int(x) for x in ids.tolist()]
    return [int(x) for x in ids]


def split_realization_ids(
    ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> Dict[str, List[int]]:
    """Deterministically split unique realization/group IDs into disjoint train/val/test sets."""
    total = train_ratio + val_ratio + test_ratio
    if total <= 0.0:
        raise ValueError("Split ratios must sum to a positive value.")
    tr_r = train_ratio / total
    va_r = val_ratio / total

    unique_ids = sorted(set(_to_int_list(ids)))
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(unique_ids))
    shuffled = [unique_ids[i] for i in perm]

    n = len(shuffled)
    n_train = int(round(n * tr_r))
    n_val = int(round(n * va_r))
    if n >= 3:
        n_train = max(1, min(n - 2, n_train))
        n_val = max(1, min(n - n_train - 1, n_val))

    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val :]),
    }


def assign_splits(
    ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> List[str]:
    """Assign each sample ID (preserving identical IDs in the same split) to train/val/test."""
    id_list = _to_int_list(ids)
    splits = split_realization_ids(
        id_list,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    lookup: Dict[int, str] = {}
    for split_name, s_ids in splits.items():
        for sid in s_ids:
            lookup[sid] = split_name
    return [lookup[sid] for sid in id_list]


def assign_stratified_splits(
    ids: Union[torch.Tensor, np.ndarray, Sequence[Any]],
    labels: Sequence[Any],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> List[str]:
    """Stratified group-aware split keeping identical ``ids`` in the same split."""
    if len(ids) != len(labels):
        raise ValueError("ids and labels must have the same length.")
    id_list = list(ids.detach().cpu().tolist() if isinstance(ids, torch.Tensor) else ids)

    # Map each unique group ID to its first label for stratification
    group_to_label: Dict[Any, Any] = {}
    for gid, lbl in zip(id_list, labels):
        if gid not in group_to_label:
            group_to_label[gid] = lbl

    label_to_groups: Dict[Any, List[Any]] = {}
    for gid, lbl in group_to_label.items():
        label_to_groups.setdefault(lbl, []).append(gid)

    rng = np.random.default_rng(int(seed))
    total = train_ratio + val_ratio + test_ratio
    if total <= 0.0:
        raise ValueError("Split ratios must sum to a positive value.")
    tr_r = train_ratio / total
    va_r = val_ratio / total

    group_to_split: Dict[Any, str] = {}
    for lbl in sorted(label_to_groups.keys(), key=str):
        groups = sorted(label_to_groups[lbl], key=str)
        perm = rng.permutation(len(groups))
        shuffled = [groups[i] for i in perm]
        n = len(shuffled)
        n_train = int(round(n * tr_r))
        n_val = int(round(n * va_r))
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))
        for g in shuffled[:n_train]:
            group_to_split[g] = "train"
        for g in shuffled[n_train : n_train + n_val]:
            group_to_split[g] = "val"
        for g in shuffled[n_train + n_val :]:
            group_to_split[g] = "test"

    return [group_to_split[gid] for gid in id_list]


def verify_no_data_leakage(
    train_ids: Union[torch.Tensor, np.ndarray, Sequence[Any]],
    val_ids: Union[torch.Tensor, np.ndarray, Sequence[Any]],
    test_ids: Union[torch.Tensor, np.ndarray, Sequence[Any]],
    *,
    train_groups: Optional[Sequence[Any]] = None,
    val_groups: Optional[Sequence[Any]] = None,
    test_groups: Optional[Sequence[Any]] = None,
) -> bool:
    """Verify zero overlap across train/val/test for both realization IDs and frame groups."""
    def _to_set(seq: Union[torch.Tensor, np.ndarray, Sequence[Any]]) -> set:
        if isinstance(seq, torch.Tensor):
            return set(seq.detach().cpu().tolist())
        if isinstance(seq, np.ndarray):
            return set(seq.tolist())
        return set(seq)

    tr_s = _to_set(train_ids)
    va_s = _to_set(val_ids)
    te_s = _to_set(test_ids)

    if tr_s & va_s:
        raise ValueError(f"Data leakage between train and val realization_id: {sorted(tr_s & va_s)[:5]}")
    if tr_s & te_s:
        raise ValueError(f"Data leakage between train and test realization_id: {sorted(tr_s & te_s)[:5]}")
    if va_s & te_s:
        raise ValueError(f"Data leakage between val and test realization_id: {sorted(va_s & te_s)[:5]}")

    tg = _to_set(train_groups) if train_groups is not None else set()
    vg = _to_set(val_groups) if val_groups is not None else set()
    eg = _to_set(test_groups) if test_groups is not None else set()
    if tg & vg:
        raise ValueError(f"Data leakage between train and val frame_group_id: {sorted(tg & vg)[:5]}")
    if tg & eg:
        raise ValueError(f"Data leakage between train and test frame_group_id: {sorted(tg & eg)[:5]}")
    if vg & eg:
        raise ValueError(f"Data leakage between val and test frame_group_id: {sorted(vg & eg)[:5]}")

    return True


class SionnaStreamingDataset:
    """Deterministic split-isolated on-the-fly GPU streaming dataset."""

    def __init__(
        self,
        config: Union[ChannelConfig, Mapping[str, Any]],
        *,
        split: str = "train",
        batch_size: int = 16,
        num_batches: Optional[int] = None,
        mode: Optional[str] = None,
        seed: Optional[int] = None,
        tx_grid_fn: Optional[Callable[[int, int, torch.Tensor, torch.Tensor, torch.device], torch.Tensor]] = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r}; expected one of {VALID_SPLITS}.")
        cfg = config if isinstance(config, ChannelConfig) else ChannelConfig.from_dict(config)

        if mode is not None:
            if mode == "single_ssb" and cfg.num_bursts != 1:
                cfg_dict = cfg.to_dict()
                cfg_dict["num_bursts"] = 1
                cfg = ChannelConfig.from_dict(cfg_dict)
            elif mode == "multi_burst" and cfg.num_bursts < 2:
                cfg_dict = cfg.to_dict()
                cfg_dict["num_bursts"] = 2
                cfg = ChannelConfig.from_dict(cfg_dict)

        self.config = cfg
        self.split = split
        self.batch_size = int(batch_size)
        self.num_batches = num_batches
        self.mode = "single_ssb" if cfg.num_bursts == 1 else "multi_burst"
        self.base_seed = int(cfg.seed if seed is None else seed)
        self.tx_grid_fn = tx_grid_fn
        self.generator = SionnaSSBChannelGenerator(cfg)
        self._split_offset = SPLIT_OFFSETS[split]
        self._split_seed_offset = SPLIT_SEED_OFFSETS[split]
        self._cursor = 0

    @property
    def device(self) -> torch.device:
        return self.generator.device

    def reset(self) -> None:
        self._cursor = 0

    def next_batch(self) -> SSBChannelBatch:
        idx = self._cursor
        self._cursor += 1
        start_rid = self._split_offset + idx * self.batch_size
        batch_seed = self.base_seed + self._split_seed_offset + idx
        return self.generator.generate_batch(
            self.batch_size,
            start_realization_id=start_rid,
            seed=batch_seed,
            tx_grid_fn=self.tx_grid_fn,
        )

    def __len__(self) -> int:
        if self.num_batches is None:
            raise TypeError("Infinite SionnaStreamingDataset has no fixed length.")
        return int(self.num_batches)

    def __iter__(self) -> Iterator[SSBChannelBatch]:
        self._cursor = 0
        if self.num_batches is None:
            while True:
                yield self.next_batch()
        else:
            for _ in range(self.num_batches):
                yield self.next_batch()


def _concat_batches(batches: Sequence[SSBChannelBatch]) -> SSBChannelBatch:
    if len(batches) == 1:
        return batches[0]
    models: List[str] = []
    for b in batches:
        models.extend(b.channel_model)
    return SSBChannelBatch(
        rx=torch.cat([b.rx for b in batches], dim=0),
        h_true=torch.cat([b.h_true for b in batches], dim=0),
        tx_grid=torch.cat([b.tx_grid for b in batches], dim=0),
        nv_true=torch.cat([b.nv_true for b in batches], dim=0),
        pci=torch.cat([b.pci for b in batches], dim=0),
        ssb_index=torch.cat([b.ssb_index for b in batches], dim=0),
        realization_id=torch.cat([b.realization_id for b in batches], dim=0),
        snr_db=torch.cat([b.snr_db for b in batches], dim=0),
        delay_spread_ns=torch.cat([b.delay_spread_ns for b in batches], dim=0),
        doppler_hz=torch.cat([b.doppler_hz for b in batches], dim=0),
        ue_speed_mps=torch.cat([b.ue_speed_mps for b in batches], dim=0),
        cfo_hz=torch.cat([b.cfo_hz for b in batches], dim=0),
        sto_samples=torch.cat([b.sto_samples for b in batches], dim=0),
        channel_model=tuple(models),
        meta=dict(batches[0].meta),
    )


def export_dataset_cache(
    path: Union[str, Path],
    batch_or_batches: Union[SSBChannelBatch, Sequence[SSBChannelBatch]],
    *,
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = DEFAULT_SEED,
    group_ids: Optional[Sequence[Any]] = None,
    stratify_by_model: bool = True,
) -> Path:
    """Persist one or more ``SSBChannelBatch`` objects to ``.pt`` or ``.h5`` with zero-leakage splits."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(batch_or_batches, SSBChannelBatch):
        merged = batch_or_batches
    else:
        merged = _concat_batches(list(batch_or_batches))

    n = merged.batch_size
    ids_for_split: Sequence[Any]
    if group_ids is not None:
        if len(group_ids) != n:
            raise ValueError("group_ids length must match total batch size.")
        ids_for_split = list(group_ids)
    else:
        ids_for_split = merged.realization_id.detach().cpu().tolist()

    if stratify_by_model:
        split_labels = assign_stratified_splits(
            ids_for_split,
            merged.channel_model,
            train_ratio=split_ratios[0],
            val_ratio=split_ratios[1],
            test_ratio=split_ratios[2],
            seed=seed,
        )
    else:
        split_labels = assign_splits(
            ids_for_split,
            train_ratio=split_ratios[0],
            val_ratio=split_ratios[1],
            test_ratio=split_ratios[2],
            seed=seed,
        )

    mode = "single_ssb" if merged.num_bursts == 1 else "multi_burst"
    suffix = out_path.suffix.lower()

    if suffix == ".pt":
        payload: Dict[str, Any] = {
            "rx": merged.rx.detach().cpu(),
            "h_true": merged.h_true.detach().cpu(),
            "tx_grid": merged.tx_grid.detach().cpu(),
            "nv_true": merged.nv_true.detach().cpu(),
            "pci": merged.pci.detach().cpu(),
            "ssb_index": merged.ssb_index.detach().cpu(),
            "realization_id": merged.realization_id.detach().cpu(),
            "snr_db": merged.snr_db.detach().cpu(),
            "delay_spread_ns": merged.delay_spread_ns.detach().cpu(),
            "doppler_hz": merged.doppler_hz.detach().cpu(),
            "ue_speed_mps": merged.ue_speed_mps.detach().cpu(),
            "cfo_hz": merged.cfo_hz.detach().cpu(),
            "sto_samples": merged.sto_samples.detach().cpu(),
            "channel_model": list(merged.channel_model),
            "split": split_labels,
            "frame_group_id": [str(g) for g in ids_for_split],
            "mode": mode,
            "meta": dict(merged.meta),
        }
        torch.save(payload, out_path)
    elif suffix in (".h5", ".hdf5"):
        with h5py.File(out_path, "w") as f:
            f.attrs["mode"] = mode
            f.attrs["seed"] = int(seed)
            for key in (
                "rx",
                "h_true",
                "tx_grid",
                "nv_true",
                "pci",
                "ssb_index",
                "realization_id",
                "snr_db",
                "delay_spread_ns",
                "doppler_hz",
                "ue_speed_mps",
                "cfo_hz",
                "sto_samples",
            ):
                arr = getattr(merged, key).detach().cpu().numpy()
                f.create_dataset(key, data=arr)
            str_dt = h5py.string_dtype(encoding="utf-8")
            f.create_dataset("channel_model", data=np.array(list(merged.channel_model), dtype=object), dtype=str_dt)
            f.create_dataset("split", data=np.array(split_labels, dtype=object), dtype=str_dt)
            f.create_dataset("frame_group_id", data=np.array([str(g) for g in ids_for_split], dtype=object), dtype=str_dt)
    else:
        raise ValueError(f"Unsupported cache extension {suffix!r}; expected '.pt' or '.h5'.")

    return out_path


class SSBCachedDataset:
    """Cached ``.pt`` or ``.h5`` SSB dataset with split filtering and GPU placement."""

    def __init__(
        self,
        path: Union[str, Path],
        *,
        split: str = "train",
        mode: Optional[str] = None,
        device: str = "auto",
    ) -> None:
        if split not in (*VALID_SPLITS, "all"):
            raise ValueError(f"Invalid split {split!r}; expected 'train', 'val', 'test', or 'all'.")
        self.path = Path(path)
        self.split = split
        self.device = torch.device(resolve_device(device))

        suffix = self.path.suffix.lower()
        if suffix == ".pt":
            data = torch.load(self.path, map_location="cpu", weights_only=False)
            splits = list(data["split"])
            models = list(data["channel_model"])
            groups = list(data.get("frame_group_id", data["realization_id"].tolist()))
            cached_mode = str(data.get("mode", "single_ssb"))
            tensors = {
                k: data[k]
                for k in (
                    "rx",
                    "h_true",
                    "tx_grid",
                    "nv_true",
                    "pci",
                    "ssb_index",
                    "realization_id",
                    "snr_db",
                    "delay_spread_ns",
                    "doppler_hz",
                    "ue_speed_mps",
                    "cfo_hz",
                    "sto_samples",
                )
            }
        elif suffix in (".h5", ".hdf5"):
            with h5py.File(self.path, "r") as f:
                cached_mode = str(f.attrs.get("mode", "single_ssb"))
                splits = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in f["split"][:]]
                models = [m.decode("utf-8") if isinstance(m, bytes) else str(m) for m in f["channel_model"][:]]
                if "frame_group_id" in f:
                    groups = [g.decode("utf-8") if isinstance(g, bytes) else str(g) for g in f["frame_group_id"][:]]
                else:
                    groups = f["realization_id"][:].tolist()
                tensors = {
                    k: torch.from_numpy(f[k][:])
                    for k in (
                        "rx",
                        "h_true",
                        "tx_grid",
                        "nv_true",
                        "pci",
                        "ssb_index",
                        "realization_id",
                        "snr_db",
                        "delay_spread_ns",
                        "doppler_hz",
                        "ue_speed_mps",
                        "cfo_hz",
                        "sto_samples",
                    )
                }
        else:
            raise ValueError(f"Unsupported cache extension {suffix!r}; expected '.pt' or '.h5'.")

        if split == "all":
            idx = list(range(len(splits)))
        else:
            idx = [i for i, s in enumerate(splits) if s == split]
        idx_t = torch.tensor(idx, dtype=torch.long)

        rx = tensors["rx"][idx_t]
        h_true = tensors["h_true"][idx_t]
        tx_grid = tensors["tx_grid"][idx_t]

        eff_mode = cached_mode if mode is None else mode
        if eff_mode == "single_ssb" and rx.shape[1] > 1:
            rx = rx[:, :1]
            h_true = h_true[:, :1]
            tx_grid = tx_grid[:, :1]
        elif eff_mode == "multi_burst" and rx.shape[1] < 2:
            raise ValueError(f"Requested mode='multi_burst' but cached dataset has K={rx.shape[1]}.")

        self.mode = eff_mode
        self.rx = rx.to(self.device)
        self.h_true = h_true.to(self.device)
        self.tx_grid = tx_grid.to(self.device)
        self.nv_true = tensors["nv_true"][idx_t].to(self.device)
        self.pci = tensors["pci"][idx_t].to(self.device)
        self.ssb_index = tensors["ssb_index"][idx_t].to(self.device)
        self.realization_id = tensors["realization_id"][idx_t].to(self.device)
        self.snr_db = tensors["snr_db"][idx_t].to(self.device)
        self.delay_spread_ns = tensors["delay_spread_ns"][idx_t].to(self.device)
        self.doppler_hz = tensors["doppler_hz"][idx_t].to(self.device)
        self.ue_speed_mps = tensors["ue_speed_mps"][idx_t].to(self.device)
        self.cfo_hz = tensors["cfo_hz"][idx_t].to(self.device)
        self.sto_samples = tensors["sto_samples"][idx_t].to(self.device)
        self.channel_model = tuple(models[i] for i in idx)
        self.frame_group_id = tuple(groups[i] for i in idx)

    def __len__(self) -> int:
        return int(self.rx.shape[0])

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {
            "rx": self.rx[index],
            "h_true": self.h_true[index],
            "tx_grid": self.tx_grid[index],
            "nv_true": self.nv_true[index],
            "pci": self.pci[index],
            "ssb_index": self.ssb_index[index],
            "realization_id": self.realization_id[index],
            "snr_db": self.snr_db[index],
            "delay_spread_ns": self.delay_spread_ns[index],
            "doppler_hz": self.doppler_hz[index],
            "ue_speed_mps": self.ue_speed_mps[index],
            "cfo_hz": self.cfo_hz[index],
            "sto_samples": self.sto_samples[index],
            "channel_model": self.channel_model[index],
            "frame_group_id": self.frame_group_id[index],
        }

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int = DEFAULT_SEED,
    ) -> Iterator[SSBChannelBatch]:
        n = len(self)
        if shuffle:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed))
            order = torch.randperm(n, generator=gen).to(self.device)
            order_list = order.tolist()
        else:
            order = torch.arange(n, dtype=torch.long, device=self.device)
            order_list = list(range(n))

        for start in range(0, n, batch_size):
            sl = order[start : start + batch_size]
            sl_list = order_list[start : start + batch_size]
            yield SSBChannelBatch(
                rx=self.rx[sl],
                h_true=self.h_true[sl],
                tx_grid=self.tx_grid[sl],
                nv_true=self.nv_true[sl],
                pci=self.pci[sl],
                ssb_index=self.ssb_index[sl],
                realization_id=self.realization_id[sl],
                snr_db=self.snr_db[sl],
                delay_spread_ns=self.delay_spread_ns[sl],
                doppler_hz=self.doppler_hz[sl],
                ue_speed_mps=self.ue_speed_mps[sl],
                cfo_hz=self.cfo_hz[sl],
                sto_samples=self.sto_samples[sl],
                channel_model=tuple(self.channel_model[i] for i in sl_list),
                meta={"split": self.split, "mode": self.mode, "cached": True},
            )


__all__ = [
    "SPLIT_OFFSETS",
    "SPLIT_SEED_OFFSETS",
    "SSBCachedDataset",
    "SionnaStreamingDataset",
    "VALID_SPLITS",
    "assign_splits",
    "assign_stratified_splits",
    "export_dataset_cache",
    "split_realization_ids",
    "verify_no_data_leakage",
]
