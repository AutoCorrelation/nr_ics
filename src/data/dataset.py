"""HDF5 dataset builder and PyTorch Dataset reader with zero Data Leakage.

Implements deterministic ``realization_id``-grouped Train/Val/Test splitting
(default 80/10/10) with explicit disjointness assertions across all split pairs,
HDF5 persistence, and a PyTorch ``Dataset`` supporting both ``single_ssb``
(``[240, 4]``) and ``multi_burst`` (``[K, 240, 4]``) modes from the exact same
realizations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.channel import (
    ChannelConfig,
    RealizationParams,
    RealizationSample,
    SionnaSSBChannelGenerator,
)

VALID_SPLITS: Tuple[str, ...] = ("train", "val", "test")
VALID_MODES: Tuple[str, ...] = ("single_ssb", "multi_burst")

REQUIRED_HDF5_DATASETS: Tuple[str, ...] = (
    "rx",
    "h_true",
    "pci",
    "ssb_index",
    "snr_db",
    "nv_true",
    "delay_spread_ns",
    "doppler_hz",
    "channel_model",
    "realization_id",
    "split",
)


def _decode_str(value: Any) -> str:
    """Decode HDF5 string/bytes scalars cleanly into Python ``str``."""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def verify_no_data_leakage(
    realization_ids: Sequence[int] | np.ndarray,
    splits: Sequence[str] | np.ndarray,
) -> None:
    """Assert strictly zero overlap of ``realization_id`` across Train/Val/Test splits."""
    ids_arr = np.asarray(realization_ids, dtype=np.int64)
    splits_arr = np.asarray([_decode_str(s) for s in splits], dtype=object)

    if ids_arr.shape[0] != splits_arr.shape[0]:
        raise ValueError(
            f"Length mismatch: realization_ids ({ids_arr.shape[0]}) != splits ({splits_arr.shape[0]})"
        )

    unknown = set(splits_arr.tolist()) - set(VALID_SPLITS)
    if unknown:
        raise ValueError(f"Unknown split labels: {unknown}. Expected subset of {VALID_SPLITS}.")

    train_ids = set(ids_arr[splits_arr == "train"].tolist())
    val_ids = set(ids_arr[splits_arr == "val"].tolist())
    test_ids = set(ids_arr[splits_arr == "test"].tolist())

    assert train_ids & val_ids == set(), (
        f"Data leakage detected between train and val splits: {sorted(train_ids & val_ids)[:10]}"
    )
    assert train_ids & test_ids == set(), (
        f"Data leakage detected between train and test splits: {sorted(train_ids & test_ids)[:10]}"
    )
    assert val_ids & test_ids == set(), (
        f"Data leakage detected between val and test splits: {sorted(val_ids & test_ids)[:10]}"
    )


def split_realization_ids(
    realization_ids: Sequence[int] | np.ndarray,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Deterministically partition unique ``realization_id`` values into Train/Val/Test.

    Groups by unique ``realization_id`` so all records sharing a channel realization
    always belong to the exact same split.
    """
    if train_ratio < 0.0 or val_ratio < 0.0 or test_ratio < 0.0:
        raise ValueError(
            f"Split ratios must be non-negative, got ({train_ratio}, {val_ratio}, {test_ratio})"
        )
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    unique_ids = np.unique(np.asarray(realization_ids, dtype=np.int64))
    n_unique = int(unique_ids.shape[0])

    rng = np.random.default_rng(int(seed))
    shuffled = unique_ids.copy()
    rng.shuffle(shuffled)

    n_train = int(round(n_unique * train_ratio))
    n_val = int(round(n_unique * val_ratio))
    # Clamp so counts never exceed n_unique
    if n_train + n_val > n_unique:
        n_val = max(0, n_unique - n_train)
    n_test = n_unique - n_train - n_val

    train_ids = np.sort(shuffled[:n_train])
    val_ids = np.sort(shuffled[n_train : n_train + n_val])
    test_ids = np.sort(shuffled[n_train + n_val :])

    assert len(train_ids) + len(val_ids) + len(test_ids) == n_unique
    assert set(train_ids.tolist()) & set(val_ids.tolist()) == set()
    assert set(train_ids.tolist()) & set(test_ids.tolist()) == set()
    assert set(val_ids.tolist()) & set(test_ids.tolist()) == set()

    return {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }


def assign_splits(
    realization_ids: Sequence[int] | np.ndarray,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Assign ``'train'``/``'val'``/``'test'`` labels grouped strictly by ``realization_id``."""
    ids_arr = np.asarray(realization_ids, dtype=np.int64)
    groups = split_realization_ids(
        ids_arr,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    id_to_split: Dict[int, str] = {}
    for split_name, split_ids in groups.items():
        for rid in split_ids.tolist():
            id_to_split[rid] = split_name

    splits = np.asarray([id_to_split[int(rid)] for rid in ids_arr], dtype=object)
    verify_no_data_leakage(ids_arr, splits)
    return splits


def assign_stratified_splits(
    realization_ids: Sequence[int] | np.ndarray,
    strata_labels: Sequence[str] | np.ndarray,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Assign stratified ``'train'``/``'val'``/``'test'`` labels grouped by ``realization_id``."""
    ids_arr = np.asarray(realization_ids, dtype=np.int64)
    labels_arr = np.asarray([_decode_str(s) for s in strata_labels], dtype=object)
    if ids_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError(
            f"Length mismatch: realization_ids ({ids_arr.shape[0]}) != strata_labels ({labels_arr.shape[0]})"
        )

    id_to_label: Dict[int, str] = {}
    label_to_ids: Dict[str, List[int]] = {}
    for rid_raw, label_raw in zip(ids_arr.tolist(), labels_arr.tolist()):
        rid = int(rid_raw)
        label = str(label_raw)
        prev = id_to_label.get(rid)
        if prev is not None and prev != label:
            raise ValueError(
                f"realization_id {rid} has conflicting strata labels: {prev!r} vs {label!r}"
            )
        if prev is None:
            id_to_label[rid] = label
            label_to_ids.setdefault(label, []).append(rid)

    id_to_split: Dict[int, str] = {}
    for stratum_idx, label in enumerate(sorted(label_to_ids.keys())):
        stratum_ids = np.asarray(label_to_ids[label], dtype=np.int64)
        groups = split_realization_ids(
            stratum_ids,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=int(seed) + stratum_idx * 1009,
        )
        for split_name, split_ids in groups.items():
            for rid in split_ids.tolist():
                id_to_split[int(rid)] = split_name

    splits = np.asarray([id_to_split[int(rid)] for rid in ids_arr], dtype=object)
    verify_no_data_leakage(ids_arr, splits)
    return splits


def write_dataset_hdf5(
    output_path: Union[str, Path],
    samples: Sequence[RealizationSample],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    split_seed: int = 42,
    metadata: Optional[Mapping[str, Any]] = None,
    stratify_by_model: bool = False,
    include_residual_rf_meta: bool = False,
    rf_impairments_baked: bool = False,
) -> Path:
    """Write generated ``RealizationSample`` records to an HDF5 file with grouped splits."""
    if not samples:
        raise ValueError("Cannot write an empty sample list to HDF5.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rx_arr = np.stack([s.rx for s in samples], axis=0).astype(np.complex64, copy=False)
    h_true_arr = np.stack([s.h_true for s in samples], axis=0).astype(
        np.complex64, copy=False
    )
    if rx_arr.ndim != 4 or h_true_arr.shape != rx_arr.shape:
        raise ValueError(
            f"Expected rx and h_true of shape [N, K, 240, 4], got rx={rx_arr.shape}, h_true={h_true_arr.shape}"
        )

    pci_arr = np.asarray([s.params.pci for s in samples], dtype=np.int32)
    ssb_index_arr = np.asarray([s.params.ssb_index for s in samples], dtype=np.int32)
    snr_db_arr = np.asarray([s.params.snr_db for s in samples], dtype=np.float32)
    nv_true_arr = np.asarray([s.nv_true for s in samples], dtype=np.float32)
    delay_spread_ns_arr = np.asarray(
        [s.params.delay_spread_ns for s in samples], dtype=np.float32
    )
    doppler_hz_arr = np.asarray(
        [s.params.doppler_hz for s in samples], dtype=np.float32
    )
    channel_model_list = [str(s.params.channel_model) for s in samples]
    realization_id_arr = np.asarray(
        [s.params.realization_id for s in samples], dtype=np.int64
    )

    if stratify_by_model:
        splits_arr = assign_stratified_splits(
            realization_id_arr,
            channel_model_list,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=split_seed,
        )
    else:
        splits_arr = assign_splits(
            realization_id_arr,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=split_seed,
        )
    verify_no_data_leakage(realization_id_arr, splits_arr)

    str_dtype = h5py.string_dtype(encoding="utf-8")

    with h5py.File(out_path, "w") as h5f:
        h5f.create_dataset("rx", data=rx_arr, dtype=np.complex64)
        h5f.create_dataset("h_true", data=h_true_arr, dtype=np.complex64)
        h5f.create_dataset("pci", data=pci_arr, dtype=np.int32)
        h5f.create_dataset("ssb_index", data=ssb_index_arr, dtype=np.int32)
        h5f.create_dataset("snr_db", data=snr_db_arr, dtype=np.float32)
        h5f.create_dataset("nv_true", data=nv_true_arr, dtype=np.float32)
        h5f.create_dataset(
            "delay_spread_ns", data=delay_spread_ns_arr, dtype=np.float32
        )
        h5f.create_dataset("doppler_hz", data=doppler_hz_arr, dtype=np.float32)
        h5f.create_dataset("channel_model", data=channel_model_list, dtype=str_dtype)
        h5f.create_dataset(
            "realization_id", data=realization_id_arr, dtype=np.int64
        )
        h5f.create_dataset(
            "split", data=[str(s) for s in splits_arr.tolist()], dtype=str_dtype
        )
        if include_residual_rf_meta:
            cfo_hz_arr = np.asarray(
                [s.params.cfo_hz for s in samples], dtype=np.float32
            )
            sto_samples_arr = np.asarray(
                [s.params.sto_samples for s in samples], dtype=np.float32
            )
            h5f.create_dataset("cfo_hz", data=cfo_hz_arr, dtype=np.float32)
            h5f.create_dataset("sto_samples", data=sto_samples_arr, dtype=np.float32)

        h5f.attrs["num_samples"] = int(rx_arr.shape[0])
        h5f.attrs["num_bursts"] = int(rx_arr.shape[1])
        h5f.attrs["num_ssb_subcarriers"] = int(rx_arr.shape[2])
        h5f.attrs["num_ssb_symbols"] = int(rx_arr.shape[3])
        h5f.attrs["train_ratio"] = float(train_ratio)
        h5f.attrs["val_ratio"] = float(val_ratio)
        h5f.attrs["test_ratio"] = float(test_ratio)
        h5f.attrs["split_seed"] = int(split_seed)
        h5f.attrs["stratified_by_model"] = bool(stratify_by_model)
        h5f.attrs["rf_impairments_baked"] = bool(rf_impairments_baked)
        if metadata is not None:
            for key, val in metadata.items():
                if isinstance(val, (str, int, float, bool, np.number)):
                    h5f.attrs[str(key)] = val

    return out_path


def build_dataset_hdf5(
    config: ChannelConfig,
    output_path: Union[str, Path],
    num_realizations: int,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    split_seed: int = 42,
    tx_grid_fn: Optional[Callable[[RealizationParams], np.ndarray]] = None,
    batch_size: int = 256,
) -> Path:
    """Generate ``num_realizations`` channels using ``config`` and save to HDF5."""
    generator = SionnaSSBChannelGenerator(config=config)
    samples = generator.generate_batch(
        num_realizations=num_realizations,
        start_id=0,
        tx_grid_fn=tx_grid_fn,
        batch_size=batch_size,
    )
    metadata = {
        "t_ssb_ms": float(config.t_ssb_ms),
        "rf_impairments": bool(config.rf_impairments),
        "carrier_frequency_hz": float(config.carrier_frequency_hz),
        "subcarrier_spacing_hz": float(config.subcarrier_spacing_hz),
        "seed": int(config.seed),
    }
    return write_dataset_hdf5(
        output_path=output_path,
        samples=samples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_seed=split_seed,
        metadata=metadata,
    )


class SSBChannelDataset(Dataset):
    """PyTorch ``Dataset`` reader for multi-burst SSB HDF5 datasets.

    Supports:
    - ``mode="single_ssb"``: returns ``rx`` and ``h_true`` of shape ``[240, 4]``
      sliced at ``burst_index``.
    - ``mode="multi_burst"``: returns ``rx`` and ``h_true`` of shape ``[K, 240, 4]``.
    """

    def __init__(
        self,
        hdf5_path: Union[str, Path],
        split: Optional[str] = None,
        mode: str = "multi_burst",
        burst_index: int = 0,
        load_in_memory: bool = False,
        apply_rf_impairment: bool = False,
        scs_hz: float = 30e3,
        n_fft: int = 1024,
    ) -> None:
        super().__init__()
        if split is not None and split not in VALID_SPLITS:
            raise ValueError(f"split must be None or one of {VALID_SPLITS}, got {split!r}")
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")

        self.hdf5_path = Path(hdf5_path)
        self.split = split
        self.mode = mode
        self.burst_index = int(burst_index)
        self.load_in_memory = bool(load_in_memory)
        self.apply_rf_impairment = bool(apply_rf_impairment)
        self.scs_hz = float(scs_hz)
        self.n_fft = int(n_fft)
        self._h5f: Optional[h5py.File] = None
        self._cache: Optional[Dict[str, np.ndarray]] = None

        with h5py.File(self.hdf5_path, "r") as h5f:
            missing = [k for k in REQUIRED_HDF5_DATASETS if k not in h5f]
            if missing:
                raise KeyError(
                    f"HDF5 file {self.hdf5_path} is missing required datasets: {missing}"
                )

            self._has_residual_rf_meta = "cfo_hz" in h5f and "sto_samples" in h5f
            self.rf_impairments_baked = bool(h5f.attrs.get("rf_impairments_baked", False))
            if self.apply_rf_impairment:
                if not self._has_residual_rf_meta:
                    raise KeyError(
                        "apply_rf_impairment=True requires 'cfo_hz' and 'sto_samples' datasets in HDF5."
                    )
                if self.rf_impairments_baked:
                    raise ValueError(
                        "HDF5 dataset already has rf_impairments_baked=True; refusing to apply CFO/STO twice."
                    )
                if "subcarrier_spacing_hz" in h5f.attrs and scs_hz == 30e3:
                    self.scs_hz = float(h5f.attrs["subcarrier_spacing_hz"])
                if "n_fft" in h5f.attrs and n_fft == 1024:
                    self.n_fft = int(h5f.attrs["n_fft"])

            all_ids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
            all_splits = np.asarray(
                [_decode_str(s) for s in h5f["split"][:]], dtype=object
            )
            verify_no_data_leakage(all_ids, all_splits)

            self.num_bursts = int(h5f["rx"].shape[1])
            if self.mode == "single_ssb" and not (0 <= self.burst_index < self.num_bursts):
                raise ValueError(
                    f"burst_index ({self.burst_index}) out of range for K={self.num_bursts}"
                )

            if self.split is None:
                self._indices = np.arange(all_ids.shape[0], dtype=np.int64)
            else:
                self._indices = np.nonzero(all_splits == self.split)[0].astype(np.int64)

            self._realization_ids = all_ids[self._indices]

            if self.load_in_memory:
                idx = self._indices
                self._cache = {
                    "rx": np.asarray(h5f["rx"][idx], dtype=np.complex64),
                    "h_true": np.asarray(h5f["h_true"][idx], dtype=np.complex64),
                    "pci": np.asarray(h5f["pci"][idx], dtype=np.int32),
                    "ssb_index": np.asarray(h5f["ssb_index"][idx], dtype=np.int32),
                    "snr_db": np.asarray(h5f["snr_db"][idx], dtype=np.float32),
                    "nv_true": np.asarray(h5f["nv_true"][idx], dtype=np.float32),
                    "delay_spread_ns": np.asarray(
                        h5f["delay_spread_ns"][idx], dtype=np.float32
                    ),
                    "doppler_hz": np.asarray(h5f["doppler_hz"][idx], dtype=np.float32),
                    "channel_model": np.asarray(
                        [_decode_str(s) for s in h5f["channel_model"][idx]],
                        dtype=object,
                    ),
                    "realization_id": all_ids[idx],
                    "split": all_splits[idx],
                }
                if self._has_residual_rf_meta:
                    self._cache["cfo_hz"] = np.asarray(
                        h5f["cfo_hz"][idx], dtype=np.float32
                    )
                    self._cache["sto_samples"] = np.asarray(
                        h5f["sto_samples"][idx], dtype=np.float32
                    )

    @property
    def realization_ids(self) -> np.ndarray:
        """Array of ``realization_id`` values belonging to this dataset view."""
        return self._realization_ids.copy()

    def _get_h5(self) -> h5py.File:
        if self._h5f is None:
            self._h5f = h5py.File(self.hdf5_path, "r")
        return self._h5f

    def close(self) -> None:
        """Close any open HDF5 file handle."""
        if self._h5f is not None:
            self._h5f.close()
            self._h5f = None

    def __enter__(self) -> "SSBChannelDataset":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return int(self._indices.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self)}")

        if self._cache is not None:
            rx_np = self._cache["rx"][idx]
            h_true_np = self._cache["h_true"][idx]
            pci = int(self._cache["pci"][idx])
            ssb_index = int(self._cache["ssb_index"][idx])
            snr_db = float(self._cache["snr_db"][idx])
            nv_true = float(self._cache["nv_true"][idx])
            delay_spread_ns = float(self._cache["delay_spread_ns"][idx])
            doppler_hz = float(self._cache["doppler_hz"][idx])
            channel_model = str(self._cache["channel_model"][idx])
            realization_id = int(self._cache["realization_id"][idx])
            split = str(self._cache["split"][idx])
            cfo_hz = (
                float(self._cache["cfo_hz"][idx])
                if self._has_residual_rf_meta
                else None
            )
            sto_samples = (
                float(self._cache["sto_samples"][idx])
                if self._has_residual_rf_meta
                else None
            )
        else:
            file_idx = int(self._indices[idx])
            h5f = self._get_h5()
            rx_np = np.asarray(h5f["rx"][file_idx], dtype=np.complex64)
            h_true_np = np.asarray(h5f["h_true"][file_idx], dtype=np.complex64)
            pci = int(h5f["pci"][file_idx])
            ssb_index = int(h5f["ssb_index"][file_idx])
            snr_db = float(h5f["snr_db"][file_idx])
            nv_true = float(h5f["nv_true"][file_idx])
            delay_spread_ns = float(h5f["delay_spread_ns"][file_idx])
            doppler_hz = float(h5f["doppler_hz"][file_idx])
            channel_model = _decode_str(h5f["channel_model"][file_idx])
            realization_id = int(h5f["realization_id"][file_idx])
            split = _decode_str(h5f["split"][file_idx])
            cfo_hz = float(h5f["cfo_hz"][file_idx]) if self._has_residual_rf_meta else None
            sto_samples = (
                float(h5f["sto_samples"][file_idx])
                if self._has_residual_rf_meta
                else None
            )

        if self.mode == "single_ssb":
            rx_np = rx_np[self.burst_index]
            h_true_np = h_true_np[self.burst_index]

        if self.apply_rf_impairment:
            from src.features.dump_aware import apply_residual_cfo_sto

            rx_np, h_true_np = apply_residual_cfo_sto(
                rx_np,
                h_true_np,
                cfo_hz=float(cfo_hz),
                sto_samples=float(sto_samples),
                scs_hz=self.scs_hz,
                n_fft=self.n_fft,
            )

        item: Dict[str, Any] = {
            "rx": torch.from_numpy(np.ascontiguousarray(rx_np)),
            "h_true": torch.from_numpy(np.ascontiguousarray(h_true_np)),
            "pci": pci,
            "ssb_index": ssb_index,
            "snr_db": snr_db,
            "nv_true": nv_true,
            "delay_spread_ns": delay_spread_ns,
            "doppler_hz": doppler_hz,
            "channel_model": channel_model,
            "realization_id": realization_id,
            "split": split,
        }
        if self._has_residual_rf_meta:
            item["cfo_hz"] = float(cfo_hz)
            item["sto_samples"] = float(sto_samples)
        return item


__all__ = [
    "REQUIRED_HDF5_DATASETS",
    "VALID_MODES",
    "VALID_SPLITS",
    "SSBChannelDataset",
    "assign_splits",
    "assign_stratified_splits",
    "build_dataset_hdf5",
    "split_realization_ids",
    "verify_no_data_leakage",
    "write_dataset_hdf5",
]
