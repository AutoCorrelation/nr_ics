from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


@dataclass
class ChronologicalSplit:
    train: dict[str, torch.Tensor]
    val: dict[str, torch.Tensor]
    test: dict[str, torch.Tensor]


def _slice_split(data: dict[str, Any], start: int, end: int) -> dict[str, torch.Tensor]:
    total = int(data["H"].shape[0])
    out: dict[str, torch.Tensor] = {
        "H": data["H"][start:end].contiguous(),
        "time_index": data["time_index"][start:end].contiguous(),
        "trajectory_id": data["trajectory_id"][start:end].contiguous(),
    }
    for key, val in data.items():
        if key in out or key == "meta":
            continue
        if isinstance(val, torch.Tensor) and val.ndim >= 1 and int(val.shape[0]) == total:
            out[key] = val[start:end].contiguous()
    return out


def _select_indices_split(data: dict[str, Any], indices: torch.Tensor) -> dict[str, torch.Tensor]:
    total = int(data["H"].shape[0])
    out: dict[str, torch.Tensor] = {
        "H": data["H"][indices].contiguous(),
        "time_index": data["time_index"][indices].contiguous(),
        "trajectory_id": data["trajectory_id"][indices].contiguous(),
    }
    for key, val in data.items():
        if key in out or key == "meta":
            continue
        if isinstance(val, torch.Tensor) and val.ndim >= 1 and int(val.shape[0]) == total:
            out[key] = val[indices].contiguous()
    return out


def verify_zero_leakage(split: ChronologicalSplit) -> bool:
    """Verify strict chronological ordering and zero overlap across train/val/test."""
    splits = [("train", split.train), ("val", split.val), ("test", split.test)]

    # 1. Check strict chronological ordering within each split per trajectory_id
    per_split_traj_bounds: dict[str, dict[int, tuple[int, int, set[int]]]] = {}
    for name, s in splits:
        t_idx = s["time_index"]
        traj = s["trajectory_id"]
        if t_idx.shape[0] != traj.shape[0] or t_idx.shape[0] != s["H"].shape[0]:
            raise ValueError(f"Mismatched tensor lengths in split {name!r}.")

        bounds: dict[int, tuple[int, int, set[int]]] = {}
        for tid_val in torch.unique(traj).tolist():
            mask = traj == tid_val
            t_sub = t_idx[mask]
            if t_sub.numel() > 1 and not bool(torch.all(t_sub[1:] > t_sub[:-1])):
                raise ValueError(
                    f"Non-chronological or duplicate time_index within split {name!r} "
                    f"for trajectory_id={tid_val}."
                )
            t_list = t_sub.tolist()
            t_set = set(t_list)
            if len(t_set) != len(t_list):
                raise ValueError(
                    f"Duplicate time_index within split {name!r} for trajectory_id={tid_val}."
                )
            bounds[int(tid_val)] = (min(t_list), max(t_list), t_set)
        per_split_traj_bounds[name] = bounds

    # 2. Check zero overlap and strict chronological order across splits for same trajectory_id
    ordered_pairs = [("train", "val"), ("val", "test"), ("train", "test")]
    for earlier, later in ordered_pairs:
        b_early = per_split_traj_bounds[earlier]
        b_late = per_split_traj_bounds[later]
        for tid in set(b_early.keys()) & set(b_late.keys()):
            _, early_max, early_set = b_early[tid]
            late_min, _, late_set = b_late[tid]
            overlap = early_set & late_set
            if overlap:
                raise ValueError(
                    f"Data leakage: overlapping time_index {sorted(overlap)[:5]} between "
                    f"{earlier!r} and {later!r} for trajectory_id={tid}."
                )
            if early_max >= late_min:
                raise ValueError(
                    f"Data leakage: {earlier!r} max time_index ({early_max}) >= "
                    f"{later!r} min time_index ({late_min}) for trajectory_id={tid}."
                )

    return True


def split_chronological(
    data: dict[str, Any],
    num_train: int,
    num_val: int,
    num_test: int,
) -> ChronologicalSplit:
    """Strictly partition a chronological sequence into train, val, and test splits."""
    total = data["H"].shape[0]
    if num_train < 0 or num_val < 0 or num_test < 0:
        raise ValueError("Split sizes must be non-negative.")
    if num_train + num_val + num_test > total:
        raise ValueError(
            f"Requested {num_train + num_val + num_test} frames, but data only has {total}."
        )

    i0 = num_train
    i1 = num_train + num_val
    i2 = i1 + num_test

    split = ChronologicalSplit(
        train=_slice_split(data, 0, i0),
        val=_slice_split(data, i0, i1),
        test=_slice_split(data, i1, i2),
    )
    verify_zero_leakage(split)
    return split


def split_by_trajectory(
    data: dict[str, Any],
    num_train_traj: int,
    num_val_traj: int,
    num_test_traj: int,
) -> ChronologicalSplit:
    """Partition multi-trajectory data into disjoint train/val/test trajectory sets."""
    if num_train_traj < 0 or num_val_traj < 0 or num_test_traj < 0:
        raise ValueError("Trajectory split counts must be non-negative.")

    traj = data["trajectory_id"]
    unique_trajs = torch.unique(traj, sorted=True)
    n_avail = int(unique_trajs.numel())
    needed = num_train_traj + num_val_traj + num_test_traj
    if needed > n_avail:
        raise ValueError(
            f"Requested {needed} trajectories, but data only has {n_avail} unique trajectories."
        )

    tr_set = unique_trajs[:num_train_traj]
    va_set = unique_trajs[num_train_traj : num_train_traj + num_val_traj]
    te_set = unique_trajs[num_train_traj + num_val_traj : needed]

    tr_idx = torch.nonzero(torch.isin(traj, tr_set), as_tuple=False).squeeze(-1)
    va_idx = torch.nonzero(torch.isin(traj, va_set), as_tuple=False).squeeze(-1)
    te_idx = torch.nonzero(torch.isin(traj, te_set), as_tuple=False).squeeze(-1)

    split = ChronologicalSplit(
        train=_select_indices_split(data, tr_idx),
        val=_select_indices_split(data, va_idx),
        test=_select_indices_split(data, te_idx),
    )
    verify_zero_leakage(split)
    return split


class SSBChannelDataset(Dataset):
    """PyTorch Dataset wrapping a split dict with keys H, time_index, trajectory_id."""

    def __init__(self, split_data: dict[str, torch.Tensor]) -> None:
        self.H = split_data["H"]
        self.time_index = split_data["time_index"]
        self.trajectory_id = split_data["trajectory_id"]

    def __len__(self) -> int:
        return int(self.H.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "H": self.H[idx],
            "time_index": self.time_index[idx],
            "trajectory_id": self.trajectory_id[idx],
        }


def save_channel_cache(path: str | Path, data: dict[str, Any]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, out_path)


def load_channel_cache(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location, weights_only=False)
