"""Device resolution and GPU runtime utilities for PyTorch and Sionna 2.2."""

from __future__ import annotations

import os
from typing import Dict, Union

import sionna.phy
import torch


def resolve_device(device: Union[str, torch.device, None] = None) -> str:
    """Resolve device string compatible with both PyTorch and Sionna 2.2.

    Sionna 2.2 expects indexed CUDA identifiers (e.g. ``"cuda:0"``) rather than
    bare ``"cuda"``. When ``device`` is ``None`` or ``"auto"``, selects
    ``"cuda:0"`` if CUDA is available else ``"cpu"``.
    """
    if device is None:
        raw = os.environ.get("NR_ICS_DEVICE", "auto").strip().lower()
    elif isinstance(device, torch.device):
        if device.type == "cuda":
            idx = 0 if device.index is None else device.index
            return f"cuda:{idx}"
        return device.type
    else:
        raw = str(device).strip().lower()

    if raw in ("", "auto"):
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if raw == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested ('cuda'), but torch.cuda.is_available() is False.")
        return "cuda:0"
    if raw.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA requested ({raw!r}), but torch.cuda.is_available() is False.")
        return raw
    if raw == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device specification: {device!r}")


def configure_sionna_device(
    device: Union[str, torch.device, None] = None,
    precision: str = "single",
) -> str:
    """Resolve device and apply global Sionna ``device`` and ``precision`` settings."""
    resolved = resolve_device(device)
    sionna.phy.config.device = resolved
    sionna.phy.config.precision = precision
    return resolved


def get_device_info(device: Union[str, torch.device, None] = None) -> Dict[str, object]:
    """Return runtime information for the resolved compute device."""
    resolved = resolve_device(device)
    info: Dict[str, object] = {
        "device": resolved,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "sionna_device": str(sionna.phy.config.device),
    }
    if resolved.startswith("cuda") and torch.cuda.is_available():
        idx = int(resolved.split(":")[1])
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_memory_mb"] = round(props.total_memory / (1024.0 * 1024.0), 1)
    return info


__all__ = ["configure_sionna_device", "get_device_info", "resolve_device"]
