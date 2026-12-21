"""PyTorch and Sionna 2.2+ device resolution utilities."""

from __future__ import annotations

import torch


def resolve_device(device: str | torch.device | None = None) -> str:
    """Resolve device string, returning indexed 'cuda:0' when CUDA is available."""
    if device is None or str(device).strip().lower() == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    dev_str = str(device).strip()
    if dev_str == "cuda":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return dev_str


def configure_sionna_device(
    device: str | torch.device | None = None,
    precision: str = "single",
) -> str:
    """Configure sionna.phy.config.device and precision, returning resolved device."""
    import sionna.phy

    resolved = resolve_device(device)
    sionna.phy.config.device = resolved
    sionna.phy.config.precision = precision
    return resolved
