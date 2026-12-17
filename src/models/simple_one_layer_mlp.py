"""Unified 0-hidden (linear) and 1-hidden-layer MLP channel estimators.

Supports three output parameterizations while exposing a uniform
``forward(x, pci=...) -> [B, 2, 576, 1]`` interface:
    - ``"out_576"``: Direct prediction of 576 PBCH+DM-RS REs (1152 real values).
    - ``"out_243_crop"``: Prediction of 243x4 SSB map (1944 real values),
      cropped to ``[B, 2, 240, 4]`` via ``3 - (pci % 4)`` and then extracted
      to ``[B, 2, 576, 1]``.
    - ``"out_240x4"``: Direct prediction of ``[B, 2, 240, 4]`` grid (1920 real
      values), then extracted to ``[B, 2, 576, 1]``.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from src.models.simple_mlp_243 import extract_pbch_576_torch

_OUT_MODE_FEATURES: dict[str, int] = {
    "out_576": 2 * 576,      # 1152
    "out_243_crop": 2 * 243 * 4,  # 1944
    "out_240x4": 2 * 240 * 4,     # 1920
}
_SUPPORTED_ARCH_MODES = ("linear", "mlp1")
_SUPPORTED_ACTIVATIONS = ("relu", "leaky_relu")


def _make_hidden_activation(activation: str, negative_slope: float) -> nn.Module:
    """Build the configured hidden activation module."""
    if activation == "relu":
        return nn.ReLU(inplace=True)
    if activation == "leaky_relu":
        return nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
    raise ValueError(
        f"activation must be one of {_SUPPORTED_ACTIVATIONS}, got {activation!r}"
    )


class SimpleOneLayerEstimator(nn.Module):
    """Unified linear / 1-hidden-layer MLP estimator with selectable output head.

    Args:
        in_features: Input feature dimension (positive integer).
        arch_mode: ``"linear"`` (0 hidden layers, pure ``nn.Linear``) or
            ``"mlp1"`` (1 hidden layer: ``Linear -> Activation -> Dropout -> Linear``).
        out_mode: Output parameterization: ``"out_576"`` (1152),
            ``"out_243_crop"`` (1944), or ``"out_240x4"`` (1920).
        hidden_dim: Hidden layer width used when ``arch_mode == "mlp1"`` (> 0).
        dropout: Dropout probability in ``[0.0, 1.0)`` used when ``arch_mode == "mlp1"``.
        activation: Hidden activation for ``arch_mode == "mlp1"``: ``"relu"``
            (default) or ``"leaky_relu"``. Output layer is always linear.
        negative_slope: Negative slope for ``"leaky_relu"`` (finite float >= 0.0,
            default ``0.01``).
    """

    def __init__(
        self,
        in_features: int,
        arch_mode: str = "mlp1",
        out_mode: str = "out_576",
        hidden_dim: int = 512,
        dropout: float = 0.1,
        activation: str = "relu",
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if isinstance(in_features, bool) or int(in_features) <= 0:
            raise ValueError(f"in_features must be a positive int, got {in_features}")
        if arch_mode not in _SUPPORTED_ARCH_MODES:
            raise ValueError(
                f"arch_mode must be one of {_SUPPORTED_ARCH_MODES}, got {arch_mode!r}"
            )
        if out_mode not in _OUT_MODE_FEATURES:
            raise ValueError(
                f"out_mode must be one of {tuple(_OUT_MODE_FEATURES)}, got {out_mode!r}"
            )
        if isinstance(hidden_dim, bool) or int(hidden_dim) <= 0:
            raise ValueError(f"hidden_dim must be a positive int, got {hidden_dim}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        if activation not in _SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {_SUPPORTED_ACTIVATIONS}, got {activation!r}"
            )
        slope_val = float(negative_slope)
        if isinstance(negative_slope, bool) or not (
            math.isfinite(slope_val) and slope_val >= 0.0
        ):
            raise ValueError(
                f"negative_slope must be a finite float >= 0.0, got {negative_slope!r}"
            )

        self.in_features = int(in_features)
        self.arch_mode = str(arch_mode)
        self.out_mode = str(out_mode)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.activation = str(activation)
        self.negative_slope = slope_val
        self.out_features = _OUT_MODE_FEATURES[self.out_mode]

        if self.arch_mode == "linear":
            self.net = nn.Sequential(nn.Linear(self.in_features, self.out_features))
        else:
            self.net = nn.Sequential(
                nn.Linear(self.in_features, self.hidden_dim),
                _make_hidden_activation(self.activation, self.negative_slope),
                nn.Dropout(p=self.dropout),
                nn.Linear(self.hidden_dim, self.out_features),
            )

        self.register_buffer(
            "_crop_offsets",
            torch.arange(240, dtype=torch.long),
            persistent=False,
        )

    @staticmethod
    def _resolve_pci_tensor(
        pci: torch.Tensor | Sequence[int] | int | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if pci is None:
            raise ValueError("pci must be provided when out_mode='out_243_crop'")
        if isinstance(pci, torch.Tensor):
            pci_t = pci.to(device=device)
        else:
            pci_t = torch.as_tensor(pci, device=device)

        if pci_t.is_floating_point() or pci_t.is_complex():
            raise ValueError(f"pci must have an integer dtype, got {pci_t.dtype}")
        if pci_t.ndim == 0:
            pci_t = pci_t.reshape(1).expand(batch_size)
        elif pci_t.ndim == 1 and pci_t.shape[0] == batch_size:
            pass
        else:
            raise ValueError(
                f"pci must be scalar or shape ({batch_size},), got {tuple(pci_t.shape)}"
            )

        pci_long = pci_t.to(dtype=torch.long)
        if bool((pci_long < 0).any() or (pci_long > 1007).any()):
            raise ValueError("pci values must be in [0, 1007]")
        return pci_long

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        """Run the network on ``[B, in_features]`` (or ``[B, ...]`` with trailing product == ``in_features``)."""
        if x.ndim < 2:
            raise ValueError(
                f"Expected input with at least 2 dims [B, {self.in_features}], got {tuple(x.shape)}"
            )
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        if x.shape[1] != self.in_features:
            raise ValueError(
                f"Expected input feature dimension {self.in_features}, got {x.shape[1]} (shape {tuple(x.shape)})"
            )
        return self.net(x)

    def forward_grid(
        self,
        x: torch.Tensor,
        pci: torch.Tensor | Sequence[int] | int | None = None,
    ) -> torch.Tensor:
        """Predict full ``[B, 2, 240, 4]`` SSB channel grid (supported for ``out_240x4`` and ``out_243_crop``)."""
        if self.out_mode == "out_576":
            raise ValueError(
                "forward_grid is not supported for out_mode='out_576' "
                "(only produces 576 PBCH REs, not full 240x4 grid)."
            )

        raw = self.forward_raw(x)
        batch_size = raw.shape[0]
        if self.out_mode == "out_240x4":
            return raw.view(batch_size, 2, 240, 4)

        out_243 = raw.view(batch_size, 2, 243, 4)
        pci_long = self._resolve_pci_tensor(pci, batch_size, out_243.device)
        starts = 3 - torch.remainder(pci_long, 4)
        freq_idx = starts.unsqueeze(1) + self._crop_offsets.unsqueeze(0)
        gather_idx = (
            freq_idx.unsqueeze(1)
            .unsqueeze(-1)
            .expand(batch_size, 2, 240, 4)
        )
        return torch.gather(out_243, dim=2, index=gather_idx)

    def forward(
        self,
        x: torch.Tensor,
        pci: torch.Tensor | Sequence[int] | int | None = None,
    ) -> torch.Tensor:
        """Uniformly predict canonical ``[B, 2, 576, 1]`` PBCH+DM-RS channel estimates."""
        if self.out_mode == "out_576":
            raw = self.forward_raw(x)
            return raw.view(raw.shape[0], 2, 576, 1)
        return extract_pbch_576_torch(self.forward_grid(x, pci=pci))
