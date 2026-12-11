"""Simple explicit 243->240x4 PCI-cropped MLP channel estimator for 144-RE SSB DM-RS.

Architecture specification:
    - Input (288): Flattened Re/Im of 144 raw PBCH DM-RS LS estimates (without
      RMS normalization or phase alignment).
    - 3 hidden FC layers with ReLU: ``288 -> 500 -> 250 -> 120`` (no BN/Dropout).
    - Linear output head (no activation): ``120 -> 1944``, reshaped to
      ``[B, 2, 243, 4]`` (``[Re/Im, subcarriers_243, symbols_4]``).
    - PCI-dependent crop: for ``v = PCI mod 4``, crops 240 subcarriers starting
      at ``3 - v`` so pilot positions ``4*m + v`` align to ``4*m + 3`` on the
      243-subcarrier reference grid, yielding ``[B, 2, 240, 4]``.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class ExplicitCropMLP(nn.Module):
    """Explicit 5-layer FC MLP predicting a 243x4 SSB map and cropping by ``PCI mod 4``.

    Args:
        in_features: Input dimension (default: 288 for 144 complex DM-RS LS estimates).
        hidden_dims: Hidden layer widths (default: ``(500, 250, 120)``).
        out_freq: Full predicted frequency dimension before cropping (default: 243).
        crop_freq: Final cropped SSB frequency dimension (default: 240).
        grid_time: Number of SSB OFDM symbols (default: 4).
        dropout: Dropout probability after each ReLU hidden layer (default: 0.0).
    """

    def __init__(
        self,
        in_features: int = 288,
        hidden_dims: Sequence[int] = (500, 250, 120),
        out_freq: int = 243,
        crop_freq: int = 240,
        grid_time: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if in_features <= 0:
            raise ValueError(f"in_features must be positive, got {in_features}")
        if len(hidden_dims) == 0 or any(h <= 0 for h in hidden_dims):
            raise ValueError(f"hidden_dims must be non-empty positive ints, got {hidden_dims}")
        if out_freq < crop_freq + 3:
            raise ValueError(
                f"out_freq ({out_freq}) must be at least crop_freq + 3 ({crop_freq + 3}) "
                "to accommodate PCI mod 4 shift offsets 0..3."
            )
        if crop_freq <= 0 or grid_time <= 0:
            raise ValueError(f"crop_freq and grid_time must be positive, got {crop_freq}, {grid_time}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.in_features = int(in_features)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.out_freq = int(out_freq)
        self.crop_freq = int(crop_freq)
        self.grid_time = int(grid_time)
        self.dropout = float(dropout)
        self.out_features = 2 * self.out_freq * self.grid_time

        layers: list[nn.Module] = []
        prev_dim = self.in_features
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU(inplace=True))
            if self.dropout > 0.0:
                layers.append(nn.Dropout(p=self.dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, self.out_features))
        self.mlp = nn.Sequential(*layers)

        self.register_buffer(
            "_crop_offsets",
            torch.arange(self.crop_freq, dtype=torch.long),
            persistent=False,
        )

    def _resolve_pci_tensor(
        self,
        pci: torch.Tensor | Sequence[int] | int | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if pci is None:
            raise ValueError("pci must be provided to ExplicitCropMLP.forward()")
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

    def forward_243(self, x: torch.Tensor) -> torch.Tensor:
        """Predict uncropped ``[B, 2, out_freq, grid_time]`` channel map from ``[B, 288]``."""
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(
                f"Expected input shape [B, {self.in_features}], got {tuple(x.shape)}"
            )
        raw = self.mlp(x)
        return raw.view(x.shape[0], 2, self.out_freq, self.grid_time)

    def forward(
        self,
        x: torch.Tensor,
        pci: torch.Tensor | Sequence[int] | int | None = None,
    ) -> torch.Tensor:
        """Predict ``[B, 2, 243, 4]`` and crop to ``[B, 2, 240, 4]`` via ``3 - (pci % 4)``."""
        out_243 = self.forward_243(x)
        batch_size = out_243.shape[0]
        pci_long = self._resolve_pci_tensor(pci, batch_size, out_243.device)

        starts = 3 - torch.remainder(pci_long, 4)  # [B] in {0, 1, 2, 3}
        freq_idx = starts.unsqueeze(1) + self._crop_offsets.unsqueeze(0)  # [B, 240]
        gather_idx = (
            freq_idx.unsqueeze(1)
            .unsqueeze(-1)
            .expand(batch_size, 2, self.crop_freq, self.grid_time)
        )
        return torch.gather(out_243, dim=2, index=gather_idx)


def extract_pbch_576_torch(grid: torch.Tensor) -> torch.Tensor:
    """Differentiable PyTorch extraction of canonical 576 PBCH+DM-RS REs from ``[B, 2, 240, 4]``.

    Returns shape ``[B, 2, 576, 1]`` matching :func:`src.features.pilots.extract_pbch_576_from_grid`.
    """
    if grid.ndim != 4 or grid.shape[1:] != (2, 240, 4):
        raise ValueError(f"Expected grid shape [B, 2, 240, 4], got {tuple(grid.shape)}")
    parts = (
        grid[:, :, :, 1],
        grid[:, :, :48, 2],
        grid[:, :, 192:, 2],
        grid[:, :, :, 3],
    )
    return torch.cat(parts, dim=2).unsqueeze(-1)
