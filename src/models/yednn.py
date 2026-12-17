"""YeDNN: 5-Layer Deep Neural Network for OFDM Channel Estimation.

Paper Reference:
    Hao Ye, Geoffrey Ye Li, and Biing-Hwang Juang,
    "Power of Deep Learning for Channel Estimation and Signal Detection
    in OFDM Systems,"
    IEEE Wireless Communications Letters (WCL), vol. 7, no. 1,
    pp. 114-117, Feb. 2018. DOI: 10.1109/LWC.2017.2757490.

Architecture & Hyperparameters Extracted from the Original PDF:
    - Section II-A (p. 115), Section II-C (p. 116), & Fig. 1 (p. 115):
      * 5-layer fully-connected MLP (input layer + 3 hidden layers + output layer).
      * Neuron counts per layer in the original paper:
        [256, 500, 250, 120, 16]
        - Input layer: 256 (Real and Imag parts of 2 OFDM blocks x 64 subcarriers)
        - Hidden layer 1: 500 neurons + ReLU
        - Hidden layer 2: 250 neurons + ReLU
        - Hidden layer 3: 120 neurons + ReLU
        - Output layer: 16 neurons (original paper used Sigmoid [0, 1] for
          grouped 16-bit symbol detection).
      * No Batch Normalization and no Dropout in the original architecture.
      * Loss function (Section II-C, Eq. 4): L2 (MSE) loss.
      * Simulation setup (Section III, p. 116): 64 subcarriers, CP=16,
        WINNER II 2.6 GHz, 24 paths, max delay 16 samples, QPSK.

Adaptation for Explicit 5G NR SSB Channel Estimation (240 x 4 Grid):
    - Keeps the exact 3-hidden-layer MLP backbone (500 -> 250 -> 120 with ReLU).
    - Replaces the 16-bit Sigmoid output layer with a linear output layer of
      size `2 * 240 * 4 = 1920`, reshaped to `[B, 2, 240, 4]` (ch0=Real,
      ch1=Imag), since complex channel coefficients are unbounded real values.
    - Supports two input modes:
      * `input_mode="grid"` (default): accepts `[B, in_channels, 240, 4]`,
        flattens to `[B, in_channels * 960]` for unified Early Fusion
        (`in_channels` in {3, 6, 8}).
      * `input_mode="flat"`: accepts compact pilot vector `[B, in_features]`
        (e.g., `in_features=288` for 144 REs x 2, or `796` for 398 REs x 2).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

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


class YeDNN(nn.Module):
    """5-layer MLP channel estimator based on Ye et al. (IEEE WCL 2018).

    Args:
        in_channels: Input channels when `input_mode="grid"` (default: 3).
        input_mode: Either `"grid"` (expects `[B, in_channels, 240, 4]`) or
            `"flat"` (expects `[B, in_features]`).
        in_features: Explicit flat input dimension required when
            `input_mode="flat"` (e.g. 288 for 144 REs, 796 for 398 REs).
            Ignored when `input_mode="grid"`.
        hidden_dims: Hidden layer widths (paper default: `(500, 250, 120)`).
        grid_freq: Output frequency dimension (5G NR SSB = 240).
        grid_time: Output time dimension (5G NR SSB = 4).
        dropout: Dropout probability in `[0.0, 1.0)` applied after each hidden
            activation layer when `dropout > 0.0` (default: `0.0`).
        activation: Hidden activation function: `"relu"` (default) or
            `"leaky_relu"`. Output layer is always linear.
        negative_slope: Negative slope for `"leaky_relu"` (finite float >= 0.0,
            default: `0.01`).
    """

    def __init__(
        self,
        in_channels: int = 3,
        input_mode: str = "grid",
        in_features: int | None = None,
        hidden_dims: Sequence[int] = (500, 250, 120),
        grid_freq: int = 240,
        grid_time: int = 4,
        dropout: float = 0.0,
        activation: str = "relu",
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if input_mode not in ("grid", "flat"):
            raise ValueError(
                f"input_mode must be 'grid' or 'flat', got {input_mode!r}"
            )
        if len(hidden_dims) == 0 or any(h <= 0 for h in hidden_dims):
            raise ValueError(f"hidden_dims must be non-empty positive ints, got {hidden_dims}")
        dropout_val = float(dropout)
        if not (0.0 <= dropout_val < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout!r}")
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

        self.in_channels = in_channels
        self.input_mode = input_mode
        self.hidden_dims = tuple(hidden_dims)
        self.grid_freq = grid_freq
        self.grid_time = grid_time
        self.dropout = dropout_val
        self.activation = str(activation)
        self.negative_slope = slope_val

        if input_mode == "grid":
            if in_channels <= 0:
                raise ValueError(f"in_channels must be positive, got {in_channels}")
            self.in_features = in_channels * grid_freq * grid_time
        else:
            if in_features is None or in_features <= 0:
                raise ValueError(
                    "in_features must be a positive integer when input_mode='flat'"
                )
            self.in_features = int(in_features)

        self.out_features = 2 * grid_freq * grid_time

        layers: list[nn.Module] = []
        prev_dim = self.in_features
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(_make_hidden_activation(self.activation, self.negative_slope))
            if self.dropout > 0.0:
                layers.append(nn.Dropout(p=self.dropout))
            prev_dim = h_dim
        # Linear output layer for unbounded complex channel coefficients (Re/Im)
        layers.append(nn.Linear(prev_dim, self.out_features))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_mode == "grid":
            if (
                x.ndim != 4
                or x.shape[1] != self.in_channels
                or x.shape[2] != self.grid_freq
                or x.shape[3] != self.grid_time
            ):
                raise ValueError(
                    f"Expected [B, {self.in_channels}, {self.grid_freq}, {self.grid_time}], "
                    f"got {tuple(x.shape)}"
                )
            flat = x.reshape(x.shape[0], -1)
        else:
            if x.ndim != 2 or x.shape[1] != self.in_features:
                raise ValueError(
                    f"Expected 2D input [B, {self.in_features}], got {tuple(x.shape)}"
                )
            flat = x

        out = self.mlp(flat)
        return out.reshape(x.shape[0], 2, self.grid_freq, self.grid_time)
