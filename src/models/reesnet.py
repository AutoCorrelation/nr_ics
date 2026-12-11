"""ReEsNet: Deep Residual Channel Estimation Network for OFDM Systems.

Paper Reference:
    Lianjun Li, Hao Chen, Hao-Hsuan Chang, and Lingjia Liu,
    "Deep Residual Learning Meets OFDM Channel Estimation,"
    IEEE Wireless Communications Letters (WCL), vol. 9, no. 5,
    pp. 615-618, May 2020. DOI: 10.1109/LWC.2019.2962796.

Architecture & Hyperparameters Extracted from the Original PDF:
    - Section III-C (p. 617) & Fig. 2 Row Two (p. 616):
      1. Input Conv: 16 filters of size 3x3 (padding=1), mapping
         [N_pf, N_pn, 2] -> [N_pf, N_pn, 16]. Output saved for global skip.
      2. Residual Body: 4 ResBlocks (Footnote 3 tested [16,64], [8,64],
         [4,64], [4,32], [4,16], [4,8]; selected 4 blocks & 16 filters,
         ~53k params in the paper's 72x14 grid setup).
         Each ResBlock (Fig. 2 inset): Conv(16->16, 3x3) -> ReLU ->
         Conv(16->16, 3x3) + local residual skip. No Batch Normalization
         (following EDSR [13]).
      3. Post-ResBlock Conv: 16 filters of size 3x3 (padding=1), followed
         by global residual addition with the Input Conv output.
      4. Upsampling Layer: Transposed convolution (ConvTranspose2d, ref [14])
         to scale [N_pf, N_pn, 16] -> [N_f, N_n, 16] with independent
         frequency and time scaling factors.
      5. Output Conv: 2 filters of size 3x3 (padding=1), mapping
         [N_f, N_n, 16] -> [N_f, N_n, 2] (Real & Imag parts of H_hat).
    - Training note (Section III-C Eq. 8, Footnote 4 & Footnote 5):
      Original paper used L1 loss (empirically slightly better than L2),
      Adam optimizer (lr=1e-3), batch size 128, 100 epochs, SNR 0..20 dB
      (5 dB step), UE speed 0..50 km/h under 3GPP UMi (2.1 GHz, 20 MHz).
      In this benchmark, all models are evaluated fairly with MSE loss
      (`mse_channel_loss`) on the 5G NR SSB grid (240 subcarriers x 4 symbols).

Adaptation for 5G NR SSB 2x2 Ablation (144 RE vs 398 RE, single vs multi-burst):
    - Input projection accepts dynamic `in_channels` (e.g. 3 for single_ssb
      [Re, Im, Mask], 6 for multi_burst K=2, 8 for multi_burst K=2 with
      complex conjugate product difference) while keeping the 4-block,
      16-channel residual backbone identical across ablation settings.
    - Supports both:
      * `compact_input=False` (default): full zero-filled/interpolated grid
        `[B, in_channels, 240, 4]` -> `[B, 2, 240, 4]` using stride-1
        ConvTranspose2d(16, 16, kernel_size=3, padding=1).
      * `compact_input=True`: compact PBCH DM-RS pilot grid
        `[B, in_channels, 60, 3]` -> `[B, 2, 240, 4]` using asymmetric
        ConvTranspose2d(16, 16, kernel_size=(4, 2), stride=(4, 1), padding=(0, 0)).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Residual block from Li et al. (IEEE WCL 2020), Fig. 2 inset.

    Structure: Conv2d(3x3) -> ReLU -> Conv2d(3x3) + identity skip (no BN).
    """

    def __init__(self, num_filters: int = 16, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(
            num_filters, num_filters, kernel_size=kernel_size, padding=padding
        )
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            num_filters, num_filters, kernel_size=kernel_size, padding=padding
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv2(self.relu(self.conv1(x)))
        return x + residual


class ReEsNet(nn.Module):
    """Deep Residual Channel Estimation Network (ReEsNet).

    Args:
        in_channels: Number of input feature channels (default: 3 for
            [Re, Im, Mask]; 6 or 8 for multi-burst Early Fusion).
        num_filters: Feature width of residual convolutions (paper default: 16).
        num_res_blocks: Number of stacked ResBlocks (paper default: 4).
        kernel_size: Convolution kernel size (paper default: 3).
        compact_input: If True, expects compact pilot grid `[B, C, 60, 3]`
            and upsamples via ConvTranspose2d to `[B, 2, 240, 4]`.
            If False (default), expects `[B, C, 240, 4]` and outputs `[B, 2, 240, 4]`.
        grid_freq: Target frequency grid size (5G NR SSB = 240 subcarriers).
        grid_time: Target time grid size (5G NR SSB = 4 OFDM symbols).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_filters: int = 16,
        num_res_blocks: int = 4,
        kernel_size: int = 3,
        compact_input: bool = False,
        grid_freq: int = 240,
        grid_time: int = 4,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if num_filters <= 0 or num_res_blocks <= 0:
            raise ValueError("num_filters and num_res_blocks must be positive")

        self.in_channels = in_channels
        self.num_filters = num_filters
        self.num_res_blocks = num_res_blocks
        self.kernel_size = kernel_size
        self.compact_input = compact_input
        self.grid_freq = grid_freq
        self.grid_time = grid_time

        padding = kernel_size // 2

        # 1. Input convolutional layer (Section III-C: 16 filters of 3x3)
        self.head = nn.Conv2d(
            in_channels, num_filters, kernel_size=kernel_size, padding=padding
        )

        # 2. Residual body (Section III-C: 4 ResBlocks, no BN)
        self.res_blocks = nn.Sequential(
            *[ResBlock(num_filters=num_filters, kernel_size=kernel_size) for _ in range(num_res_blocks)]
        )

        # 3. Post-ResBlock conv before global residual addition
        self.body_conv = nn.Conv2d(
            num_filters, num_filters, kernel_size=kernel_size, padding=padding
        )

        # 4. Learnable upsampling via Transposed Convolution (Section III-C, ref [14])
        if compact_input:
            # Scales (60, 3) -> (240, 4):
            # H_out = (60 - 1) * 4 + 4 = 240; W_out = (3 - 1) * 1 + 2 = 4
            self.upsample = nn.ConvTranspose2d(
                num_filters,
                num_filters,
                kernel_size=(4, 2),
                stride=(4, 1),
                padding=(0, 0),
            )
        else:
            # Preserves (240, 4) -> (240, 4) with identical learnable deconvolution layer
            self.upsample = nn.ConvTranspose2d(
                num_filters,
                num_filters,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
            )

        # 5. Final convolutional layer (Section III-C: 2 filters of 3x3 -> Re/Im)
        self.tail = nn.Conv2d(
            num_filters, 2, kernel_size=kernel_size, padding=padding
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected 4D input [B, {self.in_channels}, H, W], got {tuple(x.shape)}"
            )
        if self.compact_input:
            if x.shape[2] != 60 or x.shape[3] != 3:
                raise ValueError(
                    f"compact_input=True expects spatial size (60, 3), got {tuple(x.shape[2:])}"
                )
        else:
            if x.shape[2] != self.grid_freq or x.shape[3] != self.grid_time:
                raise ValueError(
                    f"Expected spatial size ({self.grid_freq}, {self.grid_time}), "
                    f"got {tuple(x.shape[2:])}"
                )

        feat0 = self.head(x)
        res = self.body_conv(self.res_blocks(feat0))
        feat = feat0 + res  # Global residual skip (Fig. 2 Row Two)
        up = self.upsample(feat)
        out = self.tail(up)
        return out
