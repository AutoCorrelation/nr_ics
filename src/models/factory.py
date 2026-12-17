"""Model factory, MSE channel loss, and parameter counting utilities.

Supports the 3 paper-grounded DL channel estimation models with unified
Early Fusion I/O (`[B, in_channels, 240, 4] -> [B, 2, 240, 4]`):
    - `"reesnet"`: ReEsNet (Li et al., IEEE WCL 2020)
    - `"yednn"`:   YeDNN   (Ye et al., IEEE WCL 2018)
    - `"ce_vit"`:  CE-ViT  (Liu et al., IEEE GLOBECOM 2023)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ce_vit import CEViT
from src.models.kd_students import (
    CompactYeDNNStudent,
    FlatResMLPStudent,
    PatchMixerDNNStudent,
)
from src.models.mlp_mixer import MLPMixer
from src.models.reesnet import ReEsNet
from src.models.simple_mlp_243 import ExplicitCropMLP
from src.models.simple_one_layer_mlp import SimpleOneLayerEstimator
from src.models.sp_sepmixer import ConvSepSSBNet, SPSepMixer
from src.models.yednn import YeDNN

SUPPORTED_MODELS = (
    "reesnet",
    "yednn",
    "ce_vit",
    "mlp_mixer",
    "flat_resmlp",
    "patch_mixer",
    "compact_yednn",
    "sp_sepmixer",
    "conv_sep_ssb",
    "simple_mlp_243",
    "simple_one_layer_mlp",
)


def build_model(name: str, in_channels: int | None = None, **kwargs: Any) -> nn.Module:
    """Instantiate a channel estimation model by canonical name.

    Args:
        name: Model identifier (`"reesnet"`, `"yednn"`, `"ce_vit"`,
            `"mlp_mixer"`, `"flat_resmlp"`, `"patch_mixer"`, `"compact_yednn"`,
            `"sp_sepmixer"`, `"conv_sep_ssb"`, `"simple_mlp_243"`, or
            `"simple_one_layer_mlp"`).
        in_channels: Number of input feature channels (defaults to 5 for
            `"sp_sepmixer"`/`"conv_sep_ssb"` and 3 for Early Fusion models).
        **kwargs: Additional model-specific keyword arguments.

    Returns:
        Instantiated `torch.nn.Module`.
    """
    key = name.strip().lower()
    if key == "sp_sepmixer":
        resolved_in = 5 if in_channels is None else in_channels
        return SPSepMixer(in_channels=resolved_in, **kwargs)
    if key == "conv_sep_ssb":
        resolved_in = 5 if in_channels is None else in_channels
        return ConvSepSSBNet(in_channels=resolved_in, **kwargs)
    if key == "simple_mlp_243":
        return ExplicitCropMLP(**kwargs)
    if key == "simple_one_layer_mlp":
        return SimpleOneLayerEstimator(**kwargs)

    resolved_in = 3 if in_channels is None else in_channels
    if key == "reesnet":
        return ReEsNet(in_channels=resolved_in, **kwargs)
    if key == "yednn":
        return YeDNN(in_channels=resolved_in, **kwargs)
    if key == "ce_vit":
        return CEViT(in_channels=resolved_in, **kwargs)
    if key == "mlp_mixer":
        return MLPMixer(in_channels=resolved_in, **kwargs)
    if key == "flat_resmlp":
        return FlatResMLPStudent(in_channels=resolved_in, **kwargs)
    if key == "patch_mixer":
        return PatchMixerDNNStudent(in_channels=resolved_in, **kwargs)
    if key == "compact_yednn":
        return CompactYeDNNStudent(in_channels=resolved_in, **kwargs)
    raise ValueError(
        f"Unknown model name {name!r}. Supported models: {SUPPORTED_MODELS}"
    )


def mse_channel_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute Mean Squared Error between estimated and true SSB channel grids.

    Evaluates standard element-wise MSE over the full 960 REs (240 subcarriers
    x 4 OFDM symbols, Real and Imag channels).

    Args:
        pred: Estimated channel tensor of shape `[B, 2, 240, 4]`.
        target: Ground-truth channel tensor of shape `[B, 2, 240, 4]`.

    Returns:
        Scalar MSE loss tensor.
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}"
        )
    if pred.ndim != 4 or pred.shape[1:] != (2, 240, 4):
        raise ValueError(
            f"Expected channel tensor shape [B, 2, 240, 4], got {tuple(pred.shape)}"
        )
    return F.mse_loss(pred, target)


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
