"""Stage 2 AI/ML SSB channel estimator base interface and model registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional, Type

import torch
import torch.nn as nn

MODEL_REGISTRY: Dict[str, Type["BaseSSBChannelEstimator"]] = {}


class BaseSSBChannelEstimator(nn.Module, ABC):
    """Abstract base class for Stage 2 AI/ML 5G NR SSB channel estimators.

    Subclasses map real-valued pilot feature tensors ``[..., C, 240, 4]``
    (for example ``[B, C, 240, 4]``, ``[B, RxAnt, C, 240, 4]``, or
    ``[B, K, RxAnt, C, 240, 4]``) to real/imag channel estimates ``[..., 2, 240, 4]``.
    """

    def __init__(self, in_channels: int = 2, out_channels: int = 2) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

    @abstractmethod
    def forward(self, x: torch.Tensor, **meta: Any) -> torch.Tensor:
        """Estimate channel ``[..., 2, 240, 4]`` from input features ``[..., C, 240, 4]``."""

    def predict_complex(
        self,
        x: torch.Tensor,
        scale: Optional[torch.Tensor] = None,
        **meta: Any,
    ) -> torch.Tensor:
        """Run ``forward`` and convert ``[..., 2, 240, 4]`` output to complex64 ``[..., 240, 4]``."""
        out = self.forward(x, **meta)
        if out.shape[-3] != 2:
            raise ValueError(
                f"Expected channel dimension 2 (real, imag) at dim -3, got shape {tuple(out.shape)}."
            )
        h_complex = torch.complex(out[..., 0, :, :], out[..., 1, :, :]).to(dtype=torch.complex64)
        if scale is not None:
            h_complex = h_complex * scale.to(device=h_complex.device, dtype=torch.float32)
        return h_complex


def register_model(
    name: str,
    *,
    override: bool = False,
) -> Callable[[Type[BaseSSBChannelEstimator]], Type[BaseSSBChannelEstimator]]:
    """Class decorator to register a ``BaseSSBChannelEstimator`` subclass."""
    key = str(name).strip()
    if not key:
        raise ValueError("Model name must be non-empty.")

    def _decorator(cls: Type[BaseSSBChannelEstimator]) -> Type[BaseSSBChannelEstimator]:
        if not issubclass(cls, BaseSSBChannelEstimator):
            raise TypeError(f"{cls.__name__} must subclass BaseSSBChannelEstimator.")
        if key in MODEL_REGISTRY and not override:
            raise ValueError(f"Model {key!r} is already registered.")
        MODEL_REGISTRY[key] = cls
        return cls

    return _decorator


def build_model(name: str, **kwargs: Any) -> BaseSSBChannelEstimator:
    """Instantiate a registered ``BaseSSBChannelEstimator`` by name."""
    key = str(name).strip()
    if key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys())) or "<none>"
        raise KeyError(f"Unknown model {key!r}. Available: {available}.")
    return MODEL_REGISTRY[key](**kwargs)


def count_parameters(model: nn.Module, *, trainable_only: bool = True) -> int:
    """Count total (or trainable-only) parameters in ``model``."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


__all__ = [
    "BaseSSBChannelEstimator",
    "MODEL_REGISTRY",
    "build_model",
    "count_parameters",
    "register_model",
]
