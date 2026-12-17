"""Deterministic seeding utilities across Python, NumPy, PyTorch, and Sionna."""

from __future__ import annotations

import os
import random

import numpy as np
import sionna.phy
import torch

DEFAULT_SEED: int = 42


def get_default_seed() -> int:
    """Return configured seed from ``NR_ICS_SEED`` or default ``42``."""
    raw = os.environ.get("NR_ICS_SEED", str(DEFAULT_SEED))
    return int(raw)


def set_global_seed(seed: int = DEFAULT_SEED, *, deterministic: bool = False) -> int:
    """Seed Python, NumPy, PyTorch (CPU/CUDA), and Sionna RNGs deterministically."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    sionna.phy.config.seed = seed_int
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed_int


__all__ = ["DEFAULT_SEED", "get_default_seed", "set_global_seed"]
