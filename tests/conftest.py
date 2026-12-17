"""Shared pytest fixtures for GPU-native Sionna 5G NR ICS tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.utils import configure_sionna_device, set_global_seed


@pytest.fixture(autouse=True)
def _reset_seed() -> None:
    """Keep test execution deterministic with default seed 42."""
    set_global_seed(42)


@pytest.fixture(scope="session")
def compute_device() -> str:
    """Return resolved CUDA device (or CPU fallback if CUDA unavailable)."""
    return configure_sionna_device("auto")


@pytest.fixture(scope="session")
def cuda_available() -> bool:
    """Whether a CUDA GPU is available in the current environment."""
    return bool(torch.cuda.is_available())


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return repository root path."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def nrdump_root(repo_root: Path) -> Path:
    """Return read-only NRdump directory path."""
    return repo_root / "NRdump"
