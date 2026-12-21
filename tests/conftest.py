"""Shared pytest fixtures for nr-ics."""

from __future__ import annotations

import pytest

from src.standard.ssb import SSBGridSpec
from src.utils.seed import seed_everything


@pytest.fixture(autouse=True)
def _default_seed() -> None:
    seed_everything(42)


@pytest.fixture
def ssb_pbch_spec() -> SSBGridSpec:
    return SSBGridSpec(pci=0, grid_mode="pbch_symbols", device="cpu")


@pytest.fixture
def ssb_full_spec() -> SSBGridSpec:
    return SSBGridSpec(pci=0, grid_mode="full_ssb", device="cpu")
