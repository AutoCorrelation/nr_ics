"""JSON configuration loading, merging, and path resolution helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Union


def get_repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def get_nrdump_root(override: Union[str, Path, None] = None) -> Path:
    """Return the read-only NRdump directory path."""
    if override is not None:
        return Path(override)
    env_val = os.environ.get("NR_ICS_NRDUMP_ROOT")
    if env_val:
        return Path(env_val)
    return get_repo_root() / "NRdump"


def load_json_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a JSON configuration file into a plain dictionary."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {cfg_path}, got {type(data).__name__}")
    return data


def save_json_config(data: Mapping[str, Any], path: Union[str, Path]) -> Path:
    """Persist a configuration or summary dictionary as formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(dict(data), fh, indent=2, ensure_ascii=False)
    return out_path


__all__ = ["get_nrdump_root", "get_repo_root", "load_json_config", "save_json_config"]
