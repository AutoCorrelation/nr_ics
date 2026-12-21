"""JSON configuration loader and saver."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON configuration file into a dictionary."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    """Save a configuration dictionary as formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
