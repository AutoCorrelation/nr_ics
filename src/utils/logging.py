"""Structured logging setup for NR ICS scripts and pipelines."""

from __future__ import annotations

import logging
import sys
from typing import Optional


def get_logger(name: str = "nr_ics", level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a formatted stdout logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def set_log_level(level: int, name: Optional[str] = "nr_ics") -> None:
    """Update log level for a named logger."""
    logging.getLogger(name).setLevel(level)


__all__ = ["get_logger", "set_log_level"]
