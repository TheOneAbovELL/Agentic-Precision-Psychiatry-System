"""Disk budget guard: the development session must stay small (warn at 150 MB, fail at 200 MB)."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from qeeg_pipeline.paths import REPO_ROOT

logger = logging.getLogger(__name__)
EXCLUDE = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ipynb_checkpoints"}


class DiskBudgetExceeded(RuntimeError):
    """Raised when the working tree grows past the hard limit."""


def dir_size_mb(root: str | Path = REPO_ROOT, exclude: set[str] = EXCLUDE) -> float:
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in exclude]
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total / 1e6


def check_disk_budget(root: str | Path = REPO_ROOT, warn_mb: float = 150.0, fail_mb: float = 200.0) -> float:
    """Return the tree size in MB; warn above ``warn_mb`` and raise above ``fail_mb``."""
    size = dir_size_mb(root)
    if size > fail_mb:
        raise DiskBudgetExceeded(f"{size:.1f} MB under {root} exceeds the {fail_mb:.0f} MB budget")
    if size > warn_mb:
        logger.warning("disk use %.1f MB is above the %.0f MB warning level", size, warn_mb)
    return size
