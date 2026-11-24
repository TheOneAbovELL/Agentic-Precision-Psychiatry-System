"""Disk budget guard: the working tree must stay small (warn at 300 MB, fail at 400 MB; D-031).

The sprint used 150/200 MB for a 19-channel development cohort. The v1 protocol cohort (32 channels, 100 s,
48 subjects) needs ~190 MB of regenerable, git-ignored data, so the limits were raised in decision D-031 and the
raw cohort is pruned after use. Local tool caches that are not project data are excluded from the count."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from qeeg_pipeline.paths import REPO_ROOT

logger = logging.getLogger(__name__)
EXCLUDE = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints",
           "graphify-out", "graphify-code"}
WARN_MB, FAIL_MB = 300.0, 400.0
# Real data (user-supplied sources and everything derived from a drop-in data set, D-036) is not regenerable synthetic data
# and is far larger than the budget by nature: it is reported, never limited.
REAL_DATA_TOP = {"ICMR"}
REAL_DATA_PARENTS = {"datasets", "processed", "metadata", "experiments"}


def _is_real_data(root: Path, dirpath: str, name: str) -> bool:
    rel = (Path(dirpath) / name).relative_to(root).parts
    if rel[0] in REAL_DATA_TOP and len(rel) == 1:
        return True
    return len(rel) >= 2 and ((rel[0] == "data" and rel[1] == "datasets" and len(rel) == 2)
                              or (rel[-2] in REAL_DATA_PARENTS and rel[-1].startswith(("ds_", "bundle-ds_")) and len(rel) <= 3))


class DiskBudgetExceeded(RuntimeError):
    """Raised when the working tree grows past the hard limit."""


def dir_size_mb(root: str | Path = REPO_ROOT, exclude: set[str] = EXCLUDE) -> float:
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in exclude and not d.startswith(".") and not _is_real_data(Path(root), dirpath, d)]
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total / 1e6


def check_disk_budget(root: str | Path = REPO_ROOT, warn_mb: float = WARN_MB, fail_mb: float = FAIL_MB) -> float:
    """Return the tree size in MB; warn above ``warn_mb`` and raise above ``fail_mb``."""
    size = dir_size_mb(root)
    if size > fail_mb:
        raise DiskBudgetExceeded(f"{size:.1f} MB under {root} exceeds the {fail_mb:.0f} MB budget")
    if size > warn_mb:
        logger.warning("disk use %.1f MB is above the %.0f MB warning level", size, warn_mb)
    return size
