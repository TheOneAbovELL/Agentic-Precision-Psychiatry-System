"""Structured, idempotent logging setup."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_MARK = "_eeg_project_handler"


def setup_logging(level: int | str = "INFO", log_file: str | Path | None = None) -> logging.Logger:
    """Configure the root logger once; calling again only updates the level / adds the file."""
    root = logging.getLogger()
    root.setLevel(level)
    if not any(getattr(h, _MARK, False) for h in root.handlers):
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(logging.Formatter(_FORMAT))
        setattr(console, _MARK, True)
        root.addHandler(console)
    if log_file is not None:
        path = Path(log_file).resolve()
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == path for h in root.handlers):
            path.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(path, encoding="utf-8")
            fh.setFormatter(logging.Formatter(_FORMAT))
            setattr(fh, _MARK, True)
            root.addHandler(fh)
    return root


def close_log_files(under: str | Path) -> int:
    """Close and detach every file handler writing below ``under`` (a finished run's ``run.log``); on Windows an
    open handler would keep the run folder locked for the rest of the process. Returns how many were closed."""
    base = Path(under).resolve()
    root = logging.getLogger()
    closed = 0
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler) and (Path(h.baseFilename) == base or base in Path(h.baseFilename).parents):
            root.removeHandler(h)
            h.close()
            closed += 1
    return closed
