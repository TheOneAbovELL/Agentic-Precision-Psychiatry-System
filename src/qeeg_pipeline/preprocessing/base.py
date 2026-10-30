"""Shared pieces for preprocessing steps.

Every step is a function ``step(raw, cfg, ...) -> (new_raw, StepLog)`` that never mutates its input
and records the parameters it used and what it did, so the per-subject QC record is complete.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import mne
import numpy as np


@dataclass
class StepLog:
    step: str
    params: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PreprocessingError(RuntimeError):
    """A recording cannot be preprocessed under the current config (e.g. too many bad channels)."""


def data_uv(raw: mne.io.BaseRaw, picks: Any = "eeg") -> np.ndarray:
    """Signal in microvolts (MNE stores volts)."""
    return raw.get_data(picks=picks) * 1e6
