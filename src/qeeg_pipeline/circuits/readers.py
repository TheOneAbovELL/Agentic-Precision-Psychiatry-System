"""Readers for the two training datasets, written from their papers and tested on mock files (no real file was available).

MODMA (Cai et al. 2022; Lanzhou University, 128-channel EGI HydroCel net, 250 Hz, Cz reference):
  * resting state: 5 min eyes closed, exported as ``.mat``; the paper says "EEG.data" holds 129 signals, E1..E128 then the
    Cz reference; file names starting ``0201`` are patients with MDD and ``0203`` healthy controls;
  * dot-probe task: ``.raw`` files (EGI), 128 signals, three blocks (fear/neutral, sad/neutral, happy/neutral), event marks
    ``*fix``, ``*cue``, ``*isi``, ``*dot``, ``*wrp`` with the prefix f, s or h.
TDBRAIN (van Dijk et al. 2022): BIDS, ``.bdf`` (V3.1) or ``.vhdr`` (paper); the project loader reads both, 26 EEG channels + EOG/ECG/EMG,
500 Hz, eyes open and eyes closed in separate files, ``participants.tsv``.

Everything file-specific that could not be confirmed from a paper is detected from the file and reported, never assumed
silently: the variable names inside a ``.mat``, the scale of the numbers, the event descriptions.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODMA_SFREQ = 250.0
MODMA_CHANNELS = tuple(f"E{i}" for i in range(1, 129))
MODMA_GROUP_PREFIX = {"0201": "patient_mdd", "0203": "control"}
CUE_MARKS = {"fear": "fcue", "sad": "scue", "happy": "hcue"}


class ReaderError(ValueError):
    """A file does not look like the dataset it is supposed to be from; the message says what was found."""


def modma_group_from_name(name: str) -> str | None:
    stem = Path(name).stem
    for prefix, group in MODMA_GROUP_PREFIX.items():
        if stem.startswith(prefix):
            return group
    return None


def _find_signal_array(obj: Any, depth: int = 0) -> tuple[np.ndarray, float | None] | None:
    """Locate the (channels x samples) matrix inside what scipy returned for a .mat: a bare array, or a struct with .data."""
    if isinstance(obj, np.ndarray) and obj.ndim == 2 and min(obj.shape) in (128, 129) and max(obj.shape) > 1000:
        return obj, None
    if depth < 3 and hasattr(obj, "_fieldnames"):
        sr = getattr(obj, "srate", None)
        srate = float(sr) if isinstance(sr, int | float | np.number) else None
        for f in obj._fieldnames:
            hit = _find_signal_array(getattr(obj, f), depth + 1)
            if hit:
                return hit[0], hit[1] or srate
    return None


def read_modma_resting_mat(path: str | Path, *, scale_to_volts: float = 1e-6) -> Any:
    """MODMA resting ``.mat`` -> ``mne.io.RawArray`` with channels E1..E128 (the 129th signal, the Cz reference, is dropped).
    The numbers are assumed to be microvolts (Net Station export); the intake check prints their spread so a wrong scale shows."""
    import mne
    from scipy.io import loadmat

    p = Path(path)
    try:
        mat = loadmat(p, squeeze_me=True, struct_as_record=False)
    except NotImplementedError as exc:
        raise ReaderError(f"{p.name} is a MATLAB v7.3 (HDF5) file; save it as v7 or convert it before use") from exc
    found = None
    for key, val in mat.items():
        if key.startswith("__"):
            continue
        found = _find_signal_array(val)
        if found:
            break
    if not found:
        raise ReaderError(f"{p.name}: no 128- or 129-row signal matrix found among {[k for k in mat if not k.startswith('__')]}")
    data, srate = found
    if data.shape[0] not in (128, 129):
        data = data.T
    if data.shape[0] == 129:
        data = data[:128]
    info = mne.create_info(list(MODMA_CHANNELS), float(srate or MODMA_SFREQ), "eeg")
    return mne.io.RawArray(np.asarray(data, float) * scale_to_volts, info, verbose="ERROR")


def read_modma_dotprobe_raw(path: str | Path) -> Any:
    """MODMA dot-probe ``.raw`` (EGI) -> Raw with the task marks as annotations."""
    import mne

    try:
        raw = mne.io.read_raw_egi(Path(path), events_as_annotations=True, preload=True, verbose="ERROR")
    except Exception as exc:  # MNE raises several types for unreadable EGI files
        raise ReaderError(f"{Path(path).name}: cannot read as EGI .raw ({exc})") from exc
    return raw


def cue_events(raw: Any) -> dict[str, list[float]]:
    """Onset (seconds) of every cue mark, per emotion block. Matches the paper's marks 'fcue', 'scue', 'hcue' and also any
    description that ends in the mark (EGI sometimes adds a suffix); the counts are returned so the intake check can verify
    the ~160 trials per block the paper states."""
    out: dict[str, list[float]] = {k: [] for k in CUE_MARKS}
    t_first = float(getattr(raw, "first_time", 0.0))
    for ann in raw.annotations:
        desc = str(ann["description"]).strip().lower()
        for block, mark in CUE_MARKS.items():
            if desc == mark or desc.endswith(mark):
                out[block].append(float(ann["onset"]) - t_first)
    return out


# ------------------------------------------------------------------------------------------------ TDBRAIN tables
_TDB_COLUMNS = {
    "participant_id": ("participants_id", "participant_id", "subject_id", "participant"),
    "age": ("age",),
    "sex": ("gender", "sex"),
    "indication": ("indication", "referral_indication", "diagnosis"),
    "formal_status": ("formal_status", "formal_dx", "formal_diagnosis"),
    "bdi_pre": ("bdi_pre", "bdi_baseline", "bdi", "bdi_before"),
    "bdi_post": ("bdi_post", "bdi_after", "bdi_followup"),
    "session": ("sessid", "session", "ses"),
    "replication": ("replication", "is_replication"),
}


def harmonise_tdbrain_participants(tsv: str | Path | pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """TDBRAIN ``participants.tsv`` -> a small table with fixed column names, plus a report of what was and was not found.
    Column names are matched case-insensitively against the plausible names (the paper does not list them); nothing is guessed
    from values except the replication flag, which the paper ties to ids starting ``sub-19``."""
    df = tsv.copy() if isinstance(tsv, pd.DataFrame) else pd.read_csv(tsv, sep="\t", dtype=str)
    lower = {c.lower().strip(): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    found, missing = {}, []
    for target, options in _TDB_COLUMNS.items():
        src = next((lower[o] for o in options if o in lower), None)
        if src is None:
            missing.append(target)
        else:
            out[target] = df[src]
            found[target] = src
    if "participant_id" not in out:
        raise ReaderError(f"no participant id column among {list(df.columns)}")
    if "replication" not in out:
        out["replication"] = out["participant_id"].astype(str).str.startswith("sub-19")
        found["replication"] = "derived from id prefix sub-19"
    for c in ("age", "bdi_pre", "bdi_post"):
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    ind = out["indication"].astype(str).str.upper() if "indication" in out else pd.Series("", index=out.index)
    out["is_control"] = ind.str.contains("HEALTHY") | ind.eq("HEALTHY")
    out["is_mdd"] = ind.str.contains("MDD")
    return out, {
        "columns_found": found,
        "columns_missing": missing,
        "n_rows": int(len(out)),
        "n_controls": int(out["is_control"].sum()),
        "n_mdd": int(out["is_mdd"].sum()),
        "n_replication_blinded": int(out["replication"].astype(str).str.lower().isin(["true", "replication", "1"]).sum()),
    }


def parse_vhdr(path: str | Path) -> dict[str, Any]:
    """Channel names, sampling rate and file names from a BrainVision header (plain text; no MNE needed)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    interval = re.search(r"SamplingInterval\s*=\s*([0-9.eE+-]+)", text)
    n_ch = re.search(r"NumberOfChannels\s*=\s*(\d+)", text)
    channels = re.findall(r"^Ch\d+\s*=\s*([^,\r\n]+)", text, flags=re.M)
    return {
        "sfreq": 1e6 / float(interval.group(1)) if interval else None,
        "n_channels": int(n_ch.group(1)) if n_ch else len(channels),
        "channels": [c.strip() for c in channels],
    }
