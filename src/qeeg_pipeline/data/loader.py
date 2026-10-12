"""Format-agnostic EEG loading, validation and channel alignment.

Rules (Master Prompt §3 and sprint §3):
* Channel names, sampling rate and duration are READ from the file and logged, never assumed.
* A recording is aligned to the configured montage by name (aliases, case, affixes). Extra EEG
  channels are dropped only if ``data.validation.allow_channel_reduction`` is true (logged);
  auxiliary channels (EOG/ECG/EMG/triggers/reference electrodes) are always dropped and logged.
* Invalid files fail with a precise reason and are listed in ``rejected.csv``; nothing is skipped
  silently and a rejected file never reaches preprocessing.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd

from qeeg_pipeline.config.schema import DataConfig
from qeeg_pipeline.montage import ChannelMapping, Montage, dig_montage, map_channels

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".edf", ".bdf", ".fif", ".csv"}
# Non-EEG channels that are dropped (and logged) without counting as "extra EEG channels".
AUX_PATTERN = re.compile(r"^(EOG|VEOG|HEOG|ECG|EKG|EMG|STI|TRIG|STATUS|MARKER|EVENT|RESP|GSR|A1|A2|M1|M2|REF|GND)",
                         re.IGNORECASE)


class LoadError(ValueError):
    """The file could not be read as EEG."""


@dataclass
class RecordingInfo:
    """What the file actually says about itself (logged, never assumed)."""
    path: str
    format: str
    ch_names: list[str]
    sfreq: float
    n_times: int

    @property
    def duration_s(self) -> float:
        return self.n_times / self.sfreq

    def to_record(self) -> dict[str, Any]:
        return {"path": self.path, "format": self.format, "n_channels_found": len(self.ch_names),
                "channels_found": "|".join(self.ch_names), "sfreq_found": self.sfreq,
                "duration_s": round(self.duration_s, 3)}


def read_sidecar(path: Path) -> dict[str, Any]:
    """``<stem>.json`` next to a CSV: {"sfreq": 250, "ch_names": [...], "units": "uV"|"V"}."""
    side = path.with_suffix(".json")
    if not side.exists():
        raise LoadError(f"{path.name}: CSV needs a sidecar {side.name} with sfreq, ch_names and units")
    try:
        spec = json.loads(side.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LoadError(f"{side.name}: invalid JSON ({exc})") from exc
    for key in ("sfreq", "units"):
        if key not in spec:
            raise LoadError(f"{side.name}: missing '{key}'")
    if spec["units"] not in ("uV", "V"):
        raise LoadError(f"{side.name}: units must be 'uV' or 'V'")
    return spec


def load_recording(path: str | Path) -> tuple[mne.io.BaseRaw, RecordingInfo]:
    """Read EDF/BDF/FIF/CSV(+sidecar) into memory and report what the file contains."""
    p = Path(path)
    if not p.exists():
        raise LoadError(f"file not found: {p}")
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise LoadError(f"{p.name}: unsupported format '{suffix}' (supported: {sorted(SUPPORTED_SUFFIXES)})")
    try:
        if suffix in (".edf", ".bdf"):
            raw = mne.io.read_raw_edf(p, preload=True, verbose="ERROR") if suffix == ".edf" \
                else mne.io.read_raw_bdf(p, preload=True, verbose="ERROR")
        elif suffix == ".fif":
            raw = mne.io.read_raw_fif(p, preload=True, verbose="ERROR")
        else:
            spec = read_sidecar(p)
            table = pd.read_csv(p)
            ch_names = list(spec.get("ch_names") or table.columns)
            if len(ch_names) != table.shape[1]:
                raise LoadError(f"{p.name}: sidecar lists {len(ch_names)} channels but CSV has {table.shape[1]} columns")
            data = table.to_numpy(dtype=np.float64).T
            if spec["units"] == "uV":
                data = data * 1e-6
            info = mne.create_info(ch_names, sfreq=float(spec["sfreq"]), ch_types="eeg")
            raw = mne.io.RawArray(data, info, verbose="ERROR")
    except LoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - any reader failure becomes a LoadError with the file name
        raise LoadError(f"{p.name}: could not be read ({type(exc).__name__}: {exc})") from exc

    info = RecordingInfo(str(p), suffix.lstrip("."), list(raw.ch_names), float(raw.info["sfreq"]), raw.n_times)
    logger.info("loaded %s: %d channels %s, %.1f Hz, %.1f s", p.name, len(info.ch_names),
                info.ch_names, info.sfreq, info.duration_s)
    return raw, info


# ---- validation -----------------------------------------------------------------------------------
@dataclass
class ValidationResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)      # rejection reasons (empty if ok)
    warnings: list[str] = field(default_factory=list)     # non-fatal notes (flat channels, dropped aux...)
    mapping: ChannelMapping | None = None
    reduced: bool = False                                 # extra EEG channels were dropped by name
    dropped_aux: list[str] = field(default_factory=list)
    flat_channels: list[str] = field(default_factory=list)
    content_hash: str | None = None

    def reason_text(self) -> str:
        return "; ".join(self.reasons)


def content_hash(data: np.ndarray) -> str:
    """Hash of the signal values (used to catch duplicate recordings under different names)."""
    return hashlib.sha1(np.ascontiguousarray(data, dtype=np.float32).tobytes()).hexdigest()[:16]


def validate_recording(raw: mne.io.BaseRaw, info: RecordingInfo, montage: Montage,
                       cfg: DataConfig) -> ValidationResult:
    """Apply every validation rule; collect ALL reasons rather than stopping at the first."""
    v = cfg.validation
    res = ValidationResult(ok=True)

    # 1) channels
    aux = [c for c in raw.ch_names if AUX_PATTERN.match(c.strip()) and montage.canonical(c) is None]
    res.dropped_aux = aux
    if aux:
        res.warnings.append(f"dropped auxiliary channels {aux}")
    mapping = map_channels([c for c in raw.ch_names if c not in aux], montage)
    res.mapping = mapping
    if mapping.duplicates:
        res.reasons.append(f"ambiguous channel names {mapping.duplicates}")
    if len(mapping.missing) > v.max_missing_channels:
        res.reasons.append(f"missing {len(mapping.missing)} required channel(s) {mapping.missing} "
                           f"(max_missing_channels={v.max_missing_channels})")
    elif mapping.missing:
        res.warnings.append(f"missing channels {mapping.missing} added as zero signals marked bad "
                            "(interpolated only if preprocess.bad_channels.interpolate is true)")
    if mapping.extra:
        if v.allow_channel_reduction:
            res.reduced = True
            res.warnings.append(f"reduced to montage '{montage.name}' by name; dropped extra EEG channels {mapping.extra}")
        else:
            res.reasons.append(f"{len(mapping.extra)} extra EEG channel(s) {mapping.extra} not in montage "
                               f"'{montage.name}' (set data.validation.allow_channel_reduction to allow)")

    # 2) sampling rate (only if the dataset config fixes one; resampling to target_fs happens later)
    if cfg.sampling_rate_hz is not None and abs(info.sfreq - cfg.sampling_rate_hz) > v.sampling_rate_tolerance_hz:
        res.reasons.append(f"sampling rate {info.sfreq:g} Hz differs from expected {cfg.sampling_rate_hz:g} Hz "
                           f"(tolerance {v.sampling_rate_tolerance_hz:g})")

    # 3) duration
    if cfg.min_duration_s is not None and info.duration_s < cfg.min_duration_s:
        res.reasons.append(f"duration {info.duration_s:.1f} s shorter than minimum {cfg.min_duration_s:g} s")

    # 4) signal content, on the channels that map (if any)
    found_names = mapping.found_in_montage_order()
    if found_names:
        data_uv = raw.get_data(picks=found_names) * 1e6
        bad_finite = [n for n, row in zip(found_names, data_uv) if not np.isfinite(row).all()]
        if bad_finite:
            res.reasons.append(f"non-finite values (NaN/inf) in channels {bad_finite}")
            data_uv = np.nan_to_num(data_uv)
        stds = data_uv.std(axis=1)
        flat = [mapping.mapping[n] for n, s in zip(found_names, stds) if s < v.flat_std_uv]
        res.flat_channels = flat
        if flat:
            frac = len(flat) / montage.n_channels
            if frac > v.max_flat_channel_fraction:
                res.reasons.append(f"{len(flat)}/{montage.n_channels} channels flat (std < {v.flat_std_uv} µV): {flat} "
                                   f"exceeds max_flat_channel_fraction={v.max_flat_channel_fraction}")
            else:
                res.warnings.append(f"flat channels {flat}")
        peak = float(np.abs(data_uv).max())
        if peak > v.max_abs_amplitude_uv:
            res.reasons.append(f"implausible amplitude: max |x| = {peak:.0f} µV > {v.max_abs_amplitude_uv:g} µV")
        med = float(np.median(stds))
        if med < v.min_median_std_uv:
            res.reasons.append(f"signal too small: median channel std {med:.3g} µV < {v.min_median_std_uv:g} µV "
                               f"(wrong units?)")
        res.content_hash = content_hash(data_uv)

    res.ok = not res.reasons
    level = logging.INFO if res.ok else logging.WARNING
    logger.log(level, "validate %s: %s%s", Path(info.path).name, "OK" if res.ok else "REJECT " + res.reason_text(),
               f" | notes: {'; '.join(res.warnings)}" if res.warnings else "")
    return res


def align_to_montage(raw: mne.io.BaseRaw, result: ValidationResult, montage: Montage) -> mne.io.BaseRaw:
    """Return a copy with exactly the montage's channels, canonical names, montage order and positions.

    Allowed-missing channels are added as zero signals and marked bad so interpolation can repair them.
    """
    if not result.ok or result.mapping is None:
        raise LoadError(f"cannot align a rejected recording: {result.reason_text()}")
    mapping = result.mapping
    found = mapping.found_in_montage_order()
    out = raw.copy().pick(found)
    out.rename_channels({f: mapping.mapping[f] for f in found})
    if mapping.missing:
        zeros = np.zeros((len(mapping.missing), out.n_times))
        info = mne.create_info(mapping.missing, out.info["sfreq"], ch_types="eeg")
        out.add_channels([mne.io.RawArray(zeros, info, verbose="ERROR")], force_update_info=True)
        out.info["bads"] = list(mapping.missing)
        logger.warning("added missing channels %s as zeros, marked bad", mapping.missing)
    out.reorder_channels(list(montage.channels))
    out.set_montage(dig_montage(montage), verbose="ERROR")
    return out


# ---- cohort table ---------------------------------------------------------------------------------
TABLE_FILES = {"metadata.csv", "subjects.csv", "rejected.csv", "participants.csv"}  # tables, not recordings


def discover_files(raw_dir: str | Path) -> list[Path]:
    """Every recording file under ``raw_dir`` (known metadata tables are excluded and logged)."""
    root = Path(raw_dir)
    files = [p for p in sorted(root.rglob("*")) if p.suffix.lower() in SUPPORTED_SUFFIXES
             and not p.name.startswith(".")]
    tables = [p for p in files if p.name.lower() in TABLE_FILES]
    if tables:
        logger.info("skipping metadata tables (not recordings): %s", [p.name for p in tables])
    return [p for p in files if p not in tables]


def build_subjects_table(raw_dir: str | Path, montage: Montage, cfg: DataConfig, *,
                         subjects_csv: str | Path | None = None, rejected_csv: str | Path | None = None,
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load + validate every file under ``raw_dir``; write ``subjects.csv`` and ``rejected.csv``.

    If the folder has a ``metadata.csv`` (synthetic cohorts, or a real dataset's participant sheet)
    its ``subject_id`` / ``archetype`` or ``group`` columns are joined by relative path.
    """
    root = Path(raw_dir)
    meta = pd.read_csv(root / "metadata.csv") if (root / "metadata.csv").exists() else None
    meta_by_path: dict[str, dict[str, Any]] = {}
    if meta is not None and "path" in meta.columns:
        meta_by_path = {str(Path(r["path"])): dict(r) for _, r in meta.iterrows()}

    if meta is None or "subject_id" not in (meta.columns if meta is not None else []):
        logger.warning("%s has no metadata.csv with subject_id: subject IDs are INFERRED from file names. "
                       "Several files of one person would count as separate subjects, which breaks "
                       "subject-level splits. Supply a metadata.csv for real data.", root)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    seen_subjects: dict[str, str] = {}
    for path in discover_files(root):
        rel = str(path.relative_to(root))
        m = meta_by_path.get(rel, {})
        sid_meta = m.get("subject_id")
        subject_id = str(sid_meta) if sid_meta is not None and not pd.isna(sid_meta) else path.stem.replace("_raw", "")
        group = m.get("archetype", m.get("group", ""))
        group = "" if group is None or (isinstance(group, float) and pd.isna(group)) else group
        session = m.get("session")
        session = "" if session is None or (isinstance(session, float) and pd.isna(session)) else str(session)
        synthetic = bool(m.get("synthetic", False)) if not pd.isna(m.get("synthetic", False)) else False
        base = {"subject_id": subject_id, "session": session, "group": group, "path": rel,
                "montage": montage.name, "synthetic": synthetic}
        try:
            raw, info = load_recording(path)
        except LoadError as exc:
            rejected.append({**base, "reason": str(exc)})
            continue
        res = validate_recording(raw, info, montage, cfg)
        if res.ok and res.content_hash and cfg.validation.reject_duplicate_content:
            if res.content_hash in seen_hashes:
                res.ok = False
                res.reasons.append(f"duplicate content of {seen_hashes[res.content_hash]}")
            else:
                seen_hashes[res.content_hash] = rel
        key = f"{subject_id}/{session}" if session else subject_id
        if res.ok:
            if key in seen_subjects:
                # Two accepted files for one subject(+session) would overwrite each other downstream and
                # silently split one person across folds. Refuse until a session column disambiguates them.
                res.ok = False
                res.reasons.append(f"second recording for subject '{subject_id}'"
                                   f"{' session ' + session if session else ''} (first: {seen_subjects[key]}); "
                                   "add a 'session' column to metadata.csv to keep both")
            else:
                seen_subjects[key] = rel
        record = {**info.to_record(), **base, "n_channels_mapped": montage.n_channels - len(res.mapping.missing)
                  if res.mapping else 0, "reduced": res.reduced, "flat_channels": "|".join(res.flat_channels),
                  "notes": "; ".join(res.warnings), "content_hash": res.content_hash or ""}
        if res.ok:
            accepted.append({**record, "status": "valid"})
        else:
            rejected.append({**record, "reason": res.reason_text()})

    subjects = pd.DataFrame(accepted)
    rejects = pd.DataFrame(rejected)
    if subjects_csv:
        Path(subjects_csv).parent.mkdir(parents=True, exist_ok=True)
        subjects.to_csv(subjects_csv, index=False)
    if rejected_csv:
        Path(rejected_csv).parent.mkdir(parents=True, exist_ok=True)
        rejects.to_csv(rejected_csv, index=False)
    logger.info("subjects table: %d valid, %d rejected (from %s)", len(subjects), len(rejects), root)
    return subjects, rejects
