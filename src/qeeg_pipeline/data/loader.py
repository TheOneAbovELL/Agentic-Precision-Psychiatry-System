"""Format-agnostic EEG loading, validation and channel alignment.

Rules (Master Prompt §3 and sprint §3):
* Channel names, sampling rate and duration are READ from the file and logged, never assumed.
* A recording is aligned to the configured montage by name (aliases, case, affixes). Extra EEG
  channels are dropped only if ``data.validation.allow_channel_reduction`` is true (logged);
  auxiliary channels (EOG/ECG/EMG/triggers/reference electrodes, any channel the file or a BIDS
  ``*_channels.tsv`` types as non-EEG, and ``data.ignore_channels``) are always dropped and logged.
* Recorded EOG (``data.eog_channels``, channels named/typed EOG, or bipolar derivations such as TDBRAIN's
  VPVA-VNVB in ``data.eog_bipolar``) is kept aside by ``eog_signals`` for the ICA eye-artefact rule.
* Invalid files fail with a precise reason and are listed in ``rejected.csv``; nothing is skipped
  silently and a rejected file never reaches preprocessing.
"""
from __future__ import annotations

import fnmatch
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

SUPPORTED_SUFFIXES = {".edf", ".bdf", ".gdf", ".vhdr", ".set", ".fif", ".csv"}
# Non-EEG channels that are dropped (and logged) without counting as "extra EEG channels".
AUX_PATTERN = re.compile(r"^(EOG|VEOG|HEOG|LOC|ROC|ECG|EKG|EMG|STI|TRIG|STATUS|MARKER|EVENT|RESP|GSR|PHOTIC|"
                         r"A1|A2|M1|M2|REF|GND)", re.IGNORECASE)
EOG_PATTERN = re.compile(r"^(EOG|VEOG|HEOG|LOC|ROC)", re.IGNORECASE)
# BIDS channels.tsv type -> MNE channel type (anything else that is not EEG becomes misc)
BIDS_TYPES = {"EEG": "eeg", "EOG": "eog", "VEOG": "eog", "HEOG": "eog", "ECG": "ecg", "EMG": "emg",
              "TRIG": "stim", "RESP": "resp", "MISC": "misc", "REF": "misc", "GSR": "gsr", "TEMP": "temperature"}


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


def bids_channels_tsv(path: Path) -> Path | None:
    """``sub-01_task-rest_channels.tsv`` for ``sub-01_task-rest_eeg.vhdr`` (BIDS), if it exists."""
    stem = path.stem
    if not stem.endswith("_eeg"):
        return None
    side = path.with_name(stem[: -len("_eeg")] + "_channels.tsv")
    return side if side.exists() else None


def apply_bids_channel_types(raw: mne.io.BaseRaw, tsv: Path) -> dict[str, str]:
    """Set channel types from a BIDS ``channels.tsv``; returns the non-EEG types applied (logged)."""
    try:
        table = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001
        raise LoadError(f"{tsv.name}: could not be read ({exc})") from exc
    if not {"name", "type"} <= set(table.columns):
        raise LoadError(f"{tsv.name}: a BIDS channels.tsv needs 'name' and 'type' columns")
    applied = {}
    for name, typ in zip(table["name"], table["type"]):
        if name in raw.ch_names and typ.upper() != "EEG":
            applied[name] = BIDS_TYPES.get(typ.upper(), "misc")
    if applied:
        raw.set_channel_types(applied, on_unit_change="ignore", verbose="ERROR")
    return applied


def load_recording(path: str | Path) -> tuple[mne.io.BaseRaw, RecordingInfo]:
    """Read EDF/BDF/GDF/BrainVision/EEGLAB/FIF/CSV(+sidecar) into memory and report what the file contains."""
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
        elif suffix == ".gdf":
            raw = mne.io.read_raw_gdf(p, preload=True, verbose="ERROR")
        elif suffix == ".vhdr":
            raw = mne.io.read_raw_brainvision(p, preload=True, verbose="ERROR")
        elif suffix == ".set":
            raw = mne.io.read_raw_eeglab(p, preload=True, verbose="ERROR")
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
    tsv = bids_channels_tsv(p)
    if tsv is not None:
        typed = apply_bids_channel_types(raw, tsv)
        if typed:
            logger.info("%s: channel types from %s: %s", p.name, tsv.name, typed)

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
    eog_channels: list[str] = field(default_factory=list)            # recorded EOG kept for ICA (file names)
    eog_bipolar: dict[str, list[str]] = field(default_factory=dict)  # derived EOG name -> [positive, negative]

    def reason_text(self) -> str:
        return "; ".join(self.reasons)

    @property
    def eog_names(self) -> list[str]:
        return list(self.eog_channels) + list(self.eog_bipolar)


def content_hash(data: np.ndarray) -> str:
    """Hash of the signal values (used to catch duplicate recordings under different names)."""
    return hashlib.sha1(np.ascontiguousarray(data, dtype=np.float32).tobytes()).hexdigest()[:16]


def _amplitude_signal(data_uv: np.ndarray, sfreq: float, highpass_hz: float | None) -> np.ndarray:
    """|x| the plausibility check judges: as recorded, or after removing each channel's median and a zero-phase
    high-pass (the first and last 2 s are dropped: filter edge transients)."""
    if not highpass_hz:
        return np.abs(data_uv)
    from scipy.signal import butter, sosfiltfilt
    sos = butter(2, highpass_hz, btype="highpass", fs=sfreq, output="sos")
    y = sosfiltfilt(sos, data_uv - np.median(data_uv, axis=1, keepdims=True), axis=1)
    edge = int(2 * sfreq)
    return np.abs(y[:, edge:-edge] if y.shape[1] > 4 * edge else y)


def validate_recording(raw: mne.io.BaseRaw, info: RecordingInfo, montage: Montage,
                       cfg: DataConfig) -> ValidationResult:
    """Apply every validation rule; collect ALL reasons rather than stopping at the first."""
    v = cfg.validation
    res = ValidationResult(ok=True)

    # 1) channels: auxiliary (by name, file/BIDS type, or listed in the dataset config) are dropped, never
    #    counted as extra EEG; a channel that IS a montage channel always stays EEG.
    types = dict(zip(raw.ch_names, raw.get_channel_types()))
    listed = set(cfg.ignore_channels) | set(cfg.eog_channels or []) | {c for pair in cfg.eog_bipolar.values() for c in pair}
    aux = [c for c in raw.ch_names if montage.canonical(c) is None
           and (AUX_PATTERN.match(c.strip()) or types[c] != "eeg" or c in listed)]
    res.dropped_aux = aux
    if aux:
        res.warnings.append(f"dropped auxiliary channels {aux}")
    eog_resolution(raw, cfg, res)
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
                               f"'{montage.name}' (non-EEG channels: list them in data.ignore_channels, "
                               "data.eog_channels or data.eog_bipolar; extra EEG electrodes: set "
                               "data.validation.allow_channel_reduction, or use a montage with these channels)")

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
        amp = _amplitude_signal(data_uv, info.sfreq, v.amplitude_highpass_hz)
        peak = float(np.percentile(amp, v.amplitude_percentile) if v.amplitude_percentile else amp.max())
        if peak > v.max_abs_amplitude_uv:
            what = f"{v.amplitude_percentile:g}th percentile of |x|" if v.amplitude_percentile else "max |x|"
            hp = f" after a {v.amplitude_highpass_hz:g} Hz high-pass" if v.amplitude_highpass_hz else ""
            res.reasons.append(f"implausible amplitude: {what}{hp} = {peak:.0f} µV > {v.max_abs_amplitude_uv:g} µV")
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


def eog_resolution(raw: mne.io.BaseRaw, cfg: DataConfig, res: ValidationResult) -> None:
    """Which recorded EOG signals this file offers: ``data.eog_channels`` (explicit) or channels named/typed EOG,
    plus every ``data.eog_bipolar`` pair whose two channels exist. Absent configured channels are warnings."""
    types = dict(zip(raw.ch_names, raw.get_channel_types()))
    if cfg.eog_channels is not None:
        res.eog_channels = [c for c in cfg.eog_channels if c in raw.ch_names]
        absent = [c for c in cfg.eog_channels if c not in raw.ch_names]
        if absent:
            res.warnings.append(f"configured EOG channels {absent} not in this file")
    else:
        sources = {c for pair in cfg.eog_bipolar.values() for c in pair}
        res.eog_channels = [c for c in raw.ch_names if c not in sources
                            and (types[c] == "eog" or EOG_PATTERN.match(c.strip()))]
    for name, (pos, neg) in cfg.eog_bipolar.items():
        if pos in raw.ch_names and neg in raw.ch_names:
            res.eog_bipolar[name] = [pos, neg]
        else:
            res.warnings.append(f"EOG derivation {name} = {pos} - {neg} skipped: "
                                f"{[c for c in (pos, neg) if c not in raw.ch_names]} not in this file")
    if res.eog_names:
        res.warnings.append(f"recorded EOG kept for ICA: {res.eog_names}")


def eog_signals(raw: mne.io.BaseRaw, result: ValidationResult) -> mne.io.BaseRaw | None:
    """The recorded EOG (and bipolar derivations) as a separate Raw on the recording's time base, or None.

    Typed ``eeg`` so the same filter/resample step as the EEG applies; it never joins the montage channels."""
    if not result.eog_names:
        return None
    rows = [raw.get_data(picks=[c])[0] for c in result.eog_channels]
    rows += [raw.get_data(picks=[p])[0] - raw.get_data(picks=[n])[0] for p, n in result.eog_bipolar.values()]
    info = mne.create_info(result.eog_names, raw.info["sfreq"], ch_types="eeg")
    return mne.io.RawArray(np.vstack(rows), info, verbose="ERROR")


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
TABLE_FILES = {"metadata.csv", "subjects.csv", "rejected.csv", "participants.csv", "participants.tsv"}  # tables, not recordings
SKIP_DIRS = {"derivatives", "sourcedata", "code", "_onboarding"}   # BIDS folders that hold copies, not raw recordings


def discover_files(raw_dir: str | Path, file_glob: str | None = None, only: set[str] | None = None) -> list[Path]:
    """Every recording file under ``raw_dir`` (known metadata tables are excluded and logged). ``file_glob`` keeps
    only matching relative paths (e.g. ``*task-restEC*`` for the eyes-closed runs of a BIDS dataset)."""
    root = Path(raw_dir)
    files = [p for p in sorted(root.rglob("*")) if p.suffix.lower() in SUPPORTED_SUFFIXES
             and not p.name.startswith(".") and not (SKIP_DIRS & {d.lower() for d in p.relative_to(root).parts[:-1]})
             and (file_glob is None or fnmatch.fnmatch(p.relative_to(root).as_posix(), file_glob))
             and (only is None or p.relative_to(root).as_posix().lower() in only)]
    tables = [p for p in files if p.name.lower() in TABLE_FILES]
    if tables:
        logger.info("skipping metadata tables (not recordings): %s", [p.name for p in tables])
    return [p for p in files if p not in tables]


def participant_sheet(root: Path) -> Path | None:
    """``participants.csv`` (Appendix-1 sheet) or a BIDS ``participants.tsv`` in the dataset folder; a sheet with
    no data rows (the unfilled template) counts as absent."""
    for n in ("participants.csv", "participants.tsv"):
        p = root / n
        if p.exists():
            with p.open(encoding="utf-8-sig", errors="replace") as fh:
                if sum(1 for line in fh if line.strip()) > 1:
                    return p
            logger.warning("%s has no rows (unfilled template): treated as absent", p.name)
    return None


def _match_participant(rel: str, by_file: dict[str, dict[str, Any]], by_id: dict[str, list[dict[str, Any]]],
                       ) -> dict[str, Any] | None:
    """Sheet row for a recording: by ``recording_file``, else a BIDS-style path containing the participant id."""
    row = by_file.get(Path(rel).as_posix().lower())
    if row is not None:
        return row
    parts = [p.lower() for p in Path(rel).parts]
    stem = Path(rel).stem.lower()
    for pid, rows in by_id.items():
        p = pid.lower()
        if p in parts[:-1] or stem == p or stem.startswith(p + "_") or f"sub-{p}" in parts[:-1]:
            if len(rows) == 1:
                return rows[0]
            tokens = set(parts[:-1]) | set(stem.split("_"))          # e.g. ses-2 folder or _ses-2_ in the name
            for r in rows:
                s = str(r.get("session") or "").lower()
                if s and (s in tokens or f"ses-{s}" in tokens):
                    return r
            return None
    return None


def build_subjects_table(raw_dir: str | Path, montage: Montage, cfg: DataConfig, *,
                         subjects_csv: str | Path | None = None, rejected_csv: str | Path | None = None,
                         sheet: str | Path | None = None, only_listed: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load + validate every file under ``raw_dir``; write ``subjects.csv`` and ``rejected.csv``.

    Subject ids and labels come from the participant sheet (``participants.csv``, Appendix-1, validated by
    ``data.participants``) when the folder has one - every recording must then have a row, rows without consent or
    excluded by the clinician are rejected, and the sheet's normalised content is written as ``clinical.csv`` next
    to ``subjects.csv``. Otherwise a synthetic cohort's ``metadata.csv`` is joined by relative path.
    """
    from qeeg_pipeline.data.participants import load_participants

    root = Path(raw_dir)
    meta = pd.read_csv(root / "metadata.csv") if (root / "metadata.csv").exists() else None
    meta_by_path: dict[str, dict[str, Any]] = {}
    if meta is not None and "path" in meta.columns:
        meta_by_path = {str(Path(r["path"])): dict(r) for _, r in meta.iterrows()}
    sheet = Path(sheet) if sheet is not None else participant_sheet(root)
    by_file: dict[str, dict[str, Any]] = {}
    by_id: dict[str, list[dict[str, Any]]] = {}
    if sheet is not None:
        rep = load_participants(sheet)
        for e in rep.errors:
            logger.error("%s: %s", sheet.name, e)
        for w in rep.warnings:
            logger.warning("%s: %s", sheet.name, w)
        for r in rep.table.to_dict("records"):
            if r.get("recording_file"):
                by_file[Path(str(r["recording_file"])).as_posix().lower()] = r
            by_id.setdefault(str(r["participant_id"]), []).append(r)
        if subjects_csv:
            out = Path(subjects_csv).parent
            out.mkdir(parents=True, exist_ok=True)
            rep.table.rename(columns={"participant_id": "subject_id"}).to_csv(out / "clinical.csv", index=False)
            (out / "participants_report.json").write_text(json.dumps(rep.to_dict(), indent=1, default=str), encoding="utf-8")
    elif meta is None or "subject_id" not in meta.columns:
        logger.warning("%s has no participants.csv (or metadata.csv with subject_id): subject IDs are INFERRED from file "
                       "names. Several files of one person would count as separate subjects, which breaks "
                       "subject-level splits. Supply a participants.csv for real data.", root)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    seen_subjects: dict[str, str] = {}
    listed = set(by_file) if (sheet is not None and only_listed) else None
    for path in discover_files(root, cfg.file_glob, listed):
        rel = str(path.relative_to(root))
        m = meta_by_path.get(rel, {})
        synthetic = bool(m.get("synthetic", False)) if not pd.isna(m.get("synthetic", False)) else False
        if sheet is not None:
            row = _match_participant(rel, by_file, by_id)
            if row is None:
                rejected.append({"subject_id": path.stem, "session": "", "group": "", "path": rel, "montage": montage.name,
                                 "synthetic": synthetic, "reason": f"no row for this recording in {sheet.name} "
                                 "(add recording_file, or name files after participant_id)"})
                continue
            subject_id, session = str(row["participant_id"]), str(row.get("session") or "")
            group = row.get("biotype_id") or ""
            excluded = [c for c in ("consent_obtained", "inclusion_confirmed") if row.get(c) == "no"]
            if excluded:
                rejected.append({"subject_id": subject_id, "session": session, "group": group, "path": rel,
                                 "montage": montage.name, "synthetic": synthetic,
                                 "reason": f"excluded by the participant sheet: {', '.join(c + ' = no' for c in excluded)}"})
                continue
        else:
            sid_meta = m.get("subject_id")
            subject_id = str(sid_meta) if sid_meta is not None and not pd.isna(sid_meta) else path.stem.replace("_raw", "")
            group = m.get("archetype", m.get("group", ""))
            group = "" if group is None or (isinstance(group, float) and pd.isna(group)) else group
            ses = m.get("session")
            session = "" if ses is None or (isinstance(ses, float) and pd.isna(ses)) else str(ses)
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
