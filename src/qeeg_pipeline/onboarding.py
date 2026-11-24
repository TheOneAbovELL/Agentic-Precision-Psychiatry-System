"""Drop-in dataset onboarding: one folder of recordings + one participant sheet in, a trained and served model out.

The folder (``data/datasets/<name>/`` by default, any path works)::

    dataset.yaml        optional manifest - every key has a default (see DATASET_TEMPLATE)
    participants.csv    Appendix-1 participant sheet (data.participants), or a BIDS participants.tsv
    <recordings>        EDF / BDF / GDF / BrainVision / EEGLAB / FIF / CSV, any sub-folder layout (BIDS works)

``check(folder)`` reads every recording header, decides the montage (an existing ``configs/montages`` file whose
channels match exactly, else a NEW montage generated from the channel names with standard 10-05 positions, pairs
and regions), makes sure the cortical operator exists for it, validates the participant sheet, counts usable
labels per class, and writes a readiness report (``_onboarding/readiness.{json,md}``) whose verdict is one of

* ``READY_TO_TRAIN``      labels with a single provenance and at least two classes that are large enough;
* ``READY_FOR_INFERENCE`` recordings are usable but there are no (usable) labels;
* ``BLOCKED``             something must be fixed first - every blocking item says what to change.

It also writes ``configs/profiles/ds_<name>.yaml`` (inherits the protocol profile; only dataset facts such as the
montage, mains frequency, EOG and ignored channels, label provenance and file filter are set there), so every
downstream script and the UI run on the dataset unchanged. ``train(folder)`` runs check -> subjects table ->
preprocessing -> features -> the experiment bundle and marks the bundle as the served model.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from qeeg_pipeline.montage import Montage, list_montages, load_montage, map_channels, normalise_name
from qeeg_pipeline.paths import CONFIG_DIR, MONTAGE_DIR, REPO_ROOT

logger = logging.getLogger(__name__)

DATASETS_DIR = REPO_ROOT / "data" / "datasets"
ONBOARDING_DIR = "_onboarding"
ACTIVE_FILE = REPO_ROOT / "experiments" / "ACTIVE"
BASE_PROFILE = "protocol_32ch.yaml"
DATASET_TEMPLATE = """\
# Dataset manifest - every key is optional; delete what you do not need. See docs/DATA_INTEGRATION_GUIDE.md.
name: {name}
montage: auto              # auto = detect from the recordings (a new configs/montages/<name>.yaml is written if none fits)
mains_hz: 50               # power-line frequency: 50 (India, Europe) or 60
file_glob: null            # keep only matching recordings, e.g. "*task-restEC*" (eyes-closed runs of a BIDS dataset)
eog_channels: null         # recorded EOG channel names; null = detect channels named/typed EOG (VEOG, HEOG, LOC, ROC)
eog_bipolar: {{}}            # derived EOG, e.g. {{VEOG: [VPVA, VNVB], HEOG: [HPHL, HNHR]}} (TDBRAIN)
ignore_channels: []        # other non-EEG channels to drop, e.g. [Erbs, OrbOcc, Mass]
labels: from_sheet         # from_sheet (biotype_label + label_source in participants.csv) | none
reference_group: null      # class id whose training subjects are the biomarker reference (healthy controls, once present)
min_duration_s: null       # null = the protocol's 90 s
experiment_scope: core     # core = baselines + each branch + fusion + controls; full = also branch pairs and ablations
"""


class OnboardingError(RuntimeError):
    pass


class DatasetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    montage: str = "auto"
    mains_hz: float = Field(50.0, gt=0)
    file_glob: str | None = None
    eog_channels: list[str] | None = None
    eog_bipolar: dict[str, list[str]] = {}
    ignore_channels: list[str] = []
    labels: str = "from_sheet"
    validation: dict[str, Any] = {}                    # overrides of data.validation (e.g. dc_removed for DC-offset recordings)
    preprocess: dict[str, Any] = {}                    # overrides of the protocol's preprocess section (documented per data set)
    only_listed: bool = False                          # read only the recordings listed in participants.csv
    recordings_dir: str | None = None                  # recordings outside the folder (read in place, never modified)
    association_measures: list[str] = []               # further numeric sheet columns related to model output
    cluster_k: list[int] = [2, 3, 4, 5, 6]             # labels: cluster - candidate numbers of subtypes (D-039)
    reference_group: str | None = None
    min_duration_s: float | None = Field(None, gt=0)
    experiment_scope: str = "core"

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", v):
            raise ValueError("name must be letters, digits, _ or - (max 48)")
        return v

    @field_validator("labels")
    @classmethod
    def _labels(cls, v: str) -> str:
        if v not in ("from_sheet", "cluster", "none"):
            raise ValueError("labels must be from_sheet, cluster or none")
        return v

    @field_validator("experiment_scope")
    @classmethod
    def _scope(cls, v: str) -> str:
        if v not in ("core", "full"):
            raise ValueError("experiment_scope must be core or full")
        return v

    @property
    def cohort(self) -> str:
        return "ds_" + re.sub(r"[^a-z0-9_]", "_", self.name.lower())


def recordings_root(folder: Path, spec: DatasetSpec) -> Path:
    """Where the recordings are: ``recordings_dir`` (relative to the data set folder, or absolute) or the folder."""
    if not spec.recordings_dir:
        return folder
    p = Path(spec.recordings_dir)
    p = p if p.is_absolute() else (folder / p)
    if not p.is_dir():
        raise OnboardingError(f"recordings_dir not found: {p}")
    return p.resolve()


def dataset_dir(name_or_path: str | Path) -> Path:
    p = Path(name_or_path)
    bare = len(p.parts) == 1 and not p.is_absolute()
    if bare:      # a bare name is ALWAYS data/datasets/<name> (on Windows "icmr" would otherwise match a source folder ICMR/)
        return (DATASETS_DIR / name_or_path).resolve()
    return p.resolve()


def load_spec(folder: Path) -> DatasetSpec:
    path = folder / "dataset.yaml"
    raw: dict[str, Any] = {}
    if path.exists():
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise OnboardingError(f"dataset.yaml: invalid YAML ({exc})") from exc
    raw.setdefault("name", folder.name)
    try:
        return DatasetSpec.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 - pydantic message lists every field
        raise OnboardingError(f"dataset.yaml: {exc}") from exc


def new_dataset(name: str, root: Path = DATASETS_DIR) -> Path:
    """Create ``root/<name>/`` with a commented dataset.yaml, an empty participant sheet and a recordings/ folder."""
    from qeeg_pipeline.data.participants import write_template

    DatasetSpec(name=name)                                   # validates the name
    folder = root / name
    if folder.exists() and any(folder.iterdir()):
        raise OnboardingError(f"{folder} already exists and is not empty")
    (folder / "recordings").mkdir(parents=True, exist_ok=True)
    (folder / "dataset.yaml").write_text(DATASET_TEMPLATE.format(name=name), encoding="utf-8")
    write_template(folder / "participants.csv")
    (folder / "README.txt").write_text(
        "Put the recordings into recordings/ (any sub-folders), fill participants.csv (one row per recording; "
        "Participant ID only - no names), adjust dataset.yaml if needed, then run\n"
        f"    python scripts/onboard_dataset.py check {name}\n    python scripts/onboard_dataset.py train {name}\n"
        "or use the Datasets screen of the web UI.\n", encoding="utf-8")
    return folder


# ---- montage ----------------------------------------------------------------------------------------------
OLD_NEW = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
REGION_RULES = (("frontocentral", ("FC",)), ("centroparietal", ("CP",)), ("temporal", ("FT", "TP", "T")),
                ("occipital", ("PO", "O", "I")), ("frontal", ("FP", "AF", "F")), ("central", ("C",)),
                ("parietal", ("P",)))


def clean_label(raw: str) -> str:
    """File label -> montage channel name: strips 'EEG ' prefixes and '-REF'-style suffixes, keeps the spelling."""
    from qeeg_pipeline.montage.core import _PREFIX_RE, _SUFFIX_RE
    return _SUFFIX_RE.sub("", _PREFIX_RE.sub("", raw.strip())).strip()


def _region(name: str) -> str | None:
    u = name.upper()
    for region, prefixes in REGION_RULES:
        if any(u.startswith(p) and (len(u) == len(p) or u[len(p)].isdigit() or u[len(p)] == "Z") for p in prefixes):
            return region
    return None


def _pairs(names: list[str]) -> list[tuple[str, str]]:
    """10-20 rule: odd numbers left, the next even number on the right (F3-F4, FC5-FC6, T7-T8, TP9-TP10)."""
    by_upper = {n.upper(): n for n in names}
    out = []
    for n in names:
        m = re.fullmatch(r"([A-Za-z]+)(\d+)", n)
        if m and int(m.group(2)) % 2 == 1:
            right = f"{m.group(1)}{int(m.group(2)) + 1}".upper()
            if right in by_upper:
                out.append((n, by_upper[right]))
    for left, right in (("T3", "T4"), ("T5", "T6")):
        if left in by_upper and right in by_upper and (by_upper[left], by_upper[right]) not in out:
            out.append((by_upper[left], by_upper[right]))
    return out


def generate_montage(name: str, file_labels: list[str], template: str = "colin27_1005") -> tuple[Montage, str]:
    """A montage (and its YAML text) for the channels of a recording, with template positions, pairs and regions."""
    import mne

    pos = {c.upper(): c for c in mne.channels.make_standard_montage(template).ch_names}
    channels = [clean_label(c) for c in file_labels]
    position_names, missing = {}, []
    for c in channels:
        u = c.upper()
        if u in pos:
            if pos[u] != c:
                position_names[c] = pos[u]
        elif OLD_NEW.get(u, "").upper() in pos:
            position_names[c] = pos[OLD_NEW[u].upper()]
        else:
            missing.append(c)
    if missing:
        raise OnboardingError(f"channels {missing} have no standard 10-05 position; if they are not EEG, list them in "
                              "dataset.yaml ignore_channels (or eog_channels / eog_bipolar)")
    aliases = {}
    for c in channels:
        alt = {v: k for k, v in OLD_NEW.items()}.get(c.upper()) or OLD_NEW.get(c.upper())
        if alt and alt.upper() not in {x.upper() for x in channels}:
            aliases[alt] = c
    regions: dict[str, list[str]] = {}
    for c in channels:
        r = _region(c)
        if r:
            regions.setdefault(r, []).append(c)
    m = Montage(name=name, channels=tuple(channels), status="ASSUMED",
                description=f"generated by onboarding from the recordings' channel names ({len(channels)} channels)",
                position_template=template, aliases=aliases, position_names=position_names,
                homologous_pairs=tuple(_pairs(channels)), regions={k: tuple(v) for k, v in regions.items()})
    text = ("# Generated by qeeg_pipeline.onboarding from the recordings' channel names. Positions come from the\n"
            f"# {template} template; check pairs and regions, then set status: CONFIRMED.\n"
            + yaml.safe_dump({"name": m.name, "status": m.status, "description": m.description,
                              "position_template": template, "channels": list(m.channels), "aliases": aliases,
                              "position_names": position_names, "homologous_pairs": [list(p) for p in m.homologous_pairs],
                              "regions": {k: list(v) for k, v in m.regions.items()}}, sort_keys=False, allow_unicode=True))
    return m, text


# ---- scanning ---------------------------------------------------------------------------------------------
@dataclass
class FileHeader:
    path: str
    format: str
    sfreq: float | None = None
    duration_s: float | None = None
    channels: list[str] = field(default_factory=list)
    eeg: list[str] = field(default_factory=list)
    error: str | None = None


def listed_files(folder: Path, spec: DatasetSpec) -> set[str] | None:
    """Lower-case relative paths of the sheet's ``recording_file`` column when ``only_listed`` (else None: all files)."""
    from qeeg_pipeline.data.loader import participant_sheet
    from qeeg_pipeline.data.participants import read_table
    sheet = participant_sheet(folder)
    if not spec.only_listed or sheet is None:
        return None
    t = read_table(sheet)
    return {Path(str(x)).as_posix().lower() for x in t.get("recording_file", []) if str(x).strip()}


def scan_headers(folder: Path, spec: DatasetSpec, only: set[str] | None = None) -> list[FileHeader]:
    """Header of every recording (no signal loaded): rate, duration, all channels and the presumed EEG channels."""
    import mne

    from qeeg_pipeline.data.loader import AUX_PATTERN, apply_bids_channel_types, bids_channels_tsv, discover_files, load_recording
    listed = set(spec.ignore_channels) | set(spec.eog_channels or []) | {c for p in spec.eog_bipolar.values() for c in p}
    out = []
    for p in discover_files(folder, spec.file_glob, only):
        rel = p.relative_to(folder).as_posix()
        h = FileHeader(rel, p.suffix.lower().lstrip("."))
        try:
            if p.suffix.lower() == ".csv":
                raw, _ = load_recording(p)
            else:
                raw = mne.io.read_raw(p, preload=False, verbose="ERROR")
                tsv = bids_channels_tsv(p)
                if tsv is not None:
                    apply_bids_channel_types(raw, tsv)
            types = dict(zip(raw.ch_names, raw.get_channel_types()))
            h.sfreq, h.duration_s = float(raw.info["sfreq"]), round(raw.n_times / float(raw.info["sfreq"]), 2)
            h.channels = list(raw.ch_names)
            h.eeg = [c for c in raw.ch_names if not (AUX_PATTERN.match(c.strip()) or types[c] != "eeg" or c in listed)]
        except Exception as exc:  # noqa: BLE001 - reported per file
            h.error = f"{type(exc).__name__}: {exc}"
        out.append(h)
    return out


def resolve_montage(headers: list[FileHeader], spec: DatasetSpec, write: bool = True) -> tuple[Montage | None, dict[str, Any]]:
    """Existing montage that fits exactly, else a generated one (written to configs/montages when ``write``)."""
    sets = Counter(tuple(sorted(normalise_name(c) for c in h.eeg)) for h in headers if h.eeg and not h.error)
    if not sets:
        return None, {"decision": "none", "reason": "no readable recording with EEG channels"}
    common, n_common = sets.most_common(1)[0]
    others = {", ".join(k): v for k, v in sets.items() if k != common}
    example = next(h for h in headers if h.eeg and tuple(sorted(normalise_name(c) for c in h.eeg)) == common)
    info: dict[str, Any] = {"n_files_with_common_layout": n_common, "other_layouts": others,
                            "channels": [clean_label(c) for c in example.eeg]}
    if spec.montage != "auto":
        m = load_montage(spec.montage)
        mapping = map_channels(example.eeg, m)
        info.update(decision="configured", montage=m.name, missing=mapping.missing, extra=mapping.extra)
        return m, info
    for name in list_montages():
        if name.startswith("test"):
            continue
        m = load_montage(name)
        mapping = map_channels(example.eeg, m)
        if not mapping.missing and not mapping.extra and not mapping.duplicates:
            info.update(decision="existing", montage=m.name)
            return m, info
    gen_name = f"{spec.cohort}_{len(example.eeg)}ch"
    m, text = generate_montage(gen_name, example.eeg)
    if write:
        (MONTAGE_DIR / f"{gen_name}.yaml").write_text(text, encoding="utf-8")
    info.update(decision="generated", montage=m.name, file=f"configs/montages/{gen_name}.yaml",
                n_pairs=len(m.homologous_pairs), regions=sorted(m.regions))
    return m, info


# ---- profile ------------------------------------------------------------------------------------------------
def profile_name(spec: DatasetSpec) -> str:
    return spec.cohort


def write_profile(spec: DatasetSpec, montage: Montage, folder: Path, provenance: str | None,
                  extra: dict[str, Any] | None = None) -> Path:
    """``configs/profiles/ds_<name>.yaml``: the protocol profile plus this dataset's facts (nothing else).
    ``extra`` adds generated sections (the subtype registry and knowledge base of ``labels: cluster``)."""
    n = montage.n_channels
    rec = recordings_root(folder, spec)
    data: dict[str, Any] = {"dataset_name": spec.cohort, "montage": montage.name, "raw_dir": str(rec),
                            "eog_channels": spec.eog_channels, "eog_bipolar": spec.eog_bipolar,
                            "ignore_channels": spec.ignore_channels, "file_glob": spec.file_glob}
    if spec.min_duration_s:
        data["min_duration_s"] = spec.min_duration_s
    if spec.validation:
        data["validation"] = dict(spec.validation)
    prof: dict[str, Any] = {"_base": BASE_PROFILE, "data": data,
            "preprocess": {"notch_hz": spec.mains_hz,
                           "bad_channels": {"max_interpolate": max(1, round(n / 8))}},   # 12.5 % as the protocol's 4 of 32
            "train": {"label_provenance": provenance, "split": {"small_class_policy": "drop"}},
            "agent": {"reference_group": spec.reference_group},
            "api": {"allowed_input_roots": ["data", str(rec)]}}
    if spec.preprocess:
        from qeeg_pipeline.config.schema import deep_merge
        prof["preprocess"] = deep_merge(prof["preprocess"], spec.preprocess)
    for section, values in (extra or {}).items():
        prof.setdefault(section, {}).update(values)
    text = ("# GENERATED by qeeg_pipeline.onboarding for data set '" + spec.name + "' - regenerated by every check;\n"
            "# change dataset.yaml (or the protocol profile), not this file.\n" + yaml.safe_dump(prof, sort_keys=False))
    path = CONFIG_DIR / "profiles" / f"{profile_name(spec)}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# ---- readiness ----------------------------------------------------------------------------------------------
@dataclass
class Readiness:
    dataset: str
    folder: str
    verdict: str
    blocking: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_recordings: int = 0
    n_valid: int = 0
    rejected: list[dict[str, str]] = field(default_factory=list)
    sampling_rates_hz: dict[str, int] = field(default_factory=dict)
    duration_s: dict[str, float] = field(default_factory=dict)
    montage: dict[str, Any] = field(default_factory=dict)
    cortical: dict[str, Any] | None = None
    eog: dict[str, int] = field(default_factory=dict)
    participants: dict[str, Any] | None = None
    label_provenance: str | None = None
    class_counts: dict[str, int] = field(default_factory=dict)
    classes_trainable: list[str] = field(default_factory=list)
    profile: str | None = None
    cohort: str = ""
    checked_utc: str = ""
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def markdown(self) -> str:
        icon = {"READY_TO_TRAIN": "READY TO TRAIN", "READY_FOR_INFERENCE": "READY FOR INFERENCE ONLY", "BLOCKED": "BLOCKED"}
        lines = [f"# Data set `{self.dataset}` - {icon.get(self.verdict, self.verdict)}", "",
                 f"Checked {self.checked_utc} · folder `{self.folder}` · profile `{self.profile}`", ""]
        if self.blocking:
            lines += ["## Must be fixed", ""] + [f"- {b}" for b in self.blocking] + [""]
        if self.warnings:
            lines += ["## Warnings", ""] + [f"- {w}" for w in self.warnings] + [""]
        lines += ["## Recordings", "", f"{self.n_valid} of {self.n_recordings} valid · sampling rates "
                  f"{self.sampling_rates_hz} Hz · duration {self.duration_s} s · recorded EOG in "
                  f"{self.eog.get('files_with_eog', 0)} files", ""]
        if self.rejected:
            lines += ["| file | reason |", "|---|---|"] + [f"| {r['path']} | {r['reason']} |" for r in self.rejected[:50]]
            lines += [f"| ... | {len(self.rejected) - 50} more in readiness.json |"] if len(self.rejected) > 50 else []
            lines.append("")
        m = self.montage
        written = f" (written to {m['file']})" if m.get("file") else ""
        lines += ["## Montage", "", f"{m.get('decision')}: `{m.get('montage')}`{written}", ""]
        if self.cortical:
            lines += [f"Cortical operator: {self.cortical}", ""]
        lines += ["## Labels", "", f"provenance: `{self.label_provenance}` · counts: {self.class_counts} · trainable classes: "
                  f"{self.classes_trainable}", ""]
        if self.participants:
            p = self.participants
            lines += [f"Participant sheet: {p.get('n_rows')} rows, {p.get('n_labelled')} labelled, scales {p.get('n_with_scale')}", ""]
        return "\n".join(lines) + "\n"


def check(folder: str | Path, *, write: bool = True, progress: Callable[[str], None] | None = None) -> Readiness:
    """Inspect a dataset folder and say exactly what is ready and what must be fixed (see module docstring)."""
    from qeeg_pipeline.config import load_config
    from qeeg_pipeline.cortical import CorticalError, get_operator
    from qeeg_pipeline.data.loader import build_subjects_table, participant_sheet
    from qeeg_pipeline.data.participants import ParticipantsError, label_provenance, load_participants

    t0 = time.perf_counter()
    root = dataset_dir(folder)
    if not root.is_dir():
        raise OnboardingError(f"dataset folder not found: {root}")
    spec = load_spec(root)
    say = progress or (lambda _s: None)
    rd = Readiness(dataset=spec.name, folder=str(root), verdict="BLOCKED", cohort=spec.cohort,
                   checked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    say("headers")
    try:
        rec_root = recordings_root(root, spec)
    except OnboardingError as exc:
        rd.blocking.append(str(exc))
        return _finish(rd, root, write, t0)
    headers = scan_headers(rec_root, spec, listed_files(root, spec))
    rd.n_recordings = len(headers)
    if not headers:
        rd.blocking.append("no recordings found (supported: .edf .bdf .gdf .vhdr .set .fif .csv+.json)"
                           + (f" matching file_glob '{spec.file_glob}'" if spec.file_glob else ""))
        return _finish(rd, root, write, t0)
    for h in headers:
        if h.error:
            rd.rejected.append({"path": h.path, "reason": f"unreadable: {h.error}"})
    rates = Counter(f"{h.sfreq:g}" for h in headers if h.sfreq)
    rd.sampling_rates_hz = dict(rates)
    durs = [h.duration_s for h in headers if h.duration_s]
    if durs:
        rd.duration_s = {"min": min(durs), "median": sorted(durs)[len(durs) // 2], "max": max(durs)}

    say("montage")
    try:
        montage, minfo = resolve_montage(headers, spec, write=write)
    except Exception as exc:  # noqa: BLE001 - every montage problem becomes a blocking item
        montage, minfo = None, {"decision": "failed", "reason": str(exc)}
    rd.montage = minfo
    if montage is None:
        rd.blocking.append(f"montage: {minfo.get('reason')}")
        return _finish(rd, root, write, t0)
    if minfo.get("other_layouts"):
        rd.warnings.append(f"{sum(minfo['other_layouts'].values())} recording(s) have a different channel layout and will be "
                           f"rejected unless they contain every channel of '{montage.name}'")
    if minfo.get("decision") == "generated":
        rd.warnings.append(f"no existing montage fitted: generated {minfo['file']} (status ASSUMED) - check its pairs and "
                           "regions and set status: CONFIRMED")

    sheet = participant_sheet(root)
    provenance = None
    if sheet is None:
        rd.warnings.append("no participants.csv: subject ids are taken from file names and there are no labels or scales")
    else:
        try:
            rep = load_participants(sheet)
            rd.participants = rep.to_dict()
            if rep.errors:
                rd.blocking.append(f"participants sheet: {len(rep.errors)} problem(s), e.g. {rep.errors[0]} (all in readiness.json)")
            rd.warnings += rep.warnings
            provenance = label_provenance(rep.table) if spec.labels == "from_sheet" else (
                "cluster_derived" if spec.labels == "cluster" else None)
            if spec.labels == "from_sheet" and rep.to_dict()["n_labelled"] and provenance is None:
                rd.blocking.append("labels: every labelled row needs the same label_source (clinical_consensus, circuit_score "
                                   "or cluster_derived); found " + str(rep.to_dict()["label_sources"]))
        except ParticipantsError as exc:                  # the sheet itself is refused: nothing below can use it
            rd.blocking.append(f"participants sheet: {exc}")
            return _finish(rd, root, write, t0)
    rd.label_provenance = provenance
    rd.profile = profile_name(spec)
    if write:
        write_profile(spec, montage, root, provenance)
    cfg = load_config(profile=rd.profile) if write else load_config(profile="protocol_32ch")

    if cfg.features.node_definition == "cortical":
        say("cortical")
        try:
            op = get_operator(montage, cfg.features.cortical)
            rd.cortical = op.describe()
        except CorticalError as exc:
            rd.blocking.append(f"cortical nodes: {exc}")

    say("validate")
    meta_dir = cfg.resolve(cfg.data.metadata_dir) / spec.cohort
    subjects, rejected = build_subjects_table(rec_root, montage, cfg.data, subjects_csv=meta_dir / "subjects.csv" if write else None,
                                              rejected_csv=meta_dir / "rejected.csv" if write else None, sheet=sheet,
                                              only_listed=spec.only_listed)
    rd.n_valid = int(len(subjects))
    known = {r["path"] for r in rd.rejected}
    rd.rejected += [{"path": str(r["path"]), "reason": str(r["reason"])} for _, r in rejected.iterrows()
                    if str(r["path"]) not in known]
    eog_files = sum(1 for h in headers if any(c in (h.channels or []) for c in
                                              (spec.eog_channels or []) + [x for p in spec.eog_bipolar.values() for x in p])
                    or any(re.match(r"^(V|H)?EOG|^LOC|^ROC", c, re.I) for c in h.channels))
    rd.eog = {"files_with_eog": eog_files, "files": len(headers)}
    if rd.n_valid == 0:
        rd.blocking.append("no recording passed validation - see the rejected list")
        return _finish(rd, root, write, t0)

    counts = subjects["group"].replace("", None).dropna().value_counts().to_dict() if "group" in subjects else {}
    rd.class_counts = {str(k): int(v) for k, v in counts.items()}
    need = cfg.train.split.min_subjects_per_class
    rd.classes_trainable = sorted(k for k, v in rd.class_counts.items() if v >= need)
    small = sorted(k for k, v in rd.class_counts.items() if v < need)
    if small:
        rd.warnings.append(f"classes with fewer than {need} subjects are left out of training: {small}")
    if spec.reference_group and spec.reference_group not in rd.classes_trainable:
        rd.warnings.append(f"reference_group '{spec.reference_group}' has too few labelled subjects; z-scores will use "
                           "all training subjects")
    min_cluster = max(spec.cluster_k) * cfg.train.split.min_subjects_per_class * 2
    if rd.blocking:
        rd.verdict = "BLOCKED"
    elif spec.labels == "cluster":
        rd.verdict = "READY_TO_TRAIN" if rd.n_valid >= min_cluster else "READY_FOR_INFERENCE"
        rd.label_provenance = "cluster_derived"
        if rd.n_valid < min_cluster:
            rd.warnings.append(f"subtype discovery needs at least {min_cluster} valid recordings for k <= {max(spec.cluster_k)}")
    elif provenance and len(rd.classes_trainable) >= 2:
        rd.verdict = "READY_TO_TRAIN"
    else:
        rd.verdict = "READY_FOR_INFERENCE"
        if spec.labels == "from_sheet":
            rd.warnings.append("training needs biotype_label + label_source for at least two classes with "
                               f">= {need} subjects each")
    return _finish(rd, root, write, t0)


def _finish(rd: Readiness, root: Path, write: bool, t0: float) -> Readiness:
    rd.seconds = round(time.perf_counter() - t0, 1)
    if rd.blocking:
        rd.verdict = "BLOCKED"
    if write:
        out = root / ONBOARDING_DIR
        out.mkdir(exist_ok=True)
        (out / "readiness.json").write_text(json.dumps(rd.to_dict(), indent=1, default=str), encoding="utf-8")
        (out / "readiness.md").write_text(rd.markdown(), encoding="utf-8")
    logger.info("dataset %s: %s (%d/%d valid, %d blocking)", rd.dataset, rd.verdict, rd.n_valid, rd.n_recordings, len(rd.blocking))
    return rd


# ---- training ------------------------------------------------------------------------------------------------
def prepare(folder: str | Path, *, progress: Callable[[str], None] | None = None) -> Readiness:
    """check -> preprocessing -> features, resuming where an earlier run stopped (same configuration only)."""
    from qeeg_pipeline.config import load_config
    from qeeg_pipeline.features.assembly import extract_cohort_features
    from qeeg_pipeline.preprocessing.pipeline import preprocess_cohort

    say = progress or (lambda _s: None)
    root = dataset_dir(folder)
    spec = load_spec(root)
    rd = check(root, progress=lambda s: say(f"check:{s}"))
    if rd.verdict == "BLOCKED":
        raise OnboardingError(f"data set '{spec.name}' is BLOCKED: " + "; ".join(rd.blocking))
    cfg = load_config(profile=rd.profile)
    montage = load_montage(cfg.data.montage)
    meta_dir = cfg.resolve(cfg.data.metadata_dir) / spec.cohort
    proc_dir = cfg.resolve(cfg.data.processed_dir) / spec.cohort
    say("preprocess")
    preprocess_cohort(meta_dir / "subjects.csv", recordings_root(root, spec), cfg, montage, proc_dir, resume=True)
    say("features")
    import pandas as pd
    subjects = pd.read_csv(meta_dir / "subjects.csv", keep_default_na=False)
    groups = dict(zip(subjects["subject_id"].astype(str), subjects["group"].astype(str)))
    extract_cohort_features(proc_dir, cfg, montage, proc_dir / "features", groups=groups, resume=True)
    return rd


def train(folder: str | Path, *, quick: bool = False, activate: bool = True, scope: str | None = None,
          progress: Callable[[str], None] | None = None) -> Path:
    """check -> preprocessing -> features -> experiment bundle; returns the bundle folder (served if ``activate``)."""

    say = progress or (lambda _s: None)
    root = dataset_dir(folder)
    spec = load_spec(root)
    rd = prepare(root, progress=say)
    if rd.verdict != "READY_TO_TRAIN":
        raise OnboardingError(f"data set '{spec.name}' is {rd.verdict}: " + "; ".join(rd.blocking or rd.warnings[-1:]))
    extra_args: list[str] = []
    if spec.labels == "cluster":
        say("subtypes")
        from qeeg_pipeline.training.subtypes import discover_for_dataset
        found = discover_for_dataset(root, spec, rd)
        rd.profile = found.profile
        extra_args = ["--fixed-test", str(found.test_file)]
    say("experiments")
    import importlib.util
    spec_mod = importlib.util.spec_from_file_location("run_experiments", REPO_ROOT / "scripts" / "run_experiments.py")
    assert spec_mod is not None and spec_mod.loader is not None
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    before = set((REPO_ROOT / "experiments").glob(f"bundle-{spec.cohort}*"))
    args = ["--profile", rd.profile or "", "--cohort", spec.cohort, "--scope", scope or spec.experiment_scope, *extra_args]
    if quick:
        args.append("--quick")
    try:
        status = mod.main(args)
    finally:
        from qeeg_pipeline.utils.logging_utils import close_log_files
        close_log_files(REPO_ROOT / "experiments")
    if status != 0:
        raise OnboardingError("the experiment run failed (see its log)")
    new = sorted(set((REPO_ROOT / "experiments").glob(f"bundle-{spec.cohort}*")) - before, key=lambda p: p.stat().st_mtime)
    if not new:
        raise OnboardingError("the experiment run wrote no bundle")
    bundle = new[-1]
    if activate:
        set_active(bundle)
    (root / ONBOARDING_DIR / "last_training.json").write_text(json.dumps(
        {"bundle": bundle.name, "activated": activate, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        indent=1), encoding="utf-8")
    say("done")
    return bundle


def set_active(bundle: Path) -> None:
    """Mark ``bundle`` as the model ``start.py`` and the UI serve (``experiments/ACTIVE``)."""
    if not (bundle / "bundle.json").exists():
        raise OnboardingError(f"{bundle.name} is not a results bundle")
    ACTIVE_FILE.write_text(bundle.name + "\n", encoding="utf-8")


def active_bundle() -> Path | None:
    if ACTIVE_FILE.exists():
        p = REPO_ROOT / "experiments" / ACTIVE_FILE.read_text(encoding="utf-8").strip()
        if (p / "bundle.json").exists():
            return p
    return None


def list_datasets(root: Path = DATASETS_DIR) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not root.exists():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        rj = d / ONBOARDING_DIR / "readiness.json"
        lt = d / ONBOARDING_DIR / "last_training.json"
        r = json.loads(rj.read_text(encoding="utf-8")) if rj.exists() else None
        out.append({"name": d.name, "verdict": (r or {}).get("verdict"), "checked_utc": (r or {}).get("checked_utc"),
                    "n_recordings": (r or {}).get("n_recordings"), "n_valid": (r or {}).get("n_valid"),
                    "last_training": json.loads(lt.read_text(encoding="utf-8")) if lt.exists() else None})
    return out
