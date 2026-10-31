"""The participant sheet (Appendix-1 of the problem statement) as a validated table: ``participants.csv``.

One row per recording session. Columns follow the six sections of the Sociodemographic and Clinical Profile
Sheet (A study/recording, B sociodemographic, C clinical history, D medication, E rating scales, F subtype
assignment). Rules:

* **Participant ID only.** Names, contact details and identity numbers must be kept outside the analysis
  dataset; a table with such a column (name, phone, address, email, Aadhaar, ...) is refused outright.
* Every column is optional except ``participant_id``; unknown columns are kept and listed as warnings.
  ``NA`` / ``Not known`` / empty all mean "not recorded".
* Coded answers (the ticked boxes) are normalised to lower-case codes; anything else is an error with the row.
* Scales: HAM-A total 0-56 and MADRS total 0-60 (integers). The pipeline reports raw scores only; it does not
  attach severity labels.
* ``biotype_label`` accepts a registry id (``ca_plus``) or label (``CA+``); ``label_source`` maps to the training
  label provenance (clinical_consensus -> consensus, circuit_score -> circuit_score).

``write_template`` produces an empty sheet with every column; ``docs/participants_data_dictionary.md`` is
generated from ``FIELDS``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

MISSING = {"", "na", "n/a", "not known", "unknown", "nk", "none recorded", "-", "nan"}
IDENTIFYING = re.compile(r"(^|_)(name|first_?name|last_?name|surname|full_?name|patient_?name|phone|mobile|"
                         r"contact|address|email|e_?mail|aadhaa?r|uhid|mrn|pan|passport|dob|date_of_birth)($|_)",
                         re.IGNORECASE)
LABEL_SOURCE_TO_PROVENANCE = {"clinical_consensus": "consensus", "circuit_score": "circuit_score",
                              "cluster_derived": "cluster_derived"}


@dataclass(frozen=True)
class Field:
    name: str
    section: str
    kind: str                                 # id | text | int | float | date | datetime | code | codes | yesno
    description: str
    codes: tuple[str, ...] = ()
    lo: float | None = None
    hi: float | None = None


def _f(name: str, section: str, kind: str, description: str, codes: tuple[str, ...] = (), lo: float | None = None,
       hi: float | None = None) -> Field:
    return Field(name, section, kind, description, codes, lo, hi)


A, B, C, D, E, F = ("A. Study and EEG recording", "B. Sociodemographic", "C. Clinical history",
                    "D. Current medication", "E. Clinical rating scales", "F. Subtype assignment and review")
FIELDS: tuple[Field, ...] = (
    _f("participant_id", A, "id", "Pseudonymous participant ID (the only identifier in the analysis dataset)"),
    _f("session", A, "text", "Session label when one participant has several recordings (else empty)"),
    _f("recording_file", A, "text", "Recording file, relative to the dataset folder (e.g. recordings/P001.edf)"),
    _f("assessment_date", A, "date", "Date of assessment (YYYY-MM-DD)"),
    _f("rater_id", A, "text", "Assessing clinician / rater (code, not a name)"),
    _f("consent_obtained", A, "yesno", "Informed consent obtained"),
    _f("ethics_reference", A, "text", "Ethics approval reference"),
    _f("recording_datetime", A, "datetime", "EEG recording date and time (YYYY-MM-DD HH:MM)"),
    _f("recording_condition", A, "code", "EEG recording condition", ("resting_eyes_closed", "resting_eyes_open", "other")),
    _f("technician_equipment", A, "text", "EEG technician code / equipment"),
    _f("sleep_hours", A, "float", "Hours of sleep the previous night", lo=0, hi=24),
    _f("substances_2h", A, "codes", "Caffeine, nicotine or alcohol in the 2 hours before recording (; separated)",
       ("none", "caffeine", "nicotine", "alcohol")),
    _f("participant_state", A, "code", "Participant state during recording", ("alert", "drowsy", "fell_asleep")),
    _f("fell_asleep_time", A, "text", "If fell asleep: time (mm:ss into the recording)"),
    _f("recording_notes", A, "text", "Eyes-closed compliance; notable artefacts / bad channels"),
    _f("age_years", B, "float", "Age (years)", lo=0, hi=120),
    _f("sex", B, "code", "Sex", ("male", "female", "other")),
    _f("handedness", B, "code", "Handedness", ("right", "left", "ambidextrous")),
    _f("marital_status", B, "code", "Marital status", ("single", "married", "separated_divorced", "widowed")),
    _f("education", B, "text", "Education (completed years / highest qualification)"),
    _f("occupation_status", B, "code", "Occupation and employment status",
       ("employed", "unemployed", "student", "homemaker", "retired")),
    _f("residence", B, "code", "Place of residence", ("urban", "semi_urban", "rural")),
    _f("family_type", B, "code", "Family type", ("nuclear", "joint", "living_alone")),
    _f("income_ses", B, "text", "Monthly household income / socioeconomic status"),
    _f("primary_language", B, "text", "Primary language"),
    _f("primary_diagnosis", C, "text", "Primary diagnosis (ICD-10 / DSM-5 code and name)"),
    _f("comorbid_diagnoses", C, "text", "Comorbid psychiatric diagnoses"),
    _f("age_at_onset_years", C, "float", "Age at onset (years)", lo=0, hi=120),
    _f("illness_duration_months", C, "float", "Duration of illness (months)", lo=0),
    _f("previous_episodes", C, "int", "Number of previous episodes", lo=0),
    _f("current_episode_months", C, "float", "Duration of current episode (months)", lo=0),
    _f("family_history", C, "code", "Family history of psychiatric illness", ("none", "present")),
    _f("family_history_details", C, "text", "If present: relation and diagnosis"),
    _f("suicidality", C, "code", "History of suicidal ideation / attempt", ("none", "ideation", "attempt")),
    _f("suicide_attempt_date", C, "date", "If attempt: date"),
    _f("previous_treatment", C, "codes", "Previous psychiatric treatment (; separated)",
       ("none", "medication", "psychotherapy", "tms_ect", "other")),
    _f("substance_use", C, "code", "Substance use (tobacco, alcohol, cannabis, other)", ("none", "current", "past")),
    _f("substance_details", C, "text", "Substance, quantity, duration"),
    _f("neurological_history", C, "code", "Neurological history (epilepsy, head injury with LOC, other)", ("none", "present")),
    _f("neurological_details", C, "text", "If present: specify"),
    _f("medical_conditions", C, "text", "Other medical conditions (thyroid, diabetes, hypertension, ...)"),
    _f("sensory_conditions", C, "text", "Hearing / vision or other conditions that could affect recording"),
    _f("medication_status", D, "code", "Medication status", ("drug_naive", "medication_free", "on_medication")),
    _f("washout_days", D, "float", "If medication-free: washout (days)", lo=0),
    _f("medications", D, "text", "Current medication: drug|class|daily dose|duration|last dose; one drug per ';'"),
    _f("ham_a_total", E, "int", "Hamilton Anxiety Rating Scale (HAM-A) total score", lo=0, hi=56),
    _f("ham_a_date", E, "date", "HAM-A date administered"),
    _f("ham_a_rater", E, "text", "HAM-A rater code"),
    _f("madrs_total", E, "int", "Montgomery-Asberg Depression Rating Scale (MADRS) total score", lo=0, hi=60),
    _f("madrs_date", E, "date", "MADRS date administered"),
    _f("madrs_rater", E, "text", "MADRS rater code"),
    _f("biotype_label", F, "text", "Reference biotype assigned (registry id or label, e.g. ca_plus or CA+); empty = not assigned"),
    _f("label_source", F, "code", "Source of label / ground truth", ("clinical_consensus", "circuit_score", "cluster_derived", "other")),
    _f("label_source_other", F, "text", "If other: describe"),
    _f("inclusion_confirmed", F, "yesno", "Inclusion / exclusion criteria met (confirmed by clinician)"),
    _f("exclusion_reason", F, "text", "If not met: reason"),
    _f("remarks", F, "text", "Remarks"),
    _f("completed_by", F, "text", "Completed by (code)"),
    _f("completed_date", F, "date", "Date completed"),
)
BY_NAME = {f.name: f for f in FIELDS}
SCALES = {"ham_a_total": ("HAM-A", 0, 56), "madrs_total": ("MADRS", 0, 60)}


class ParticipantsError(ValueError):
    """The participant sheet cannot be used (identifying columns, no participant_id, unreadable)."""


@dataclass
class ParticipantsReport:
    table: pd.DataFrame
    errors: list[str] = field(default_factory=list)       # row-level problems; the affected values are blanked
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        t = self.table
        scales = {s: int(t[s].notna().sum()) if s in t else 0 for s in SCALES}
        labelled = int(t["biotype_id"].notna().sum()) if "biotype_id" in t else 0
        return {"n_rows": int(len(t)), "n_participants": int(t["participant_id"].nunique()) if len(t) else 0,
                "n_labelled": labelled, "n_with_scale": scales, "errors": self.errors, "warnings": self.warnings,
                "label_sources": sorted(t["label_source"].dropna().unique().tolist()) if "label_source" in t else []}


def _norm_code(v: str) -> str:
    return re.sub(r"[\s\-/]+", "_", v.strip().lower())


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip().lower() in MISSING


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    sep = "\t" if p.suffix.lower() == ".tsv" else ","
    try:
        return pd.read_csv(p, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        raise ParticipantsError(f"{p.name}: could not be read ({exc})") from exc


def load_participants(path: str | Path, registry: Any | None = None) -> ParticipantsReport:
    """Read and validate a participant sheet; returns the normalised table plus every problem found.

    Bad values are reported with their row number and blanked (never guessed). ``biotype_id`` is added (registry id
    or empty); ``participant_id`` must be present and safe; a BIDS ``participants.tsv`` (``participant_id`` like
    ``sub-01``) is accepted as it is."""
    raw = read_table(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    ident = [c for c in raw.columns if IDENTIFYING.search(c)]
    if ident:
        raise ParticipantsError(f"{Path(path).name} has identifying columns {ident}: keep names and contact details "
                                "outside the analysis dataset (Participant ID only)")
    if "participant_id" not in raw.columns:
        raise ParticipantsError(f"{Path(path).name}: the column 'participant_id' is required")
    rep = ParticipantsReport(table=raw.astype(object))       # object columns: normalised values are numbers or str
    extra = [c for c in raw.columns if c not in BY_NAME]
    if extra:
        rep.warnings.append(f"columns not in the participant sheet kept as they are: {extra}")
    t = rep.table
    from qeeg_pipeline.utils.names import safe_name
    for i, r in raw.iterrows():
        row = i + 2                                                   # spreadsheet row (header = 1)
        pid = str(r["participant_id"]).strip()
        try:
            safe_name(pid, "participant_id")
        except ValueError as exc:
            rep.errors.append(f"row {row}: {exc}")
        for name in raw.columns:
            spec = BY_NAME.get(name)
            v = r[name]
            if spec is None or spec.kind in ("id", "text"):
                t.at[i, name] = None if _missing(v) else str(v).strip()
                continue
            if _missing(v):
                t.at[i, name] = None
                continue
            s = str(v).strip()
            bad = None
            if spec.kind in ("int", "float"):
                try:
                    num = float(s)
                    if spec.kind == "int" and num != int(num):
                        bad = "must be a whole number"
                    elif (spec.lo is not None and num < spec.lo) or (spec.hi is not None and num > spec.hi):
                        bad = f"outside {spec.lo:g}-{spec.hi:g}" if spec.hi is not None else f"below {spec.lo:g}"
                    else:
                        t.at[i, name] = int(num) if spec.kind == "int" else num
                except ValueError:
                    bad = "is not a number"
            elif spec.kind in ("date", "datetime"):
                ts = pd.to_datetime(s, errors="coerce", dayfirst=False)
                if pd.isna(ts):
                    bad = "is not a date (use YYYY-MM-DD)"
                else:
                    t.at[i, name] = ts.strftime("%Y-%m-%d" if spec.kind == "date" else "%Y-%m-%d %H:%M")
            elif spec.kind == "yesno":
                c = _norm_code(s)
                if c in ("yes", "y", "true", "1"):
                    t.at[i, name] = "yes"
                elif c in ("no", "n", "false", "0"):
                    t.at[i, name] = "no"
                else:
                    bad = "must be yes or no"
            elif spec.kind == "code":
                c = _norm_code(s)
                if c in spec.codes:
                    t.at[i, name] = c
                else:
                    bad = f"must be one of {list(spec.codes)}"
            elif spec.kind == "codes":
                cs = [_norm_code(x) for x in re.split(r"[;,|]", s) if x.strip()]
                unknown = [c for c in cs if c not in spec.codes]
                if unknown:
                    bad = f"unknown {unknown}; allowed {list(spec.codes)}"
                else:
                    t.at[i, name] = ";".join(cs)
            if bad:
                rep.errors.append(f"row {row} ({pid}): {name} = '{s}' {bad}")
                t.at[i, name] = None
    # labels -> registry ids
    t["biotype_id"] = None
    if "biotype_label" in t:
        if registry is None:
            from qeeg_pipeline.biotypes import load_registry
            registry = load_registry()
        by_label = {b.label.lower(): b.id for b in registry.biotypes}
        by_label.update({b.label.replace("−", "-").lower(): b.id for b in registry.biotypes})
        for i, v in t["biotype_label"].items():
            if v is None:
                continue
            key = str(v).strip().replace("−", "-").lower()
            bid = key if key in registry.ids else by_label.get(key)
            if bid is None:
                rep.errors.append(f"row {i + 2}: biotype_label '{v}' is not a registry id or label {registry.ids}")
            else:
                t.at[i, "biotype_id"] = bid
    key = t["participant_id"].astype(str) + "/" + (t["session"].fillna("").astype(str) if "session" in t else "")
    dups = sorted(set(key[key.duplicated()]))
    if dups:
        rep.errors.append(f"repeated participant_id(/session) {dups}: add a session column to tell recordings apart")
    if "consent_obtained" in t and (t["consent_obtained"] == "no").any():
        rep.warnings.append(f"consent_obtained = no for {t.loc[t['consent_obtained'] == 'no', 'participant_id'].tolist()}; "
                            "these rows are excluded from analysis")
    if "inclusion_confirmed" in t and (t["inclusion_confirmed"] == "no").any():
        rep.warnings.append(f"inclusion_confirmed = no for {t.loc[t['inclusion_confirmed'] == 'no', 'participant_id'].tolist()}; "
                            "these rows are excluded from analysis")
    return rep


def usable(table: pd.DataFrame) -> pd.DataFrame:
    """Rows that may be analysed: not explicitly without consent and not explicitly excluded by the clinician."""
    keep = pd.Series(True, index=table.index)
    for col in ("consent_obtained", "inclusion_confirmed"):
        if col in table:
            keep &= table[col] != "no"
    return table[keep]


def label_provenance(table: pd.DataFrame) -> str | None:
    """The single training label provenance the labelled rows support, or None (no labels / mixed / 'other')."""
    if "biotype_id" not in table or "label_source" not in table:
        return None
    src = set(table.loc[table["biotype_id"].notna(), "label_source"].dropna())
    if len(src) != 1:
        return None
    return LABEL_SOURCE_TO_PROVENANCE.get(next(iter(src)))


def write_template(path: str | Path, n_example_rows: int = 0) -> Path:
    """An empty participant sheet with every Appendix-1 column (UTF-8 with BOM so spreadsheet programs open it)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=[f.name for f in FIELDS]).to_csv(p, index=False, encoding="utf-8-sig")
    return p


def data_dictionary_markdown() -> str:
    lines = ["# Participant sheet - data dictionary", "",
             "Generated from `src/qeeg_pipeline/data/participants.py` (`python scripts/gen_docs.py`). One row per "
             "recording session in `participants.csv` next to the recordings. Participant ID only: a sheet with name, "
             "contact or identity-number columns is refused. `NA`, `Not known` or an empty cell mean not recorded.", ""]
    section = None
    for f in FIELDS:
        if f.section != section:
            section = f.section
            lines += ["", f"## {section}", "", "| column | type | allowed values | description |", "|---|---|---|---|"]
        allowed = " / ".join(f.codes) if f.codes else (
            f"{f.lo:g}-{f.hi:g}" if f.lo is not None and f.hi is not None else (f">= {f.lo:g}" if f.lo is not None else ""))
        if f.kind == "yesno":
            allowed = "yes / no"
        lines.append(f"| `{f.name}` | {f.kind} | {allowed} | {f.description} |")
    lines += ["", "Rating scales are reported as raw totals; the pipeline does not assign severity bands.", ""]
    return "\n".join(lines)
