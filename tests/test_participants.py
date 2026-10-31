"""Appendix-1 participant sheet: validation, privacy refusal, labels, joining recordings, and the HAM-A / MADRS
associations with out-of-sample predictions."""
from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from qeeg_pipeline.biotypes import load_registry
from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.loader import build_subjects_table
from qeeg_pipeline.data.participants import (
    FIELDS,
    ParticipantsError,
    data_dictionary_markdown,
    label_provenance,
    load_participants,
    usable,
    write_template,
)
from qeeg_pipeline.data.synthetic import generate_subject, reference_archetype, subject_seed, to_raw
from qeeg_pipeline.evaluation.clinical import associations_markdown, scale_associations
from qeeg_pipeline.montage import load_montage


def write_sheet(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_template_has_every_appendix1_column(tmp_path: Path) -> None:
    p = write_template(tmp_path / "participants.csv")
    cols = list(pd.read_csv(p, encoding="utf-8-sig").columns)
    assert cols == [f.name for f in FIELDS]
    for needed in ("participant_id", "ham_a_total", "madrs_total", "medication_status", "biotype_label", "label_source",
                   "consent_obtained", "inclusion_confirmed", "participant_state", "substances_2h"):
        assert needed in cols
    md = data_dictionary_markdown()
    assert "| `ham_a_total` | int | 0-56 |" in md and "| `madrs_total` | int | 0-60 |" in md


def test_values_are_normalised_and_bad_ones_reported_not_guessed(tmp_path: Path) -> None:
    p = write_sheet(tmp_path / "participants.csv", [
        {"participant_id": "P001", "sex": "Male", "ham_a_total": "18", "madrs_total": "27", "consent_obtained": "Yes",
         "biotype_label": "CA+", "label_source": "Clinical consensus", "substances_2h": "Caffeine; Nicotine",
         "medication_status": "Drug-naive", "age_years": "34"},
        {"participant_id": "P002", "sex": "x", "ham_a_total": "70", "madrs_total": "12.5", "consent_obtained": "maybe",
         "biotype_label": "not_a_biotype", "age_years": "Not known"},
    ])
    rep = load_participants(p, load_registry())
    t = rep.table.set_index("participant_id")
    assert t.loc["P001", "sex"] == "male" and t.loc["P001", "ham_a_total"] == 18 and t.loc["P001", "biotype_id"] == "ca_plus"
    assert t.loc["P001", "label_source"] == "clinical_consensus" and t.loc["P001", "substances_2h"] == "caffeine;nicotine"
    assert t.loc["P001", "medication_status"] == "drug_naive"
    assert pd.isna(t.loc["P002", "ham_a_total"]) and pd.isna(t.loc["P002", "madrs_total"]) and pd.isna(t.loc["P002", "age_years"])
    text = " ".join(rep.errors)
    for frag in ("sex = 'x'", "ham_a_total = '70' outside 0-56", "madrs_total = '12.5' must be a whole number",
                 "consent_obtained = 'maybe'", "biotype_label 'not_a_biotype'"):
        assert frag in text, frag
    assert not rep.ok and rep.to_dict()["n_with_scale"] == {"ham_a_total": 1, "madrs_total": 1}


def test_identifying_columns_are_refused(tmp_path: Path) -> None:
    for col in ("patient_name", "Phone", "address", "aadhaar_no", "email"):
        p = write_sheet(tmp_path / f"{col}.csv", [{"participant_id": "P1", col: "x"}])
        with pytest.raises(ParticipantsError, match="identifying columns"):
            load_participants(p)
    with pytest.raises(ParticipantsError, match="participant_id"):
        load_participants(write_sheet(tmp_path / "noid.csv", [{"sex": "male"}]))


def test_consent_inclusion_and_label_provenance(tmp_path: Path) -> None:
    p = write_sheet(tmp_path / "participants.csv", [
        {"participant_id": "A", "consent_obtained": "yes", "biotype_label": "ca_plus", "label_source": "clinical_consensus"},
        {"participant_id": "B", "consent_obtained": "no", "biotype_label": "ac_minus", "label_source": "clinical_consensus"},
        {"participant_id": "C", "inclusion_confirmed": "no"}])
    rep = load_participants(p)
    assert list(usable(rep.table)["participant_id"]) == ["A"]
    assert label_provenance(rep.table) == "consensus"
    mixed = rep.table.assign(label_source=["clinical_consensus", "circuit_score", None])
    assert label_provenance(mixed) is None                                      # mixed sources: never guessed


def _edf(path: Path, seed: int) -> None:
    cfg = load_config(profile="synthetic_dev")
    m = load_montage("test8")
    data, _ = generate_subject(cfg.synthetic, m, reference_archetype(cfg.synthetic), subject_seed(5, 0, seed), duration_s=35.0)
    raw = to_raw(data, m, cfg.synthetic.fs_hz, cfg.synthetic.meas_date)
    raw.info["subject_info"] = {"his_id": "X"}
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="ERROR")


def test_subjects_table_joins_the_sheet_and_rejects_unlisted_or_excluded(tmp_path: Path) -> None:
    pytest.importorskip("edfio")
    root = tmp_path / "ds"
    _edf(root / "recordings" / "rec_a.edf", 0)
    _edf(root / "sub-B" / "eeg" / "sub-B_task-restEC_eeg.edf", 1)               # BIDS-style path, no recording_file
    _edf(root / "recordings" / "rec_c.edf", 2)
    _edf(root / "recordings" / "stray.edf", 3)
    write_sheet(root / "participants.csv", [
        {"participant_id": "A", "recording_file": "recordings/rec_a.edf", "biotype_label": "ca_plus",
         "label_source": "clinical_consensus", "ham_a_total": 20, "madrs_total": 30},
        {"participant_id": "sub-B", "biotype_label": "AC−", "label_source": "clinical_consensus", "madrs_total": 15},
        {"participant_id": "C", "recording_file": "recordings/rec_c.edf", "consent_obtained": "no"}])
    cfg = load_config(profile="synthetic_dev")
    subjects, rejected = build_subjects_table(root, load_montage("test8"), cfg.data,
                                              subjects_csv=tmp_path / "meta" / "subjects.csv",
                                              rejected_csv=tmp_path / "meta" / "rejected.csv")
    assert dict(zip(subjects["subject_id"], subjects["group"])) == {"A": "ca_plus", "sub-B": "ac_minus"}
    reasons = dict(zip(rejected["path"].map(lambda s: Path(s).name), rejected["reason"]))
    assert "consent_obtained = no" in reasons["rec_c.edf"] and "no row for this recording" in reasons["stray.edf"]
    clinical = pd.read_csv(tmp_path / "meta" / "clinical.csv")
    assert set(clinical.columns) >= {"subject_id", "ham_a_total", "madrs_total", "biotype_id"}
    assert (tmp_path / "meta" / "participants_report.json").exists()


def test_scale_associations_use_out_of_sample_predictions_only() -> None:
    rng = np.random.default_rng(0)
    classes = ["a", "b", "c"]
    subs = [f"s{i}" for i in range(30)]
    true = {s: classes[i % 3] for i, s in enumerate(subs)}
    preds = {s: np.eye(3)[i % 3] * 0.7 + 0.1 for i, s in enumerate(subs)}
    madrs = {s: 10 * (i % 3) + rng.integers(0, 4) for i, s in enumerate(subs)}       # differs by class
    clinical = pd.DataFrame({"subject_id": subs, "madrs_total": [madrs[s] for s in subs],
                             "ham_a_total": rng.integers(0, 40, 30)})
    res = scale_associations(preds, classes, clinical, labels=true)
    m = res["scales"]["madrs_total"]
    assert res["available"] and m["n"] == 30 and m["by_predicted"]["kruskal_wallis"]["p_value"] < 0.001
    assert set(m["by_predicted"]["groups"]) == set(classes) and m["by_reference_label"]["kruskal_wallis"] is not None
    assert m["spearman_probability"]["c"]["rho"] > 0.5
    md = "\n".join(associations_markdown(res))
    assert "Kruskal-Wallis" in md and "Exploratory associations" in md
    none = scale_associations(preds, classes, pd.DataFrame())
    assert none["available"] is False and "no participant sheet" in none["reason"]
