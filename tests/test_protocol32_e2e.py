"""Gates I and J: a 32-channel end-to-end run on the PROTOCOL settings with the six-biotype vocabulary.

Small synthetic cohort (3 biotype classes x 3 subjects x 100 s, 250 Hz, std32_1010) -> protocol preprocessing
(0.5-45 Hz, 50 Hz notch, >= 40 clean epochs) -> features -> CNN+GCN+Transformer (2 epochs) -> reference statistics
against the no_dysfunction group -> the real app -> a 1000 Hz, 2-minute, 32-channel recording through
/api/analyze_path -> a report with the DRAFT and SYNTHETIC watermarks, the label source, the reference group and,
for task-dependent biotypes, the task-dependence note. Slow (about two minutes); run with -m slow.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from qeeg_pipeline.api.app import create_app
from qeeg_pipeline.biotypes import load_registry
from qeeg_pipeline.config import load_config
from qeeg_pipeline.cortical import node_space
from qeeg_pipeline.data.loader import build_subjects_table
from qeeg_pipeline.data.synthetic import generate_cohort, generate_subject, subject_seed, to_raw, write_recording
from qeeg_pipeline.features.assembly import extract_cohort_features
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.pipeline import preprocess_cohort
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats
from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base
from qeeg_pipeline.training.splits import make_splits
from qeeg_pipeline.training.trainer import run_cross_validation

CLASSES = ["dc_sc_ac_plus", "ca_plus", "no_dysfunction"]


@pytest.mark.slow
def test_protocol_32ch_end_to_end(tmp_path: Path) -> None:
    base = load_config(profile="synthetic_protocol32")
    m = load_montage(base.data.montage)
    assert m.name == "std32_1010" and base.preprocess.bandpass_hz == [0.5, 50.0] and base.preprocess.notch_hz == 50.0
    syn = base.synthetic.model_copy(update={
        "archetypes": [a for a in base.synthetic.archetypes if a.name in CLASSES], "subjects_per_archetype": 3,
        "artifacts": base.synthetic.artifacts.model_copy(update={"bad_channel_prob": 0.0})})
    raw_dir = tmp_path / "raw"
    generate_cohort(syn, m, raw_dir, duration_s=100.0)
    build_subjects_table(raw_dir, m, base.data, subjects_csv=tmp_path / "subjects.csv", rejected_csv=tmp_path / "rejected.csv")
    qc = preprocess_cohort(tmp_path / "subjects.csv", raw_dir, base, m, tmp_path / "proc")
    assert (qc["status"] == "ok").all(), qc[["subject_id", "reject_stage", "reject_reason"]]
    assert (qc["epochs_kept"] >= base.preprocess.min_clean_epochs_per_subject).all()
    subjects = pd.read_csv(tmp_path / "subjects.csv")
    groups = dict(zip(subjects["subject_id"], subjects["group"]))
    feat = tmp_path / "proc" / "features"
    extract_cohort_features(tmp_path / "proc", base, m, feat, groups=groups)

    cfg = base.model_copy(update={
        "train": base.train.model_copy(update={"max_epochs": 2, "batch_size": 16}),
        "model": base.model.model_copy(update={"n_classes": 3, "class_names": CLASSES}),
        "api": base.api.model_copy(update={"work_dir": str(tmp_path / "work"), "reports_dir": str(tmp_path / "reports"),
                                           "allowed_input_roots": [str(tmp_path)]})})
    labels = pd.Series(groups, name="group")
    spec = make_splits(labels, CLASSES, test_fraction=0.25, n_folds=2, seed=0, min_subjects_per_class=3)
    run_dir = tmp_path / "run"
    res = run_cross_validation(cfg, m, feat, labels, spec, CLASSES, branches=["cnn", "gcn", "transformer"],
                               run_dir=run_dir, tag="p32", seed=0)
    assert "test" in res

    reg = load_registry()
    kb = load_knowledge_base(cfg.agent.knowledge_base_path, cfg.agent.knowledge_base_schema, "development", registry=reg)
    table = pd.read_csv(feat / "subject_table.csv")
    stats = ReferenceStats().fit(table, spec.dev, kb, node_space(m, cfg.features), labels=labels, group="no_dysfunction")
    stats_path = stats.save(run_dir / "reference_stats.json")
    client = TestClient(create_app(cfg, m, checkpoint_path=run_dir / "p32_final_best.pt", reference_stats_path=stats_path))

    # a protocol-rate recording (1000 Hz, 2 minutes, 32 channels): the rate is read from the file, not assumed
    ref = syn.archetypes[CLASSES.index("ca_plus")]
    data, _ = generate_subject(syn, m, ref, subject_seed(99, 1, 0), fs=1000.0, duration_s=120.0)
    edf = write_recording(to_raw(data, m, 1000.0, syn.meas_date), tmp_path / "demo_1000hz", "edf")
    r = client.post("/api/analyze_path", json={"path": str(edf), "subject_id": "protocol-demo"})
    assert r.status_code == 200, r.text
    run = r.json()
    pred, rec = run["prediction"], run["recommendation"]
    assert run["status"] == "completed" and pred["qc"]["sfreq_in"] == 1000.0 and pred["qc"]["sfreq_out"] == 250.0
    assert pred["synthetic"] is True and pred["montage"] == "std32_1010" and len(pred["channels"]) == m.n_channels
    assert "DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED" in rec["watermark"] and "SYNTHETIC DATA" in rec["watermark"]
    bt = reg.get(pred["predicted_subtype"])
    assert rec["biotype_label"] == bt.label and rec["task_dependent"] == bt.task_dependent
    assert rec["provenance"]["label_source"] == "synthetic_generator"
    html = client.get(f"/api/runs/{run['run_id']}/report").text
    assert 'id="watermark"' in html and "DRAFT KNOWLEDGE BASE" in html and "SYNTHETIC DATA" in html
    assert "training subjects of class &#39;no_dysfunction&#39;" in html or "training subjects of class 'no_dysfunction'" in html
    assert ('id="task-dependent"' in html) == bt.task_dependent
    assert "synthetic_generator" in html and run["run_id"] in html
