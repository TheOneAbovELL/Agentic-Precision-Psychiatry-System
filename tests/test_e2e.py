"""WU-32: from scratch - generate a tiny cohort, preprocess, extract features, train a very small model for
a few steps, then push a NEW recording through /run_all and check the report. Uses no shared fixture so it
also serves as the clean-checkout smoke test."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from qeeg_pipeline.api.app import create_app
from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.loader import build_subjects_table
from qeeg_pipeline.data.synthetic import generate_cohort, generate_subject, subject_seed, to_raw, write_recording
from qeeg_pipeline.features.assembly import extract_cohort_features
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.pipeline import preprocess_cohort
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats
from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base
from qeeg_pipeline.training.splits import make_splits
from qeeg_pipeline.training.trainer import run_cross_validation


@pytest.mark.slow
def test_end_to_end_from_scratch(tmp_path: Path) -> None:
    base = load_config(profile="synthetic_dev")
    m = load_montage("test8")
    syn = base.synthetic.model_copy(update={"subjects_per_archetype": 3, "archetypes": base.synthetic.archetypes[:2],
                                            "artifacts": base.synthetic.artifacts.model_copy(update={"bad_channel_prob": 0.0})})
    class_names = [a.name for a in syn.archetypes]
    cfg = base.model_copy(update={
        "train": base.train.model_copy(update={"max_epochs": 2, "batch_size": 16}),
        "model": base.model.model_copy(update={"n_classes": 2, "class_names": class_names}),
        "api": base.api.model_copy(update={"work_dir": str(tmp_path / "work"), "reports_dir": str(tmp_path / "reports"),
                                           "allowed_input_roots": ["data", str(tmp_path)]})})
    d = tmp_path / "cohort"
    generate_cohort(syn, m, d, duration_s=32.0)
    build_subjects_table(d, m, cfg.data, subjects_csv=d / "subjects.csv")
    preprocess_cohort(d / "subjects.csv", d, cfg, m, d / "proc")
    subjects = pd.read_csv(d / "subjects.csv")
    groups = dict(zip(subjects["subject_id"], subjects["group"]))
    extract_cohort_features(d / "proc", cfg, m, d / "proc" / "features", groups=groups)
    labels = pd.Series(groups, name="group")
    spec = make_splits(labels, class_names, test_fraction=0.34, n_folds=2, seed=0)
    run_dir = tmp_path / "run"
    run_cross_validation(cfg, m, d / "proc" / "features", labels, spec, class_names, branches=["cnn", "gcn", "transformer"],
                         run_dir=run_dir, tag="e2e", seed=0)
    kb = load_knowledge_base("knowledge_base/subtype_profiles.placeholder.json", "knowledge_base/subtype_profiles.schema.json")
    table = pd.read_csv(d / "proc" / "features" / "subject_table.csv")
    stats_path = ReferenceStats().fit(table, spec.dev, kb, m).save(run_dir / "reference_stats.json")

    # a brand-new recording never seen by any stage
    data, _ = generate_subject(syn, m, syn.archetypes[1], subject_seed(777, 1, 0), duration_s=32.0)
    new_file = write_recording(to_raw(data, m, syn.fs_hz, syn.meas_date), tmp_path / "new_subject", "edf")

    app = create_app(cfg, m, checkpoint_path=run_dir / "e2e_final_best.pt", reference_stats_path=stats_path)
    client = TestClient(app)
    r = client.post("/run_all", json={"path": str(new_file), "subject_id": "new_subject"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"]["predicted_subtype"] in class_names and body["prediction"]["n_epochs"] == 16
    assert body["recommendation"]["safety_disclaimer"].startswith("AI-generated")
    assert body["recommendation"]["watermark"] and "PLACEHOLDER" in body["recommendation"]["watermark"]
    report = Path(body["report"]["html_path"])
    html = report.read_text(encoding="utf-8")
    assert report.exists() and 'id="watermark"' in html and "not clinical certainty" in html and "new_subject" in html
    assert body["report"]["watermarked"] and body["timing_s"]["total"] > 0
    assert json.loads(json.dumps(body["prediction"]))["checkpoint_meta"]["channel_hash"] == m.channel_hash
