"""WU-28: a report renders for every archetype, the watermark rules hold, missing sections fail the build.
WU-29: predict_subject runs twice identically, refuses a different channel count, uses the named
reduction only when allowed (and logs it)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.synthetic import generate_subject, subject_seed, to_raw, write_recording
from qeeg_pipeline.inference import InferenceError, predict_subject
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.recommendation.agent import AgentInput, RecommendationAgent
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats
from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base
from qeeg_pipeline.recommendation.report import ReportError, check_report, render_report, write_report
from qeeg_pipeline.training.splits import make_splits
from qeeg_pipeline.training.trainer import run_cross_validation

KB = "knowledge_base/subtype_profiles.placeholder.json"
SCHEMA = "knowledge_base/subtype_profiles.schema.json"


@pytest.fixture(scope="module")
def trained(tiny_cohort, tmp_path_factory):
    """A 2-epoch CNN+GCN model on the tiny cohort + reference stats on its dev split."""
    cfg = tiny_cohort["cfg"]
    cfg = cfg.model_copy(update={
        "train": cfg.train.model_copy(update={"max_epochs": 2, "batch_size": 16}),
        "model": cfg.model.model_copy(update={"n_classes": 3, "class_names": tiny_cohort["class_names"]})})
    run_dir = tmp_path_factory.mktemp("run")
    spec = make_splits(tiny_cohort["labels"], tiny_cohort["class_names"], test_fraction=0.25, n_folds=2, seed=0)
    run_cross_validation(cfg, tiny_cohort["montage"], tiny_cohort["features_dir"], tiny_cohort["labels"], spec,
                         tiny_cohort["class_names"], branches=["cnn", "gcn"], run_dir=run_dir, tag="t", seed=0)
    kb = load_knowledge_base(KB, SCHEMA, "development")
    table = pd.read_csv(tiny_cohort["features_dir"] / "subject_table.csv")
    stats = ReferenceStats().fit(table, spec.dev, kb, tiny_cohort["montage"])
    return {**tiny_cohort, "cfg": cfg, "ckpt": run_dir / "t_final_best.pt", "kb": kb, "stats": stats, "spec": spec}


def test_predict_subject_twice_identical_and_report_renders(trained, tmp_path: Path) -> None:
    d, cfg, m = trained["dir"], trained["cfg"], trained["montage"]
    meta = pd.read_csv(d / "metadata.csv")
    path = d / meta["path"][0]
    a = predict_subject(path, cfg, m, trained["ckpt"], work_dir=tmp_path / "a", synthetic=True)
    b = predict_subject(path, cfg, m, trained["ckpt"], work_dir=tmp_path / "b", synthetic=True)
    assert a.predicted_subtype in trained["class_names"] and 0 < a.model_confidence <= 1
    assert a.class_probabilities == b.class_probabilities and a.epoch_probabilities == b.epoch_probabilities
    assert a.n_epochs == 16 and a.channels == list(m.channels) and not a.channel_reduction and a.synthetic
    assert set(a.band_power_by_region) == set(m.regions) and a.checkpoint_meta["channel_hash"] == m.channel_hash
    assert a.qc["status"] == "ok" and "steps" not in a.qc
    # agent + report on the prediction
    agent = RecommendationAgent(cfg.agent, trained["kb"], m, trained["stats"], log_dir=tmp_path / "logs")
    rec = agent.recommend(AgentInput(subject_id=a.subject_id, predicted_subtype=a.predicted_subtype,
                                     model_confidence=a.model_confidence, class_probabilities=a.class_probabilities,
                                     supporting_features=a.subject_features, qc_summary=a.qc, montage=m.name, synthetic=True))
    html = render_report(rec, qc=a.qc, band_rel=a.band_power_by_region, conn_matrix=np.array(a.connectivity_mean),
                         channels=a.channels, conn_label=a.connectivity_label, montage_name=m.name, data_source_real=False)
    out = write_report(html, tmp_path / "report.html")
    assert Path(out["html"]).exists() and "SYNTHETIC DATA" in html and "PLACEHOLDER KNOWLEDGE BASE" in html
    assert 'id="watermark"' in html and "not clinical certainty" in html and "data:image/png;base64," in html


def test_report_for_every_archetype_and_watermark_rules(trained, tmp_path: Path) -> None:
    kb, m, stats, cfg = trained["kb"], load_montage("std19_1020"), trained["stats"], trained["cfg"]
    rng = np.random.default_rng(0)
    flat = {f"{c}__rel_{b}": float(rng.uniform(0.1, 0.3)) for c in m.channels for b in ("delta", "theta", "alpha", "beta", "gamma")}
    agent = RecommendationAgent(cfg.agent, kb, m, stats, log_dir=tmp_path / "logs")
    for i, cls in enumerate(kb.class_names):
        rec = agent.recommend(AgentInput(subject_id=f"s{i}", predicted_subtype=cls, model_confidence=0.3 if i == 0 else 0.9,
                                         supporting_features=flat, synthetic=True))
        html = render_report(rec, qc={"status": "ok"}, band_rel=None, conn_matrix=None, channels=None, montage_name=m.name)
        check_report(html, expect_watermark=True)
        assert (i == 0) == ('id="lowconf"' in html)
        assert all(f'id="{s}"' in html for s in ("sec-findings", "sec-references", "sec-quality", "sec-disclaimer"))
    # the watermark is absent only when the KB is VERIFIED in clinical_review AND the data is real
    rec = agent.recommend(AgentInput(subject_id="z", predicted_subtype=kb.class_names[0], model_confidence=0.9,
                                     supporting_features=flat, synthetic=False))
    assert 'id="watermark"' in render_report(rec, qc={}, band_rel=None, conn_matrix=None, channels=None, data_source_real=True)
    verified = rec.model_copy(update={"mode": "clinical_review", "synthetic": False,
                                      "provenance": rec.provenance.model_copy(update={"knowledge_base_status": "VERIFIED"})})
    html = render_report(verified, qc={}, band_rel=None, conn_matrix=None, channels=None, data_source_real=True)
    assert 'id="watermark"' not in html
    assert 'id="watermark"' in render_report(verified, qc={}, band_rel=None, conn_matrix=None, channels=None, data_source_real=False)


def test_missing_section_fails_the_build() -> None:
    with pytest.raises(ReportError, match="missing required section"):
        check_report("<html><div id='sec-subject'></div></html>")
    html = "".join(f'<div id="{s}"></div>' for s in ("sec-subject", "sec-prediction", "sec-findings", "sec-charts",
                                                     "sec-recommendation", "sec-rationale", "sec-references", "sec-quality", "sec-disclaimer"))
    with pytest.raises(ReportError, match="disclaimer"):
        check_report(html)


def test_inference_refuses_mismatch_and_reduces_only_when_allowed(trained, tmp_path: Path, caplog) -> None:
    cfg, m8 = trained["cfg"], trained["montage"]
    syn = cfg.synthetic
    m19 = load_montage("std19_1020")
    data, _ = generate_subject(syn, m19, syn.archetypes[0], subject_seed(9, 0, 0), duration_s=32.0)
    p19 = write_recording(to_raw(data, m19, syn.fs_hz, syn.meas_date), tmp_path / "s19", "edf")
    # a 19-channel recording into the 8-channel model: refused unless reduction is allowed
    with pytest.raises(InferenceError, match="extra EEG channel"):
        predict_subject(p19, cfg, m8, trained["ckpt"], work_dir=tmp_path / "w1")
    allow = cfg.model_copy(update={"data": cfg.data.model_copy(update={"validation": cfg.data.validation.model_copy(update={"allow_channel_reduction": True})})})
    with caplog.at_level("WARNING"):
        res = predict_subject(p19, allow, m8, trained["ckpt"], work_dir=tmp_path / "w2")
    assert res.channel_reduction and "REDUCED to montage 'test8'" in caplog.text and res.channels == list(m8.channels)
    # a checkpoint on another montage, a missing checkpoint
    with pytest.raises(InferenceError, match="refusing to run on 'std19_1020'"):
        predict_subject(p19, allow, m19, trained["ckpt"], work_dir=tmp_path / "w3")
    with pytest.raises(InferenceError, match="checkpoint not found"):
        predict_subject(p19, allow, m8, tmp_path / "nope.pt")
