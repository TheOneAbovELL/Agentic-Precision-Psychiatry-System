"""Regression tests for the final-audit findings (docs/progress/audits/final_audit.md)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from qeeg_pipeline.api.app import create_app
from qeeg_pipeline.config import ConfigError, load_config
from qeeg_pipeline.preprocessing.pipeline import preprocess_recording
from qeeg_pipeline.recommendation.agent import AgentError, RecommendationAgent, validate_rationale
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats
from qeeg_pipeline.recommendation.knowledge_base import KnowledgeBase, KnowledgeBaseError, load_knowledge_base
from qeeg_pipeline.utils.names import UnsafeNameError, safe_name

KB = "knowledge_base/subtype_profiles.placeholder.json"
SCHEMA = "knowledge_base/subtype_profiles.schema.json"


# ---- H3: rationale validator cannot be dodged --------------------------------------------------------------
def test_validator_catches_diagnosis_next_to_the_allowed_phrase() -> None:
    kb = load_knowledge_base(KB, SCHEMA)
    prof = kb.get_profile("archetype_0")
    text = "x " * 30 + "this is definitely the right diagnosis of depression; model confidence is not a clinical certainty."
    problems = validate_rationale(text, prof)
    assert any("diagnos" in p for p in problems) and any("definitely" in p for p in problems)
    assert validate_rationale("x " * 30 + "an antidepressant and left dorsolateral prefrontal stimulation with theta burst", prof)
    assert any("certainty" in p for p in validate_rationale("x " * 30 + "we are certain of this", prof))
    assert any("dose" in p for p in validate_rationale("x " * 30 + "at 10 Hz for 3000 pulses", prof))
    assert validate_rationale("The record describes " + "y " * 30 + "; model confidence is not a clinical certainty.", prof) == []
    # a treatment word that is part of the record's own field is allowed, as a whole word only
    prof2 = prof.model_copy(update={"pharmacotherapy_class": "Selective serotonin reuptake inhibitor (SSRI) class"})
    assert validate_rationale("x " * 30 + "the record lists the SSRI class", prof2) == []
    assert any("ECT" in p for p in validate_rationale("x " * 30 + "consider ECT", prof2))   # 'ect' inside 'selective' does not whitelist it


# ---- H2: request-controlled names ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["../evil", "a/b", "..", "C:\\x", "", "x" * 70, ".hidden"])
def test_unsafe_names_rejected(bad: str) -> None:
    with pytest.raises(UnsafeNameError):
        safe_name(bad)
    assert safe_name("sub-001.v2_a") == "sub-001.v2_a"


def test_preprocess_refuses_traversal_subject_id(tiny_cohort, tmp_path: Path) -> None:
    meta = pd.read_csv(tiny_cohort["dir"] / "metadata.csv")
    with pytest.raises(UnsafeNameError):
        preprocess_recording(tiny_cohort["dir"] / meta["path"][0], tiny_cohort["cfg"], tiny_cohort["montage"],
                             out_dir=tmp_path, subject_id="../../escape")


# ---- M1: synthetic flag read from the generator's header mark ---------------------------------------------
def test_synthetic_flag_comes_from_the_file_header(tiny_cohort, tmp_path: Path) -> None:
    meta = pd.read_csv(tiny_cohort["dir"] / "metadata.csv")
    qc = preprocess_recording(tiny_cohort["dir"] / meta["path"][0], tiny_cohort["cfg"], tiny_cohort["montage"], out_dir=tmp_path)
    assert qc.synthetic is True                      # no flag passed; the EDF header says SYNTHETIC


# ---- M2: reference stats provenance ---------------------------------------------------------------------------
def test_reference_stats_from_another_montage_or_kb_are_refused(trained_model) -> None:
    tm = trained_model
    other = ReferenceStats(stats={"x": {"mean": 0, "std": 1, "n": 3}}, montage="std32_1010", kb_hash=tm["kb"].content_hash)
    with pytest.raises(AgentError, match="fitted on montage"):
        RecommendationAgent(tm["cfg"].agent, tm["kb"], tm["montage"], other)
    other2 = ReferenceStats(stats={"x": {"mean": 0, "std": 1, "n": 3}}, montage=tm["montage"].name, kb_hash="deadbeef")
    with pytest.raises(AgentError, match="knowledge base"):
        RecommendationAgent(tm["cfg"].agent, tm["kb"], tm["montage"], other2)


# ---- M6 / KB construction / disclaimer -------------------------------------------------------------------------
def test_disclaimer_cannot_be_changed_and_kb_mode_is_enforced_at_construction() -> None:
    with pytest.raises(ConfigError, match="disclaimer"):
        load_config(profile="synthetic_dev", overrides={"agent.disclaimer": "whatever"})
    data = json.loads(Path(KB).read_text(encoding="utf-8"))
    with pytest.raises(KnowledgeBaseError, match="clinical_review mode refused"):
        KnowledgeBase(**data, mode="clinical_review")      # no loader involved: the model itself refuses
    with pytest.raises(Exception, match="development|clinical_review"):   # the Literal type rejects it before any validator
        KnowledgeBase(**data, mode="prod")


# ---- M4: early-stopping direction ----------------------------------------------------------------------------
def test_minimised_monitor_selects_the_lowest_loss_epoch(trained_model, tmp_path: Path) -> None:
    from qeeg_pipeline.models.fusion import build_model
    from qeeg_pipeline.training.labels import encode
    from qeeg_pipeline.training.trainer import Trainer, checkpoint_metadata, prepare_fold
    from qeeg_pipeline.utils.seeding import set_seed
    tm = trained_model
    cfg = tm["cfg"].model_copy(update={"train": tm["cfg"].train.model_copy(update={"monitor": "log_loss", "max_epochs": 3,
                                                                                    "early_stopping_patience": 10})})
    f = tm["spec"].folds[0]
    labels_int = dict(zip(tm["labels"].index, encode(tm["labels"], tm["class_names"])))
    train_ds, val_ds, std, any_sub = prepare_fold(tm["features_dir"], f.train, f.val, labels_int)
    set_seed(0)
    model = build_model(cfg.model, n_channels=train_ds.n_channels, n_times=train_ds.n_times,
                        n_node_features=train_ds.n_node_features, branches=["gcn"])
    meta = checkpoint_metadata(cfg, tm["montage"], train_ds, any_sub, std, ["gcn"], tm["class_names"], 0)
    res = Trainer(cfg, model, n_classes=3, class_counts=train_ds.class_counts(3), run_dir=tmp_path, tag="m", seed=0).fit(
        train_ds, val_ds, tm["class_names"], metadata=meta)
    losses = [h["val_log_loss"] for h in res.history]
    assert res.best_epoch == int(np.argmin(losses)) and res.best_metric == pytest.approx(-min(losses))
    bad = cfg.model_copy(update={"train": cfg.train.model_copy(update={"monitor": "roc_auc_ovr_macro"})})
    with pytest.raises(ValueError, match="train.monitor"):
        Trainer(bad, model, n_classes=3, class_counts=train_ds.class_counts(3), run_dir=tmp_path, tag="n", seed=0).fit(
            train_ds, val_ds, tm["class_names"], metadata=meta)


# ---- M5: n8n error filename -------------------------------------------------------------------------------------
def test_n8n_error_filename_is_sanitised() -> None:
    """The error file is named from the sanitised id of the Normalize step (the generated workflow replaced the
    hand-written one in v1, D-029; Node-evaluated cases live in tests/test_n8n_workflow.py)."""
    wf = json.loads(Path("orchestration/n8n/qeeg_pipeline_automation.json").read_text(encoding="utf-8"))
    save = next(n for n in wf["nodes"] if n["name"] == "Save failure")["parameters"]["fileName"]
    assert "$('Format failure').item.json.subject_id" in save
    fail = next(n for n in wf["nodes"] if n["name"] == "Format failure")["parameters"]["assignments"]["assignments"]
    assert next(a for a in fail if a["name"] == "subject_id")["value"] == "={{ $('Normalize request').item.json.subject_id }}"
    norm = next(n for n in wf["nodes"] if n["name"] == "Normalize request")["parameters"]["assignments"]["assignments"]
    assert "replace(/[^A-Za-z0-9_.-]+/g" in next(a for a in norm if a["name"] == "subject_id")["value"]


# ---- H1: the API does not trust client-posted provenance / treatment text --------------------------------------
@pytest.fixture(scope="module")
def api(trained_model, tmp_path_factory):
    tm = trained_model
    work = tmp_path_factory.mktemp("auditwork")
    cfg = tm["cfg"].model_copy(update={"api": tm["cfg"].api.model_copy(update={
        "work_dir": str(work), "reports_dir": str(work / "reports"), "allowed_input_roots": ["data", str(tm["dir"])]})})
    app = create_app(cfg, tm["montage"], checkpoint_path=tm["ckpt"], reference_stats_path=tm["stats_path"])
    meta = pd.read_csv(tm["dir"] / "metadata.csv")
    client = TestClient(app)
    pred = client.post("/predict", json={"path": str(tm["dir"] / meta["path"][0])}).json()["prediction"]
    rec = client.post("/recommend", json={"prediction": pred}).json()["recommendation"]
    return {"client": client, "pred": pred, "rec": rec, "work": work}


def test_report_rejects_forged_provenance_or_treatment_text(api) -> None:
    c, pred, rec = api["client"], api["pred"], api["rec"]
    assert c.post("/report", json={"prediction": pred, "recommendation": rec}).status_code == 200
    forged = json.loads(json.dumps(rec))
    forged["mode"] = "clinical_review"
    forged["provenance"]["knowledge_base_status"] = "VERIFIED"
    forged["synthetic"] = False
    r = c.post("/report", json={"prediction": dict(pred, synthetic=False), "recommendation": forged})
    assert r.status_code == 409 and "provenance" in r.json()["detail"]
    forged2 = json.loads(json.dumps(rec))
    forged2["pharmacotherapy_class"] = "start an SSRI at 20 mg"
    r = c.post("/report", json={"prediction": pred, "recommendation": forged2})
    assert r.status_code == 409 and "treatment fields" in r.json()["detail"]
    forged3 = json.loads(json.dumps(rec))
    forged3["safety_disclaimer"] = "no disclaimer"
    assert c.post("/report", json={"prediction": pred, "recommendation": forged3}).status_code == 409
    # even an honest recommendation with the data flagged real stays watermarked while the KB is a placeholder
    r = c.post("/report", json={"prediction": dict(pred, synthetic=False), "recommendation": dict(rec, synthetic=False)})
    assert r.status_code == 200 and r.json()["watermarked"]


def test_api_rejects_traversal_in_names(api) -> None:
    c, pred, rec = api["client"], api["pred"], api["rec"]
    assert c.post("/report", json={"prediction": pred, "recommendation": rec, "output_name": "../../evil"}).status_code == 422
    assert c.post("/predict", json={"path": "data/x.edf", "subject_id": "../x"}).status_code == 422
    assert c.post("/preprocess", json={"path": "data/x.edf", "subject_id": "a/b"}).status_code == 422


def test_predict_marks_generator_files_synthetic_without_a_flag(api) -> None:
    assert api["pred"]["synthetic"] is True and api["rec"]["synthetic"] is True
    assert "SYNTHETIC" in api["rec"]["watermark"]
