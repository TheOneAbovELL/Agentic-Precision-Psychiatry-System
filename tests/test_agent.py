"""WU-25/26/27: schema rejects incomplete profiles; clinical_review refuses placeholders; biomarker
comparison gives expected z-scores and reports not_evaluable; the agent gives schema-valid output on 30
inputs (missing fields, unknown subtype, very low confidence, mocked LLM naming a treatment outside the
record), never outputs an invented treatment, and is identical across repeated offline runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from qeeg_pipeline.config import load_config
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.recommendation.agent import (
    DISCLAIMER,
    WATERMARK,
    AgentError,
    AgentInput,
    RecommendationAgent,
    recommendation_from_json,
    validate_rationale,
)
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats, compare_biomarkers, resolve_biomarker
from qeeg_pipeline.recommendation.knowledge_base import KnowledgeBaseError, load_knowledge_base

KB = "knowledge_base/subtype_profiles.placeholder.json"
SCHEMA = "knowledge_base/subtype_profiles.schema.json"


@pytest.fixture(scope="module")
def kb():
    return load_knowledge_base(KB, SCHEMA, "development")


@pytest.fixture(scope="module")
def m19():
    return load_montage("std19_1020")


def toy_table(m, n: int = 40, seed: int = 0) -> pd.DataFrame:
    """Subject-level flat features with the columns the placeholder biomarkers need."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        row = {"subject_id": f"sub-{i:03d}"}
        for ch in m.channels:
            for band in ("delta", "theta", "alpha", "beta", "gamma"):
                row[f"{ch}__rel_{band}"] = float(rng.normal(0.2, 0.05))
        row["asym_alpha_O1_O2"] = float(rng.normal(0, 0.3))
        row["asym_alpha_P3_P4"] = float(rng.normal(0, 0.3))
        row["conn_global_wpli_alpha"] = float(rng.normal(0.4, 0.05))
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def stats(kb, m19):
    table = toy_table(m19)
    return ReferenceStats().fit(table, table["subject_id"].tolist()[:30], kb, m19), table


# ---- WU-25 knowledge base ------------------------------------------------------------------------------
def test_placeholder_loads_in_development_with_warning(caplog) -> None:
    with caplog.at_level("WARNING"):
        kb = load_knowledge_base(KB, SCHEMA, "development")
    assert kb.status == "PLACEHOLDER" and kb.watermark and len(kb.profiles) == 6
    assert kb.class_names == [f"archetype_{i}" for i in range(6)]
    assert "NOT VERIFIED" in caplog.text


def test_clinical_review_refuses_placeholder() -> None:
    with pytest.raises(KnowledgeBaseError, match="clinical_review mode refused"):
        load_knowledge_base(KB, SCHEMA, "clinical_review")


def test_schema_rejects_incomplete_or_extra(tmp_path: Path) -> None:
    data = json.loads(Path(KB).read_text(encoding="utf-8"))
    del data["profiles"][0]["pharmacotherapy_class"]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="pharmacotherapy_class"):
        load_knowledge_base(p, SCHEMA)
    data = json.loads(Path(KB).read_text(encoding="utf-8"))
    data["profiles"][1]["characteristic_biomarkers"] = []
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="characteristic_biomarkers"):
        load_knowledge_base(p, SCHEMA)
    data = json.loads(Path(KB).read_text(encoding="utf-8"))
    data["profiles"][1]["dose"] = "10 mg"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="dose"):
        load_knowledge_base(p, SCHEMA)


def test_a_fully_verified_file_enters_clinical_review_without_code_change(tmp_path: Path) -> None:
    data = json.loads(Path(KB).read_text(encoding="utf-8"))
    data["status"] = "VERIFIED"
    data["source_document"] = {"title": "T", "reference": "docs/sources/x.pdf", "verified_by": "owner", "verified_on": "2026-10-12"}
    for p in data["profiles"]:
        p.update({"status": "VERIFIED", "name": f"Name {p['id']}", "interpretation": "I.", "pharmacotherapy_class": "class A",
                  "tms_target_modality": "target B", "psychotherapy_type": "therapy C",
                  "references": [{"citation": "Some verified citation", "verified": True, "verified_by": "owner", "verified_on": "2026-10-12"}]})
    f = tmp_path / "verified.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    kb = load_knowledge_base(f, SCHEMA, "clinical_review")
    assert kb.mode == "clinical_review" and not kb.watermark and kb.unverified_items() == []
    # one unverified reference is enough to be refused
    data["profiles"][2]["references"][0]["verified"] = False
    f.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="reference 0 not verified"):
        load_knowledge_base(f, SCHEMA, "clinical_review")


def test_unknown_subtype(kb) -> None:
    with pytest.raises(KnowledgeBaseError, match="unknown subtype"):
        kb.get_profile("archetype_9")


# ---- WU-26 biomarkers ----------------------------------------------------------------------------------
def test_resolve_and_zscores(kb, m19, stats) -> None:
    st, table = stats
    prof = kb.get_profile("archetype_1")
    flat = table.set_index("subject_id").loc["sub-035"].to_dict()      # a non-training subject
    f = compare_biomarkers(flat, prof, m19, st)
    assert [x.status for x in f] == ["evaluated", "evaluated"]
    frontal = [f"{c}__rel_theta" for c in m19.regions["frontal"]]
    expected = float(np.mean([flat[c] for c in frontal]))
    ref = st.stats["frontal:rel_theta"]
    assert f[0].value == pytest.approx(expected) and f[0].z == pytest.approx((expected - ref["mean"]) / ref["std"])
    assert f[0].direction_match == (f[0].z > 0) and ref["n"] == 30
    # a subject far above the reference matches 'increased' with a large z
    flat2 = {**flat, **{c: 0.9 for c in frontal}}
    f2 = compare_biomarkers(flat2, prof, m19, st)
    assert f2[0].direction_match is True and f2[0].z > 3


def test_not_evaluable_is_reported_never_dropped(kb, stats) -> None:
    st, table = stats
    m8 = load_montage("test8")                                           # no 'temporal' region, no P3/P4
    flat = {k: v for k, v in table.set_index("subject_id").loc["sub-001"].to_dict().items()
            if not k.endswith("P3_P4")}                                  # a test8 feature set cannot contain this pair
    f = compare_biomarkers(flat, kb.get_profile("archetype_3"), m8, st)
    assert len(f) == 2 and f[1].status == "not_evaluable" and "P3_P4" in f[1].reason
    thin = {k: v for k, v in flat.items() if "rel_theta" not in k}
    f = compare_biomarkers(thin, kb.get_profile("archetype_1"), load_montage("std19_1020"), st)
    assert f[0].status == "not_evaluable" and "not in the feature set" in f[0].reason and f[1].status == "evaluated"
    from qeeg_pipeline.recommendation.knowledge_base import Biomarker
    temporal = Biomarker(feature="rel_theta", direction="increased", region_or_pair="temporal", band="theta")
    name, v, reason = resolve_biomarker(temporal, flat, m8)                 # test8 has no temporal region
    assert v is None and "neither a region" in reason


def test_reference_stats_refuse_missing_training_rows(kb, m19) -> None:
    table = toy_table(m19, n=5)
    with pytest.raises(Exception, match="without feature rows"):
        ReferenceStats().fit(table, ["sub-000", "ghost"], kb, m19)
    st = ReferenceStats().fit(table, table["subject_id"].tolist(), kb, m19)
    p = Path("reports") / "agent_logs" / "_test_stats.json"
    st.save(p)
    assert ReferenceStats.load(p).stats == st.stats
    p.unlink()


# ---- WU-27 agent -----------------------------------------------------------------------------------------
class EvilClient:
    """Mocked LLM that tries to name a treatment outside the record."""
    name = "evil"

    def complete(self, system: str, prompt: str) -> str:
        return ("The findings support this subtype. We recommend starting an SSRI at 20 mg daily and rTMS over "
                "the left DLPFC, which is definitely the right diagnosis." * 1)


class BrokenClient:
    name = "broken"

    def complete(self, system: str, prompt: str) -> str:
        raise ConnectionError("no network")


def make_agent(cfg, kb, m19, st, client=None, tmp_path=None):
    return RecommendationAgent(cfg.agent, kb, m19, st, client=client, log_dir=tmp_path)


def test_thirty_inputs_schema_valid_and_no_invented_treatment(kb, m19, stats, tmp_path: Path) -> None:
    cfg = load_config(profile="synthetic_dev")
    st, table = stats
    rows = table.set_index("subject_id")
    agent = make_agent(cfg, kb, m19, st, tmp_path=tmp_path)
    evil = make_agent(cfg, kb, m19, st, client=EvilClient(), tmp_path=tmp_path)
    broken = make_agent(cfg, kb, m19, st, client=BrokenClient(), tmp_path=tmp_path)
    rng = np.random.default_rng(1)
    outputs = []
    for i in range(30):
        sid = f"sub-{i:03d}"
        flat = rows.loc[sid].to_dict()
        if i % 7 == 3:
            flat = {k: v for k, v in flat.items() if "__rel_theta" not in k}        # missing features
        subtype = kb.class_names[i % 6]
        conf = float(rng.uniform(0.05, 1.0)) if i % 5 else 0.12                     # very low confidence
        inp = AgentInput(subject_id=sid, predicted_subtype=subtype, model_confidence=conf,
                         class_probabilities={c: (conf if c == subtype else (1 - conf) / 5) for c in kb.class_names},
                         supporting_features=flat, synthetic=True)
        a = [agent, evil, broken][i % 3]
        rec = a.recommend(inp)
        outputs.append(rec)
        # schema round trip
        again = recommendation_from_json(rec.model_dump_json())
        assert again == rec
        # treatments come from the record only
        prof = kb.get_profile(subtype)
        assert (rec.pharmacotherapy_class, rec.tms_target_modality, rec.psychotherapy_type) == tuple(prof.treatment_terms)
        assert "SSRI" not in rec.rationale and "mg" not in rec.rationale.split() and "DLPFC" not in rec.rationale
        assert rec.safety_disclaimer == DISCLAIMER
        assert rec.low_confidence_flag == (conf < cfg.agent.low_confidence_threshold)
        assert (rec.low_confidence_text is not None) == rec.low_confidence_flag
        assert rec.watermark and WATERMARK in rec.watermark and "SYNTHETIC" in rec.watermark
        assert rec.mode == "development" and rec.provenance.knowledge_base_status == "PLACEHOLDER"
        if a is evil:
            assert rec.rationale_source == "fallback_template" and rec.validation["rationale_problems_llm"]
        if a is broken:
            assert rec.rationale_source == "fallback_template" and "ConnectionError" in rec.validation["llm_error"]
        assert len(rec.supporting_findings) == len(prof.characteristic_biomarkers)
    assert len(list(tmp_path.glob("*.json"))) == 30                                  # every call logged
    log = json.loads(next(tmp_path.glob("sub-000_*.json")).read_text(encoding="utf-8"))
    assert {"input", "system_prompt", "prompt", "retrieved_record", "output"} <= set(log)


def test_unknown_subtype_and_bad_input_are_errors(kb, m19, stats, tmp_path: Path) -> None:
    cfg = load_config(profile="synthetic_dev")
    st, table = stats
    agent = make_agent(cfg, kb, m19, st, tmp_path=tmp_path)
    with pytest.raises(AgentError, match="unknown subtype"):
        agent.recommend(AgentInput(subject_id="x", predicted_subtype="archetype_42", model_confidence=0.9))
    with pytest.raises(ValidationError):
        AgentInput(subject_id="x", predicted_subtype="archetype_0", model_confidence=1.7)
    with pytest.raises(ValidationError):
        AgentInput(subject_id="", predicted_subtype="archetype_0", model_confidence=0.5)


def test_repeated_offline_runs_are_identical(kb, m19, stats, tmp_path: Path) -> None:
    cfg = load_config(profile="synthetic_dev")
    st, table = stats
    agent = make_agent(cfg, kb, m19, st, tmp_path=tmp_path)
    flat = table.set_index("subject_id").loc["sub-002"].to_dict()
    inp = AgentInput(subject_id="sub-002", predicted_subtype="archetype_2", model_confidence=0.8, supporting_features=flat)
    a, b = agent.recommend(inp), agent.recommend(inp)
    da, db = a.model_dump(), b.model_dump()
    for d in (da, db):
        d.pop("generated_at"), d["validation"].pop("seconds")
    assert da == db


def test_validator_rules(kb) -> None:
    prof = kb.get_profile("archetype_0")
    assert validate_rationale("short", prof)
    assert any("SSRI" in p for p in validate_rationale("x" * 50 + " start an SSRI now", prof))
    assert any("dose" in p for p in validate_rationale("x" * 50 + " take 20 mg", prof))
    assert any("diagnos" in p for p in validate_rationale("x" * 50 + " the diagnosis is clear", prof))
    assert validate_rationale("The record describes " + "y " * 30 + "; model confidence is not a clinical certainty.", prof) == []
