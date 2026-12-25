"""WU-25/26/27/46/47: the knowledge base (DRAFT v1) loads in development and is refused in clinical_review;
the schema rejects incomplete profiles and unreferenced 'literature' claims; the UNVERIFIED marker counts as
unverified; biomarker comparison gives the expected z-scores (including 'within norm') and reports
not_evaluable; the agent gives schema-valid output on 30 inputs (missing fields, unknown subtype, very low
confidence, mocked LLM naming a treatment outside the record), never outputs an invented treatment, carries the
registry's biotype label and task-dependence note, and is identical across repeated offline runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from qeeg_pipeline.biotypes import load_registry
from qeeg_pipeline.config import load_config
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.recommendation.agent import (
    DISCLAIMER,
    AgentError,
    AgentInput,
    RecommendationAgent,
    recommendation_from_json,
    validate_rationale,
)
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats, compare_biomarkers, resolve_biomarker
from qeeg_pipeline.recommendation.knowledge_base import (
    UNVERIFIED_TEXT,
    WATERMARK_TEXT,
    KnowledgeBaseError,
    load_knowledge_base,
)

KB = "knowledge_base/subtype_profiles.json"
SCHEMA = "knowledge_base/subtype_profiles.schema.json"
BANDS = ("delta", "theta", "alpha", "beta", "gamma")


@pytest.fixture(scope="module")
def kb():
    return load_knowledge_base(KB, SCHEMA, "development", registry=load_registry())


@pytest.fixture(scope="module")
def m19():
    return load_montage("std19_1020")


def toy_table(m, n: int = 40, seed: int = 0) -> pd.DataFrame:
    """Subject-level flat features with the columns the knowledge base's qEEG expectations need."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        row = {"subject_id": f"sub-{i:03d}"}
        for ch in m.channels:
            for band in BANDS:
                row[f"{ch}__rel_{band}"] = float(rng.normal(0.2, 0.05))
                row[f"{ch}__conn_strength_wpli_{band}"] = float(rng.normal(0.3, 0.05))
        row["asym_alpha_F3_F4"] = float(rng.normal(0, 0.3))
        row["asym_alpha_O1_O2"] = float(rng.normal(0, 0.3))
        for band in BANDS:
            row[f"conn_global_wpli_{band}"] = float(rng.normal(0.4, 0.05))
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def stats(kb, m19):
    table = toy_table(m19)
    return ReferenceStats().fit(table, table["subject_id"].tolist()[:30], kb, m19), table


def _data() -> dict:
    return json.loads(Path(KB).read_text(encoding="utf-8"))


# ---- WU-25/46 knowledge base -----------------------------------------------------------------------------
def test_draft_loads_in_development_with_warning(caplog) -> None:
    with caplog.at_level("WARNING"):
        kb = load_knowledge_base(KB, SCHEMA, "development", registry=load_registry())
    assert kb.status == "DRAFT" and kb.watermark and kb.watermark_text == WATERMARK_TEXT["DRAFT"]
    assert kb.class_names == load_registry().ids
    assert "NOT VERIFIED" in caplog.text and "DRAFT KNOWLEDGE BASE" in caplog.text


def test_clinical_review_refuses_the_draft() -> None:
    with pytest.raises(KnowledgeBaseError, match="clinical_review mode refused"):
        load_knowledge_base(KB, SCHEMA, "clinical_review")


def test_placeholder_status_keeps_its_own_watermark(tmp_path: Path) -> None:
    data = _data()
    data["status"] = "PLACEHOLDER"
    f = tmp_path / "ph.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    kb = load_knowledge_base(f, SCHEMA, "development")
    assert kb.watermark_text == WATERMARK_TEXT["PLACEHOLDER"] == "DEVELOPMENT - PLACEHOLDER KNOWLEDGE BASE"


def test_profiles_must_match_the_registry(tmp_path: Path) -> None:
    data = _data()
    data["profiles"] = data["profiles"][:5]
    f = tmp_path / "five.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="do not match the biotype registry"):
        load_knowledge_base(f, SCHEMA, "development", registry=load_registry())


def test_unsourced_fields_are_the_literal_unverified_string(kb) -> None:
    """D-019: only the three Tozzi 2024 statements are sourced; every other treatment field is the literal string."""
    sourced = {("dc_sc_ac_plus", "psychotherapy_type"), ("ac_minus", "psychotherapy_type"), ("ca_plus", "pharmacotherapy_class")}
    for p in kb.profiles:
        for field in ("pharmacotherapy_class", "tms_target_modality", "psychotherapy_type"):
            value = getattr(p, field)
            if (p.id, field) in sourced:
                assert "Tozzi 2024" in value and UNVERIFIED_TEXT not in value
                assert any(e.field == field for e in p.evidence), (p.id, field)
            else:
                assert value == UNVERIFIED_TEXT, (p.id, field)
        assert all(b.basis == "assumption" and b.source_note for b in p.characteristic_biomarkers)
        assert p.status == "DRAFT" and not any(r.verified for r in p.references)
    assert all(p.tms_target_modality == UNVERIFIED_TEXT for p in kb.profiles)       # the source has no TMS data


def test_schema_rejects_incomplete_extra_or_unreferenced_literature(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    data = _data()
    del data["profiles"][0]["pharmacotherapy_class"]
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="pharmacotherapy_class"):
        load_knowledge_base(p, SCHEMA)
    data = _data()
    data["profiles"][1]["characteristic_biomarkers"] = []
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="characteristic_biomarkers"):
        load_knowledge_base(p, SCHEMA)
    data = _data()
    data["profiles"][1]["dose"] = "10 mg"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="dose"):
        load_knowledge_base(p, SCHEMA)
    data = _data()
    data["profiles"][0]["characteristic_biomarkers"][0]["basis"] = "literature"     # a claim of literature support ...
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="reference"):                       # ... needs a reference
        load_knowledge_base(p, SCHEMA)


def _verified(data: dict) -> dict:
    data["status"] = "VERIFIED"
    data["source_document"] = {"title": "T", "reference": "docs/sources/x.pdf", "verified_by": "owner", "verified_on": "2026-10-12"}
    for p in data["profiles"]:
        p.update({"status": "VERIFIED", "name": f"Name {p['id']}", "interpretation": "I.", "pharmacotherapy_class": "class A",
                  "tms_target_modality": "target B", "psychotherapy_type": "therapy C",
                  "references": [{"citation": "Some verified citation", "verified": True, "verified_by": "owner", "verified_on": "2026-10-12"}]})
    return data


def test_a_fully_verified_file_enters_clinical_review_without_code_change(tmp_path: Path) -> None:
    data = _verified(_data())
    f = tmp_path / "verified.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    kb = load_knowledge_base(f, SCHEMA, "clinical_review")
    assert kb.mode == "clinical_review" and not kb.watermark and kb.watermark_text is None and kb.unverified_items() == []
    # one unverified reference is enough to be refused
    data["profiles"][2]["references"][0]["verified"] = False
    f.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="reference 0 not verified"):
        load_knowledge_base(f, SCHEMA, "clinical_review")
    # and so is one field still carrying the UNVERIFIED marker, even when every status says VERIFIED
    data = _verified(_data())
    data["profiles"][4]["tms_target_modality"] = UNVERIFIED_TEXT
    f.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="tms_target_modality is unverified"):
        load_knowledge_base(f, SCHEMA, "clinical_review")


def test_verified_in_development_mode_still_watermarked(tmp_path: Path) -> None:
    f = tmp_path / "verified.json"
    f.write_text(json.dumps(_verified(_data())), encoding="utf-8")
    kb = load_knowledge_base(f, SCHEMA, "development")
    assert kb.watermark and kb.watermark_text == WATERMARK_TEXT["VERIFIED"]


def test_unknown_subtype(kb) -> None:
    with pytest.raises(KnowledgeBaseError, match="unknown subtype"):
        kb.get_profile("archetype_9")


# ---- WU-26 biomarkers ----------------------------------------------------------------------------------
def test_resolve_and_zscores(kb, m19, stats) -> None:
    st, table = stats
    prof = kb.get_profile("ca_plus")                                    # Fz theta, then frontal theta
    flat = table.set_index("subject_id").loc["sub-035"].to_dict()      # a non-training subject
    f = compare_biomarkers(flat, prof, m19, st)
    assert [x.status for x in f] == ["evaluated", "evaluated"]
    assert f[0].value == pytest.approx(flat["Fz__rel_theta"]) and f[0].basis == "assumption"
    frontal = [f"{c}__rel_theta" for c in m19.regions["frontal"]]
    expected = float(np.mean([flat[c] for c in frontal]))
    ref = st.stats["frontal:rel_theta"]
    assert f[1].value == pytest.approx(expected) and f[1].z == pytest.approx((expected - ref["mean"]) / ref["std"])
    assert f[1].direction_match == (f[1].z > 0) and ref["n"] == 30
    flat2 = {**flat, **{c: 0.9 for c in frontal}}                      # far above the reference
    f2 = compare_biomarkers(flat2, prof, m19, st)
    assert f2[1].direction_match is True and f2[1].z > 3


def test_within_norm_expectation(kb, m19, stats) -> None:
    st, table = stats
    prof = kb.get_profile("no_dysfunction")
    flat = table.set_index("subject_id").loc["sub-031"].to_dict()
    ref = st.stats["global:conn_global_wpli_alpha" if "global:conn_global_wpli_alpha" in st.stats else "conn_global_wpli_alpha"]
    near = {**flat, "conn_global_wpli_alpha": ref["mean"]}
    far = {**flat, "conn_global_wpli_alpha": ref["mean"] + 5 * ref["std"]}
    assert compare_biomarkers(near, prof, m19, st)[0].direction_match is True
    assert compare_biomarkers(far, prof, m19, st)[0].direction_match is False


def test_not_evaluable_is_reported_never_dropped(kb, stats) -> None:
    st, table = stats
    m8 = load_montage("test8")                                           # no F3/F4, no temporal region
    flat = {k: v for k, v in table.set_index("subject_id").loc["sub-001"].to_dict().items()
            if not k.endswith("F3_F4")}                                  # a test8 feature set cannot contain this pair
    f = compare_biomarkers(flat, kb.get_profile("nsa_pa_plus"), m8, st)
    assert len(f) == 2 and f[0].status == "evaluated" and f[1].status == "not_evaluable" and "F3_F4" in f[1].reason
    thin = {k: v for k, v in flat.items() if "__rel_theta" not in k}
    f = compare_biomarkers(thin, kb.get_profile("ntcc_ca_minus"), load_montage("std19_1020"), st)
    assert f[0].status == "not_evaluable" and "not in the feature set" in f[0].reason and f[1].status == "evaluated"
    from qeeg_pipeline.recommendation.knowledge_base import Biomarker
    temporal = Biomarker(feature="rel_theta", direction="increased", region_or_pair="temporal", band="theta")
    name, v, reason = resolve_biomarker(temporal, flat, m8)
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


def test_reference_group_uses_only_that_class(kb, m19) -> None:
    """D-020: z-scores against a named group of TRAINING subjects; the description says which and how many."""
    table = toy_table(m19, n=12)
    ids = table["subject_id"].tolist()
    labels = pd.Series(["no_dysfunction" if i % 3 == 0 else "ca_plus" for i in range(12)], index=ids)
    st = ReferenceStats().fit(table, ids[:9], kb, m19, labels=labels, group="no_dysfunction")
    assert st.fitted_on_subjects == ["sub-000", "sub-003", "sub-006"] and st.reference_group == "no_dysfunction"
    assert st.description == "training subjects of class 'no_dysfunction' (n = 3)"
    with pytest.raises(Exception, match="at least 2"):
        ReferenceStats().fit(table, ids[:2], kb, m19, labels=labels, group="no_dysfunction")
    with pytest.raises(Exception, match="needs the training labels"):
        ReferenceStats().fit(table, ids, kb, m19, group="no_dysfunction")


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
    registry = load_registry()
    st, table = stats
    rows = table.set_index("subject_id")
    agent = make_agent(cfg, kb, m19, st, tmp_path=tmp_path)
    evil = make_agent(cfg, kb, m19, st, client=EvilClient(), tmp_path=tmp_path)
    broken = make_agent(cfg, kb, m19, st, client=BrokenClient(), tmp_path=tmp_path)
    rng = np.random.default_rng(1)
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
        assert recommendation_from_json(rec.model_dump_json()) == rec               # schema round trip
        prof = kb.get_profile(subtype)
        assert (rec.pharmacotherapy_class, rec.tms_target_modality, rec.psychotherapy_type) == tuple(prof.treatment_terms)
        assert "SSRI" not in rec.rationale and "mg" not in rec.rationale.split() and "DLPFC" not in rec.rationale
        assert rec.safety_disclaimer == DISCLAIMER
        assert rec.low_confidence_flag == (conf < cfg.agent.low_confidence_threshold)
        assert (rec.low_confidence_text is not None) == rec.low_confidence_flag
        assert rec.watermark and WATERMARK_TEXT["DRAFT"] in rec.watermark and "SYNTHETIC" in rec.watermark
        assert rec.mode == "development" and rec.provenance.knowledge_base_status == "DRAFT"
        bt = registry.get(subtype)
        assert rec.biotype_label == bt.label and rec.eeg_recoverability == bt.eeg_recoverability
        assert rec.task_dependent == bt.task_dependent and (rec.task_dependent_note is not None) == bt.task_dependent
        assert rec.evidence == [e.model_dump() for e in prof.evidence]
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
        AgentInput(subject_id="x", predicted_subtype="ca_plus", model_confidence=1.7)
    with pytest.raises(ValidationError):
        AgentInput(subject_id="", predicted_subtype="ca_plus", model_confidence=0.5)


def test_repeated_offline_runs_are_identical(kb, m19, stats, tmp_path: Path) -> None:
    cfg = load_config(profile="synthetic_dev")
    st, table = stats
    agent = make_agent(cfg, kb, m19, st, tmp_path=tmp_path)
    flat = table.set_index("subject_id").loc["sub-002"].to_dict()
    inp = AgentInput(subject_id="sub-002", predicted_subtype="nsa_pa_plus", model_confidence=0.8, supporting_features=flat)
    a, b = agent.recommend(inp), agent.recommend(inp)
    da, db = a.model_dump(), b.model_dump()
    for d in (da, db):
        d.pop("generated_at"), d["validation"].pop("seconds")
    assert da == db


def test_validator_rules(kb) -> None:
    prof = kb.get_profile("no_dysfunction")
    assert validate_rationale("short", prof)
    assert any("SSRI" in p for p in validate_rationale("x" * 50 + " start an SSRI now", prof))
    assert any("dose" in p for p in validate_rationale("x" * 50 + " take 20 mg", prof))
    assert any("diagnos" in p for p in validate_rationale("x" * 50 + " the diagnosis is clear", prof))
    assert validate_rationale("The record describes " + "y " * 30 + "; model confidence is not a clinical certainty.", prof) == []
    # a drug name IS allowed when the record's own field contains it (ca_plus names venlafaxine) ...
    assert validate_rationale("x" * 50 + " the record lists venlafaxine", kb.get_profile("ca_plus")) == []
    # ... is refused for a record that does not (an LLM adding a drug to another biotype) ...
    for other in ("dc_sc_ac_plus", "no_dysfunction"):
        assert any("venlafaxine" in p for p in validate_rationale("x" * 50 + " consider venlafaxine", kb.get_profile(other)))
    for drug in ("escitalopram", "sertraline", "fluoxetine", "duloxetine", "I-CARE"):
        assert any(drug.lower() in p.lower() for p in validate_rationale("x" * 50 + f" try {drug}", kb.get_profile("ca_plus"))), drug
    # ... and the record's own wording does not license other treatments
    assert any("tms" in p.lower() for p in validate_rationale("x" * 50 + " add rTMS", kb.get_profile("ca_plus")))


def test_shared_expectation_counts_each_subject_once(kb, m19) -> None:
    """Regression (found in v1): 'frontal:rel_theta' is used by two profiles; each training subject must still
    contribute ONE value to its reference statistics (it used to be counted twice, n doubled, sd biased)."""
    table = toy_table(m19, n=10)
    st = ReferenceStats().fit(table, table["subject_id"].tolist(), kb, m19)
    users = [p.id for p in kb.profiles if any(b.feature == "rel_theta" and b.region_or_pair == "frontal" for b in p.characteristic_biomarkers)]
    assert len(users) >= 2
    frontal = table[[f"{c}__rel_theta" for c in m19.regions["frontal"]]].mean(axis=1)
    ref = st.stats["frontal:rel_theta"]
    assert ref["n"] == 10 and ref["std"] == pytest.approx(float(frontal.std(ddof=1)))


def test_template_rationale_carries_no_treatment_information():
    """The interpretation layer explains EEG features; it never restates treatment fields (even unverified placeholders)."""
    from qeeg_pipeline.recommendation.agent import render_template
    payload = {"record": {"id": "c0", "name": "Cluster 0", "interpretation": "Research grouping.",
                          "pharmacotherapy_class": "X-class", "tms_target_modality": "Y-target", "psychotherapy_type": "Z-type"},
               "findings": [], "model_confidence": 0.8, "reference": "the training reference"}
    text = render_template(payload)
    for term in ("X-class", "Y-target", "Z-type", "pharmacotherapy", "UNVERIFIED"):
        assert term.lower() not in text.lower()
    assert "no treatment information" in text


def test_the_api_provider_needs_a_model_named_in_the_config(monkeypatch) -> None:
    from qeeg_pipeline.recommendation.agent import AnthropicClient
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only-not-a-key")
    with pytest.raises(AgentError, match="agent.llm.model"):
        AnthropicClient(None, "low", 256, 5.0)
