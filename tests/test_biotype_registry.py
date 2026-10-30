"""D-018: the biotype registry is the only list of class ids, and every component agrees with it."""
from __future__ import annotations

import pytest

from qeeg_pipeline.biotypes import RegistryError, class_names, consistency_problems, load_registry
from qeeg_pipeline.config import load_config
from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base

EXPECTED = ["dc_sc_ac_plus", "ac_minus", "nsa_pa_plus", "ca_plus", "ntcc_ca_minus", "no_dysfunction"]


def test_registry_is_the_six_tozzi_biotypes_with_source_sizes() -> None:
    reg = load_registry()
    assert reg.ids == EXPECTED
    assert [b.label for b in reg.biotypes] == ["DC+SC+AC+", "AC−", "NSA+PA+", "CA+", "NTCC−CA−", "DXSXAXNXPXCX"]
    assert [b.n_in_source for b in reg.biotypes] == [169, 161, 154, 258, 15, 44]       # Tozzi 2024 p. 2078
    assert sum(b.n_in_source for b in reg.biotypes) == 801
    assert "10.1038/s41591-024-03057-9" in reg.source["doi"]


def test_task_dependence_follows_the_source_definitions() -> None:
    reg = load_registry()
    assert {b.id for b in reg.biotypes if b.task_dependent} == {"nsa_pa_plus", "ca_plus", "ntcc_ca_minus"}
    assert {b.id for b in reg.biotypes if b.definition_condition == "task_free"} == {"dc_sc_ac_plus", "ac_minus"}
    assert reg.get("no_dysfunction").eeg_recoverability == "partially_plausible"
    assert "cannot recover" in reg.recoverability_note("ca_plus")
    assert "subcortical" in reg.eeg_adaptation and "did not outperform" in reg.source["key_limitation"]


@pytest.mark.parametrize("profile", ["synthetic_dev", "protocol_32ch", "synthetic_protocol32"])
def test_every_component_agrees_with_the_registry(profile: str) -> None:
    cfg = load_config(profile=profile)
    reg = load_registry(cfg.model.class_registry)
    kb = load_knowledge_base(cfg.agent.knowledge_base_path, cfg.agent.knowledge_base_schema, "development", registry=reg)
    assert class_names(cfg) == reg.ids and cfg.model.n_classes == len(reg.ids)
    assert consistency_problems(reg, kb_ids=kb.class_names, synthetic_ids=[a.name for a in cfg.synthetic.archetypes],
                                config_ids=class_names(cfg)) == []
    assert [a.name for a in cfg.synthetic.archetypes] == reg.ids


def test_unknown_or_miscounted_class_names_are_refused() -> None:
    cfg = load_config(profile="synthetic_dev")
    bad = cfg.model_copy(update={"model": cfg.model.model_copy(update={"class_names": ["archetype_0"] * 6})})
    with pytest.raises(RegistryError, match="not in the biotype registry"):
        class_names(bad)
    short = cfg.model_copy(update={"model": cfg.model.model_copy(update={"class_names": EXPECTED[:3]})})
    with pytest.raises(RegistryError, match="n_classes"):
        class_names(short)
    sub = cfg.model_copy(update={"model": cfg.model.model_copy(update={"class_names": EXPECTED[:3], "n_classes": 3})})
    assert class_names(sub) == EXPECTED[:3]
    assert consistency_problems(load_registry(), kb_ids=EXPECTED[:5]) and consistency_problems(load_registry(), synthetic_ids=["x"])
