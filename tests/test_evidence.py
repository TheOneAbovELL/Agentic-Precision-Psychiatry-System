"""Evidence layer (evidence.py): observations are computed from the run's own numbers, describe position within the study
only, never carry diagnoses or treatment suggestions, and report missing information as unavailable."""
from __future__ import annotations

import json
import re

import numpy as np

from qeeg_pipeline.evidence import (
    Reference,
    build_observations,
    considerations,
    position_text,
    region_title,
    validation_summary,
)

NODES = ["superiorfrontal-lh", "superiorfrontal-rh", "lingual-lh", "lingual-rh"]
FEATURES = ["rel_alpha", "rel_beta", "rel_gamma", "higuchi_fd", "conn_strength_wpli_alpha", "peak_freq_alpha"]
NAMES = tuple(f"{n}__{f}" for n in NODES for f in FEATURES)
BANDS = {"alpha": [8, 13], "beta": [13, 30], "gamma": [30, 45]}
# words that would turn a description into a diagnosis or a recommendation
FORBIDDEN = re.compile(r"\b(diagnosed|depression|anxiety|disorder|abnormal finding|prescrib\w*|medication should|ssri|"
                       r"tms|psychotherap\w*|recommended treatment)\b", re.IGNORECASE)


def _reference(n: int = 40) -> Reference:
    rng = np.random.default_rng(0)
    m = rng.normal(0.3, 0.02, size=(n, len(NAMES)))
    return Reference(tuple(f"S{i}" for i in range(n)), NAMES, m, "h1")


def _pred(alpha: float = 0.5, **qc) -> dict:
    values = {k: 0.3 for k in NAMES}
    for node in NODES:
        values[f"{node}__rel_alpha"] = alpha
    return {"subject_id": "S0", "subject_features": values, "model_confidence": 0.55,
            "checkpoint_meta": {"features_config_hash": "h1"},
            "qc": {"epochs_total": 100, "epochs_dropped": 30, "ica_removed": list(range(8)),
                   "channels_interpolated": {"Fz": []}, "ica_eog_source": "proxy", **qc}}


def test_observations_are_relative_to_the_study_and_exclude_the_recording_itself() -> None:
    obs = build_observations(_pred(), _reference(), bands_hz=BANDS, ica_cap=8)
    assert obs["reference"]["n"] == 39 and "not healthy controls" in obs["reference"]["description"]
    alpha = next(m for m in obs["measures"] if m["id"] == "rel_alpha")
    assert alpha["value"] == 0.5 and alpha["reference"]["percentile"] == 100.0
    assert sum(alpha["reference"]["histogram"]["counts"]) == 39
    assert "rel_alpha" in obs["key_findings"]
    alpha_finding = next(f for f in obs["findings"] if f["id"] == "rel_alpha")
    assert "percentile" in alpha_finding["where"] and alpha_finding["why"] and "medication" in alpha_finding["limitations"]
    assert {lobe["lobe"] for lobe in alpha["lobes"]} >= {"frontal", "occipital"}
    assert obs["deviations"]["top"][0]["feature"] == "rel_alpha" and obs["deviations"]["n_evaluated"] == len(NAMES)
    assert "not a test" in obs["deviations"]["note"]


def test_considerations_follow_the_facts_of_the_run_and_never_prescribe() -> None:
    obs = build_observations(_pred(), _reference(), bands_hz=BANDS, ica_cap=8)
    topics = [c["topic"] for c in obs["considerations"]]
    assert topics.count("Signal quality") == 4 and "Model output" in topics and "Clinical assessment" in topics
    clean = considerations({"qc": {"epochs_total": 100, "epochs_dropped": 1}, "model_confidence": 0.95}, [], ica_cap=8,
                           has_reference=True)
    assert [c["topic"] for c in clean] == ["Recording conditions", "Comparison group", "Clinical assessment"]
    text = json.dumps({k: obs[k] for k in ("headline", "findings", "considerations")})
    assert not FORBIDDEN.search(text), FORBIDDEN.search(text)


def test_no_reference_means_no_high_or_low_statement() -> None:
    obs = build_observations(_pred(), None, bands_hz=BANDS)
    assert obs["reference"] is None and obs["deviations"] is None and obs["key_findings"] == []
    assert all("No comparison group" in f["statement"] for f in obs["findings"])
    other = build_observations({**_pred(), "checkpoint_meta": {"features_config_hash": "other"}}, _reference(), bands_hz=BANDS)
    assert other["reference"] is None and "another feature configuration" in other["reference_note"]


def test_words() -> None:
    assert "higher than 95 %" in position_text(95) and "lower than 95 %" in position_text(5)
    assert "middle half" in position_text(50)
    assert "every one" in position_text(100) and "100 %" not in position_text(100) and "every one" in position_text(0)
    assert region_title("isthmuscingulate-rh") == "right isthmus cingulate" and region_title("Fz") == "Fz"


def test_validation_summary_reads_artifacts_and_never_claims_validity(tmp_path) -> None:
    assert validation_summary(None, None) == {**validation_summary(tmp_path, None)}
    assert validation_summary(None, None)["available"] is False
    bundle = {"primary_endpoint": {"model": "fusion", "macro_f1": 0.6, "n": 30}, "label_provenance": "cluster_derived",
              "comparison": [{"model": "lr", "kind": "baseline", "cv_macro_f1": 0.9},
                             {"model": "fusion", "kind": "fusion", "cv_macro_f1": 0.7}],
              "models": {"lr": {"test": {"macro_f1": 0.9}}, "fusion": {"test": {"macro_f1": 0.6, "ece": 0.1}}}}
    (tmp_path / "bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
    (tmp_path / "subtypes").mkdir()
    (tmp_path / "subtypes" / "discovery.json").write_text(json.dumps({"structure_validated": False, "criteria": "rule"}),
                                                          encoding="utf-8")
    v = validation_summary(tmp_path, tmp_path)
    assert v["established"] is False and v["beats_baselines"] is False and v["structure_validated"] is False
    joined = " ".join(v["statements"])
    assert "No number of clusters passed" in joined and "did not beat" in joined and "not biological validity" in joined
    assert v["calibration"]["reliability"] is None
    assert v["calibration"]["ece_raw"] == 0.1 and v["shuffle_controls"] is None
    bundle["models"]["fusion"]["test"]["macro_f1"] = bundle["primary_endpoint"]["macro_f1"] = 0.95
    (tmp_path / "bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
    better = validation_summary(tmp_path, None)
    assert better["beats_baselines"] is True and better["established"] is False and better["structure_validated"] is None


def test_an_unvalidated_cluster_is_never_worded_as_a_subtype() -> None:
    from qeeg_pipeline.recommendation.report import cluster_wording
    assert cluster_wording("Subtype 0 (data-derived) and Subtype 1") == "Exploratory cluster 0 and Exploratory cluster 1"


def test_about_text_follows_the_served_model() -> None:
    from qeeg_pipeline.api.about import about
    derived = " ".join(about("cluster_derived")["limitations"])
    assert "no diagnostic labels" in derived and "SYNTHETIC recordings" not in derived and "TMS" not in derived
    assert "SYNTHETIC recordings" in " ".join(about("synthetic_generator")["limitations"])
