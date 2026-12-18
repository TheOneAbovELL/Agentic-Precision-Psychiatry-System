"""Gate G0 of the biotype protocol: the circuit machinery is correct on simulated data, before any real data exists."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from qeeg_pipeline.biotypes import load_registry
from qeeg_pipeline.circuits import assign_person, load_protocol
from qeeg_pipeline.circuits.assign import assign_cohort, prevalence
from qeeg_pipeline.circuits.harmonize import HarmonizeError, combat, site_variance_fraction, z_by_site
from qeeg_pipeline.circuits.protocol import FMRI_MEASURES, ProtocolError
from qeeg_pipeline.circuits.protocol import load_protocol as load_protocol_file
from qeeg_pipeline.circuits.report import evidence_table, summary
from qeeg_pipeline.circuits.scores import (
    ScoreError,
    circuit_raw_values,
    frontal_midline_theta,
    pooled_wpli,
    resolve_nodes,
    resting_pair_values,
)
from qeeg_pipeline.circuits.simulate import simulate_profile_cohort, simulate_region_epochs
from qeeg_pipeline.circuits.task_scores import block_contrast, cue_power_change, cue_wpli
from qeeg_pipeline.circuits.validation import (
    agreement,
    bh_fdr,
    g1_reliability,
    g2_descriptive,
    g3_stability,
    g4_cross_dataset,
    g5_clinical,
    hedges_g,
    icc_2_1,
)
from qeeg_pipeline.cortical import load_operator_file
from qeeg_pipeline.paths import REPO_ROOT

PROTO = load_protocol()
LABELS = list(load_operator_file(REPO_ROOT / "configs" / "cortical" / "ds_icmr_31ch__aparc__eLORETA.npz").labels)
FS = 250.0


# ------------------------------------------------------------------------------------------------------ protocol
def test_protocol_is_the_paper_structure():
    assert sum(len(c.fmri_features) for c in PROTO.circuits.values()) == FMRI_MEASURES == 41
    assert set(PROTO.circuits) == {"D", "S", "A", "NS", "NT", "NTN", "P", "C"}
    assert len(PROTO.biotypes) == 6 and sum(b.n_in_paper for b in PROTO.biotypes.values()) == 801
    assert PROTO.threshold == 0.5 and len(PROTO.sha) == 16


def test_protocol_biotypes_agree_with_the_registry():
    reg = load_registry()
    assert set(PROTO.biotypes) == {b.id for b in reg.biotypes}
    for b in reg.biotypes:
        assert PROTO.biotypes[b.id].label == b.label.replace("\u2212", "-") and PROTO.biotypes[b.id].n_in_paper == b.n_in_source


def test_protocol_hash_changes_with_content_and_bad_files_are_refused(tmp_path):
    raw = yaml.safe_load((REPO_ROOT / "configs" / "biotype_protocol.yaml").read_text(encoding="utf-8"))
    changed = dict(raw, dysfunction_threshold_sd=0.6)
    f = tmp_path / "p.yaml"
    f.write_text(yaml.safe_dump(changed), encoding="utf-8")
    assert load_protocol_file(f).sha != PROTO.sha
    bad = dict(raw)
    bad["circuits"] = {k: v for k, v in raw["circuits"].items() if k != "C"}
    g = tmp_path / "bad.yaml"
    g.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ProtocolError):
        load_protocol_file(g)


def test_every_protocol_region_exists_in_the_cortical_operator():
    for cid in PROTO.resting_circuits:
        nodes = resolve_nodes(PROTO, cid, LABELS)
        assert all(idxs for idxs in nodes.values())
    for cid, c in PROTO.circuits.items():
        for regions in c.nodes.values():
            assert set(regions) <= set(LABELS), (cid, regions)


# ------------------------------------------------------------------------------------------------------- scores
def _couple(circuit: str, pairs: list[tuple[str, str]], band: tuple[float, float], lag_ms: float, seed: int = 1) -> np.ndarray:
    nodes = resolve_nodes(PROTO, circuit, LABELS)
    n_reg = len(LABELS)
    coupling = {(nodes[a][0], nodes[b][0]): 1.0 for a, b in pairs}
    return simulate_region_epochs(60, n_reg, FS, coupling, band, lag_ms=lag_ms, seed=seed)


def test_wpli_recovers_a_planted_lagged_coupling_and_ignores_zero_lag_mixing():
    lagged = pooled_wpli(simulate_region_epochs(60, 4, FS, {(0, 1): 1.0}, (8, 13), lag_ms=12, seed=3), FS, {"alpha": [8, 13]})["alpha"]
    mixed = pooled_wpli(simulate_region_epochs(60, 4, FS, {(0, 1): 1.0}, (8, 13), lag_ms=0, seed=3), FS, {"alpha": [8, 13]})["alpha"]
    assert lagged[0, 1] > 0.5 and lagged[0, 1] > lagged[2, 3] + 0.3  # planted pair stands out from an uncoupled pair
    assert mixed[0, 1] < 0.25  # instantaneous mixing is not counted


def test_resting_scores_find_a_planted_default_mode_effect_and_not_an_attention_one():
    coupled = _couple("D", [("AG_L", "PCC"), ("AG_R", "PCC"), ("PCC", "amPFC")], (8, 13), 12)
    control = simulate_region_epochs(60, len(LABELS), FS, {}, (8, 13), seed=2)
    a = circuit_raw_values(resting_pair_values(coupled, FS, LABELS, PROTO, "wpli"))
    b = circuit_raw_values(resting_pair_values(control, FS, LABELS, PROTO, "wpli"))
    assert a.loc["D", "alpha"] > b.loc["D", "alpha"] + 0.1
    assert abs(a.loc["A", "alpha"] - b.loc["A", "alpha"]) < 0.08  # a circuit nothing was planted in does not move
    assert a.loc["D", "alpha"] > a.loc["D", "theta"] + 0.05  # the effect sits in the band it was planted in


def test_aec_orth_also_sees_the_planted_coupling():
    coupled = _couple("D", [("AG_L", "PCC"), ("AG_R", "PCC"), ("PCC", "amPFC")], (8, 13), 12)
    control = simulate_region_epochs(60, len(LABELS), FS, {}, (8, 13), seed=2)
    a = circuit_raw_values(resting_pair_values(coupled, FS, LABELS, PROTO, "aec_orth"))
    b = circuit_raw_values(resting_pair_values(control, FS, LABELS, PROTO, "aec_orth"))
    assert a.loc["D", "alpha"] > b.loc["D", "alpha"] + 0.05


def test_scoring_refuses_bad_input_and_the_proxy_is_not_a_connectivity_score():
    with pytest.raises(ScoreError):
        resting_pair_values(np.zeros((5, len(LABELS), 500)), FS, LABELS, PROTO)  # too few epochs
    with pytest.raises(ScoreError):
        resting_pair_values(np.zeros((30, 10, 500)), FS, LABELS, PROTO)  # regions do not match labels
    x = simulate_region_epochs(30, len(LABELS), FS, {}, (4, 8), seed=5)
    assert np.isfinite(frontal_midline_theta(x, FS, LABELS, PROTO))


# ------------------------------------------------------------------------------------------------------ task scores
def test_task_scores_detect_a_cue_locked_response():
    rng = np.random.default_rng(0)
    n_t, t0 = int(1.4 * FS), 0.2
    trials = rng.normal(size=(40, 6, n_t))
    lo, hi = int((t0 + 0.3) * FS), int((t0 + 0.7) * FS)
    trials[:, 2, lo:hi] += 3 * np.sin(2 * np.pi * 5 * np.arange(hi - lo) / FS)
    assert cue_power_change(trials, FS, [2], t0_s=t0) > cue_power_change(trials, FS, [3], t0_s=t0) + 0.4
    vals = {"fear": 0.2, "sad": 0.8, "happy": 0.2}
    assert block_contrast(vals, "sad") == pytest.approx(0.6) and np.isnan(block_contrast({"sad": 1.0}, "sad"))


def test_cue_wpli_detects_a_lagged_theta_pair():
    x = simulate_region_epochs(60, 4, FS, {(0, 1): 1.0}, (4, 8), epoch_s=1.4, lag_ms=20, seed=4)
    assert cue_wpli(x, FS, [0], [1], t0_s=0.2) > cue_wpli(x, FS, [2], [3], t0_s=0.2) + 0.15


# ------------------------------------------------------------------------------------------------------ harmonise
def test_combat_removes_site_effects_and_keeps_the_biological_effect():
    rng = np.random.default_rng(1)
    n, p = 120, 30
    site = np.array(["A"] * 60 + ["B"] * 60)
    group = np.tile([0, 1], 60)
    x = rng.normal(size=(n, p)) + 0.8 * group[:, None]
    x[site == "B"] = x[site == "B"] * 1.6 + 2.0
    out, fit = combat(x, site, covariates=group[:, None].astype(float))
    before, after = site_variance_fraction(x, site).mean(), site_variance_fraction(out, site).mean()
    assert before > 0.3 and after < 0.05
    assert out[group == 1].mean() - out[group == 0].mean() == pytest.approx(0.8, abs=0.2)
    assert out.shape == x.shape and fit.batches == ["A", "B"]


def test_combat_refuses_a_site_with_one_person_and_z_by_site_flags_missing_controls():
    with pytest.raises(HarmonizeError):
        combat(np.random.default_rng(0).normal(size=(5, 3)), ["A", "A", "A", "A", "B"])
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(size=(70, 2)), columns=["x", "y"])
    site = pd.Series(["A"] * 40 + ["B"] * 30, index=df.index)
    ctrl = pd.Series([True] * 25 + [False] * 15 + [False] * 30, index=df.index)  # site B has no controls
    z, norms = z_by_site(df, site, ctrl, min_controls=20)
    kinds = dict(zip(norms["site"], norms["reference"], strict=True))
    assert kinds == {"A": "healthy_controls", "B": "within_site_all_participants"}
    assert z.loc[ctrl, "x"].mean() == pytest.approx(0, abs=1e-9)


# ---------------------------------------------------------------------------------------------------- assignment
def zrow(**kw) -> dict:
    base = {c: np.nan for c in PROTO.circuit_ids}
    base.update(kw)
    return base


def test_posteriors_are_probabilities_and_a_prior_alone_never_assigns():
    a = assign_person(zrow(D=0.1, S=0.0, A=0.2), PROTO)
    assert sum(a.posterior.values()) == pytest.approx(1.0)
    assert a.biotype is None and a.method == "unresolved"
    assert {"ca_plus", "nsa_pa_plus"} <= set(a.not_excluded)  # what resting data cannot rule out
    b = assign_person(zrow(D=0.0, S=0.0, A=0.0, NS=0.0, NT=0.0, P=0.0), PROTO)
    assert b.biotype is None and b.flags  # ca_plus has the largest prior but C is not measured


def test_resting_only_data_identify_biotypes_one_and_two_with_analogue_evidence():
    a = assign_person(zrow(D=1.2, S=1.0, A=1.1), PROTO)
    assert (a.biotype, a.method, a.evidence, a.identifiable) == ("dc_sc_ac_plus", "posterior", "analogue", True)
    b = assign_person(zrow(D=0.0, S=0.0, A=-2.5), PROTO)
    assert (b.biotype, b.evidence) == ("ac_minus", "analogue")
    weak = assign_person(zrow(D=0.0, S=0.0, A=-0.8), PROTO)  # one modest deviation is not enough
    assert weak.biotype is None


def test_task_circuits_identify_the_emotion_biotype_with_proxy_evidence():
    a = assign_person(zrow(D=0.0, S=0.1, A=0.0, NS=2.0, NT=0.0, P=2.0), PROTO)
    assert (a.biotype, a.method, a.evidence) == ("nsa_pa_plus", "posterior", "proxy")
    b = assign_person(zrow(D=0.0, S=0.1, A=0.0, NS=0.0, NT=-2.5, P=0.0), PROTO)  # needs C, which is not measured
    assert b.biotype is None and "ntcc_ca_minus" in b.not_excluded


def test_unmeasurable_circuit_is_ignored_unless_the_exploratory_mode_is_on():
    z = zrow(D=0.0, S=0.0, A=0.0, NS=0.0, NT=0.0, P=0.0, C=2.5)
    assert assign_person(z, PROTO, "primary").biotype is None
    e = assign_person(z, PROTO, "proxy_extended")
    assert (e.biotype, e.evidence) == ("ca_plus", "exploratory")


def test_empty_or_unmeasurable_input_is_no_data():
    assert assign_person(zrow(), PROTO).method == "no_data"
    assert assign_person(zrow(D=float("nan"), C=2.0), PROTO).method == "no_data"  # C alone is unmeasurable in primary mode


def test_cohort_assignment_and_prevalence_tables():
    z = pd.DataFrame([zrow(D=1.2, S=1.0, A=1.1), zrow(A=-2.5, D=0, S=0), zrow(D=0, S=0, A=0)], index=["p1", "p2", "p3"])[PROTO.circuit_ids]
    out = assign_cohort(z, PROTO)
    assert list(out["biotype"].fillna("-")) == ["dc_sc_ac_plus", "ac_minus", "-"]
    prev = prevalence(out)
    assert prev.loc["unresolved", "n"] == 1 and "expected_n_soft" in prev.columns
    assert out.filter(like="p_").sum(axis=1).round(6).eq(1.0).all()


def test_planted_biotypes_are_recovered_and_healthy_controls_are_almost_never_labelled():
    """Regression test for the design flaw found in simulation: a forced nearest-prototype rule labelled 94% of controls."""
    sim = simulate_profile_cohort(
        PROTO,
        n_patients=1200,
        n_controls=300,
        sites=("A",),
        effect_sd=2.0,
        noise_sd=0.5,
        site_shift_sd=0.0,
        site_scale_sd=0.0,
        measured=("D", "S", "A"),
        seed=3,
    )
    ctrl = sim["group"] == "control"
    z, _ = z_by_site(sim[["D", "S", "A"]], sim["site"], ctrl, min_controls=20)
    got = assign_cohort(z, PROTO)["biotype"]
    for bid in ("dc_sc_ac_plus", "ac_minus"):
        rows = sim["true_biotype"] == bid
        assert (got[rows] == bid).mean() > 0.8, bid
    assert got[ctrl].notna().mean() < 0.10


# --------------------------------------------------------------------------------------------------------- report
def test_evidence_tables_state_what_each_dataset_can_identify():
    modma = {r["biotype"]: r for r in evidence_table(PROTO, "modma")}
    tdb = {r["biotype"]: r for r in evidence_table(PROTO, "tdbrain")}
    assert modma["nsa_pa_plus"]["identifiable"] and not modma["ca_plus"]["identifiable"] and not modma["ntcc_ca_minus"]["identifiable"]
    assert tdb["dc_sc_ac_plus"]["identifiable"] and tdb["ac_minus"]["identifiable"] and not tdb["nsa_pa_plus"]["identifiable"]
    assert summary(PROTO)["protocol_sha"] == PROTO.sha and "analogue" in summary(PROTO)["evidence_levels"]


# ------------------------------------------------------------------------------------------------------ validation
def test_icc_and_reliability_gate():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=80)
    assert icc_2_1(np.c_[truth, truth]) == pytest.approx(1.0)
    noisy = np.c_[truth, truth + rng.normal(scale=2.0, size=80)]
    assert icc_2_1(noisy) < 0.4
    good = g1_reliability(pd.Series(truth), pd.Series(truth + rng.normal(scale=0.3, size=80)), name="D", n_boot=100)
    assert good.passed is True and good.ci is not None
    assert g1_reliability(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0]), name="x").passed is None


def test_descriptive_effect_sizes_and_multiple_testing():
    rng = np.random.default_rng(1)
    a, b = rng.normal(1.0, 1, 200), rng.normal(0, 1, 200)
    assert hedges_g(a, b) == pytest.approx(1.0, abs=0.25)
    z = pd.DataFrame({"D": np.r_[a, b]})
    g2 = g2_descriptive(z, pd.Series([True] * 200 + [False] * 200), n_boot=100)
    assert g2.loc["D", "ci_low"] > 0.5
    q = bh_fdr(np.array([0.001, 0.02, 0.04, 0.5]))
    assert (q >= np.array([0.001, 0.02, 0.04, 0.5])).all() and q[0] < q[-1] <= 1


def test_assignment_stability_gate_on_a_strong_simulated_signal():
    sim = simulate_profile_cohort(
        PROTO,
        n_patients=300,
        n_controls=120,
        sites=("A",),
        effect_sd=1.8,
        noise_sd=0.5,
        site_shift_sd=0.0,
        site_scale_sd=0.0,
        measured=("D", "S", "A"),
        seed=4,
    )
    values, site, ctrl = sim[["D", "S", "A"]], sim["site"], sim["group"] == "control"

    def z_fn(v, s, c):
        return z_by_site(v, s, c, min_controls=20)[0]

    def assign_fn(z):
        return assign_cohort(z, PROTO)["biotype"]

    res = g3_stability(values, site, ctrl, assign_fn, z_fn, n_boot=15, seed=1)
    assert res.value is not None and res.value > 0.8 and res.passed is True


def test_cross_dataset_clinical_and_agreement_helpers():
    a = pd.DataFrame({"D": [1.0], "S": [0.8], "A": [0.9]}, index=["dc_sc_ac_plus"])
    b = pd.DataFrame({"D": [0.7], "S": [-0.2], "A": [0.6]}, index=["dc_sc_ac_plus"])
    g4 = g4_cross_dataset(a, b, {"dc_sc_ac_plus": PROTO.biotypes["dc_sc_ac_plus"].defining})
    assert g4.loc["dc_sc_ac_plus", "same_sign"] == 2 and bool(g4.loc["dc_sc_ac_plus", "passed"])
    rng = np.random.default_rng(2)
    bio = pd.Series(["x"] * 30 + ["y"] * 30)
    meas = pd.DataFrame({"phq": np.r_[rng.normal(10, 2, 30), rng.normal(5, 2, 30)]})
    g5 = g5_clinical(bio, meas)
    assert g5["q"].max() < 0.01 and set(g5["biotype"]) == {"x", "y"}
    s = pd.Series(["a", "a", "b", None])
    assert agreement(s, s)["ari"] == pytest.approx(1.0)


def test_profile_simulator_follows_the_paper_proportions():
    sim = simulate_profile_cohort(PROTO, n_patients=3000, n_controls=100, seed=7)
    share = sim.loc[sim["group"] == "patient", "true_biotype"].value_counts(normalize=True)
    assert share["ca_plus"] == pytest.approx(258 / 801, abs=0.03) and share["ntcc_ca_minus"] == pytest.approx(15 / 801, abs=0.01)


# ---------------------------------------------------------------------------------------------------- cohort runner
def test_cohort_analysis_harmonises_sites_standardises_and_assigns():
    from qeeg_pipeline.circuits.cohort import analyse_scores, render_report

    sim = simulate_profile_cohort(
        PROTO,
        n_patients=360,
        n_controls=120,
        sites=("A", "B"),
        effect_sd=1.5,
        noise_sd=0.6,
        site_shift_sd=1.0,
        site_scale_sd=0.2,
        measured=("D", "S", "A"),
        seed=11,
    )
    rng = np.random.default_rng(0)
    table = pd.DataFrame({f"{c}|{b}": sim[c] + rng.normal(0, 0.1, len(sim)) for c in ("D", "S", "A") for b in PROTO.bands}, index=sim.index)
    meta = pd.DataFrame({"site": sim["site"], "is_control": sim["group"] == "control"}, index=sim.index)
    res = analyse_scores(table, meta, PROTO, n_boot=50)
    assert res["site_variance_fraction"]["after"] < res["site_variance_fraction"]["before"] and "ComBat applied" in res["harmonisation"]
    assert set(res["circuit_z"].columns) == {"D", "S", "A"} and (res["norms"]["reference"] == "healthy_controls").all()
    assert res["assignments"]["biotype"].notna().sum() > 20 and "g2_descriptive" in res
    text = render_report(res)
    assert "Reference used for each site" in text and PROTO.sha in text


def test_cohort_analysis_flags_a_site_without_controls_and_refuses_missing_scores():
    from qeeg_pipeline.circuits.cohort import analyse_scores

    rng = np.random.default_rng(1)
    table = pd.DataFrame(rng.normal(size=(60, 3)), columns=["D|alpha", "S|alpha", "A|alpha"], index=[f"r{i}" for i in range(60)])
    meta = pd.DataFrame({"site": ["ICMR"] * 60, "is_control": [False] * 60}, index=table.index)
    res = analyse_scores(table, meta, PROTO, n_boot=10)
    assert res["norms"].loc[0, "reference"] == "within_site_all_participants" and "single site" in res["harmonisation"]
    table.iloc[3, 1] = np.nan
    with pytest.raises(ValueError):
        analyse_scores(table, meta, PROTO)
