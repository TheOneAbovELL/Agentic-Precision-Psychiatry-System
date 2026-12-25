"""Task circuits for the six-biotype work (protocol 1.2.0): Go/NoGo and passive emotional-face viewing."""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd
import pytest

from qeeg_pipeline.circuits import assign_person, load_protocol
from qeeg_pipeline.circuits.assign import assign_cohort
from qeeg_pipeline.circuits.harmonize import z_by_site
from qeeg_pipeline.circuits.pipeline import composite_circuit_scores
from qeeg_pipeline.circuits.protocol import Protocol
from qeeg_pipeline.circuits.scores import ScoreError
from qeeg_pipeline.circuits.simulate import simulate_profile_cohort
from qeeg_pipeline.circuits.task_circuits import (
    condition_onsets,
    correct_onsets,
    task_circuit_values,
    task_columns,
)
from qeeg_pipeline.circuits.task_pipeline import MIN_TRIALS

V10 = load_protocol()
FS = 250.0
NEEDED = {"D", "S", "A", "NS", "NT", "P", "C"}  # every circuit that defines at least one of the six biotypes


def v12():
    return load_protocol("configs/biotype_protocol_1.2.yaml")


def test_protocol_1_2_measures_every_defining_circuit_and_changes_only_the_assignment_method():
    p = v12()
    assert V10.sha == "04e5457a27475ae9"  # the locked 1.0.0 file is untouched
    assert p.protocol_version == "1.2.0" and p.sha != V10.sha
    assert {c for b in p.biotypes.values() for c in b.defining} == NEEDED
    assert all(p.circuits[c].evidence != "unmeasurable" for c in NEEDED)
    assert p.circuits["NTN"].evidence == "unmeasurable"  # masked faces define no biotype
    assert p.circuits["C"].exploratory_proxy is None  # resting frontal theta can never stand in for Go/NoGo
    assert p.biotypes == V10.biotypes and p.gates == V10.gates
    changed = {k for k in set(p.assignment) | set(V10.assignment) if p.assignment.get(k) != V10.assignment.get(k)}
    assert changed == {"method", "gate_false_positive", "design_note"}
    assert p.assignment["method"] == "healthy_gate" and V10.assignment["method"] == "posterior"
    assert all(p.circuits[c] == V10.circuits[c] for c in ("D", "S", "A", "NTN"))


# ------------------------------------------------------------------------------------------------------ event marks
def _raw_with_marks(marks: list[tuple[float, str]]):
    raw = mne.io.RawArray(np.zeros((1, 100 * 100)), mne.create_info(["Cz"], 100.0, "eeg"), verbose="ERROR")
    raw.set_annotations(mne.Annotations([t for t, _ in marks], 0.0, [d for _, d in marks]))
    return raw


def test_condition_onsets_reads_the_named_marks_of_every_condition():
    raw = _raw_with_marks([(1.0, "GO"), (3.0, "nogo"), (5.0, "go"), (6.0, "boundary")])
    assert condition_onsets(raw, {"go": "go", "nogo": "NoGo"}) == {"go": [1.0, 5.0], "nogo": [3.0]}
    assert condition_onsets(raw, {"go": ["go", "nogo"]}) == {"go": [1.0, 3.0, 5.0]}


def test_only_correct_trials_are_kept_when_responses_are_marked():
    onsets = {"go": [1.0, 5.0, 9.0], "nogo": [3.0, 7.0]}
    kept = correct_onsets(onsets, [1.4, 7.5, 9.05])  # 9.05 is too early to be an answer to the stimulus at 9.0
    assert kept == {"go": [1.0], "nogo": [3.0]}
    assert correct_onsets(onsets, []) == onsets  # no response marks: every trial is used


# ------------------------------------------------------------------------------------------------------ scores
LABELS = [
    f"{name}-{side}"
    for name in ("insula", "rostralanteriorcingulate", "medialorbitofrontal", "caudalanteriorcingulate", "rostralmiddlefrontal",
                 "caudalmiddlefrontal")
    for side in ("lh", "rh")
]
DLPFC_DACC = ("rostralmiddlefrontal", "caudalmiddlefrontal", "caudalanteriorcingulate")


def _trials(n, seed, *, burst=(), at=(0.2, 0.5), amp=3.0):
    """Noise trials with the stimulus at 0.2 s; a 6 Hz burst ``at`` seconds after it in the named regions."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(LABELS), int(1.4 * FS)))
    lo, hi = int((0.2 + at[0]) * FS), int((0.2 + at[1]) * FS)
    for i, label in enumerate(LABELS):
        if label.rsplit("-", 1)[0] in burst:
            x[:, i, lo:hi] += amp * np.sin(2 * np.pi * 6 * np.arange(hi - lo) / FS)
    return x


def test_cognitive_control_rises_with_a_theta_response_on_nogo_trials_only():
    trials = {"go": _trials(60, 1), "nogo": _trials(40, 2, burst=DLPFC_DACC)}
    values = task_circuit_values(trials, FS, LABELS, v12(), "gonogo")
    assert set(values) == {"C"} and values["C"] > 0.3
    same = {"go": _trials(60, 1, burst=DLPFC_DACC), "nogo": _trials(40, 2, burst=DLPFC_DACC)}
    assert abs(task_circuit_values(same, FS, LABELS, v12(), "gonogo")["C"]) < 0.1  # a response to both cancels


def test_face_scores_are_the_emotion_minus_neutral():
    late = (0.3, 0.7)
    trials = {
        "sad": _trials(40, 1, burst=("insula", "rostralanteriorcingulate"), at=late),
        "happy": _trials(40, 2, burst=("medialorbitofrontal",), at=late),
        "fear": _trials(40, 3),
        "neutral": _trials(40, 4),
    }
    v = task_circuit_values(trials, FS, LABELS, v12(), "faces")
    assert set(v) == {"NS", "NT", "P"} and v["NS"] > 0.3 and v["P"] > 0.3 and abs(v["NT"]) < 0.2


def test_threat_connectivity_compares_equal_numbers_of_trials():
    """wPLI is higher with fewer trials, so 30 fear against 300 neutral trials would look like a threat response."""
    values = [
        task_circuit_values({"fear": _trials(30, s), "neutral": _trials(300, 100 + s)}, FS, LABELS, v12(), "faces")["NT"]
        for s in range(40)
    ]
    # over 150 seeds: mean -0.01 with equal counts, +0.10 without (sd 0.08), so 40 seeds separate the two clearly
    assert abs(float(np.mean(values))) < 0.05


def test_a_circuit_with_too_few_trials_is_left_out():
    trials = {"sad": _trials(MIN_TRIALS - 1, 1), "happy": _trials(40, 2), "neutral": _trials(40, 3)}
    assert set(task_circuit_values(trials, FS, LABELS, v12(), "faces")) == {"P"}  # sad is one trial short, fear is missing
    with pytest.raises(ScoreError):
        task_circuit_values(trials, FS, LABELS[:2], v12(), "faces")  # a region the protocol needs is missing


def test_task_scores_join_the_resting_circuits_and_reach_the_assignment():
    p = v12()
    table = pd.DataFrame([{"A|theta": 0.1, "A|alpha": 0.0, "A|beta": -0.1, **task_columns({"C": 2.4, "NS": 0.1})}], index=["p1"])
    circuits = composite_circuit_scores(table, p)
    assert list(circuits.columns) == ["A", "NS", "C"] and circuits.loc["p1", "C"] == 2.4
    assert assign_person(circuits.loc["p1"].to_dict(), p).biotype == "ca_plus"


# ------------------------------------------------------------------------------------------ the healthy-gate rule
CIRCUITS = ["D", "S", "A", "NS", "NT", "P", "C"]


def _z(**values):
    return {**{c: 0.0 for c in CIRCUITS}, **values}


def test_a_biotype_needs_its_defining_circuits_beyond_the_healthy_range():
    p = v12()
    ac = assign_person(_z(A=-2.5), p)
    assert (ac.biotype, ac.method, ac.identifiable) == ("ac_minus", "gate", True)
    assert assign_person(_z(C=1.5), p).biotype == "no_dysfunction"  # inside the healthy range
    assert assign_person(_z(C=2.5), p).biotype == "ca_plus"


def test_nothing_supported_is_reported_as_no_dysfunction_detected_only_with_every_circuit():
    p = v12()
    none = assign_person(_z(), p)
    assert (none.biotype, none.method, none.identifiable) == ("no_dysfunction", "no_biotype_supported", False)
    assert "not evidence" in none.flags[0]
    resting = assign_person({"D": 0.0, "S": 0.0, "A": 0.0}, p)
    assert (resting.biotype, resting.method) == (None, "unresolved")
    assert assign_person(_z(), V10).method == "unresolved"  # the locked resting protocol is unchanged


def test_the_gate_uses_the_spread_of_the_healthy_controls():
    """Correlated circuits make their average vary more than independent ones would, so the cut-off has to move out."""
    rng = np.random.default_rng(0)
    cov = np.full((3, 3), 0.8) + 0.2 * np.eye(3)
    people = pd.DataFrame(rng.multivariate_normal(np.zeros(3), cov, 400), columns=["D", "S", "A"])
    people.index = [f"c{i}" for i in range(len(people))]
    people.loc["patient"] = [1.4, 1.4, 1.4]
    control = pd.Series(people.index != "patient", index=people.index)
    calibrated = assign_cohort(people, v12(), is_control=control)
    assumed = assign_cohort(people, v12())  # independence assumed when no controls are given
    assert assumed.loc["patient", "biotype"] == "dc_sc_ac_plus"
    assert pd.isna(calibrated.loc["patient", "biotype"])
    assert (calibrated.loc[control, "biotype"].notna().mean()) < 0.06


# -------------------------------------------------------------------------------------- all six on simulated data (G0)
def test_all_six_are_recovered_and_few_healthy_people_are_labelled():
    p = v12()
    sim = simulate_profile_cohort(p, n_patients=1500, n_controls=600, sites=("A",), effect_sd=2.0, noise_sd=0.5,
                                  site_shift_sd=0.0, site_scale_sd=0.0, seed=3)
    ctrl = sim["group"] == "control"
    z, _ = z_by_site(sim[CIRCUITS], sim["site"], ctrl, min_controls=20)
    got = assign_cohort(z, p, is_control=ctrl)["biotype"]
    for bid in p.biotypes:
        assert (got[sim["true_biotype"] == bid] == bid).mean() > 0.85, bid
    assert got[ctrl].isin([b for b, d in p.biotypes.items() if d.defining]).mean() < 0.15


def test_an_unknown_assignment_method_is_refused():
    raw = v12().model_dump()
    raw["assignment"]["method"] = "healthy_gat"
    with pytest.raises(ValueError, match="assignment method"):
        Protocol.model_validate(raw)
