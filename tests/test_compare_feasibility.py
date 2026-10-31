"""WU-49: paired comparisons (exact McNemar, paired bootstrap), per-class AUC, the multi-seed shuffle check and
the feasibility endpoints computed from the files a cohort run writes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from qeeg_pipeline.evaluation.compare import (
    compare_pair,
    mcnemar_exact,
    paired_bootstrap_diff,
    per_class_auc,
    shuffle_summary,
)
from qeeg_pipeline.evaluation.feasibility import feasibility_markdown, feasibility_summary


def test_mcnemar_counts_and_p_value() -> None:
    y = np.array([0] * 20)
    a = np.array([0] * 18 + [1] * 2)          # A right on 18
    b = np.array([1] * 10 + [0] * 10)          # B right on 10
    r = mcnemar_exact(y, a, b)
    assert r["a_correct_b_wrong"] == 10 and r["a_wrong_b_correct"] == 2 and r["discordant"] == 12
    assert r["p_value"] == pytest.approx(2 * (1 + 12 + 66) / 4096)   # exact binomial: 2 x P(X <= 2), X ~ Bin(12, 1/2)
    same = mcnemar_exact(y, a, a)
    assert same["discordant"] == 0 and same["p_value"] == 1.0


def test_paired_bootstrap_sign_and_ci() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 60)
    good = np.eye(3)[y] * 0.8 + 0.1 / 3
    bad = np.full((60, 3), 1 / 3) + rng.normal(0, 0.01, (60, 3))
    r = paired_bootstrap_diff(y, good, bad, n_boot=300, seed=1)
    assert r["diff_macro_f1"] > 0.5 and r["ci_low"] > 0 and r["p_value"] < 0.05
    out = compare_pair("good", "bad", y, good, bad, where="test", seed=1)
    assert out["mcnemar"]["a_correct_b_wrong"] > out["mcnemar"]["a_wrong_b_correct"] and "not shown" in out["caveat"]


@settings(max_examples=30, deadline=None)
@given(st.integers(min_value=5, max_value=40), st.integers(0, 1000))
def test_mcnemar_is_symmetric_and_bounded(n: int, seed: int) -> None:
    """Property: swapping the models swaps the discordant counts and leaves p unchanged; p is in (0, 1]."""
    rng = np.random.default_rng(seed)
    y, a, b = rng.integers(0, 3, n), rng.integers(0, 3, n), rng.integers(0, 3, n)
    r1, r2 = mcnemar_exact(y, a, b), mcnemar_exact(y, b, a)
    assert r1["a_correct_b_wrong"] == r2["a_wrong_b_correct"] and r1["p_value"] == pytest.approx(r2["p_value"])
    assert 0 < r1["p_value"] <= 1


def test_per_class_auc_and_absent_class() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([[0.9, 0.1, 0.0], [0.8, 0.2, 0.0], [0.2, 0.8, 0.0], [0.3, 0.7, 0.0]])
    auc = per_class_auc(y, p, ["a", "b", "c"])
    assert auc["a"] == 1.0 and auc["b"] == 1.0 and auc["c"] is None


def test_shuffle_summary_flags_leakage() -> None:
    ok = shuffle_summary([0.15, 0.2, 0.18, 0.12], chance=0.167)
    assert not ok["leakage_suspected"] and ok["n_seeds"] == 4
    leak = shuffle_summary([0.6, 0.62, 0.61], chance=0.167)
    assert leak["leakage_suspected"]


def test_feasibility_summary_from_cohort_files(tmp_path: Path) -> None:
    meta, proc = tmp_path / "meta", tmp_path / "proc"
    meta.mkdir()
    (proc / "features").mkdir(parents=True)
    pd.DataFrame({"subject_id": ["s1", "s2", "s3"], "group": ["a", "b", "a"]}).to_csv(meta / "subjects.csv", index=False)
    pd.DataFrame({"path": ["bad.edf"], "reason": ["could not be read"]}).to_csv(meta / "rejected.csv", index=False)
    for sid, status in (("s1", "ok"), ("s2", "ok"), ("s3", "rejected")):
        (proc / f"{sid}_qc.json").write_text(json.dumps({
            "subject_id": sid, "status": status, "reject_stage": None if status == "ok" else "epoching",
            "reject_reason": None if status == "ok" else "too few clean epochs", "epochs_total": 50, "epochs_dropped": 5,
            "ica_removed": [0], "channels_interpolated": {"T3": ["flat"]} if sid == "s1" else {},
            "timing_s": {"ica": 10.0 if sid == "s1" else 20.0, "filter": 1.0}}), encoding="utf-8")
    pd.DataFrame({"subject_id": ["s1", "s2"], "status": ["ok", "ok"]}).to_csv(proc / "features" / "features_index.csv", index=False)
    f = feasibility_summary(meta, proc, synthetic=True, inference_timings=[{"total": 3.0}, {"total": 5.0}])
    assert f["recordings"] == {"total": 4, "passed_validation": 3, "passed_preprocessing": 2, "features_extracted": 2}
    assert f["completion_rate"] == 0.5 and f["qc_exclusion_rate"] == 0.5
    assert f["excluded"]["at_preprocessing"][0]["stage"] == "epoching" and f["excluded"]["at_validation"][0]["path"] == "bad.edf"
    assert f["artifacts"]["epoch_rejection_rate"] == pytest.approx(0.1) and f["artifacts"]["recordings_with_interpolation"] == 1
    assert f["median_stage_seconds"]["preprocess.ica"] == 15.0 and f["median_stage_seconds"]["inference.total"] == 4.0
    md = feasibility_markdown(f, {"model": "fusion", "macro_f1": 0.5, "ci_low": 0.3, "ci_high": 0.7, "chance": 0.17, "n": 12})
    assert md.startswith("# SYNTHETIC - Feasibility endpoints") and "50.0 %" in md


def test_feasibility_with_no_rejections_and_an_empty_rejected_file(tmp_path: Path) -> None:
    """Regression: build_subjects_table writes a column-less rejected.csv when nothing is rejected."""
    meta, proc = tmp_path / "meta", tmp_path / "proc"
    meta.mkdir()
    proc.mkdir()
    pd.DataFrame({"subject_id": ["s1"]}).to_csv(meta / "subjects.csv", index=False)
    pd.DataFrame().to_csv(meta / "rejected.csv", index=False)
    f = feasibility_summary(meta, proc, synthetic=True)
    assert f["recordings"]["total"] == 1 and f["excluded"]["at_validation"] == []
