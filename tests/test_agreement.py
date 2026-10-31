"""WU-51: agreement statistics for the rater benchmark, checked against hand calculations and properties."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from qeeg_pipeline.evaluation.agreement import cohens_kappa, fleiss_kappa, interpret_kappa, rater_summary


def test_fleiss_hand_calculation() -> None:
    """3 items x 2 raters: (a,a), (b,b), (a,b). P_i = 1, 1, 0 -> P = 2/3; p_a = p_b = 1/2 -> Pe = 1/2;
    kappa = (2/3 - 1/2) / (1 - 1/2) = 1/3."""
    r = pd.DataFrame({"r1": ["a", "b", "a"], "r2": ["a", "b", "b"]})
    assert fleiss_kappa(r, ["a", "b"]) == pytest.approx(1 / 3)


def test_cohen_hand_calculation() -> None:
    """Agreement 3/4; marginals: rater A a,a,b,b; rater B a,b,b,b -> pe = 0.5*0.25 + 0.5*0.75 = 0.5;
    kappa = (0.75 - 0.5) / 0.5 = 0.5."""
    assert cohens_kappa(["a", "a", "b", "b"], ["a", "b", "b", "b"]) == pytest.approx(0.5)


def test_perfect_and_degenerate_agreement() -> None:
    assert cohens_kappa(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert cohens_kappa(["a", "a"], ["a", "a"]) == 1.0
    assert fleiss_kappa(pd.DataFrame({"r1": ["a", "b"], "r2": ["a", "b"], "r3": ["a", "b"]}), ["a", "b"]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="every item"):
        fleiss_kappa(pd.DataFrame({"r1": ["a", None], "r2": ["a", "b"]}), ["a", "b"])
    assert interpret_kappa(0.5) == "moderate" and interpret_kappa(-0.1) == "poor" and interpret_kappa(0.9) == "almost perfect"


@settings(max_examples=30, deadline=None)
@given(st.integers(min_value=5, max_value=30), st.integers(min_value=3, max_value=6), st.integers(0, 10_000))
def test_fleiss_is_at_most_one_and_invariant_to_rater_order(n_items: int, n_raters: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    cats = ["a", "b", "c"]
    r = pd.DataFrame({f"r{i}": rng.choice(cats, n_items) for i in range(n_raters)})
    k = fleiss_kappa(r, cats)
    assert k <= 1.0 + 1e-12
    assert fleiss_kappa(r[r.columns[::-1]], cats) == pytest.approx(k)


def test_rater_summary_against_automated_and_reference() -> None:
    key = pd.DataFrame({"item_id": ["i1", "i2", "i3", "i4"], "automated_class": ["a", "b", "a", "b"],
                        "reference_class": ["a", "b", "b", "b"]})
    sheets = pd.DataFrame({"item_id": ["i1", "i2", "i3", "i4"] * 2, "rater_id": ["R1"] * 4 + ["R2"] * 4,
                           "chosen_class": ["a", "b", "a", "b", "a", "b", "b", "b"], "seconds": [60, 90, 30, 120, 50, 50, 50, 50]})
    s = rater_summary(sheets, key, ["a", "b"])
    assert s["per_rater"]["R1"]["agreement_with_automated"] == 1.0 and s["per_rater"]["R1"]["median_seconds_per_item"] == 75.0
    assert s["per_rater"]["R2"]["accuracy_vs_reference"] == 1.0 and s["inter_rater"]["statistic"] == "cohen"
    assert s["automated_accuracy_vs_reference"] == 0.75 and s["inter_rater"]["n_items_rated_by_all"] == 4
