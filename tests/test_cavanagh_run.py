"""The Cavanagh runner's condition spans and group selection, on made-up tables."""

import sys

import pandas as pd

from qeeg_pipeline.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import biotype_cavanagh_run as C  # noqa: E402


def test_condition_spans_split_at_gaps_and_ignore_the_other_condition():
    closed = [float(t) for t in range(0, 61, 2)] + [float(t) for t in range(120, 181, 2)]
    events = pd.DataFrame({"onset": closed + [70.0, 90.0], "value": [1] * len(closed) + [2, 2]})
    assert C.spans(events, C.CODES["EC"]) == [(0.0, 60.0), (120.0, 180.0)]
    assert C.spans(events, C.CODES["EO"]) == []


def test_only_clear_low_and_high_scorers_are_kept(tmp_path):
    pd.DataFrame({"participant_id": ["sub-1", "sub-2", "sub-3"], "BDI": [2, 9, 20], "STAI": [30, 40, 50]}).to_csv(
        tmp_path / "participants.tsv", sep="\t", index=False)
    assert list(C.participants(tmp_path).index) == ["sub-1", "sub-3"]
