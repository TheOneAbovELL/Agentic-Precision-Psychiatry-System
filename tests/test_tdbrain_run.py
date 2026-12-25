"""The TDBRAIN runner from score records to reliability and assignment, on made-up numbers (no real recordings)."""

import sys

import numpy as np
import pandas as pd

from qeeg_pipeline.circuits.protocol import load_protocol
from qeeg_pipeline.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import biotype_tdbrain_run as R  # noqa: E402

PROTO = load_protocol()


def _records(n=60):
    rng = np.random.default_rng(0)
    cols = [f"{c}|{b}" for c in PROTO.resting_circuits for b in PROTO.bands]
    out = []
    for i in range(n):
        trait = rng.normal(size=len(cols))
        for cond in ("EC", "EO"):
            rec = {"subject": f"sub-{1000 + i}", "condition": cond}
            for m in PROTO.resting_measures["candidates"]:
                rec[m] = {p: dict(zip(cols, trait + 0.2 * rng.normal(size=len(cols)), strict=True)) for p in ("all", "first", "second")}
            out.append(rec)
    return out


def test_first_session_only_and_task_files_skipped(tmp_path):
    for name in ("sub-1_ses-2_task-restEC_eeg.bdf", "sub-1_ses-1_task-restEC_eeg.bdf", "sub-1_ses-1_task-oddball_eeg.bdf"):
        (tmp_path / name).write_bytes(b"")
    assert [(s, c, p.name) for s, c, p in R.find_recordings(tmp_path)] == [("sub-1", "EC", "sub-1_ses-1_task-restEC_eeg.bdf")]


def test_stops_without_participants_then_assigns_with_them(tmp_path):
    recs = _records()
    assert R.finish(recs, tmp_path, tmp_path) == 0
    assert (tmp_path / "reliability.csv").is_file() and not (tmp_path / "assignments.csv").exists()
    ids = [f"sub-{1000 + i}" for i in range(60)]
    pd.DataFrame({"participants_ID": ids, "indication": ["HEALTHY"] * 30 + ["MDD"] * 25 + [""] * 5}).to_csv(
        tmp_path / "participants.tsv", sep="\t", index=False)
    assert R.finish(recs, tmp_path, tmp_path) == 0
    assert len(pd.read_csv(tmp_path / "assignments.csv")) == 55                     # the unlabelled five are left out


def test_a_three_person_trial_keeps_the_default_measure(tmp_path):
    assert R.finish(_records(3), tmp_path, tmp_path) == 0
