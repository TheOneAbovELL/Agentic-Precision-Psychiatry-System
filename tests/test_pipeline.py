"""WU-11: the orchestrator runs end to end on all three montages, is deterministic, writes complete
QC records, and reports (never hides) rejected recordings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.synthetic import generate_cohort
from qeeg_pipeline.data.loader import build_subjects_table
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.paths import REPO_ROOT
from qeeg_pipeline.preprocessing.pipeline import load_processed, preprocess_cohort, preprocess_recording

MONTAGES = ["test8", "std19_1020", "std32_1010"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="synthetic_dev")


@pytest.fixture(scope="module")
def cohorts(cfg, tmp_path_factory) -> dict[str, Path]:
    """Two short subjects per montage, generated once for the module."""
    out = {}
    for mname in MONTAGES:
        d = tmp_path_factory.mktemp(mname)
        syn = cfg.synthetic.model_copy(update={"subjects_per_archetype": 1, "archetypes": cfg.synthetic.archetypes[:2]})
        generate_cohort(syn, load_montage(mname), d, duration_s=40.0)
        build_subjects_table(d, load_montage(mname), cfg.data, subjects_csv=d / "subjects.csv")
        out[mname] = d
    return out


@pytest.mark.parametrize("mname", MONTAGES)
def test_end_to_end_single_recording(cfg, cohorts, mname: str, tmp_path: Path) -> None:
    d = cohorts[mname]
    m = load_montage(mname)
    meta = pd.read_csv(d / "metadata.csv")
    qc = preprocess_recording(d / meta["path"][0], cfg, m, out_dir=tmp_path, subject_id="sub-001")
    assert qc.status == "ok", (qc.reject_stage, qc.reject_reason)
    assert qc.sfreq_out == cfg.preprocess.target_fs and qc.reference == "average"
    assert qc.epochs_total == 20 and qc.epochs_kept >= cfg.preprocess.min_clean_epochs_per_subject
    assert qc.ica_n_components and qc.ica_n_components <= m.n_channels - 1
    assert len(qc.ica_decisions) == qc.ica_n_components
    assert {"load_validate", "filter", "bad_channels", "reference", "ica", "epoching"} <= set(qc.timing_s)
    assert [s["step"] for s in qc.steps] == ["filter_and_resample", "bad_channels", "rereference", "ica", "epoching"]
    epochs, info = load_processed(qc.output_path)
    assert epochs.shape == (qc.epochs_kept, m.n_channels, int(2.0 * cfg.preprocess.target_fs))
    assert info["channels"] == list(m.channels) and info["channel_hash"] == m.channel_hash
    assert info["config_hash"] == cfg.hash and info["montage"] == mname
    assert np.isfinite(epochs).all() and 1 < np.median(epochs.std(axis=(0, 2))) < 100
    qc_json = json.loads((tmp_path / "sub-001_qc.json").read_text(encoding="utf-8"))
    assert qc_json["status"] == "ok" and len(qc_json["psd_before"]["freqs_hz"]) == len(qc_json["psd_after"]["psd_uv2_hz"])


def test_deterministic(cfg, cohorts, tmp_path: Path) -> None:
    d = cohorts["test8"]
    meta = pd.read_csv(d / "metadata.csv")
    a = preprocess_recording(d / meta["path"][0], cfg, load_montage("test8"), out_dir=tmp_path / "a")
    b = preprocess_recording(d / meta["path"][0], cfg, load_montage("test8"), out_dir=tmp_path / "b")
    ea, _ = load_processed(a.output_path)
    eb, _ = load_processed(b.output_path)
    assert np.array_equal(ea, eb) and a.ica_removed == b.ica_removed and a.epochs_kept == b.epochs_kept


def test_int16_round_trip_precision(cfg, cohorts, tmp_path: Path) -> None:
    from qeeg_pipeline.preprocessing.pipeline import save_processed
    m = load_montage("test8")
    x = np.random.default_rng(0).normal(0, 10, (3, m.n_channels, 100)).astype(np.float32)
    x[0, 0, 0] = 150.0
    p = save_processed(tmp_path / "x.npz", x, montage=m, sfreq=250.0, epoch_length_s=0.4, config_hash="h",
                       subject_id="s", kept_indices=[0, 1, 2], reference="average")
    y, meta = load_processed(p)
    assert np.abs(y - x).max() < 150.0 / 32767 + 1e-6 and meta["kept_indices"] == [0, 1, 2]


def test_rejections_are_recorded_not_hidden(cfg, cohorts, tmp_path: Path) -> None:
    d = cohorts["std19_1020"]
    m = load_montage("std19_1020")
    (d / "broken.edf").write_bytes(b"nonsense")
    qc = preprocess_recording(d / "broken.edf", cfg, m, out_dir=tmp_path)
    assert qc.status == "rejected" and qc.reject_stage == "load" and "could not be read" in qc.reject_reason
    assert (tmp_path / "broken_qc.json").exists()
    short_cfg = cfg.model_copy(update={"preprocess": cfg.preprocess.model_copy(update={"min_clean_epochs_per_subject": 1000})})
    meta = pd.read_csv(d / "metadata.csv")
    qc2 = preprocess_recording(d / meta["path"][0], cfg=short_cfg, montage=m, out_dir=tmp_path)
    assert qc2.status == "rejected" and qc2.reject_stage == "epoching" and "subject excluded" in qc2.reject_reason
    assert qc2.epochs_total is None and qc2.ica_n_components is not None  # got through ICA, failed at epoching
    (d / "broken.edf").unlink()


@pytest.mark.parametrize("mname", MONTAGES)
def test_cohort_runner_summary_complete(cfg, cohorts, mname: str, tmp_path: Path) -> None:
    d = cohorts[mname]
    summary = preprocess_cohort(d / "subjects.csv", d, cfg, load_montage(mname), tmp_path)
    assert len(summary) == 2 and (summary["status"] == "ok").all()
    ok_cols = [c for c in summary.columns if c not in ("reject_stage", "reject_reason", "interpolated", "ica_removed")]
    assert not summary[ok_cols].isna().any().any(), summary[ok_cols].isna().sum()
    totals = json.loads((tmp_path / "qc_summary.json").read_text(encoding="utf-8"))
    assert totals["n_ok"] == 2 and totals["n_rejected"] == 0 and totals["montage"] == mname
    assert (tmp_path / "qc_summary.csv").exists() and len(list(tmp_path.glob("*.npz"))) == 2


def test_no_hard_coded_channel_count_in_preprocessing() -> None:
    import re
    bad = []
    for p in (REPO_ROOT / "src/qeeg_pipeline/preprocessing").glob("*.py"):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"(?<![\w.])(19|32)(?![\w.])", line.split("#")[0]):
                bad.append(f"{p.name}:{i}")
    assert not bad, bad
