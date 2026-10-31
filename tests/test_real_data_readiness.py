"""docs/REAL_DATA_READINESS.md: a recording in the shape a hospital export is expected to have goes through the
real-data profile without code changes.

The fixture imitates an anonymised clinical EDF+ export (assumptions, not a specification from AIIMS Patna):
512 Hz, the protocol's 32 electrodes under vendor labels ("EEG T7-REF", modern 10-10 names T7/T8/P7/P8) in a
non-montage order, extra non-EEG channels (ECG, ear references A1/A2), an anonymised patient field and a
file name that carries a person's name. The signal itself is synthetic.
"""
from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.cortical import node_space
from qeeg_pipeline.data.loader import load_recording, validate_recording
from qeeg_pipeline.data.synthetic import generate_subject, reference_archetype, subject_seed
from qeeg_pipeline.features.assembly import extract_subject_features
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.pipeline import preprocess_recording

FS_EXPORT = 512.0          # AIIMS protocol sampling rate (read from the file by the pipeline, never assumed)
DURATION_S = 100.0


def _hospital_style_edf(tmp_path: Path) -> tuple[Path, list[str]]:
    cfg = load_config(profile="synthetic_protocol32")
    m = load_montage("std32_1010")
    data, _ = generate_subject(cfg.synthetic, m, reference_archetype(cfg.synthetic), subject_seed(7, 0, 0),
                               fs=FS_EXPORT, duration_s=DURATION_S)
    modern = [m.position_names.get(c, c) for c in m.channels]                  # T3 -> T7 ... as a vendor writes them
    labels = [f"EEG {c}-REF" for c in modern]
    order = np.random.default_rng(0).permutation(len(labels))                  # not the montage order
    rng = np.random.default_rng(1)
    extra = {"ECG": rng.normal(0, 200, data.shape[1]), "A1": rng.normal(0, 5, data.shape[1]),
             "A2": rng.normal(0, 5, data.shape[1])}
    names = [labels[i] for i in order] + list(extra)
    values = np.vstack([data[order] * 1e-6] + [v[None] * 1e-6 for v in extra.values()])
    types = ["eeg"] * len(order) + ["ecg", "eeg", "eeg"]
    raw = mne.io.RawArray(values, mne.create_info(names, FS_EXPORT, types), verbose="ERROR")
    raw.info["subject_info"] = {"his_id": "X"}                                 # EDF+ anonymised patient field
    path = tmp_path / "Ramesh Kumar 1980-05-01 resting.edf"                     # a name in the file name
    raw.export(path, fmt="edf", overwrite=True, verbose="ERROR")
    return path, names


@pytest.mark.slow
def test_anonymised_hospital_export_runs_through_the_real_data_profile(tmp_path: Path) -> None:
    pytest.importorskip("edfio")
    path, names = _hospital_style_edf(tmp_path)
    cfg = load_config(profile="protocol_32ch")
    m = load_montage(cfg.data.montage)

    raw, info = load_recording(path)
    assert info.sfreq == FS_EXPORT                                             # read from the file
    res = validate_recording(raw, info, m, cfg.data)
    assert res.ok, res.reasons
    assert res.mapping is not None and sorted(res.mapping.mapping.values()) == sorted(m.channels) and not res.mapping.missing
    assert {"ECG", "A1", "A2"} <= set(res.dropped_aux)                         # non-EEG channels dropped, logged

    qc = preprocess_recording(path, cfg, m, out_dir=tmp_path / "proc", subject_id="P0001")
    assert qc.status == "ok", (qc.reject_stage, qc.reject_reason)
    assert qc.synthetic is False                                               # no generator mark in this header
    assert qc.sfreq_in == FS_EXPORT and qc.sfreq_out == cfg.preprocess.target_fs
    assert qc.epochs_kept >= cfg.preprocess.min_clean_epochs_per_subject
    assert qc.subject_id == "P0001"
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "proc").glob("*_qc.json")]
    assert recs and all(r.pop("path").endswith(path.name) for r in recs)      # the source path is recorded once ...
    assert "Ramesh" not in json.dumps(recs)                                     # ... and nowhere else

    sf = extract_subject_features(next((tmp_path / "proc").glob("P0001*.npz")), cfg, m)
    space = node_space(m, cfg.features)                                         # the protocol's cortical regions
    assert sf.node_definition == "cortical" and sf.node.shape[1] == space.n_channels and sf.n_epochs == qc.epochs_kept
    assert sf.load_epochs().shape[1] == m.n_channels
