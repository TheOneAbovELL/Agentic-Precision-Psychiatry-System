"""WU-06: loader reads what the file says; validator rejects corrupt fixtures with the right reason;
rejected files never reach the subjects table."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.config.schema import DataConfig
from qeeg_pipeline.data.loader import (
    LoadError,
    align_to_montage,
    build_subjects_table,
    load_recording,
    validate_recording,
)
from qeeg_pipeline.data.synthetic import generate_subject, to_raw, write_recording
from qeeg_pipeline.montage import load_montage

MONTAGES = ["test8", "std19_1020", "std32_1010"]


@pytest.fixture(scope="module")
def cfg() -> DataConfig:
    return load_config(profile="synthetic_dev").data   # min_duration 30 s, expected 250 Hz


@pytest.fixture(scope="module")
def syn():
    return load_config(profile="synthetic_dev").synthetic


def make_raw(syn, mname: str, seed: int = 1, duration: float = 35.0, quiet: bool = True) -> mne.io.RawArray:
    m = load_montage(mname)
    s = syn
    if quiet:
        s = syn.model_copy(update={"artifacts": syn.artifacts.model_copy(update={
            "blink_rate_per_min": 0.0, "muscle_rate_per_min": 0.0, "bad_channel_prob": 0.0, "line_noise_uv": 0.0})})
    data, _ = generate_subject(s, m, s.archetypes[0], seed, duration_s=duration)
    return to_raw(data, m, s.fs_hz, s.meas_date)


# ---- loading ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("mname", MONTAGES)
@pytest.mark.parametrize("fmt", ["edf", "fif"])
def test_load_reads_actual_header(syn, tmp_path: Path, mname: str, fmt: str) -> None:
    raw = make_raw(syn, mname, duration=5.0)
    p = write_recording(raw, tmp_path / "s", fmt)
    loaded, info = load_recording(p)
    m = load_montage(mname)
    assert info.ch_names == list(m.channels) and info.sfreq == syn.fs_hz
    assert abs(info.duration_s - 5.0) < 1.0 / syn.fs_hz + 1e-9
    assert loaded.get_data().shape == (m.n_channels, info.n_times)


def test_load_csv_with_sidecar(syn, tmp_path: Path) -> None:
    m = load_montage("test8")
    raw = make_raw(syn, "test8", duration=3.0)
    data_uv = raw.get_data() * 1e6
    pd.DataFrame(data_uv.T, columns=m.channels).to_csv(tmp_path / "s.csv", index=False)
    (tmp_path / "s.json").write_text(json.dumps({"sfreq": syn.fs_hz, "units": "uV"}), encoding="utf-8")
    loaded, info = load_recording(tmp_path / "s.csv")
    assert info.format == "csv" and info.ch_names == list(m.channels) and info.sfreq == syn.fs_hz
    assert np.allclose(loaded.get_data() * 1e6, data_uv, atol=1e-6)


def test_csv_without_sidecar_or_bad_sidecar(tmp_path: Path) -> None:
    pd.DataFrame({"Fp1": [0.0, 1.0]}).to_csv(tmp_path / "x.csv", index=False)
    with pytest.raises(LoadError, match="sidecar"):
        load_recording(tmp_path / "x.csv")
    (tmp_path / "x.json").write_text(json.dumps({"sfreq": 250}), encoding="utf-8")
    with pytest.raises(LoadError, match="units"):
        load_recording(tmp_path / "x.csv")


def test_unsupported_and_missing_files(tmp_path: Path) -> None:
    (tmp_path / "x.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(LoadError, match="unsupported"):
        load_recording(tmp_path / "x.txt")
    with pytest.raises(LoadError, match="not found"):
        load_recording(tmp_path / "nope.edf")
    (tmp_path / "junk.edf").write_bytes(b"not an edf file at all")
    with pytest.raises(LoadError, match="could not be read"):
        load_recording(tmp_path / "junk.edf")


# ---- validation: each corrupt fixture is rejected with the right reason ------------------------------
def _validate(raw: mne.io.BaseRaw, mname: str, cfg: DataConfig, tmp_path: Path, name: str = "f"):
    p = write_recording(raw, tmp_path / name, "fif")
    loaded, info = load_recording(p)
    return validate_recording(loaded, info, load_montage(mname), cfg)


@pytest.mark.parametrize("mname", MONTAGES)
def test_valid_recording_passes(syn, cfg, tmp_path: Path, mname: str) -> None:
    res = _validate(make_raw(syn, mname), mname, cfg, tmp_path)
    assert res.ok and res.reasons == [] and not res.reduced
    assert res.content_hash and len(res.content_hash) == 16


def test_missing_channel_rejected_with_name(syn, cfg, tmp_path: Path) -> None:
    raw = make_raw(syn, "std19_1020").drop_channels(["Cz"])
    res = _validate(raw, "std19_1020", cfg, tmp_path)
    assert not res.ok and any("missing 1 required channel" in r and "Cz" in r for r in res.reasons)


def test_missing_channel_allowed_is_added_as_bad(syn, cfg, tmp_path: Path) -> None:
    lenient = cfg.model_copy(update={"validation": cfg.validation.model_copy(update={"max_missing_channels": 1})})
    raw = make_raw(syn, "std19_1020").drop_channels(["Cz"])
    res = _validate(raw, "std19_1020", lenient, tmp_path)
    assert res.ok and any("Cz" in w for w in res.warnings)
    loaded, _ = load_recording(tmp_path / "f_raw.fif")
    aligned = align_to_montage(loaded, res, load_montage("std19_1020"))
    assert aligned.ch_names == list(load_montage("std19_1020").channels) and aligned.info["bads"] == ["Cz"]


def test_nan_block_rejected(syn, cfg, tmp_path: Path) -> None:
    raw = make_raw(syn, "std19_1020")
    raw._data[3, 1000:1500] = np.nan
    res = _validate(raw, "std19_1020", cfg, tmp_path)
    assert not res.ok and any("non-finite" in r and "F3" in r for r in res.reasons)


def test_wrong_rate_metadata_rejected(syn, cfg, tmp_path: Path) -> None:
    m = load_montage("test8")
    raw = make_raw(syn, "test8", duration=40.0)
    pd.DataFrame((raw.get_data() * 1e6).T, columns=m.channels).to_csv(tmp_path / "s.csv", index=False)
    (tmp_path / "s.json").write_text(json.dumps({"sfreq": 500.0, "units": "uV"}), encoding="utf-8")  # claims 500 Hz
    loaded, info = load_recording(tmp_path / "s.csv")
    assert info.sfreq == 500.0                               # the loader reports what the file says...
    res = validate_recording(loaded, info, m, cfg)           # ...and the validator rejects it
    assert not res.ok and any("sampling rate 500 Hz differs from expected 250 Hz" in r for r in res.reasons)


def test_too_short_rejected(syn, cfg, tmp_path: Path) -> None:
    res = _validate(make_raw(syn, "std19_1020", duration=10.0), "std19_1020", cfg, tmp_path)
    assert not res.ok and any("duration 10.0 s shorter than minimum 30 s" in r for r in res.reasons)


def test_flat_channels_fraction(syn, cfg, tmp_path: Path) -> None:
    raw = make_raw(syn, "std19_1020")
    raw._data[:5] = 0.0                                      # 5/19 = 26% flat > 20% -> reject
    res = _validate(raw, "std19_1020", cfg, tmp_path, "many")
    assert not res.ok and any("channels flat" in r for r in res.reasons)
    raw2 = make_raw(syn, "std19_1020")
    raw2._data[:2] = 0.0                                     # 2/19 = 10% -> warning only
    res2 = _validate(raw2, "std19_1020", cfg, tmp_path, "few")
    assert res2.ok and res2.flat_channels == ["Fp1", "Fp2"]


def test_implausible_amplitude_and_wrong_units(syn, cfg, tmp_path: Path) -> None:
    big = make_raw(syn, "std19_1020")
    big._data *= 1e3                                         # millivolts -> rejected
    res = _validate(big, "std19_1020", cfg, tmp_path, "big")
    assert not res.ok and any("implausible amplitude" in r for r in res.reasons)
    tiny = make_raw(syn, "std19_1020")
    tiny._data *= 1e-3                                       # looks like data already in µV read as V
    res2 = _validate(tiny, "std19_1020", cfg, tmp_path, "tiny")
    assert not res2.ok and any("signal too small" in r for r in res2.reasons)


def test_32_to_19_reduction_needs_explicit_permission(syn, cfg, tmp_path: Path) -> None:
    raw32 = make_raw(syn, "std32_1010")
    res = _validate(raw32, "std19_1020", cfg, tmp_path)
    assert not res.ok and any("extra EEG channel" in r and "allow_channel_reduction" in r for r in res.reasons)
    allow = cfg.model_copy(update={"validation": cfg.validation.model_copy(update={"allow_channel_reduction": True})})
    res2 = _validate(raw32, "std19_1020", allow, tmp_path)
    assert res2.ok and res2.reduced and any("reduced to montage" in w for w in res2.warnings)
    loaded, _ = load_recording(tmp_path / "f_raw.fif")
    aligned = align_to_montage(loaded, res2, load_montage("std19_1020"))
    assert aligned.ch_names == list(load_montage("std19_1020").channels)


def test_aux_channels_dropped_and_aliases_mapped(syn, cfg, tmp_path: Path) -> None:
    raw = make_raw(syn, "std19_1020")
    raw.rename_channels({"T3": "EEG T7-REF", "T6": "p8", "Fp1": "eeg fp1"})
    aux = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-5, (2, raw.n_times)),
                          mne.create_info(["ECG", "VEOG"], raw.info["sfreq"], "eeg"), verbose="ERROR")
    raw.add_channels([aux], force_update_info=True)
    res = _validate(raw, "std19_1020", cfg, tmp_path)
    assert res.ok and res.dropped_aux == ["ECG", "VEOG"] and not res.reduced
    loaded, _ = load_recording(tmp_path / "f_raw.fif")
    aligned = align_to_montage(loaded, res, load_montage("std19_1020"))
    assert aligned.ch_names == list(load_montage("std19_1020").channels)


# ---- subjects table ---------------------------------------------------------------------------------
def test_build_subjects_table_separates_valid_and_rejected(syn, cfg, tmp_path: Path) -> None:
    m = load_montage("test8")
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    rows = []
    for k in range(3):
        p = write_recording(make_raw(syn, "test8", seed=k), cohort / f"sub-{k:03d}", "edf")
        rows.append({"subject_id": f"sub-{k:03d}", "archetype": ["dc_sc_ac_plus", "ac_minus", "nsa_pa_plus"][k], "path": p.name})
    shutil.copy(cohort / "sub-000.edf", cohort / "sub-dup.edf")                       # duplicate content
    write_recording(make_raw(syn, "test8", duration=5.0), cohort / "sub-short", "edf")  # too short
    (cohort / "garbage.edf").write_bytes(b"xx")                                         # unreadable
    pd.DataFrame(rows).to_csv(cohort / "metadata.csv", index=False)

    subjects, rejected = build_subjects_table(cohort, m, cfg, subjects_csv=tmp_path / "subjects.csv",
                                              rejected_csv=tmp_path / "rejected.csv")
    assert list(subjects["subject_id"]) == ["sub-000", "sub-001", "sub-002"]
    assert list(subjects["group"]) == ["dc_sc_ac_plus", "ac_minus", "nsa_pa_plus"]
    assert (subjects["status"] == "valid").all() and (subjects["sfreq_found"] == syn.fs_hz).all()
    reasons = dict(zip(rejected["path"], rejected["reason"]))
    assert "duplicate content of sub-000.edf" in reasons["sub-dup.edf"]
    assert "shorter than minimum" in reasons["sub-short.edf"]
    assert "could not be read" in reasons["garbage.edf"]
    assert set(subjects["path"]).isdisjoint(set(rejected["path"]))   # a rejected file never reaches the table
    assert (tmp_path / "subjects.csv").exists() and (tmp_path / "rejected.csv").exists()


def test_second_file_for_one_subject_is_refused_unless_session_given(syn, cfg, tmp_path: Path) -> None:
    m = load_montage("test8")
    cohort = tmp_path / "c"
    cohort.mkdir()
    pa = write_recording(make_raw(syn, "test8", seed=1), cohort / "a", "edf")
    pb = write_recording(make_raw(syn, "test8", seed=2), cohort / "b", "edf")
    pd.DataFrame([{"subject_id": "sub-X", "path": pa.name}, {"subject_id": "sub-X", "path": pb.name}]
                 ).to_csv(cohort / "metadata.csv", index=False)
    subjects, rejected = build_subjects_table(cohort, m, cfg)
    assert list(subjects["subject_id"]) == ["sub-X"] and len(rejected) == 1
    assert "second recording for subject 'sub-X'" in rejected["reason"][0] and "session" in rejected["reason"][0]
    pd.DataFrame([{"subject_id": "sub-X", "session": "ses-1", "path": pa.name},
                  {"subject_id": "sub-X", "session": "ses-2", "path": pb.name}]).to_csv(cohort / "metadata.csv", index=False)
    subjects, rejected = build_subjects_table(cohort, m, cfg)
    assert len(subjects) == 2 and list(subjects["session"]) == ["ses-1", "ses-2"] and len(rejected) == 0


def test_blank_subject_id_falls_back_to_filename_not_nan(syn, cfg, tmp_path: Path, caplog) -> None:
    m = load_montage("test8")
    cohort = tmp_path / "c"
    cohort.mkdir()
    pa = write_recording(make_raw(syn, "test8", seed=1), cohort / "alpha", "edf")
    pb = write_recording(make_raw(syn, "test8", seed=2), cohort / "beta", "edf")
    pd.DataFrame([{"subject_id": None, "path": pa.name}, {"subject_id": None, "path": pb.name}]
                 ).to_csv(cohort / "metadata.csv", index=False)
    subjects, rejected = build_subjects_table(cohort, m, cfg)
    assert sorted(subjects["subject_id"]) == ["alpha", "beta"] and len(rejected) == 0


def test_synthetic_column_propagates(syn, cfg, tmp_path: Path) -> None:
    from qeeg_pipeline.data.synthetic import generate_cohort
    m = load_montage("test8")
    generate_cohort(syn, m, tmp_path, duration_s=35.0, subjects_per_archetype=1)
    subjects, _ = build_subjects_table(tmp_path, m, cfg)
    assert subjects["synthetic"].all() and len(subjects) == len(syn.archetypes)
    raw, _ = load_recording(tmp_path / subjects["path"][0])
    assert raw.info["subject_info"]["his_id"] == "SYNTHETIC"


def test_csv_in_volts_and_sidecar_mismatch(syn, tmp_path: Path) -> None:
    m = load_montage("test8")
    raw = make_raw(syn, "test8", duration=3.0)
    pd.DataFrame(raw.get_data().T, columns=m.channels).to_csv(tmp_path / "v.csv", index=False)   # volts
    (tmp_path / "v.json").write_text(json.dumps({"sfreq": syn.fs_hz, "units": "V"}), encoding="utf-8")
    loaded, _ = load_recording(tmp_path / "v.csv")
    assert np.allclose(loaded.get_data(), raw.get_data(), atol=1e-12)
    (tmp_path / "v.json").write_text(json.dumps({"sfreq": syn.fs_hz, "units": "V", "ch_names": ["A", "B"]}), encoding="utf-8")
    with pytest.raises(LoadError, match="sidecar lists 2 channels but CSV has 8"):
        load_recording(tmp_path / "v.csv")
