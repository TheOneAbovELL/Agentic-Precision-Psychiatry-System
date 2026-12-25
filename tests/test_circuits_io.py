"""Dataset readers, intake checks, operators and the task-trial path of the biotype protocol, tested on mock and synthetic files."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from qeeg_pipeline.circuits import load_protocol
from qeeg_pipeline.circuits.intake import TDBRAIN_EEG, check_modma, check_tdbrain, render_markdown
from qeeg_pipeline.circuits.readers import (
    ReaderError,
    cue_events,
    harmonise_tdbrain_participants,
    modma_group_from_name,
    parse_vhdr,
    read_modma_resting_mat,
)
from qeeg_pipeline.cortical import load_operator_file
from qeeg_pipeline.paths import REPO_ROOT

PROTO = load_protocol()


# ------------------------------------------------------------------------------------------------------ operators
@pytest.mark.parametrize("montage", ["tdbrain_26ch", "modma_128ch", "ds_icmr_31ch"])
def test_every_dataset_operator_contains_all_protocol_regions(montage):
    op = load_operator_file(REPO_ROOT / "configs" / "cortical" / f"{montage}__aparc__eLORETA.npz")
    assert op.n_labels == 68 and np.isfinite(op.matrix).all()
    need = {r for c in PROTO.circuits.values() for regions in c.nodes.values() for r in regions}
    assert need <= set(op.labels)
    assert op.meta["electrode_scalp_distance_mm"]["median"] < 10


# ------------------------------------------------------------------------------------------------------- MODMA
def _fake_modma_array(rows=129, seconds=20, seed=0):
    return np.random.default_rng(seed).normal(0, 20, size=(rows, int(250 * seconds)))


def test_modma_resting_mat_bare_array_and_struct_and_orientation(tmp_path):
    arr = _fake_modma_array()
    savemat(tmp_path / "a.mat", {"data_matrix": arr})
    raw = read_modma_resting_mat(tmp_path / "a.mat")
    assert raw.info["nchan"] == 128 and raw.info["sfreq"] == 250.0 and raw.ch_names[0] == "E1" and raw.ch_names[-1] == "E128"
    assert np.std(raw.get_data()) == pytest.approx(20e-6, rel=0.1)  # microvolts converted to volts
    savemat(tmp_path / "b.mat", {"EEG": {"data": arr.T, "srate": 250.0}})  # transposed, inside a struct
    assert read_modma_resting_mat(tmp_path / "b.mat").info["nchan"] == 128
    savemat(tmp_path / "c.mat", {"junk": np.zeros((5, 5))})
    with pytest.raises(ReaderError):
        read_modma_resting_mat(tmp_path / "c.mat")


def test_modma_groups_and_cue_events():
    assert modma_group_from_name("02010001_rest.mat") == "patient_mdd" and modma_group_from_name("02030007.mat") == "control"
    assert modma_group_from_name("x.mat") is None
    import mne

    raw = mne.io.RawArray(np.zeros((2, 5000)), mne.create_info(["E1", "E2"], 250.0, "eeg"), verbose="ERROR")
    raw.set_annotations(mne.Annotations(onset=[1, 2, 3, 4, 5], duration=0, description=["fcue", "hfix", "scue", "scue", "hcue"]))
    ev = cue_events(raw)
    assert {k: len(v) for k, v in ev.items()} == {"fear": 1, "sad": 2, "happy": 1}


def test_check_modma_reports_what_it_finds(tmp_path):
    for i, prefix in enumerate(["0201", "0201", "0203"]):
        savemat(tmp_path / f"{prefix}{i:04d}.mat", {"d": _fake_modma_array(seed=i)})
    rep = check_modma(tmp_path)
    names = {i["name"]: i for i in rep["items"]}
    assert names["resting .mat files"]["status"] == "pass" and "'patient_mdd': 2" in names["resting .mat files"]["detail"]
    assert names["resting file readable"]["status"] == "pass"
    assert names["dot-probe .raw files"]["status"] == "warn"
    assert "MODMA" not in render_markdown(rep) and "| check | status |" in render_markdown(rep)
    assert check_modma(tmp_path / "empty_does_not_exist")["ok"] is False


# ------------------------------------------------------------------------------------------------------ TDBRAIN
def _vhdr(path, channels, sfreq=500.0):
    lines = [
        "Brain Vision Data Exchange Header File Version 1.0",
        "[Common Infos]",
        f"NumberOfChannels={len(channels)}",
        f"SamplingInterval={1e6 / sfreq:g}",
        "[Channel Infos]",
    ] + [f"Ch{i + 1}={c},,0.1,µV" for i, c in enumerate(channels)]
    path.write_text("\n".join(lines), encoding="utf-8")


def test_parse_vhdr_and_participants_harmonisation(tmp_path):
    _vhdr(tmp_path / "x.vhdr", list(TDBRAIN_EEG) + ["VPVA"])
    info = parse_vhdr(tmp_path / "x.vhdr")
    assert info["sfreq"] == pytest.approx(500.0) and info["n_channels"] == 27 and info["channels"][0] == "Fp1"
    df = pd.DataFrame(
        {
            "participants_ID": ["sub-1001", "sub-19001", "sub-1003"],
            "indication": ["MDD", "MDD", "HEALTHY"],
            "age": ["40", "35", "28"],
            "gender": ["1", "0", "1"],
            "BDI_pre": ["22", "30", "2"],
        }
    )
    out, rep = harmonise_tdbrain_participants(df)
    assert list(out["is_control"]) == [False, False, True] and rep["n_mdd"] == 2 and rep["n_replication_blinded"] == 1
    assert "bdi_post" in rep["columns_missing"] and out["age"].dtype.kind in "if"
    with pytest.raises(ReaderError):
        harmonise_tdbrain_participants(pd.DataFrame({"x": [1]}))


def test_check_tdbrain_passes_a_good_folder_and_fails_a_missing_channel(tmp_path):
    for i in range(3):
        _vhdr(tmp_path / f"sub-100{i}_ses-1_task-restEC_eeg.vhdr", list(TDBRAIN_EEG) + ["VPVA", "VNVB", "HOHL", "HNHR", "Erbs"])
        _vhdr(tmp_path / f"sub-100{i}_ses-1_task-restEO_eeg.vhdr", list(TDBRAIN_EEG) + ["VPVA"])
    pd.DataFrame({"participants_ID": ["sub-1000", "sub-1001"], "indication": ["MDD", "HEALTHY"], "age": [30, 31]}).to_csv(
        tmp_path / "participants.tsv", sep="\t", index=False
    )
    rep = check_tdbrain(tmp_path)
    status = {i["name"]: i["status"] for i in rep["items"]}
    assert rep["ok"] and status["26 EEG channels"] == "pass" and status["sampling rate"] == "pass" and status["task EEG"] == "pass"
    _vhdr(tmp_path / "sub-2000_ses-1_task-restEC_eeg.vhdr", [c for c in TDBRAIN_EEG if c != "Oz"])
    assert check_tdbrain(tmp_path)["ok"] is False
    assert check_tdbrain(tmp_path / "nothing")["ok"] is False


def _bdf(path, channels, fs=500):
    """A minimal one-second BDF file: fixed-width ASCII header, then 24-bit zero samples."""

    def f(value, width):
        return str(value).ljust(width)[:width].encode("ascii")

    n = len(channels)
    head = b"\xffBIOSEMI" + f("", 80) + f("", 80) + f("01.01.20", 8) + f("00.00.00", 8) + f(256 * (n + 1), 8) + f("24BIT", 44)
    head += f(1, 8) + f(1, 8) + f(n, 4)
    for values, width in ((channels, 16), ([""] * n, 80), (["uV"] * n, 8), ([-1000] * n, 8), ([1000] * n, 8),
                          ([-8388608] * n, 8), ([8388607] * n, 8), ([""] * n, 80), ([fs] * n, 8), ([""] * n, 32)):  # not-a-channel-count: BDF field widths
        head += b"".join(f(v, width) for v in values)
    path.write_bytes(head + bytes(3 * fs * n))


def test_check_tdbrain_reads_bdf_release_and_reports_missing_participants(tmp_path):
    _bdf(tmp_path / "sub-1000_ses-1_task-restEC_eeg.bdf", list(TDBRAIN_EEG) + ["VPVA"])
    _bdf(tmp_path / "sub-1000_ses-1_task-oddball_eeg.bdf", list(TDBRAIN_EEG))
    status = {i["name"]: i["status"] for i in check_tdbrain(tmp_path)["items"]}
    assert status["26 EEG channels"] == "pass" and status["sampling rate"] == "pass"
    assert status["participants.tsv"] == "fail" and status["task EEG"] == "warn"


# ------------------------------------------------------------------------ slow: the real cleaning path on synthetic data
@pytest.fixture(scope="module")
def synthetic_raw_factory():
    from qeeg_pipeline.config import load_config
    from qeeg_pipeline.data.synthetic import generate_subject, subject_seed, to_raw
    from qeeg_pipeline.montage import load_montage

    def make(montage_name: str, fs: float, seconds: float):
        syn = load_config(profile="synthetic_protocol32").synthetic
        m = load_montage(montage_name)
        data, _ = generate_subject(syn, m, syn.archetypes[0], subject_seed(2026, 0, 0), fs=fs, duration_s=seconds)
        return to_raw(data, m, fs, syn.meas_date), m

    return make


@pytest.mark.slow
def test_task_trials_pipeline_on_a_synthetic_recording(synthetic_raw_factory):
    import mne

    from qeeg_pipeline.circuits.task_pipeline import block_trials
    from qeeg_pipeline.config import load_config

    raw, m = synthetic_raw_factory("ds_icmr_31ch", 250.0, 200.0)
    onsets = {"fear": [5 + 3 * i for i in range(20)], "sad": [70 + 3 * i for i in range(20)], "happy": [135 + 3 * i for i in range(20)]}
    marks = {"fear": "fcue", "sad": "scue", "happy": "hcue"}
    raw.set_annotations(
        mne.Annotations(onset=[t for k in onsets for t in onsets[k]], duration=0, description=[marks[k] for k in onsets for _ in onsets[k]])
    )
    assert {k: len(v) for k, v in cue_events(raw).items()} == {"fear": 20, "sad": 20, "happy": 20}
    out = block_trials(raw, cue_events(raw), load_config(profile="ds_icmr"), m)
    assert set(out.regions) == {"fear", "sad", "happy"} and out.sfreq == 250.0
    trials = out.regions["sad"]
    assert trials.ndim == 3 and trials.shape[1] == 68 and trials.shape[2] == int(round(1.4 * out.sfreq)) + 1 or trials.shape[2] >= 340
    assert out.counts["sad"]["found"] == 20 and out.counts["sad"]["kept"] >= 20


@pytest.mark.slow
def test_tdbrain_profile_runs_on_a_synthetic_26_channel_recording(synthetic_raw_factory, tmp_path):
    from qeeg_pipeline.circuits.pipeline import recording_scores
    from qeeg_pipeline.config import load_config

    raw, m = synthetic_raw_factory("tdbrain_26ch", 500.0, 130.0)
    f = tmp_path / "SYNTHETIC_tdbrain_like.edf"
    raw.export(f, fmt="edf", overwrite=True, verbose="ERROR")
    res = recording_scores(f, load_config(profile="biotype_tdbrain"), m, PROTO, subject_id="t26", work_dir=tmp_path / "w", synthetic=True)
    assert res.n_epochs >= 30 and np.isfinite(res.circuit_raw.to_numpy()).all()
    assert set(res.circuit_raw.index) == {"D", "S", "A"} and res.provenance["protocol_sha"] == PROTO.sha


@pytest.mark.slow
def test_run_manifest_on_synthetic_recordings(synthetic_raw_factory, tmp_path):
    from qeeg_pipeline.circuits.cohort import run_manifest

    rows = []
    for i in range(4):
        raw, _ = synthetic_raw_factory("tdbrain_26ch", 500.0, 130.0 + 4 * i)
        f = tmp_path / f"SYNTHETIC_{i}.edf"
        raw.export(f, fmt="edf", overwrite=True, verbose="ERROR")
        rows.append({"subject": f"s{i}", "file": str(f), "site": "T", "is_control": i < 2})
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    res = run_manifest(manifest, "biotype_tdbrain", tmp_path / "out", synthetic=True)
    assert (tmp_path / "out" / "report.md").exists() and (tmp_path / "out" / "scores.csv").exists()
    assert set(res["circuit_z"].columns) == {"D", "S", "A"} and len(res["assignments"]) == 4
    again = run_manifest(manifest, "biotype_tdbrain", tmp_path / "out", synthetic=True)  # second run resumes from the cache
    assert again["circuit_z"].round(9).equals(res["circuit_z"].round(9))


@pytest.mark.slow
def test_go_nogo_recording_is_cleaned_cut_and_scored(synthetic_raw_factory):
    import mne

    from qeeg_pipeline.circuits.task_circuits import condition_onsets, task_scores_from_raw
    from qeeg_pipeline.config import load_config

    v11 = load_protocol("configs/biotype_protocol_1.2.yaml")
    raw, m = synthetic_raw_factory("ds_icmr_31ch", 250.0, 200.0)
    onsets = {"go": [5.0 + 2 * i for i in range(60)], "nogo": [130.0 + 2 * i for i in range(30)]}
    raw.set_annotations(mne.Annotations([t for k in onsets for t in onsets[k]], 0.0, [k for k in onsets for _ in onsets[k]]))
    marked = condition_onsets(raw, {"go": "go", "nogo": "nogo"})
    out = task_scores_from_raw(raw, marked, "gonogo", load_config(profile="ds_icmr"), m, v11)
    assert set(out.values) == {"C"} and np.isfinite(out.values["C"])
    assert out.counts["go"]["found"] == 60 and out.counts["nogo"]["kept"] >= 20
    assert out.qc["paradigm"] == "gonogo" and out.qc["protocol_sha"] == v11.sha
