"""Recorded EOG for ICA, auxiliary-channel handling and the extra input formats (BrainVision, BIDS channels.tsv).

The TDBRAIN-style fixture imitates what the public TDBRAIN release is documented to contain (EEG plus bipolar
eye channels VPVA/VNVB and HPHL/HNHR and further non-EEG channels such as Erbs, OrbOcc, Mass). The signal is
synthetic; only the channel layout is imitated.
"""
from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.loader import RecordingInfo, eog_signals, load_recording, validate_recording
from qeeg_pipeline.data.synthetic import generate_subject, reference_archetype, subject_seed, to_raw
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.epoching import rereference
from qeeg_pipeline.preprocessing.filtering import filter_and_resample
from qeeg_pipeline.preprocessing.ica import run_ica
from qeeg_pipeline.preprocessing.pipeline import preprocess_recording

TDBRAIN_EXTRA = ["VPVA", "VNVB", "HPHL", "HNHR", "Erbs", "OrbOcc", "Mass"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="synthetic_dev")


def write_brainvision(path: Path, data_uv: np.ndarray, names: list[str], sfreq: float) -> Path:
    """Minimal BrainVision triplet (vhdr/vmrk/eeg, float32 multiplexed), as an amplifier export writes it."""
    stem = path.with_suffix("")
    hdr = ["Brain Vision Data Exchange Header File Version 1.0", "", "[Common Infos]", "Codepage=UTF-8",
           f"DataFile={stem.name}.eeg", f"MarkerFile={stem.name}.vmrk", "DataFormat=BINARY",
           "DataOrientation=MULTIPLEXED", f"NumberOfChannels={len(names)}", f"SamplingInterval={1e6 / sfreq:g}", "",
           "[Binary Infos]", "BinaryFormat=IEEE_FLOAT_32", "", "[Channel Infos]"]
    hdr += [f"Ch{i + 1}={n},,1,ÂµV" for i, n in enumerate(names)]
    stem.with_suffix(".vhdr").write_text("\n".join(hdr) + "\n", encoding="utf-8")
    stem.with_suffix(".vmrk").write_text("Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\n"
                                         f"Codepage=UTF-8\nDataFile={stem.name}.eeg\n\n[Marker Infos]\n"
                                         "Mk1=New Segment,,1,1,0\n", encoding="utf-8")
    data_uv.T.astype("<f4").tofile(stem.with_suffix(".eeg"))
    return stem.with_suffix(".vhdr")


def blink_signal(inj, n_times: int, sfreq: float, amp_uv: float = 150.0) -> np.ndarray:
    t = np.arange(n_times) / sfreq
    out = np.zeros(n_times)
    for b in inj.blink_times_s:
        out += amp_uv * np.exp(-0.5 * ((t - b) / 0.08) ** 2)
    return out


def tdbrain_style(cfg, seed: int = 0, dur: float = 40.0):
    m = load_montage("std19_1020")
    syn = cfg.synthetic.model_copy(update={"artifacts": cfg.synthetic.artifacts.model_copy(update={
        "blink_rate_per_min": 30.0, "muscle_rate_per_min": 0.0, "bad_channel_prob": 0.0, "line_noise_uv": 0.0})})
    data, inj = generate_subject(syn, m, reference_archetype(syn), subject_seed(31, 0, seed), duration_s=dur)
    rng = np.random.default_rng(seed)
    blink = blink_signal(inj, data.shape[1], syn.fs_hz)
    extra = {"VPVA": blink / 2 + rng.normal(0, 3, blink.size), "VNVB": -blink / 2 + rng.normal(0, 3, blink.size),
             "HPHL": rng.normal(0, 8, blink.size), "HNHR": rng.normal(0, 8, blink.size),
             "Erbs": rng.normal(0, 40, blink.size), "OrbOcc": rng.normal(0, 20, blink.size),
             "Mass": rng.normal(0, 20, blink.size)}
    return m, syn, data, extra, inj


def test_brainvision_and_bids_channel_types(tmp_path: Path, cfg) -> None:
    m, syn, data, extra, _ = tdbrain_style(cfg, dur=32.0)
    names = list(m.channels) + ["EKG1", "MyEye"]
    rows = np.vstack([data, extra["Erbs"][None], extra["VPVA"][None]])
    vhdr = write_brainvision(tmp_path / "sub-01_task-restEC_eeg.vhdr", rows, names, syn.fs_hz)
    (tmp_path / "sub-01_task-restEC_channels.tsv").write_text(
        "name\ttype\tunits\n" + "\n".join(f"{c}\tEEG\tuV" for c in m.channels) + "\nEKG1\tECG\tuV\nMyEye\tVEOG\tuV\n",
        encoding="utf-8")
    raw, info = load_recording(vhdr)
    assert info.format == "vhdr" and info.sfreq == syn.fs_hz and info.ch_names == names
    assert raw.get_channel_types(picks=["EKG1", "MyEye"]) == ["ecg", "eog"]              # from channels.tsv
    np.testing.assert_allclose(raw.get_data(picks=[m.channels[0]])[0] * 1e6, data[0], rtol=1e-5, atol=1e-3)
    res = validate_recording(raw, info, m, cfg.data)
    assert res.ok, res.reasons
    assert set(res.dropped_aux) == {"EKG1", "MyEye"} and res.eog_channels == ["MyEye"]   # typed EOG is kept for ICA


def test_tdbrain_style_channels_need_a_dataset_config_and_then_feed_ica(tmp_path: Path, cfg) -> None:
    m, syn, data, extra, _ = tdbrain_style(cfg, dur=32.0)
    names = list(m.channels) + TDBRAIN_EXTRA
    raw = mne.io.RawArray(np.vstack([data] + [extra[c][None] for c in TDBRAIN_EXTRA]) * 1e-6,
                          mne.create_info(names, syn.fs_hz, "eeg"), verbose="ERROR")
    info = RecordingInfo("x.fif", "fif", names, syn.fs_hz, raw.n_times)
    plain = validate_recording(raw, info, m, cfg.data)
    assert not plain.ok and "data.ignore_channels" in plain.reason_text()               # says how to fix it
    dcfg = cfg.data.model_copy(update={"eog_bipolar": {"VEOG": ["VPVA", "VNVB"], "HEOG": ["HPHL", "HNHR"]},
                                       "ignore_channels": ["Erbs", "OrbOcc", "Mass"]})
    res = validate_recording(raw, info, m, dcfg)
    assert res.ok, res.reasons
    assert set(res.dropped_aux) == set(TDBRAIN_EXTRA) and res.eog_names == ["VEOG", "HEOG"]
    eog = eog_signals(raw, res)
    assert eog is not None and eog.ch_names == ["VEOG", "HEOG"] and eog.n_times == raw.n_times
    np.testing.assert_allclose(eog.get_data()[0], (extra["VPVA"] - extra["VNVB"]) * 1e-6)


def test_ica_uses_recorded_eog_when_present(cfg) -> None:
    m, syn, data, extra, inj = tdbrain_style(cfg)
    raw, _ = filter_and_resample(to_raw(data, m, syn.fs_hz, syn.meas_date), cfg.preprocess)
    raw, _ = rereference(raw, "average")
    veog = mne.io.RawArray((extra["VPVA"] - extra["VNVB"])[None] * 1e-6, mne.create_info(["VEOG"], syn.fs_hz, "eeg"),
                           verbose="ERROR")
    veog, _ = filter_and_resample(veog, cfg.preprocess)
    _, log, dec = run_ica(raw, cfg.preprocess.ica, seed=42, eog=veog)
    assert dec is not None and dec.eog_source == "recorded" and dec.eog_proxy == ["VEOG"]
    assert log.details["eog_source"] == "recorded" and dec.removed
    assert any(d.removed and d.eog_corr >= cfg.preprocess.ica.eog_corr_threshold for d in dec.decisions)
    proxy_cfg = cfg.preprocess.ica.model_copy(update={"eog_source": "proxy"})
    assert run_ica(raw, proxy_cfg, seed=42, eog=veog)[2].eog_source == "proxy"
    strict = cfg.preprocess.ica.model_copy(update={"eog_source": "recorded"})
    assert run_ica(raw, strict, seed=42)[2].eog_source == "none"                         # no silent fallback


def test_preprocessing_records_the_eog_source(tmp_path: Path, cfg) -> None:
    m, syn, data, extra, _ = tdbrain_style(cfg)
    names = list(m.channels) + ["VEOG", "HEOG", "ECG"]
    rows = np.vstack([data, (extra["VPVA"] - extra["VNVB"])[None], extra["HPHL"][None], extra["Erbs"][None]])
    raw = mne.io.RawArray(rows * 1e-6, mne.create_info(names, syn.fs_hz, "eeg"), verbose="ERROR")
    path = tmp_path / "rec_eog.fif"
    raw.save(path, verbose="ERROR")
    qc = preprocess_recording(path, cfg, m, out_dir=tmp_path / "proc", subject_id="E01")
    assert qc.status == "ok", qc.reject_reason
    assert qc.eog_channels == ["VEOG", "HEOG"] and qc.ica_eog_source == "recorded"       # named EOG detected
    assert qc.summary_row()["ica_eog_source"] == "recorded"

