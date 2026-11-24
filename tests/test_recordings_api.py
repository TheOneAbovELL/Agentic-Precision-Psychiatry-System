"""Recordings API (api/recordings.py): participant listing, signal windows, path safety, upload validation."""
from __future__ import annotations

import types

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from qeeg_pipeline.api.recordings import _decimate_mean, register_recordings  # noqa: E402

CHANNELS = ["Fp1", "Fz", "Pz"]


def _write_edf(path, seconds=12, fs=100):
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(0)
    data = rng.standard_normal((3, seconds * fs)) * 20e-6 + 5e-3          # 5 mV DC offset like the real files
    info = mne.create_info(CHANNELS, fs, "eeg")
    try:
        mne.export.export_raw(str(path), mne.io.RawArray(data, info, verbose="ERROR"), fmt="edf", overwrite=True,
                              verbose="ERROR")
    except Exception as exc:                                              # pragma: no cover - exporter needs edfio
        pytest.skip(f"cannot write EDF here: {exc}")


@pytest.fixture()
def client(tmp_path):
    folder = tmp_path / "data" / "datasets" / "toy"
    (folder / "recordings").mkdir(parents=True)
    _write_edf(folder / "recordings" / "a.edf")
    (folder / "participants.csv").write_text("participant_id,recording_file\nP1,a.edf\nP2,missing.edf\n", encoding="utf-8")
    (folder / "dataset.yaml").write_text("recordings_dir: recordings\n", encoding="utf-8")
    proc = tmp_path / "processed"
    proc.mkdir()
    ctx = {"name": "toy", "folder": folder, "processed": proc, "bundle_dir": tmp_path / "bundle", "bundle": {}}
    state = types.SimpleNamespace(work_dir=tmp_path / "work")
    cfg = types.SimpleNamespace(api=types.SimpleNamespace(max_upload_mb=1.0))
    montage = types.SimpleNamespace(channels=CHANNELS, n_channels=3)
    app = FastAPI()
    register_recordings(app, state, cfg, montage, lambda: ctx)
    return TestClient(app)


def test_decimate_mean_shapes():
    x = np.arange(20, dtype=float).reshape(2, 10)
    assert _decimate_mean(x, 1) is x
    assert _decimate_mean(x, 4).shape == (2, 2)


def test_list_has_ids_only_and_no_file_names(client):
    body = client.get("/api/recordings").json()
    assert [i["id"] for i in body["items"]] == ["P1", "P2"]
    assert "a.edf" not in str(body)
    assert body["items"][0]["qc"] == "not processed"


def test_raw_signal_window_removes_dc_and_limits(client):
    r = client.get("/api/recordings/P1/signal", params={"kind": "raw", "channels": "Fp1,Fz", "t0": 1, "dur": 4})
    assert r.status_code == 200
    j = r.json()
    assert j["channels"] == ["Fp1", "Fz"] and len(j["data"]) == 2
    assert abs(np.median(j["data"][0])) < 1.0                      # 5 mV offset removed, only microvolts remain
    assert j["dur_s"] == pytest.approx(4.0, abs=0.1)
    assert "file" not in str(j).lower().replace("filtered", "")


def test_signal_rejects_unknown_channel_kind_and_ids(client):
    assert client.get("/api/recordings/P1/signal", params={"channels": "Cz"}).status_code == 400
    assert client.get("/api/recordings/P1/signal", params={"kind": "x"}).status_code == 400
    assert client.get("/api/recordings/P2/signal").status_code == 404          # listed but file absent
    assert client.get("/api/recordings/nope").status_code == 404
    assert client.get("/api/recordings/P1/signal", params={"kind": "processed"}).status_code == 404


def test_validate_upload_reports_unreadable_and_deletes(client, tmp_path):
    r = client.post("/api/validate_upload", files={"file": ("x.edf", b"junk", "application/octet-stream")})
    assert r.status_code == 200 and r.json()["ok"] is False
    assert not list((tmp_path / "work" / "uploads").glob("validate-*"))
    assert client.post("/api/validate_upload", files={"file": ("noext", b"1", "text/plain")}).status_code == 400
    big = client.post("/api/validate_upload", files={"file": ("x.edf", b"0" * 1_200_000, "application/octet-stream")})
    assert big.status_code == 413
