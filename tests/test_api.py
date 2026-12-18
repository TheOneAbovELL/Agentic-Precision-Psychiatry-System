"""WU-30: every endpoint and failure case through TestClient, plus a real uvicorn start-up."""
from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from qeeg_pipeline.api.app import create_app
from qeeg_pipeline.data.synthetic import generate_subject, subject_seed, to_raw, write_recording
from qeeg_pipeline.montage import load_montage


@pytest.fixture(scope="module")
def api(trained_model, tmp_path_factory):
    tm = trained_model
    work = tmp_path_factory.mktemp("apiwork")
    cfg = tm["cfg"].model_copy(update={"api": tm["cfg"].api.model_copy(update={
        "work_dir": str(work), "reports_dir": str(work / "reports"), "max_upload_mb": 0.5,
        "allowed_input_roots": ["data", str(tm["dir"])]})})
    app = create_app(cfg, tm["montage"], checkpoint_path=tm["ckpt"], reference_stats_path=tm["stats_path"])
    meta = pd.read_csv(tm["dir"] / "metadata.csv")
    return {"client": TestClient(app), "app": app, "cfg": cfg, "file": str(tm["dir"] / meta["path"][0]),
            "dir": tm["dir"], "work": work, "montage": tm["montage"]}


def test_health(api) -> None:
    r = api["client"].get("/health")
    assert r.status_code == 200 and "X-Request-ID" in r.headers
    body = r.json()
    assert body["checkpoint_loaded"] and body["knowledge_base_status"] == "DRAFT" and body["reference_stats"]
    assert body["montage"] == api["montage"].name and body["n_channels"] == api["montage"].n_channels


def test_validate_ok_and_rejected(api, tmp_path: Path) -> None:
    r = api["client"].post("/validate", json={"path": api["file"]})
    assert r.status_code == 200 and r.json()["ok"] and len(r.json()["channels_found"]) == api["montage"].n_channels
    syn = api["cfg"].synthetic
    m = api["montage"]
    data, _ = generate_subject(syn, m, syn.archetypes[0], subject_seed(3, 0, 0), duration_s=5.0)
    short = write_recording(to_raw(data, m, syn.fs_hz, syn.meas_date), api["work"] / "short", "edf")
    r = api["client"].post("/validate", json={"path": str(short)})
    assert r.status_code == 200 and not r.json()["ok"] and "shorter than minimum" in r.json()["reasons"][0]
    r = api["client"].post("/preprocess", json={"path": str(short)})
    assert r.status_code == 422 and "shorter than minimum" in r.json()["detail"]


def test_path_policy_and_missing_file(api) -> None:
    r = api["client"].post("/validate", json={"path": "C:/Windows/notes.edf"})
    assert r.status_code == 400 and "inside" in r.json()["detail"]
    r = api["client"].post("/validate", json={"path": str(api["dir"] / "ghost.edf")})
    assert r.status_code == 404


def test_stage_endpoints_chain(api) -> None:
    c = api["client"]
    r = c.post("/preprocess", json={"path": api["file"], "synthetic": True})
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["epochs_kept"] == 16
    r2 = c.post("/features", json={"processed_path": r.json()["processed_path"]})
    assert r2.status_code == 200 and r2.json()["n_epochs"] == 16 and r2.json()["connectivity_measure"] == "wpli"
    r3 = c.post("/features", json={"processed_path": str(api["work"] / "nope.npz")})
    assert r3.status_code == 404


def test_predict_recommend_report_and_run_all(api) -> None:
    c = api["client"]
    r = c.post("/predict", json={"path": api["file"], "synthetic": True})
    assert r.status_code == 200
    pred = r.json()["prediction"]
    assert pred["predicted_subtype"] in pred["class_names"] and 0 < pred["model_confidence"] <= 1
    r_again = c.post("/predict", json={"path": api["file"], "synthetic": True})
    assert r_again.json()["prediction"]["class_probabilities"] == pred["class_probabilities"]
    r2 = c.post("/recommend", json={"prediction": pred})
    assert r2.status_code == 200
    rec = r2.json()["recommendation"]
    assert rec["safety_disclaimer"].startswith("AI-generated") and rec["watermark"]
    bad = dict(pred, predicted_subtype="archetype_99")
    assert c.post("/recommend", json={"prediction": bad}).status_code == 400
    assert c.post("/recommend", json={"prediction": {"subject_id": "x"}}).status_code == 400
    r3 = c.post("/report", json={"prediction": pred, "recommendation": rec})
    assert r3.status_code == 200 and Path(r3.json()["html_path"]).exists() and r3.json()["watermarked"]
    assert c.post("/report", json={"prediction": pred, "recommendation": {"junk": 1}}).status_code == 400
    r4 = c.post("/run_all", json={"path": api["file"], "synthetic": True})
    assert r4.status_code == 200
    body = r4.json()
    assert body["prediction"]["predicted_subtype"] == pred["predicted_subtype"]
    assert Path(body["report"]["html_path"]).exists() and body["timing_s"]["total"] > 0


def test_mismatched_montage_and_upload_limit(api) -> None:
    c = api["client"]
    syn = api["cfg"].synthetic
    m19 = load_montage("std19_1020")
    data, _ = generate_subject(syn, m19, syn.archetypes[0], subject_seed(4, 0, 0), duration_s=32.0)
    p19 = write_recording(to_raw(data, m19, syn.fs_hz, syn.meas_date), api["work"] / "s19", "edf")
    r = c.post("/predict", json={"path": str(p19)})
    assert r.status_code == 422 and "extra EEG channel" in r.json()["detail"]
    with open(api["file"], "rb") as fh:
        r = c.post("/upload", files={"file": ("x.edf", fh, "application/octet-stream")})
    assert r.status_code == 200 and Path(r.json()["path"]).exists()
    big = b"\0" * int(0.6e6)
    r = c.post("/upload", files={"file": ("big.edf", big, "application/octet-stream")})
    assert r.status_code == 413


def test_no_checkpoint_gives_503(trained_model) -> None:
    app = create_app(trained_model["cfg"], trained_model["montage"], checkpoint_path=None)
    c = TestClient(app)
    assert c.get("/health").json()["checkpoint_loaded"] is False
    assert c.post("/predict", json={"path": "data/x.edf"}).status_code == 503


def test_openapi_lists_every_endpoint(api) -> None:
    paths = set(api["app"].openapi()["paths"])
    assert {"/health", "/upload", "/validate", "/preprocess", "/features", "/predict", "/recommend", "/report", "/run_all"} <= paths


def test_real_uvicorn_startup(api) -> None:
    import uvicorn
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(api["app"], host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.1)
        r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=5.0)
        assert r.status_code == 200 and r.json()["status"] == "ok"
    finally:
        server.should_exit = True
        t.join(timeout=5)


def test_biotype_protocol_endpoint_is_read_only_and_states_the_limits(api) -> None:
    r = api["client"].get("/api/biotype_protocol")
    assert r.status_code == 200
    body = r.json()
    assert len(body["biotypes"]) == 6 and len(body["protocol_sha"]) == 16 and body["threshold_sd"] == 0.5
    assert any("does not transfer" in s for s in body["claim_limits"])
    levels = {b["biotype"]: b["evidence"] for b in body["biotypes"]}
    assert levels["dc_sc_ac_plus"] == "analogue" and levels["ca_plus"] == "unmeasurable"
    assert api["client"].post("/api/biotype_protocol").status_code == 405
