"""Block G: the UI/run API on the REAL app (tiny injected model, real preprocessing/features/agent/report).

Confirms: GET /, /api/config, POST /api/analyze (synthetic EDF), /api/analyze_path, /api/runs, /api/runs/{id},
/api/runs/{id}/report, failed runs recorded with the right HTTP code, 413 oversize upload, QEEG_API_KEY
401/200, watermark/synthetic decided by the server, path policy and report-root containment.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from qeeg_pipeline.api.app import create_app
from qeeg_pipeline.data.synthetic import generate_subject, subject_seed, to_raw, write_recording


def make_client(trained_model, work: Path, max_upload_mb: float = 0.5, extra_roots: list[str] | None = None) -> tuple[TestClient, dict]:
    tm = trained_model
    cfg = tm["cfg"].model_copy(update={"api": tm["cfg"].api.model_copy(update={
        "work_dir": str(work), "reports_dir": str(work / "reports"), "max_upload_mb": max_upload_mb, "max_runs": 4,
        "allowed_input_roots": ["data", str(tm["dir"])] + (extra_roots or [])})})
    app = create_app(cfg, tm["montage"], checkpoint_path=tm["ckpt"], reference_stats_path=tm["stats_path"])
    meta = pd.read_csv(tm["dir"] / "metadata.csv")
    return TestClient(app), {"cfg": cfg, "file": tm["dir"] / meta["path"][0], "work": work, "montage": tm["montage"]}


@pytest.fixture(scope="module")
def ui(trained_model, tmp_path_factory):
    client, ctx = make_client(trained_model, tmp_path_factory.mktemp("uiwork"))
    return {"client": client, **ctx}


def test_index_static_config(ui) -> None:
    c = ui["client"]
    r = c.get("/")
    assert r.status_code == 200 and "Not a diagnostic or treatment system" in r.text
    for label in ("Overview", "Analyse EEG", "Recordings", "Results", "Reports"):      # the five primary screens
        assert f">{label}</a>" in r.text
    assert "Analyse your EEG recording" in r.text and 'id="drop"' in r.text          # the main task is on the first screen
    assert r.headers["x-frame-options"] == "DENY" and "script-src 'self'" in r.headers["content-security-policy"]
    assert c.get("/static/app.js").status_code == 200 and c.get("/static/app.css").status_code == 200
    assert c.get("/static/../app.py").status_code in (404, 400)
    j = c.get("/api/config").json()
    assert j["checkpoint_loaded"] and j["knowledge_base_status"] == "DRAFT" and j["kb_watermark"] is True
    assert j["kb_watermark_text"] == "DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED"
    assert [b["id"] for b in j["biotypes"]] == ["dc_sc_ac_plus", "ac_minus", "nsa_pa_plus", "ca_plus", "ntcc_ca_minus", "no_dysfunction"]
    assert j["montage"] == ui["montage"].name and j["n_channels"] == ui["montage"].n_channels and j["auth_required"] is False
    assert "not clinical certainty" in j["confidence_note"]


def test_analyze_upload_full_pipeline_and_history(ui) -> None:
    c = ui["client"]
    with open(ui["file"], "rb") as fh:
        r = c.post("/api/analyze", files={"file": (ui["file"].name, fh, "application/octet-stream")},
                   data={"subject_id": "ui-sub-1"})
    assert r.status_code == 200, r.text
    run = r.json()
    assert run["status"] == "completed" and run["prediction"]["subject_id"] == "ui-sub-1"
    assert run["prediction"]["predicted_subtype"] in run["prediction"]["class_names"]
    # synthetic + watermark come from the SERVER (header mark + placeholder KB), the client sent no flag
    assert run["prediction"]["synthetic"] is True and run["recommendation"]["synthetic"] is True
    assert "DRAFT KNOWLEDGE BASE" in run["recommendation"]["watermark"] and "SYNTHETIC" in run["recommendation"]["watermark"]
    assert run["report"]["watermarked"] is True
    assert run["recommendation"]["safety_disclaimer"].startswith("AI-generated")
    assert Path(run["report"]["html_path"]).name == f"ui-sub-1_{run['run_id']}_report.html"
    lst = c.get("/api/runs").json()
    assert lst["total"] >= 1 and lst["runs"][0]["run_id"] == run["run_id"] and lst["runs"][0]["watermarked"] is True
    detail = c.get(f"/api/runs/{run['run_id']}").json()
    assert detail["status"] == "completed" and detail["prediction"]["class_probabilities"] == run["prediction"]["class_probabilities"]
    rep = c.get(f"/api/runs/{run['run_id']}/report")
    assert rep.status_code == 200 and 'id="watermark"' in rep.text and "not clinical certainty" in rep.text
    assert rep.headers["content-security-policy"].startswith("sandbox; default-src 'none'")
    assert rep.headers["x-frame-options"] == "SAMEORIGIN" and "script-src" not in rep.headers["content-security-policy"]


def test_client_cannot_remove_synthetic_or_watermark(ui) -> None:
    c = ui["client"]
    with open(ui["file"], "rb") as fh:
        r = c.post("/api/analyze", files={"file": ("x.edf", fh, "application/octet-stream")}, data={"synthetic": "false"})
    assert r.status_code == 200
    run = r.json()
    assert run["prediction"]["synthetic"] is True and run["report"]["watermarked"] is True   # header mark wins


def test_analyze_path_policy_and_run(ui) -> None:
    c = ui["client"]
    r = c.post("/api/analyze_path", json={"path": str(ui["file"]), "subject_id": "path-sub"})
    assert r.status_code == 200 and r.json()["status"] == "completed" and r.json()["source"] == "path"
    r = c.post("/api/analyze_path", json={"path": "C:/Windows/system.ini"})
    assert r.status_code == 400 and "inside" in r.json()["detail"]
    r = c.post("/api/analyze_path", json={"path": str(ui["file"].parent / "missing.edf")})
    assert r.status_code == 404
    assert c.post("/api/analyze_path", json={"path": str(ui["file"]), "subject_id": "../x"}).status_code == 422


def test_failed_runs_are_recorded_with_the_right_code(ui, tmp_path: Path) -> None:
    c = ui["client"]
    before = c.get("/api/runs").json()["total"]
    r = c.post("/api/analyze", files={"file": ("broken.edf", b"not an edf at all", "application/octet-stream")})
    assert r.status_code == 422 and "could not be read" in r.json()["detail"]   # rejected at the load stage, like /predict
    runs = c.get("/api/runs").json()
    assert runs["total"] == before + 1 and runs["runs"][0]["status"] == "failed" and runs["runs"][0]["error"]["status_code"] == 422
    syn = ui["cfg"].synthetic
    data, _ = generate_subject(syn, ui["montage"], syn.archetypes[0], subject_seed(5, 0, 0), duration_s=5.0)
    short = write_recording(to_raw(data, ui["montage"], syn.fs_hz, syn.meas_date), tmp_path / "short", "edf")
    with open(short, "rb") as fh:
        r = c.post("/api/analyze", files={"file": ("short.edf", fh, "application/octet-stream")})
    assert r.status_code == 422 and "shorter than minimum" in r.json()["detail"]
    assert c.get("/api/runs").json()["runs"][0]["error"]["status_code"] == 422
    # a form subject_id with traversal is a 422, not a 500, and is recorded
    with open(ui["file"], "rb") as fh:
        r = c.post("/api/analyze", files={"file": ("x.edf", fh, "application/octet-stream")}, data={"subject_id": "../evil"})
    assert r.status_code == 422 and c.get("/api/runs").json()["runs"][0]["status"] == "failed"


def test_oversize_upload_413_and_no_record(ui) -> None:
    c = ui["client"]
    before = c.get("/api/runs").json()["total"]
    r = c.post("/api/analyze", files={"file": ("big.edf", b"\0" * int(0.6e6), "application/octet-stream")})
    assert r.status_code == 413 and c.get("/api/runs").json()["total"] == before
    assert not list(Path(ui["work"]).glob("*big.edf"))          # partial upload removed


def test_run_records_are_bounded_and_ids_validated(ui) -> None:
    c = ui["client"]
    runs_dir = Path(ui["work"]) / "runs"
    assert len(list(runs_dir.glob("*.json"))) <= ui["cfg"].api.max_runs
    assert c.get("/api/runs/..%2f..%2fetc").status_code in (400, 404)
    assert c.get("/api/runs/ZZZZ").status_code == 400 and c.get("/api/runs/abcdef012345").status_code == 404


def test_report_endpoint_never_leaves_reports_dir(ui) -> None:
    c = ui["client"]
    with open(ui["file"], "rb") as fh:
        run = c.post("/api/analyze", files={"file": ("y.edf", fh, "application/octet-stream")}).json()
    p = Path(ui["work"]) / "runs" / f"{run['run_id']}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    outside = Path(ui["work"]) / "secret.html"
    outside.write_text("<html>secret</html>", encoding="utf-8")
    d["report"]["html_path"] = str(outside)
    p.write_text(json.dumps(d), encoding="utf-8")
    assert c.get(f"/api/runs/{run['run_id']}/report").status_code == 404


def test_api_key_flow(trained_model, tmp_path_factory, monkeypatch) -> None:
    monkeypatch.setenv("QEEG_API_KEY", "s3cret")
    c, ctx = make_client(trained_model, tmp_path_factory.mktemp("keyed"))
    assert c.get("/").status_code == 200 and c.get("/health").status_code == 200 and c.get("/static/app.js").status_code == 200
    assert c.get("/api/config").status_code == 401 and c.get("/api/runs").status_code == 401
    assert c.post("/predict", json={"path": str(ctx["file"])}).status_code == 401          # stage endpoints are covered too
    assert c.get("/api/runs", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/api/config", headers={"X-API-Key": "s3cret"}).json()["auth_required"] is True
    with open(ctx["file"], "rb") as fh:
        r = c.post("/api/analyze", files={"file": ("z.edf", fh, "application/octet-stream")}, headers={"X-API-Key": "s3cret"})
    assert r.status_code == 200 and r.json()["status"] == "completed"


def test_static_assets_are_compressed_and_revalidated(ui) -> None:
    c = ui["client"]
    first = c.get("/static/app.js", headers={"Accept-Encoding": "gzip"})
    assert first.headers["content-encoding"] == "gzip" and first.headers["cache-control"] == "no-cache"
    again = c.get("/static/app.js", headers={"If-None-Match": first.headers["etag"]})
    assert again.status_code == 304 and not again.content
    assert c.get("/api/config").headers["cache-control"] == "no-store"


def test_ready_and_full_queue_refuses_new_analyses(trained_model, tmp_path, monkeypatch) -> None:
    client, _ = make_client(trained_model, tmp_path / "ready")
    assert client.get("/ready").status_code == 200
    monkeypatch.setenv("QEEG_MAX_QUEUED", "0")
    full, _ = make_client(trained_model, tmp_path / "full")
    assert full.get("/ready").status_code == 503
    r = full.post("/api/analyze", files={"file": ("x.edf", b"0", "application/octet-stream")})
    assert r.status_code == 503 and r.headers["retry-after"] == "30"
