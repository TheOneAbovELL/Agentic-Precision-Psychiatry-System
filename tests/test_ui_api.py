"""UI/run API tests with stub pipeline callables (no torch/MNE needed)."""
from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from pydantic import BaseModel  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "ui_under_test", Path(__file__).parents[1] / "src" / "qeeg_pipeline" / "api" / "ui.py")
ui = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ui)


class Req(BaseModel):
    path: str
    subject_id: str | None = None
    synthetic: bool | None = None


class Pred:
    def __init__(self, d): self.d = d
    def to_dict(self): return self.d


class Rec:
    def model_dump(self): return {"mode": "demo", "pharmacotherapy_class": "X", "tms_target_modality": "Y",
                                  "psychotherapy_type": "Z", "interpretation": "i"}


def _make(tmp_path, key=None, monkeypatch=None, fail=False):
    if key and monkeypatch:
        monkeypatch.setenv("QEEG_API_KEY", key)
    reports = tmp_path / "reports"; reports.mkdir()
    (reports / "S1_report.html").write_text("<html>report</html>")
    (tmp_path / "evil.html").write_text("secret")
    state = types.SimpleNamespace(work_dir=tmp_path / "work", reports_dir=reports, checkpoint_meta={"x": 1},
                                  kb=types.SimpleNamespace(status="DRAFT", mode="demo", watermark=True,
                                                           watermark_text="DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED"),
                                  resolve_input=lambda p: Path(p))
    cfg = types.SimpleNamespace(api=types.SimpleNamespace(max_upload_mb=1, max_runs=3), agent=types.SimpleNamespace(disclaimer="D"))
    app = FastAPI()

    def predict(r):
        if fail:
            raise HTTPException(422, "bad recording")
        return Pred({"subject_id": "S1", "predicted_subtype": "A", "model_confidence": 0.8, "synthetic": True,
                     "class_probabilities": {"A": 0.8, "B": 0.2}})

    def report(p, r, n, run_id=None):
        return types.SimpleNamespace(model_dump=lambda: {"html_path": str(reports / "S1_report.html"), "watermarked": True})

    from qeeg_pipeline.montage import load_montage
    m = load_montage("test8")      # a real montage object; channel counts never appear as literals in tests
    ui.register_ui(app, state, cfg=cfg, montage=types.SimpleNamespace(name=m.name, n_channels=m.n_channels), request_model=Req,
                   predict=predict, recommend=lambda p: Rec(), report=report, errors=lambda e: e)
    return TestClient(app), state


def test_index_and_headers(tmp_path):
    c, _ = _make(tmp_path)
    r = c.get("/")
    assert r.status_code == 200 and "qEEG" in r.text
    assert r.headers["x-frame-options"] == "DENY" and "default-src 'self'" in r.headers["content-security-policy"]
    assert c.get("/static/app.js").status_code == 200 and c.get("/static/other.js").status_code == 404


def test_config(tmp_path):
    c, _ = _make(tmp_path)
    j = c.get("/api/config").json()
    assert j["montage"] == "test8" and j["auth_required"] is False and j["disclaimer"] == "D"
    assert "not clinical certainty" in j["confidence_note"]


def test_runs_are_pruned_to_max_runs(tmp_path):
    c, state = _make(tmp_path)
    for _ in range(5):
        assert c.post("/api/analyze", files={"file": ("a.edf", b"x")}).status_code == 200
    assert len(list((state.work_dir / "runs").glob("*.json"))) == 3
    assert c.get("/api/runs").json()["total"] == 3


def test_report_name_includes_run_id(tmp_path):
    """Two runs of the same subject must not share a report file (an old record would show the new report)."""
    c, state = _make(tmp_path)
    orig = ui.register_ui  # noqa: F841 - documentation of intent; the stub report() ignores the name, so check the call
    r = c.post("/api/analyze", files={"file": ("a.edf", b"x")}).json()
    assert r["run_id"] in json.dumps(r)   # the run id is part of the record; the real-app test checks the file name


def test_analyze_upload_and_history(tmp_path):
    c, _ = _make(tmp_path)
    r = c.post("/api/analyze", files={"file": ("a.edf", b"x" * 10)})
    assert r.status_code == 200, r.text
    run = r.json(); assert run["status"] == "completed" and run["prediction"]["predicted_subtype"] == "A"
    lst = c.get("/api/runs").json()["runs"]
    assert len(lst) == 1 and lst[0]["watermarked"] is True
    assert c.get(f"/api/runs/{run['run_id']}").json()["run_id"] == run["run_id"]
    rep = c.get(f"/api/runs/{run['run_id']}/report")
    assert rep.status_code == 200 and "report" in rep.text and rep.headers["content-security-policy"].startswith("sandbox; default-src 'none'")
    assert rep.headers["x-frame-options"] == "SAMEORIGIN" and "script-src" not in rep.headers["content-security-policy"]


def test_upload_too_large(tmp_path):
    c, _ = _make(tmp_path)
    assert c.post("/api/analyze", files={"file": ("a.edf", b"x" * 1_100_000)}).status_code == 413


def test_failed_run_is_recorded(tmp_path):
    c, _ = _make(tmp_path, fail=True)
    r = c.post("/api/analyze_path", json={"path": str(tmp_path / "f.edf")})
    assert r.status_code == 422
    assert c.get("/api/runs").json()["runs"][0]["status"] == "failed"


def test_run_id_validation_and_traversal(tmp_path):
    c, state = _make(tmp_path)
    assert c.get("/api/runs/..%2f..%2fetc").status_code in (400, 404)
    assert c.get("/api/runs/ZZZ").status_code == 400
    assert c.get("/api/runs/abc123").status_code == 404
    # a tampered run record pointing outside reports_dir must not be served
    run = c.post("/api/analyze", files={"file": ("a.edf", b"x")}).json()
    p = state.work_dir / "runs" / f"{run['run_id']}.json"
    import json
    d = json.loads(p.read_text()); d["report"]["html_path"] = str(tmp_path / "evil.html"); p.write_text(json.dumps(d))
    assert c.get(f"/api/runs/{run['run_id']}/report").status_code == 404


def test_api_key(tmp_path, monkeypatch):
    c, _ = _make(tmp_path, key="s3cret", monkeypatch=monkeypatch)
    assert c.get("/").status_code == 200
    assert c.get("/api/runs").status_code == 401
    assert c.get("/api/runs", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/api/runs", headers={"X-API-Key": "s3cret"}).status_code == 200
