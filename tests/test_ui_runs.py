"""WU-54 / D-027 / D-028: asynchronous runs, stage progress, cancellation, privacy retention and the audit trail.

Stub pipeline callables (fast, deterministic); the real chain is covered by test_ui_integration.py.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import types
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from qeeg_pipeline.api import ui  # noqa: E402
from qeeg_pipeline.inference import RunCancelled  # noqa: E402
from qeeg_pipeline.montage import load_montage  # noqa: E402

PROVENANCE = {"checkpoint_sha256": "c" * 64, "config_hash": "cfg123", "knowledge_base_status": "DRAFT",
              "knowledge_base_hash": "kb456", "label_provenance": "synthetic_generator"}


class Req(BaseModel):
    path: str
    subject_id: str | None = None
    synthetic: bool | None = None


class Pred:
    def __init__(self, d): self.d = d
    def to_dict(self): return self.d


class Rec:
    def model_dump(self): return {"mode": "development", "watermark": "DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED",
                                  "biotype_label": "CA+", "low_confidence_flag": False}


def _wait(c: TestClient, run_id: str, until=("completed", "failed", "cancelled"), timeout=10.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = c.get(f"/api/runs/{run_id}").json()
        if r["status"] in until:
            return r
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} did not reach {until}: {r['status']}")


@pytest.fixture()
def make(tmp_path):
    def _make(*, gate: threading.Event | None = None, keep_uploads=False, max_concurrent=1, bundle=None):
        reports = tmp_path / "reports"
        reports.mkdir(exist_ok=True)
        seen = {}
        state = types.SimpleNamespace(work_dir=tmp_path / "work", reports_dir=reports, checkpoint_meta={"x": 1},
                                      checkpoint=None, provenance=PROVENANCE, registry=None,
                                      kb=types.SimpleNamespace(status="DRAFT", mode="development", watermark=True,
                                                               watermark_text="DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED"),
                                      resolve_input=lambda p: Path(p))
        api = types.SimpleNamespace(max_upload_mb=1, max_runs=50, max_concurrent_runs=max_concurrent, keep_uploads=keep_uploads,
                                    results_dir=str(bundle) if bundle else None)
        cfg = types.SimpleNamespace(api=api, agent=types.SimpleNamespace(disclaimer="D"),
                                    resolve=lambda p: tmp_path / p if not Path(p).is_absolute() else Path(p))

        def predict(req, progress=None, work=None):
            seen.setdefault("paths", []).append(req.path)
            seen["subject_id"] = req.subject_id
            progress("load_model")
            work.mkdir(parents=True, exist_ok=True)
            (work / "scratch.npy").write_bytes(b"x")
            seen.setdefault("work", []).append(work)
            if gate is not None:
                gate.wait(10)
            for name in ("validate", "filter", "artifacts", "epochs"):
                progress(name)
            progress("features")
            progress("model")
            return Pred({"subject_id": req.subject_id or "S1", "predicted_subtype": "ca_plus", "model_confidence": 0.8,
                         "synthetic": True, "class_probabilities": {"ca_plus": 0.8, "ac_minus": 0.2}, "qc": {"status": "ok"}})

        def report(p, r, n, run_id=None):
            path = reports / f"{n}.html"
            path.write_text("<html>report</html>")
            return types.SimpleNamespace(model_dump=lambda: {"html_path": str(path), "watermarked": True})

        m = load_montage("test8")
        app = FastAPI()
        ui.register_ui(app, state, cfg=cfg, montage=types.SimpleNamespace(name=m.name, n_channels=m.n_channels), request_model=Req,
                       predict=predict, recommend=lambda p: Rec(), report=report, errors=lambda e: e)
        return TestClient(app), state, seen
    return _make


def test_async_upload_progress_privacy_and_audit(make) -> None:
    c, state, seen = make()
    data = b"EDF-bytes-of-a-test-recording"
    r = c.post("/api/analyze", files={"file": ("Jane Doe 1984.edf", data)}, data={"mode": "async", "operator": "Dr. Who <x>"})
    assert r.status_code == 202 and r.json()["status"] in ("queued", "running", "completed")
    run = _wait(c, r.json()["run_id"])
    assert run["status"] == "completed"
    assert [s["name"] for s in run["stages"]] == ui.STAGES and all(s["status"] == "done" for s in run["stages"])
    assert all(isinstance(s["seconds"], float) for s in run["stages"])
    digest = hashlib.sha256(data).hexdigest()
    assert run["input"] == {"sha256": digest, "bytes": len(data), "suffix": ".edf", "kept": False}
    # pseudonymous subject id from the checksum; the original file name is stored nowhere
    assert seen["subject_id"] == f"subj-{digest[:10]}"
    raw = (state.work_dir / "runs" / f"{run['run_id']}.json").read_text()
    assert "Jane" not in raw and "1984" not in raw
    # the upload and the run's working files are gone
    assert not Path(seen["paths"][0]).exists() and not seen["work"][0].exists()
    assert not list((state.work_dir / "uploads").iterdir())
    assert run["operator"] == "Dr._Who_x"
    row = c.get("/api/audit").json()["rows"][0]
    assert row["run_id"] == run["run_id"] and row["input_sha256"] == digest and row["operator"] == "Dr._Who_x"
    assert row["checkpoint_sha256"] == PROVENANCE["checkpoint_sha256"] and row["knowledge_base_hash"] == "kb456"


def test_keep_uploads_keeps_the_file(make) -> None:
    c, state, seen = make(keep_uploads=True)
    run = c.post("/api/analyze", files={"file": ("a.edf", b"abc")}).json()       # synchronous form
    assert run["status"] == "completed" and run["input"]["kept"] is True
    assert Path(seen["paths"][0]).exists()


def test_operator_header_on_path_runs(make, tmp_path: Path) -> None:
    c, state, _ = make()
    f = tmp_path / "rec.edf"
    f.write_bytes(b"123")
    run = c.post("/api/analyze_path", json={"path": str(f)}, headers={"X-Operator": "reviewer-01"}).json()
    assert run["operator"] == "reviewer-01" and run["source"] == "path" and run["input"]["sha256"] == hashlib.sha256(b"123").hexdigest()
    assert f.exists()                               # a server-side file is never deleted
    assert c.post("/api/analyze_path", json={"path": str(f)}).json()["operator"] == "unspecified"


def test_cancel_a_running_run(make) -> None:
    gate = threading.Event()
    c, state, seen = make(gate=gate)
    rid = c.post("/api/analyze", files={"file": ("a.edf", b"abc")}, data={"mode": "async"}).json()["run_id"]
    running = _wait(c, rid, until=("running",))
    assert running["stage"] == "load_model"
    assert c.post(f"/api/runs/{rid}/cancel").json()["cancel_requested"] is True
    gate.set()
    run = _wait(c, rid)
    assert run["status"] == "cancelled" and run["error"]["status_code"] == 499
    stages = {s["name"]: s["status"] for s in run["stages"]}
    assert stages["load_model"] == "cancelled" and stages["report"] == "pending"
    assert not list((state.work_dir / "uploads").iterdir()) and not seen["work"][0].exists()
    assert c.post(f"/api/runs/{rid}/cancel").status_code == 409        # already finished


def test_cancel_a_queued_run_before_it_starts(make) -> None:
    gate = threading.Event()
    c, _, seen = make(gate=gate, max_concurrent=1)
    first = c.post("/api/analyze", files={"file": ("a.edf", b"1")}, data={"mode": "async"}).json()["run_id"]
    _wait(c, first, until=("running",))
    second = c.post("/api/analyze", files={"file": ("b.edf", b"2")}, data={"mode": "async"})
    assert second.status_code == 202 and second.json()["queued_behind"] >= 1
    sid = second.json()["run_id"]
    assert c.get(f"/api/runs/{sid}").json()["status"] == "queued"
    c.post(f"/api/runs/{sid}/cancel")
    assert c.get(f"/api/runs/{sid}").json()["status"] == "cancelled"
    gate.set()
    assert _wait(c, first)["status"] == "completed"
    assert len(seen["paths"]) == 1                  # the cancelled run never reached the pipeline


def test_a_real_predict_type_error_is_a_failure_not_a_silent_retry(make, tmp_path: Path) -> None:
    c, state, _ = make()
    calls = []

    def bad(req, progress=None, work=None):
        calls.append(1)
        raise TypeError("bug inside predict")

    app = FastAPI()
    ui.register_ui(app, state, cfg=types.SimpleNamespace(api=types.SimpleNamespace(max_upload_mb=1, max_runs=5), agent=types.SimpleNamespace(disclaimer="D")),
                   montage=types.SimpleNamespace(name="m", n_channels=1), request_model=Req, predict=bad,
                   recommend=lambda p: Rec(), report=lambda *a: None, errors=lambda e: (_ for _ in ()).throw(e))
    f = tmp_path / "x.edf"
    f.write_bytes(b"1")
    r = TestClient(app, raise_server_exceptions=False).post("/api/analyze_path", json={"path": str(f)})
    assert r.status_code == 500 and "TypeError" in r.json()["detail"] and calls == [1]


def test_run_cancelled_from_inside_the_pipeline_is_recorded(make, tmp_path: Path) -> None:
    c, state, _ = make()

    def cancels(req, progress=None, work=None):
        raise RunCancelled("cancelled before features")

    app = FastAPI()
    ui.register_ui(app, state, cfg=types.SimpleNamespace(api=types.SimpleNamespace(max_upload_mb=1, max_runs=5), agent=types.SimpleNamespace(disclaimer="D")),
                   montage=types.SimpleNamespace(name="m", n_channels=1), request_model=Req, predict=cancels,
                   recommend=lambda p: Rec(), report=lambda *a: None, errors=lambda e: e)
    f = tmp_path / "y.edf"
    f.write_bytes(b"1")
    cl = TestClient(app)
    assert cl.post("/api/analyze_path", json={"path": str(f)}).status_code == 499
    assert cl.get("/api/runs").json()["runs"][0]["status"] == "cancelled"


def test_experiments_endpoint_hides_paths_and_per_subject_data(make, tmp_path: Path) -> None:
    bundle = tmp_path / "bundle-x"
    bundle.mkdir()
    (bundle / "bundle.json").write_text(json.dumps({"synthetic": True, "models": {"cnn+gcn+transformer": {
        "final_checkpoint": str(tmp_path / "secret" / "final.pt"), "oof_probabilities": {"s1": [1, 0]},
        "test_probabilities": {"s2": [0, 1]}, "kind": "fusion"}}}))
    (bundle / "fig_comparison.png").write_bytes(b"\x89PNG fake")
    c, _, _ = make(bundle=bundle)
    j = c.get("/api/experiments").json()
    m = j["bundle"]["models"]["cnn+gcn+transformer"]
    assert j["available"] and m["final_checkpoint"] == "final.pt" and "oof_probabilities" not in m and "test_probabilities" not in m
    assert str(tmp_path) not in json.dumps(j)
    assert c.get("/api/experiments/figures/fig_comparison.png").status_code == 200
    for bad in ("..%2fbundle.json", "bundle.json", "fig_x.svg"):
        assert c.get(f"/api/experiments/figures/{bad}").status_code == 404


def test_benchmark_endpoint_marks_simulated_raters(make, tmp_path: Path) -> None:
    pk = tmp_path / "benchmark" / "rating_packet_x"
    pk.mkdir(parents=True)
    (pk / "results_simulated.json").write_text(json.dumps({"simulated": True, "watermark": "SIMULATED RATERS - NOT CLINICAL DATA"}))
    c, _, _ = make()
    j = c.get("/api/benchmark").json()
    assert j["automated"] is None and j["raters"][0]["simulated"] is True
    assert j["raters"][0]["watermark"] == "SIMULATED RATERS - NOT CLINICAL DATA"


def test_static_whitelist_and_csp(make) -> None:
    c, _, _ = make()
    for name in ("app.js", "dom.js", "fmt.js", "charts.js", "app.css"):
        r = c.get(f"/static/{name}")
        assert r.status_code == 200, name
    assert c.get("/static/app.js").headers["content-type"].startswith("text/javascript")
    for bad in ("fmt.test.mjs", "..%2fui.py", "index.html", "x.json"):
        assert c.get(f"/static/{bad}").status_code == 404, bad
    csp = c.get("/").headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp and "frame-ancestors 'none'" in csp
    assert c.get("/api/runs/abc/report").status_code in (400, 404)


def test_pipeline_and_about_content() -> None:
    from qeeg_pipeline.api.about import about, pipeline
    from qeeg_pipeline.config import load_config
    cfg = load_config(profile="synthetic_protocol32")
    m = load_montage(cfg.data.montage)
    p = pipeline(cfg, m)
    names = [s["id"] for s in p["stages"]]
    assert names[0] == "validate" and names[-1] == "report" and p["config_hash"] == cfg.hash
    filt = next(s for s in p["stages"] if s["id"] == "filter")["params"]
    assert filt["band-pass"] == f"{cfg.preprocess.bandpass_hz[0]}-{cfg.preprocess.bandpass_hz[1]} Hz"
    assert str(m.n_channels) in next(s for s in p["stages"] if s["id"] == "validate")["params"]["montage"]
    a = about()
    text = json.dumps(a).lower()
    assert all(f["status"].startswith(("planned", "needs")) for f in a["future_plans"])
    assert "kappa" in text and "aiims patna" in text and "synthetic" in text and "not clinical certainty" in text
    for hype in ("revolutionary", "state-of-the-art", "guarantee", "!"):
        assert hype not in text


def test_the_requested_subject_is_recorded_even_without_a_result(make) -> None:
    gate = threading.Event()
    c, _, _ = make(gate=gate)
    rid = c.post("/api/analyze", files={"file": ("a.edf", b"abc")}, data={"mode": "async", "subject_id": "sub-77"}).json()["run_id"]
    _wait(c, rid, until=("running",))
    c.post(f"/api/runs/{rid}/cancel")
    gate.set()
    assert _wait(c, rid)["status"] == "cancelled"
    assert c.get("/api/runs").json()["runs"][0]["subject_id"] == "sub-77"
    assert c.get("/api/audit").json()["rows"][0]["subject_id"] == "sub-77"
