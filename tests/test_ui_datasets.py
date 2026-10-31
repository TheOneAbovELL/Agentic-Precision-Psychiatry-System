"""Web workflow for new data (api/datasets.py) and clinician-entered rating scales on runs (api/ui.py)."""
from __future__ import annotations

import json
import shutil
import time
import types
import uuid
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from qeeg_pipeline import onboarding as ob  # noqa: E402
from qeeg_pipeline.api import ui  # noqa: E402
from qeeg_pipeline.api.datasets import register_datasets  # noqa: E402
from qeeg_pipeline.paths import CONFIG_DIR, REPO_ROOT  # noqa: E402
from tests.test_ui_runs import Rec, Req, _wait  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    state = types.SimpleNamespace(work_dir=tmp_path / "work", checkpoint=None)
    app = FastAPI()
    register_datasets(app, state, types.SimpleNamespace())
    return TestClient(app)


@pytest.fixture()
def real_dataset():
    """A data set under the real data/datasets (the job's child process resolves names there); removed afterwards."""
    name = f"pytest_ui_{uuid.uuid4().hex[:6]}"
    yield name
    shutil.rmtree(ob.DATASETS_DIR / name, ignore_errors=True)
    (CONFIG_DIR / "profiles" / f"ds_{name}.yaml").unlink(missing_ok=True)
    for d in (REPO_ROOT / "data" / "metadata" / f"ds_{name}",):
        shutil.rmtree(d, ignore_errors=True)


def test_create_list_and_detail(client, real_dataset) -> None:
    assert client.post("/api/datasets", json={"name": "../evil"}).status_code == 400
    r = client.post("/api/datasets", json={"name": real_dataset})
    assert r.status_code == 201 and Path(r.json()["folder"]).is_dir()
    assert client.post("/api/datasets", json={"name": real_dataset}).status_code == 409        # exists, not empty
    listing = client.get("/api/datasets").json()
    assert real_dataset in [d["name"] for d in listing["datasets"]] and ".vhdr" in listing["formats"]
    d = client.get(f"/api/datasets/{real_dataset}").json()
    assert d["spec"]["montage"] == "auto" and d["readiness"] is None
    assert client.get("/api/datasets/nope_missing").status_code == 404
    assert client.post("/api/datasets/nope_missing/check").status_code == 404


def test_check_job_runs_the_cli_and_reports_its_verdict(client, real_dataset) -> None:
    client.post("/api/datasets", json={"name": real_dataset})
    j = client.post(f"/api/datasets/{real_dataset}/check")
    assert j.status_code == 202
    jid = j.json()["job_id"]
    t0 = time.time()
    while (s := client.get(f"/api/jobs/{jid}").json())["status"] == "running":
        assert time.time() - t0 < 180, s
        time.sleep(0.3)
    assert s["status"] == "not_ready" and s["returncode"] == 2                     # no recordings -> BLOCKED
    assert any("no recordings found" in line for line in s["log"])
    d = client.get(f"/api/datasets/{real_dataset}").json()
    assert d["readiness"]["verdict"] == "BLOCKED"
    assert client.post(f"/api/jobs/{jid}/cancel").status_code == 409                # already finished
    assert client.get("/api/jobs/0123456789ab").status_code == 404
    assert client.post(f"/api/datasets/{real_dataset}/train", json={"scope": "huge"}).status_code == 400


def test_models_list_and_activation(client, tmp_path, monkeypatch) -> None:
    rows = client.get("/api/models").json()
    assert any(m["name"].startswith("bundle-synthetic_protocol32") for m in rows["models"])
    m = next(m for m in rows["models"] if m["name"].startswith("bundle-synthetic_protocol32"))
    assert m["synthetic"] is True and m["primary_macro_f1"] is not None and "node_definition" in m
    monkeypatch.setattr(ob, "ACTIVE_FILE", tmp_path / "ACTIVE")
    r = client.post(f"/api/models/{m['name']}/activate", json={"restart": True})
    assert r.status_code == 200 and r.json()["restarting"] is False                   # not under start.py: never exits
    assert (tmp_path / "ACTIVE").read_text(encoding="utf-8").strip() == m["name"]
    assert client.post("/api/models/..%2Fx/activate", json={}).status_code in (400, 404)
    assert client.post("/api/models/bundle-does-not-exist/activate", json={}).status_code == 404


def _run_client(tmp_path):
    seen = {}
    reports = tmp_path / "reports"
    reports.mkdir()
    state = types.SimpleNamespace(work_dir=tmp_path / "work", reports_dir=reports, checkpoint_meta={"x": 1}, checkpoint=None,
                                  provenance={}, registry=None, resolve_input=lambda p: Path(p),
                                  kb=types.SimpleNamespace(status="DRAFT", mode="development", watermark=True, watermark_text="W"))
    cfg = types.SimpleNamespace(api=types.SimpleNamespace(max_upload_mb=1, max_runs=50, max_concurrent_runs=1, keep_uploads=False,
                                                          results_dir=None),
                                agent=types.SimpleNamespace(disclaimer="D"), resolve=lambda p: tmp_path / p)

    def predict(req, progress=None, work=None):
        progress("model")
        return types.SimpleNamespace(to_dict=lambda: {"subject_id": "S1", "predicted_subtype": "ca_plus", "model_confidence": 0.8,
                                                      "synthetic": True, "qc": {"status": "ok"}})

    def report(p, r, n, run_id=None):
        seen["pred"] = p
        path = reports / f"{n}.html"
        path.write_text("<html>r</html>")
        return types.SimpleNamespace(model_dump=lambda: {"html_path": str(path), "watermarked": True})

    app = FastAPI()
    ui.register_ui(app, state, cfg=cfg, montage=types.SimpleNamespace(name="m", n_channels=8), request_model=Req,
                   predict=predict, recommend=lambda p: Rec(), report=report, errors=lambda e: e)
    return TestClient(app), seen


def test_rating_scales_are_validated_recorded_and_reach_the_report(tmp_path) -> None:
    c, seen = _run_client(tmp_path)
    bad = c.post("/api/analyze", files={"file": ("x.edf", b"x")}, data={"ham_a_total": "57"})
    assert bad.status_code == 422 and "HAM-A" in bad.json()["detail"]
    assert c.post("/api/analyze", files={"file": ("x.edf", b"x")}, data={"madrs_total": "12.5"}).status_code == 422
    assert not list((tmp_path / "work" / "uploads").glob("*")) if (tmp_path / "work" / "uploads").exists() else True
    r = c.post("/api/analyze", files={"file": ("x.edf", b"x")}, data={"mode": "async", "ham_a_total": "18", "madrs_total": "27"})
    run = _wait(c, r.json()["run_id"])
    assert run["status"] == "completed"
    assert run["clinical"] == [{"key": "ham_a_total", "title": "HAM-A", "value": 18, "max": 56},
                               {"key": "madrs_total", "title": "MADRS", "value": 27, "max": 60}]
    assert seen["pred"]["clinical_scales"] == run["clinical"]
    assert c.get("/api/runs").json()["runs"][0]["clinical"] == run["clinical"]


def test_report_shows_scales_and_cortical_nodes() -> None:
    import numpy as np

    from qeeg_pipeline.recommendation.report import lobe_matrix
    names = ["a-lh", "b-lh", "a-rh", "b-rh"]
    lobes = {"a-lh": "frontal", "b-lh": "frontal", "a-rh": "frontal", "b-rh": "occipital"}
    m = np.array([[0, .2, .4, .6], [.2, 0, .1, .3], [.4, .1, 0, .5], [.6, .3, .5, 0]])
    out, groups = lobe_matrix(m, names, lobes)
    assert groups == ["frontal-lh", "frontal-rh", "occipital-rh"]
    assert out[0, 0] == pytest.approx(0.2) and out[0, 1] == pytest.approx(0.25) and out[1, 2] == pytest.approx(0.5)
    assert json.dumps(groups)
