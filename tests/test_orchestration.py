"""WU-31: the n8n workflow JSON parses with consistent connections and error wiring; run_pipeline.py turns
one file into a report through a live server; the error branch is exercised with a corrupt file."""
from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

from qeeg_pipeline.api.app import create_app
from qeeg_pipeline.paths import REPO_ROOT

WORKFLOW = REPO_ROOT / "orchestration" / "n8n" / "qeeg_pipeline_workflow.json"
API_PATHS = {"/validate", "/preprocess", "/features", "/predict", "/recommend", "/report"}


def test_workflow_json_structure() -> None:
    wf = json.loads(WORKFLOW.read_text(encoding="utf-8"))
    names = [n["name"] for n in wf["nodes"]]
    assert len(names) == len(set(names)), "node names must be unique"
    for src, outs in wf["connections"].items():
        assert src in names, f"connection from unknown node {src}"
        for branch in outs["main"]:
            for c in branch:
                assert c["node"] in names, f"{src} -> unknown node {c['node']}"
    http_nodes = [n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.httpRequest"]
    assert len(http_nodes) == 6
    for n in http_nodes:
        assert n.get("onError") == "continueErrorOutput", n["name"]
        outs = wf["connections"][n["name"]]["main"]
        assert len(outs) == 2 and outs[1][0]["node"] == "Record error", f"{n['name']} error output not wired"
        path = "/" + n["parameters"]["url"].rsplit("/", 1)[-1].rstrip(" }")
        assert path in API_PATHS, n["parameters"]["url"]
    trigger = [n for n in wf["nodes"] if n["type"].endswith("localFileTrigger")]
    assert len(trigger) == 1 and "add" in trigger[0]["parameters"]["events"]
    assert wf["connections"]["Valid?"]["main"][1][0]["node"] == "Record error"
    assert wf["connections"]["Record error"]["main"][0][0]["node"] == "Error to file"
    assert wf["connections"]["Error to file"]["main"][0][0]["node"] == "Save error"


@pytest.fixture(scope="module")
def live_server(trained_model, tmp_path_factory):
    import uvicorn
    tm = trained_model
    work = tmp_path_factory.mktemp("pipework")
    cfg = tm["cfg"].model_copy(update={"api": tm["cfg"].api.model_copy(update={
        "work_dir": str(work), "reports_dir": str(work / "reports"), "allowed_input_roots": ["data", str(tm["dir"]), str(work)]})})
    app = create_app(cfg, tm["montage"], checkpoint_path=tm["ckpt"], reference_stats_path=tm["stats_path"])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    yield {"url": f"http://127.0.0.1:{port}", "dir": tm["dir"], "work": work}
    server.should_exit = True
    t.join(timeout=5)


def test_run_pipeline_file_to_report_and_error_branch(live_server, tmp_path: Path) -> None:
    import sys
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import run_pipeline
    meta = pd.read_csv(live_server["dir"] / "metadata.csv")
    file = live_server["dir"] / meta["path"][0]
    out, errors = tmp_path / "out", tmp_path / "errors"
    res = run_pipeline.run(file, live_server["url"], out, errors, None, True)
    assert res["ok"], res
    report = Path(res["report"])
    assert report.exists() and report.name == f"{file.stem}_report.html" and "SYNTHETIC DATA" in report.read_text(encoding="utf-8")
    assert (out / f"{file.stem}_prediction.json").exists() and (out / f"{file.stem}_recommendation.json").exists()
    assert set(res["timing_s"]) >= {"validate", "preprocess", "features", "predict", "recommend", "report", "total"}
    assert not errors.exists()
    # error branch: a corrupt file fails at validate and is recorded with stage + file + reason
    bad = live_server["work"] / "broken.edf"
    bad.write_bytes(b"this is not an EDF")
    res2 = run_pipeline.run(bad, live_server["url"], out, errors, None, True)
    assert not res2["ok"] and res2["stage"] == "validate"
    err = json.loads(Path(res2["error_file"]).read_text(encoding="utf-8"))
    assert err["stage"] == "validate" and err["file"] == str(bad) and "could not be read" in err["detail"]
    assert Path(res2["error_file"]).name == "broken_validate.json"
    # exit code 2 through main()
    assert run_pipeline.main(["--file", str(bad), "--base-url", live_server["url"], "--out", str(out), "--errors", str(errors)]) == 2
