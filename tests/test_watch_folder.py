"""WU-53 / D-025: the watch-folder runner reproduces the n8n workflow's chain, outputs and failure semantics."""
from __future__ import annotations

import importlib.util
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

from qeeg_pipeline.api.app import create_app
from qeeg_pipeline.paths import REPO_ROOT

_spec = importlib.util.spec_from_file_location("watch_folder", REPO_ROOT / "scripts" / "watch_folder.py")
wf = importlib.util.module_from_spec(_spec)
sys.modules["watch_folder"] = wf          # dataclasses resolve their module through sys.modules
_spec.loader.exec_module(wf)


def _serve(app):
    import uvicorn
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
    return server, t, f"http://127.0.0.1:{port}"


@pytest.fixture(scope="module")
def servers(trained_model, tmp_path_factory):
    tm = trained_model
    work = tmp_path_factory.mktemp("watchwork")
    cfg = tm["cfg"].model_copy(update={"api": tm["cfg"].api.model_copy(update={
        "work_dir": str(work / "api"), "reports_dir": str(work / "reports"), "allowed_input_roots": [str(work), str(tm["dir"])]})})
    ready = _serve(create_app(cfg, tm["montage"], checkpoint_path=tm["ckpt"], reference_stats_path=tm["stats_path"]))
    no_model = _serve(create_app(cfg, tm["montage"], checkpoint_path=None, reference_stats_path=tm["stats_path"]))
    meta = pd.read_csv(tm["dir"] / "metadata.csv")
    yield {"url": ready[2], "no_model_url": no_model[2], "work": work, "file": tm["dir"] / meta["path"][0]}
    for server, t, _ in (ready, no_model):
        server.should_exit = True
        t.join(timeout=5)


def _cfg(url: str, out: Path) -> object:
    return wf.RunnerConfig(api_url=url, api_key="", output_folder=out, notify_url="", health_tries=2, health_wait_s=0.05,
                           analyze_tries=1, analyze_wait_s=0.05)


def test_success_writes_summary_and_report(servers, tmp_path: Path) -> None:
    src = servers["work"] / "Patient 01.edf"
    shutil.copy(servers["file"], src)
    res = wf.process(src, _cfg(servers["url"], tmp_path / "out"))
    assert res["ok"], res
    s = res["summary"]
    assert s["subject_id"] == "Patient_01" and s["status"] == "completed" and s["synthetic"] and s["watermarked"]
    assert Path(res["summary_file"]).name == f"Patient_01_{s['run_id']}_summary.json"
    html = Path(res["report_file"]).read_text(encoding="utf-8")
    assert 'id="watermark"' in html and "SYNTHETIC DATA" in html and "DRAFT KNOWLEDGE BASE" in html


def test_rejected_recording_writes_a_failure_file_without_retrying(servers, tmp_path: Path) -> None:
    bad = servers["work"] / "broken.edf"
    bad.write_bytes(b"not an edf")
    res = wf.process(bad, _cfg(servers["url"], tmp_path / "out"), subject_id="../../evil")
    assert not res["ok"]
    f = json.loads(Path(res["error_file"]).read_text(encoding="utf-8"))
    assert f["stage"] == "analyze" and "422" in f["reason"] and "could not be read" in f["reason"]
    assert f["subject_id"] == "evil" and f["requested_subject_id"] == "../../evil"     # sanitised for the file name
    assert Path(res["error_file"]).parent == tmp_path / "out" / "errors" and Path(res["error_file"]).name.startswith("evil_")
    assert "tries" not in f["reason"]                                                   # a 4xx answer is not retried


def test_api_down_and_no_model(servers, tmp_path: Path) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    res = wf.process(servers["file"], _cfg(dead, tmp_path / "out"))
    assert not res["ok"] and res["failure"]["stage"] == "health" and "after 2 tries" in res["failure"]["reason"]
    res = wf.process(servers["file"], _cfg(servers["no_model_url"], tmp_path / "out"))
    assert not res["ok"] and res["failure"]["stage"] == "model_ready" and res["failure"]["reason"] == "model checkpoint not loaded"


def test_watch_loop_ignores_existing_files_and_processes_new_ones(servers, tmp_path: Path) -> None:
    folder = servers["work"] / "watched"
    folder.mkdir()
    shutil.copy(servers["file"], folder / "old.edf")                    # present before watching starts: ignored
    stop = threading.Event()
    results: list = []
    t = threading.Thread(target=lambda: results.extend(wf.watch(folder, _cfg(servers["url"], tmp_path / "out"), poll_s=0.2,
                                                                 stop=stop)), daemon=True)
    t.start()
    time.sleep(0.5)
    shutil.copy(servers["file"], folder / "new_drop.edf")
    (folder / "notes.txt").write_text("ignored: not a recording")
    deadline = time.time() + 120
    while time.time() < deadline and not list((tmp_path / "out").glob("new_drop_*_summary.json")):
        time.sleep(0.3)
    stop.set()
    t.join(timeout=10)
    assert len(results) == 1 and results[0]["ok"] and results[0]["summary"]["subject_id"] == "new_drop"
    assert not list((tmp_path / "out").glob("old_*"))


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("value", ["../../etc/passwd", "Patient 01", "....", "a" * 200, "x..y", "ok-name_1.2", "  lead", "日本"])
def test_python_sanitise_matches_the_workflow_javascript(value: str) -> None:
    gen_spec = importlib.util.spec_from_file_location("build_n8n_workflow", REPO_ROOT / "scripts" / "build_n8n_workflow.py")
    gen = importlib.util.module_from_spec(gen_spec)
    gen_spec.loader.exec_module(gen)
    js = gen.sanitise("$json.v")
    out = subprocess.run(["node", "-e", f"const $json = {json.dumps({'v': value})}; process.stdout.write(String({js}));"],
                         capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert out.returncode == 0, out.stderr
    assert wf.sanitise(value) == out.stdout
