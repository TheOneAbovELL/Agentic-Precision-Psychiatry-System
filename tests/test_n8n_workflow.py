import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from qeeg_pipeline.utils.names import SAFE_NAME

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def test_generated_workflow_is_valid_and_committed_matches_generator():
    gen, val = _load("build_n8n_workflow"), _load("validate_n8n_workflow")
    assert val.validate(gen.doc) == []
    assert json.loads(gen.OUT.read_text(encoding="utf-8")) == json.loads(json.dumps(gen.doc)), "re-run scripts/build_n8n_workflow.py"


def _normalise_assignments() -> dict:
    gen = _load("build_n8n_workflow")
    node = next(n for n in gen.doc["nodes"] if n["name"] == "Normalize request")
    return {a["name"]: a["value"] for a in node["parameters"]["assignments"]["assignments"]}


def test_every_file_name_uses_a_sanitised_subject_id():
    """Audit M5 (kept from the retired stage-wise workflow): request-controlled ids never reach a file name raw."""
    gen = _load("build_n8n_workflow")
    names = [n["parameters"]["fileName"] for n in gen.doc["nodes"]
             if n["type"] == "n8n-nodes-base.readWriteFile" and str(n["parameters"].get("fileName", "")).startswith("=")]
    assert len(names) == 3
    for expr in names:
        assert "replace(/[^A-Za-z0-9_.-]+/g" in expr or "$('Format failure').item.json.subject_id" in expr, expr
    assert "replace(/[^A-Za-z0-9_.-]+/g" in _normalise_assignments()["subject_id"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("body_id, path, expected", [
    ("../../etc/passwd", "", "etc_passwd"),
    (r"..\..\win", "", "win"),
    ("Patient 01", "", "Patient_01"),
    (None, "C:/data/watched/sub-007.edf", "sub-007"),
    (None, "/data/watched/../x y.edf", "x_y"),
    ("....", "", "subject"),
    ("a" * 200, "", "a" * 64),
])
def test_subject_id_expression_evaluates_to_a_safe_name(body_id, path, expected):
    """Evaluate the n8n expression itself in Node (the same JavaScript n8n runs) and check the API's rule."""
    expr = _normalise_assignments()["subject_id"]
    assert expr.startswith("={{ ") and expr.endswith(" }}")
    js = expr[4:-3]
    payload = {"body": {"path": path, **({"subject_id": body_id} if body_id is not None else {})}}
    script = "const $json = " + json.dumps(payload) + "; process.stdout.write(String(" + js + "));"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert out.stdout == expected
    assert SAFE_NAME.match(out.stdout) and ".." not in out.stdout


def test_validator_catches_problems():
    val = _load("validate_n8n_workflow")
    bad = {"nodes": [{"id": "1", "name": "A", "type": "n8n-nodes-base.set", "typeVersion": 1, "position": [0, 0], "parameters": {}}],
           "connections": {"A": {"main": [[{"node": "ghost", "type": "main", "index": 0}]]}}}
    errs = val.validate(bad)
    assert any("unknown node" in e for e in errs) and any("no trigger" in e for e in errs)
