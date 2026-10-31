"""The one-command launcher picks the right run, profile and montage (start.py)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from qeeg_pipeline.paths import REPO_ROOT

_spec = importlib.util.spec_from_file_location("start_under_test", REPO_ROOT / "start.py")
start = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(start)


def _run(root: Path, name: str, *, bundle: dict | None = None, montage: str | None = None, age_s: float = 0) -> Path:
    d = root / "experiments" / name
    d.mkdir(parents=True)
    (d / "cnn_final_best.pt").write_bytes(b"x")
    (d / "cnn+gcn+transformer_final_best.pt").write_bytes(b"x")
    if bundle is not None:
        (d / "bundle.json").write_text(json.dumps(bundle))
    if montage:
        (d / "config.json").write_text(json.dumps({"data": {"montage": montage}}))
    t = time.time() - age_s
    os.utime(d, (t, t))
    return d


def test_results_bundles_are_preferred_and_carry_their_profile(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(start, "REPO", tmp_path)
    bundle = _run(tmp_path, "bundle-a", bundle={"profile": "synthetic_protocol32"}, montage="std32_1010", age_s=500)
    _run(tmp_path, "experiments-newer", montage="std19_1020", age_s=0)
    runs = start.run_dirs()
    assert runs[0] == bundle                       # older, but a results bundle
    assert start.run_profile(bundle) == "synthetic_protocol32" and start.run_profile(runs[1]) is None
    assert start.pick_checkpoint(bundle).name == "cnn+gcn+transformer_final_best.pt"
    assert start.run_montage(bundle) == "std32_1010"


def test_check_prints_the_plan_without_starting_anything() -> None:
    out = subprocess.run([sys.executable, str(REPO_ROOT / "start.py"), "--check", "--no-browser", "--no-model"],
                         capture_output=True, text=True, timeout=300, cwd=REPO_ROOT)
    assert out.returncode == 0, out.stderr
    assert "would run" in out.stdout and "uvicorn" in out.stdout and "profile:    synthetic_protocol32" in out.stdout
