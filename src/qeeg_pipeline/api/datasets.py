"""Data sets, training jobs and trained models for the web UI: the onboarding workflow without a terminal.

    GET  /api/datasets                      data sets under data/datasets with their last readiness verdict
    POST /api/datasets            {name}    create data/datasets/<name>/ with the templates
    GET  /api/datasets/{name}               readiness report, manifest, last training
    POST /api/datasets/{name}/check         background job: scripts/onboard_dataset.py check <name>
    POST /api/datasets/{name}/train {quick, scope}   background job: scripts/onboard_dataset.py train <name>
    GET  /api/jobs, GET /api/jobs/{id}, POST /api/jobs/{id}/cancel
    GET  /api/models                        results bundles (synthetic flag, primary endpoint, active / served)
    POST /api/models/{name}/activate {restart}       make a bundle the served model (experiments/ACTIVE)

Jobs run the same command-line script in a child process (one training at a time), so a long training never
blocks the server and Cancel simply ends the process. Their output is kept (last lines) and the stage is read from
the script's ``=== stage <name>`` lines. ``restart`` asks ``start.py`` to restart the server on the new model (exit
code 3, only when the server runs under start.py's supervision, ``QEEG_SUPERVISED=1``).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from qeeg_pipeline.paths import REPO_ROOT

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")
BUNDLE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}$")
RESTART_CODE = 3
STAGE_LINE = re.compile(r"^(?:=== stage |\.\.\. )(?P<stage>[\w:.-]+)\s*$")


class NewDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    quick: bool = False
    scope: str | None = None


class ActivateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    restart: bool = False


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Job:
    def __init__(self, kind: str, dataset: str, cmd: list[str]) -> None:
        self.id, self.kind, self.dataset, self.cmd = uuid.uuid4().hex[:12], kind, dataset, cmd
        self.status: str = "running"
        self.stage: str | None = None
        self.returncode: int | None = None
        self.started_at: str = _now()
        self.finished_at: str | None = None
        self.log: deque[str] = deque(maxlen=400)
        self.proc: subprocess.Popen | None = None
        self.cancelled = False

    def to_dict(self, log_lines: int = 200) -> dict[str, Any]:
        return {"job_id": self.id, "kind": self.kind, "dataset": self.dataset, "status": self.status, "stage": self.stage,
                "returncode": self.returncode, "started_at": self.started_at, "finished_at": self.finished_at,
                "log": list(self.log)[-log_lines:] if log_lines else []}


class JobManager:
    def __init__(self, work_dir: Path) -> None:
        self.dir = Path(work_dir) / "jobs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def start(self, kind: str, dataset: str, extra: list[str]) -> Job:
        with self.lock:
            busy = [j for j in self.jobs.values() if j.status == "running" and (j.kind == "train" or j.dataset == dataset)]
            if busy:
                raise HTTPException(409, f"job {busy[0].id} ({busy[0].kind} {busy[0].dataset}) is still running")
            cmd = [sys.executable, str(REPO_ROOT / "scripts" / "onboard_dataset.py"), kind, dataset, *extra]
            job = Job(kind, dataset, cmd)
            self.jobs[job.id] = job
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        job.proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", creationflags=flags)
        threading.Thread(target=self._pump, args=(job,), daemon=True, name=f"job-{job.id}").start()
        return job

    def _pump(self, job: Job) -> None:
        assert job.proc is not None and job.proc.stdout is not None
        for line in job.proc.stdout:
            line = line.rstrip("\n")
            job.log.append(line)
            m = STAGE_LINE.match(line)
            if m:
                job.stage = m.group("stage")
        job.returncode = job.proc.wait()
        job.finished_at = _now()
        job.status = "cancelled" if job.cancelled else ("completed" if job.returncode == 0 else
                                                        "not_ready" if job.returncode == 2 else "failed")
        (self.dir / f"{job.id}.json").write_text(json.dumps(job.to_dict(400), indent=1), encoding="utf-8")

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            p = self.dir / f"{job_id}.json"
            if re.fullmatch(r"[0-9a-f]{12}", job_id or "") and p.is_file():
                d = json.loads(p.read_text(encoding="utf-8"))
                job = Job(d["kind"], d["dataset"], [])
                job.__dict__.update({"id": d["job_id"], "status": d["status"], "stage": d["stage"], "returncode": d["returncode"],
                                     "started_at": d["started_at"], "finished_at": d["finished_at"]})
                job.log.extend(d.get("log") or [])
                return job
            raise HTTPException(404, "job not found")
        return job

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.status != "running" or job.proc is None:
            raise HTTPException(409, f"job is {job.status}")
        job.cancelled = True
        job.proc.terminate()
        return job


def _bundle_summary(d: Path, active: Path | None, served: Path | None) -> dict[str, Any] | None:
    try:
        b = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pe = b.get("primary_endpoint") or {}
    return {"name": d.name, "cohort": b.get("cohort"), "profile": b.get("profile"), "created_utc": b.get("created_utc"),
            "synthetic": b.get("synthetic"), "quick": b.get("quick"), "scope": b.get("scope", "full"),
            "montage": b.get("montage"), "n_channels": b.get("n_channels"), "node_definition": b.get("node_definition", "electrode"),
            "n_subjects": b.get("n_subjects"), "class_names": b.get("class_names"), "label_provenance": b.get("label_provenance"),
            "primary_macro_f1": pe.get("macro_f1"), "primary_ci": [pe.get("ci_low"), pe.get("ci_high")],
            "chance": pe.get("chance"), "problem": bundle_problem(d), "active": active is not None and d.resolve() == active.resolve(),
            "served": served is not None and d.resolve() == served.resolve()}


def bundle_problem(d: Path) -> str | None:
    """Why the current code and configuration cannot serve this bundle, or None."""
    from qeeg_pipeline.config import load_config
    from qeeg_pipeline.config.schema import ConfigError
    from qeeg_pipeline.montage import MontageError, load_montage
    from qeeg_pipeline.training.trainer import checkpoint_problem
    try:
        b = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
        cfg = load_config(profile=b["profile"], overrides={"data.montage": b["montage"]})
        return checkpoint_problem(d / b["final_checkpoint"], cfg, load_montage(b["montage"]))
    except (OSError, ValueError, KeyError, ConfigError, MontageError) as exc:
        return f"{d.name}: {exc}"


def register_datasets(app: FastAPI, state: Any, cfg: Any) -> JobManager:
    from qeeg_pipeline import onboarding as ob

    jobs = JobManager(Path(state.work_dir))

    def _name(name: str) -> str:
        if not NAME.match(name or ""):
            raise HTTPException(400, "data-set names are letters, digits, _ or - (max 48)")
        return name

    @app.get("/api/datasets")
    def datasets() -> dict[str, Any]:
        from qeeg_pipeline.cortical import fsaverage_dir
        from qeeg_pipeline.data.loader import SUPPORTED_SUFFIXES
        return {"root": str(ob.DATASETS_DIR), "datasets": ob.list_datasets(), "formats": sorted(SUPPORTED_SUFFIXES),
                "anatomy_template": fsaverage_dir() is not None}

    @app.post("/api/datasets", status_code=201)
    def create_dataset(req: NewDataset) -> dict[str, Any]:
        try:
            folder = ob.new_dataset(_name(req.name))
        except ob.OnboardingError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"name": req.name, "folder": str(folder), "next": "copy recordings into recordings/, fill participants.csv, "
                "then run the check"}

    @app.get("/api/datasets/{name}")
    def dataset(name: str) -> dict[str, Any]:
        folder = ob.DATASETS_DIR / _name(name)
        if not folder.is_dir():
            raise HTTPException(404, "data set not found")
        rj, lt = folder / ob.ONBOARDING_DIR / "readiness.json", folder / ob.ONBOARDING_DIR / "last_training.json"
        try:
            spec = ob.load_spec(folder).model_dump()
            spec_error = None
        except ob.OnboardingError as exc:
            spec, spec_error = None, str(exc)
        return {"name": name, "folder": str(folder), "spec": spec, "spec_error": spec_error,
                "readiness": json.loads(rj.read_text(encoding="utf-8")) if rj.exists() else None,
                "last_training": json.loads(lt.read_text(encoding="utf-8")) if lt.exists() else None}

    @app.post("/api/datasets/{name}/check", status_code=202)
    def check_dataset(name: str) -> dict[str, Any]:
        if not (ob.DATASETS_DIR / _name(name)).is_dir():
            raise HTTPException(404, "data set not found")
        return jobs.start("check", name, []).to_dict(0)

    @app.post("/api/datasets/{name}/train", status_code=202)
    def train_dataset(name: str, req: TrainRequest) -> dict[str, Any]:
        if not (ob.DATASETS_DIR / _name(name)).is_dir():
            raise HTTPException(404, "data set not found")
        if req.scope not in (None, "core", "full"):
            raise HTTPException(400, "scope must be core or full")
        extra = (["--quick"] if req.quick else []) + (["--scope", req.scope] if req.scope else [])
        return jobs.start("train", name, extra).to_dict(0)

    @app.get("/api/jobs")
    def job_list() -> dict[str, Any]:
        return {"jobs": [j.to_dict(0) for j in sorted(jobs.jobs.values(), key=lambda j: j.started_at, reverse=True)]}

    @app.get("/api/jobs/{job_id}")
    def job_detail(job_id: str) -> dict[str, Any]:
        return jobs.get(job_id).to_dict()

    @app.post("/api/jobs/{job_id}/cancel")
    def job_cancel(job_id: str) -> dict[str, Any]:
        return jobs.cancel(job_id).to_dict(0)

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        root = REPO_ROOT / "experiments"
        active = ob.active_bundle()
        served = Path(state.checkpoint).parent if getattr(state, "checkpoint", None) else None
        rows = [s for d in sorted(root.glob("bundle-*"), key=lambda p: p.stat().st_mtime, reverse=True)
                if d.is_dir() and (s := _bundle_summary(d, active, served))]
        return {"models": rows, "active": active.name if active else None, "served": served.name if served else None,
                "supervised": os.environ.get("QEEG_SUPERVISED") == "1"}

    @app.post("/api/models/{name}/activate")
    def activate(name: str, req: ActivateRequest) -> dict[str, Any]:
        if not BUNDLE_NAME.match(name or "") or ".." in name:
            raise HTTPException(400, "invalid bundle name")
        d = REPO_ROOT / "experiments" / name
        if (d / "bundle.json").exists() and (problem := bundle_problem(d)):
            raise HTTPException(409, f"this model cannot be served: {problem}")
        try:
            ob.set_active(d)
        except ob.OnboardingError as exc:
            raise HTTPException(404, str(exc)) from exc
        restart = req.restart and os.environ.get("QEEG_SUPERVISED") == "1"
        if restart:
            threading.Timer(1.0, lambda: os._exit(RESTART_CODE)).start()
        return {"active": name, "restarting": restart,
                "message": "restarting on the new model" if restart else "restart the application (python start.py) to serve it"}

    return jobs
