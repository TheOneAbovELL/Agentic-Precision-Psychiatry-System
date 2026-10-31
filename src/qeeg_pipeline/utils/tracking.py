"""Experiment tracker: every run gets ``experiments/<run_id>/`` with config, git hash, env, metrics."""
from __future__ import annotations

import json
import logging
import subprocess
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qeeg_pipeline.config.schema import ProjectConfig
from qeeg_pipeline.paths import REPO_ROOT
from qeeg_pipeline.utils.hardware import hardware_report, package_versions
from qeeg_pipeline.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def new_run_id(name: str = "run") -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in name)
    return f"{safe}-{stamp}-{uuid.uuid4().hex[:6]}"


def git_info(cwd: Path = REPO_ROOT) -> dict[str, Any]:
    """Commit hash, branch and dirty flag; never raises (no git, not a repo, etc.)."""
    def run(*args: str) -> str | None:
        try:
            res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10)
            return res.stdout.strip() if res.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    # tracked files only: the run folder this call is about to describe is itself new and untracked
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status)}


@dataclass
class Run:
    run_id: str
    dir: Path

    def path(self, name: str) -> Path:
        return self.dir / name

    def write_json(self, name: str, obj: Any) -> Path:
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")
        return p

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Append to ``metrics.jsonl`` and keep the latest values in ``metrics.json``."""
        row = {"step": step, **metrics} if step is not None else dict(metrics)
        with self.path("metrics.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        latest = json.loads(self.path("metrics.json").read_text(encoding="utf-8"))
        latest.update(metrics)
        self.write_json("metrics.json", latest)


def start_run(cfg: ProjectConfig | None, name: str, *, base_dir: str | Path | None = None,
              seed: int | None = None, extra: dict[str, Any] | None = None) -> Run:
    """Create the run folder and write the config, git, environment and hardware records."""
    if base_dir is None:
        base_dir = (cfg.resolve(cfg.train.experiments_dir) if cfg else REPO_ROOT / "experiments")
    run_id = new_run_id(name)
    run = Run(run_id, Path(base_dir) / run_id)
    run.dir.mkdir(parents=True, exist_ok=False)
    run.write_json("config.json", cfg.model_dump(mode="json") if cfg else {})
    run.write_json("git.json", git_info())
    run.write_json("env.json", {"packages": package_versions(), "hardware": hardware_report()})
    run.write_json("run_meta.json", {"run_id": run_id, "name": name, "seed": seed,
                                     "config_hash": cfg.hash if cfg else None,
                                     "profile": cfg.profile if cfg else None,
                                     "started_utc": datetime.now(UTC).isoformat(), **(extra or {})})
    run.write_json("metrics.json", {})
    setup_logging(log_file=run.path("run.log"))
    logger.info("started run %s in %s", run_id, run.dir)
    return run
