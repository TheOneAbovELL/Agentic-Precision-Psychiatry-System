"""WU-03: seeding, logging, run IDs, experiment tracker, hardware report, disk guard."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest
import torch

from qeeg_pipeline.config import load_config
from qeeg_pipeline.utils.diskguard import DiskBudgetExceeded, check_disk_budget, dir_size_mb
from qeeg_pipeline.utils.hardware import hardware_report
from qeeg_pipeline.utils.logging_utils import setup_logging
from qeeg_pipeline.utils.seeding import seed_worker, set_seed
from qeeg_pipeline.utils.tracking import git_info, new_run_id, start_run

REQUIRED_RUN_FILES = {"config.json", "git.json", "env.json", "run_meta.json", "metrics.json", "run.log"}


def _draws() -> tuple[np.ndarray, torch.Tensor, int]:
    import random
    return np.random.rand(4), torch.rand(4), random.randint(0, 10**6)


def test_same_seed_same_draws() -> None:
    set_seed(2026)
    a = _draws()
    set_seed(2026)
    b = _draws()
    assert np.array_equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2]


def test_different_seed_different_draws() -> None:
    set_seed(1)
    a = _draws()
    set_seed(2)
    b = _draws()
    assert not np.array_equal(a[0], b[0])


def test_seeded_dataloader_is_reproducible() -> None:
    data = torch.arange(32).float().unsqueeze(1)  # not-a-channel-count

    def run() -> list[int]:
        set_seed(5)
        g = torch.Generator().manual_seed(5)
        loader = torch.utils.data.DataLoader(data, batch_size=4, shuffle=True, generator=g,
                                             worker_init_fn=seed_worker)
        return [int(b[0, 0]) for b in loader]

    assert run() == run()


def test_run_ids_are_unique_and_safe() -> None:
    ids = {new_run_id("my run/1") for _ in range(20)}
    assert len(ids) == 20
    assert all("/" not in i and " " not in i for i in ids)


def test_start_run_writes_required_files(tmp_path: Path) -> None:
    cfg = load_config(profile="synthetic_dev")
    run = start_run(cfg, "unit-test", base_dir=tmp_path, seed=42)
    assert run.dir.parent == tmp_path
    assert REQUIRED_RUN_FILES <= {p.name for p in run.dir.iterdir()}
    meta = json.loads(run.path("run_meta.json").read_text(encoding="utf-8"))
    assert meta["config_hash"] == cfg.hash and meta["seed"] == 42 and meta["profile"] == "synthetic_dev"
    assert json.loads(run.path("config.json").read_text(encoding="utf-8"))["preprocess"]["target_fs"] == 250.0
    env = json.loads(run.path("env.json").read_text(encoding="utf-8"))
    assert "torch" in env["packages"] and "cpu_count" in env["hardware"]

    run.log_metrics({"loss": 1.0}, step=0)
    run.log_metrics({"loss": 0.5, "acc": 0.9}, step=1)
    latest = json.loads(run.path("metrics.json").read_text(encoding="utf-8"))
    assert latest == {"loss": 0.5, "acc": 0.9}
    assert len(run.path("metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 2
    # Detach the file handler so the tmp dir can be removed on Windows.
    for h in list(logging.getLogger().handlers):
        if isinstance(h, logging.FileHandler):
            h.close()
            logging.getLogger().removeHandler(h)


def test_git_info_never_raises(tmp_path: Path) -> None:
    info = git_info(tmp_path)  # not a repo
    assert set(info) == {"commit", "branch", "dirty"}
    assert git_info()["commit"] is not None  # the project itself is a repo


def test_hardware_report_keys() -> None:
    rep = hardware_report()
    assert {"python", "platform", "cpu_count", "ram_gb", "cuda_available", "gpu", "packages"} <= set(rep)
    assert rep["cuda_available"] in (True, False)


def test_setup_logging_is_idempotent() -> None:
    root = setup_logging("INFO")
    n = len(root.handlers)
    setup_logging("DEBUG")
    assert len(root.handlers) == n


def test_disk_guard_warns_and_fails(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\0" * 3_000_000)  # 3 MB
    assert dir_size_mb(tmp_path) == pytest.approx(3.0, rel=0.01)
    with caplog.at_level(logging.WARNING):
        check_disk_budget(tmp_path, warn_mb=2.0, fail_mb=5.0)
    assert "above" in caplog.text
    with pytest.raises(DiskBudgetExceeded):
        check_disk_budget(tmp_path, warn_mb=1.0, fail_mb=2.0)


def test_git_dirty_means_uncommitted_tracked_changes(tmp_path: Path) -> None:
    import subprocess
    def git(*a: str) -> None:
        subprocess.run(["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", *a], cwd=tmp_path, check=True,
                       capture_output=True)
    git("init", "-q")
    (tmp_path / "a.txt").write_text("1")
    git("add", "a.txt")
    git("commit", "-q", "-m", "init")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "new_run.json").write_text("{}")      # a new run folder is not a code change
    assert git_info(tmp_path)["dirty"] is False
    (tmp_path / "a.txt").write_text("2")
    assert git_info(tmp_path)["dirty"] is True


def test_disk_budget_ignores_real_data_locations(tmp_path) -> None:
    from qeeg_pipeline.utils.diskguard import dir_size_mb
    (tmp_path / "ICMR").mkdir()
    (tmp_path / "ICMR" / "a.edf").write_bytes(b"x" * 3_000_000)
    for d in ("data/datasets/site", "data/processed/ds_site", "data/metadata/ds_site", "experiments/bundle-ds_site-1"):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "f.bin").write_bytes(b"x" * 2_000_000)
    (tmp_path / "data" / "processed" / "synthetic_x").mkdir()
    (tmp_path / "data" / "processed" / "synthetic_x" / "f.bin").write_bytes(b"x" * 1_000_000)
    assert dir_size_mb(tmp_path) == 1.0            # only the synthetic folder counts


def test_disk_budget_ignores_hidden_tool_folders(tmp_path) -> None:
    from qeeg_pipeline.utils.diskguard import dir_size_mb
    (tmp_path / ".sometool" / "cache").mkdir(parents=True)
    (tmp_path / ".sometool" / "cache" / "big.bin").write_bytes(b"x" * 2_000_000)
    (tmp_path / "kept.bin").write_bytes(b"x" * 1_000_000)
    assert dir_size_mb(tmp_path) == 1.0
