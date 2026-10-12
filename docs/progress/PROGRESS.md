# Progress log

One entry per work unit, written when the unit closes (not at the end of the session).
Every "done" carries a command and its key output lines as evidence.
Checkpoint notes appear every three units; gate records live in `gates/`.

Conventions: times are UTC; `pytest` means the default fast suite (`-m 'not slow'`) from the repo
root with the project venv; disk figures come from `python scripts/status.py --disk`.

---

## Pre-session: Phase 0 (Master Prompt), 2026-10-12

Before this sprint prompt arrived, the Master Prompt's Phase 0 produced: repo skeleton, seven
placeholder YAML configs, `.gitignore`, pinned requirements, seeding utility, 19 environment
tests, [docs/decisions.md](../decisions.md) with D-001..D-006, commit `a6a978a` on `phase-0`.
Hardware measured: Ryzen 5 7530U (6C/12T), 15.3 GB RAM, no CUDA GPU, ~30 GB free disk.
The sprint builds on top of that, on branch `block-a-foundation`.

---

## WU-01 — Skeleton, environment, progress system — ✅ done — 2026-10-12

**Built**
- Package moved to `src/qeeg_pipeline/` (subpackages: config, utils, montage, data, preprocessing,
  features, models, training, evaluation, recommendation, api) and made installable via
  `pyproject.toml` (setuptools, `src` layout). Old flat top-level packages removed.
- `requirements.txt` (core, pinned) and `requirements-optional.txt` (mne-icalabel, torch_geometric,
  onnxruntime). pytest config moved into `pyproject.toml` with a `slow` marker and `-m 'not slow'`
  default; `pytest-cov` installed.
- Progress system: `docs/progress/{PROGRESS.md,status.json,STATUS_DASHBOARD.md,OPEN_QUESTIONS.md,
  IMPROVEMENTS.md,ASSUMPTIONS.md}`, `docs/progress/gates/`, and `scripts/status.py`
  (renders the dashboard; `--set`, `--gate`, `--tests`, `--coverage`, `--disk`, `--block` flags;
  exits non-zero if tracked data exceeds 200 MB).
- Placeholder knowledge base moved to `knowledge_base/subtype_profiles.placeholder.json`.
- `models/checkpoints/` kept at repo root (git-ignored) for trained weights.

**Files touched**: `pyproject.toml`, `requirements.txt`, `requirements-optional.txt`,
`scripts/status.py`, `src/qeeg_pipeline/**/__init__.py`, `tests/test_environment.py` (import path),
`docs/progress/*`, `knowledge_base/subtype_profiles.placeholder.json`.

**Tests added**: `tests/test_progress_system.py` (status.json schema, dashboard render, disk measure).

**Evidence**: see the command block appended below after the suite ran.

**Assumptions**: A-001 (Python 3.13), A-002 (`src/` layout), A-003 (venv outside OneDrive) in
[ASSUMPTIONS.md](ASSUMPTIONS.md).

**Problems**: none blocking. Node 22 / npm 10 are available, so a local n8n install via npm is
plausible for WU-31 (to be attempted then, not now).

**Evidence (2026-10-12)**
```
> pip install -e .            -> installed qeeg-pipeline 0.1.0 (editable, src layout)
> python scripts/status.py --disk --block A   -> dashboard written to docs\progress\STATUS_DASHBOARD.md
> pytest                      -> 24 passed in 15.87s   (19 environment + 5 progress-system tests)
> data on disk: 0.0 MB tracked (data/, experiments/, models/checkpoints/, reports/, tests/fixtures/)
```
