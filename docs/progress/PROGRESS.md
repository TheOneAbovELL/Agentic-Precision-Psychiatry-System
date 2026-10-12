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

---

## ⚠ Incident — parallel session in the same working tree — 2026-10-12 09:42–09:55

A second working session started Block A in this folder at the same time, writing `common/montage.py`,
`common/config.py`, four utility modules and three montage YAMLs into a flat layout. My WU-01
`git add -A` swept its montage files into commit `5ec3ab1` before I noticed. I stopped, asked the
owner, and the owner chose this session to continue. The other session parked its drafts under
`parallel-draft/` (git-excluded) and went quiet at 09:45:47.

**Resolution:** its code was reviewed and ported, not rewritten (it matched the §3 contract and was
of good quality). Each ported module is credited in the WU-02/03/04 commits. Lesson recorded in
IMPROVEMENTS I-004: never run two agents in one working tree.

---

## WU-02 — Config system — ✅ done — 2026-10-12 (commit `639d63a`)

**Built**: `src/qeeg_pipeline/config/schema.py` — strict Pydantic models for every stage
(`extra="forbid"`, so a typo is an error, never a silent default), `_base:` YAML inheritance,
profile overlays (`configs/profiles/synthetic_dev.yaml` supplies dev-only values for everything the
base files leave `null`), dotted overrides, formatted validation errors, 12-char stable
`config_hash`. `src/qeeg_pipeline/paths.py` is the only place that knows the repo root.
`configs/data.yaml`: `expected_n_channels: 19` replaced by `montage: std19_1020` so the channel
count is never a literal in code. `configs/agent.yaml` points at `knowledge_base/`.
**Docs**: `docs/configuration.md`. **Tests**: `tests/test_config.py` (11).

**Evidence**
```
tests/test_config.py: 11 passed
 - invalid value  -> ConfigError "preprocess.epoch: epoch.overlap_s must be smaller than epoch.length_s (got {...})"
 - unknown key    -> ConfigError "preprocess.bandpas_hz: Extra inputs are not permitted"
 - same config twice -> same 12-char hash; one override -> different hash
```

## WU-03 — Core utilities — ✅ done — 2026-10-12 (commit `87b98cf`)

**Built**: `utils/seeding.py` (Python/NumPy/torch + `seed_worker` + deterministic algorithms,
warn-only), `utils/logging_utils.py` (idempotent root logger, optional file), `utils/hardware.py`
(CPU/RAM/GPU/package versions), `utils/diskguard.py` (warn 150 MB, raise 200 MB),
`utils/tracking.py` (`start_run` → `experiments/<run_id>/{config,git,env,run_meta,metrics}.json`,
`run.log`, `metrics.jsonl`). **Tests**: `tests/test_utils.py` (10).

**Evidence**
```
tests/test_utils.py: 10 passed
 - set_seed(2026) twice -> identical numpy / torch / random draws; seeded DataLoader order repeats
 - start_run -> {config.json, git.json, env.json, run_meta.json, metrics.json, run.log} all present,
   run_meta.config_hash == cfg.hash
 - disk guard: 3 MB dir -> warning at warn=2, DiskBudgetExceeded at fail=2
```

## WU-04 — Montage module and channel mapping — ✅ done — 2026-10-12 (commit `39a4f2f`)

**Built**: `src/qeeg_pipeline/montage/core.py` — `Montage` (validated: no duplicate channels,
aliases/pairs/regions must reference real channels), `normalise_name` (case, `EEG ` prefix,
`-REF/-LE/-A1…` suffixes), `map_channels` (mapping, missing, extra, ambiguous duplicates,
`require(max_missing)`), `reduce_montage` (32→19 in target order), `Montage.subset`,
`dig_montage` (3-D positions from MNE's bundled `colin27_1005` template). Montage YAMLs:
`std19_1020` (ASSUMED), `std32_1010` (ASSUMED), `test8` (TEST).
**Docs**: `docs/montage_upgrade.md`. **Tests**: `tests/test_montage.py` (25; shape tests
parametrised over 8/19/32) including the §3 scan for a bare literal `19` in `src/` and `scripts/`.

**Evidence**
```
tests/test_montage.py: 25 passed in 0.78s
 - "EEG Fp1-REF", "fp2", "T7", "P8" -> Fp1, Fp2, T3, T6; extras ["ECG","EOG"] reported
 - missing ["Cz","O1"] named in the error; require(max_missing=2) passes
 - reduce_montage(std32_1010 -> std19_1020) == std19 channel order; test8 -> std19 raises "missing"
 - every channel of all three montages has a 3-D position
 - grep for bare literal 19 in src/ scripts/ (code, not comments): none
```

**Assumptions**: A-008 (position template `colin27_1005`; `standard_1005` is deprecated in MNE 1.13).

---

### Checkpoint 1 (after WU-04) — 2026-10-12

- **Solid**: config loading and hashing; montage mapping; the no-literal-19 scan; run folders.
- **Shaky**: `hardware.py` is 61 % covered (psutil/`/proc/meminfo` branches untested on Windows;
  RAM reads `None` here — acceptable, logged). `torch.use_deterministic_algorithms(warn_only=True)`
  means some ops may still be non-deterministic on CPU; the training engine (WU-22) will assert
  repeat-run tolerance explicitly.
- **Will change**: the config `DataConfig.montage` has no code default (YAML must name it) — keep it
  that way; add `synthetic.yaml` as the optional eighth stage in WU-05.
- Full suite: **69 passed in 34.7 s, coverage 92 %** (590 statements). Tracked data on disk: 0.0 MB;
  whole tree excluding `.git`: 328 KB.
