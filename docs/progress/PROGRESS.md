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
tests, [docs/decisions.md](../decisions.md) with D-001..D-006, commit `b22c222` on `phase-0`.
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
`git add -A` swept its montage files into commit `530e308` before I noticed. I stopped, asked the
owner, and the owner chose this session to continue. The other session parked its drafts under
a parallel-draft folder (git-excluded) and went quiet at 09:45:47.

**Resolution:** its code was reviewed and ported, not rewritten (it matched the §3 contract and was
of good quality). Each ported module is credited in the WU-02/03/04 commits. Lesson recorded in
IMPROVEMENTS I-004: never run two agents in one working tree.

---

## WU-02 — Config system — ✅ done — 2026-10-12 (commit `0a0dcde`)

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

## WU-03 — Core utilities — ✅ done — 2026-10-12 (commit `c95c66a`)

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

## WU-04 — Montage module and channel mapping — ✅ done — 2026-10-12 (commit `ea36aaf`)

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

---

## WU-05 — Synthetic EEG generator — ✅ done — 2026-10-12 (commit `3187a3c`)

**Built**: `src/qeeg_pipeline/data/synthetic.py` + `configs/synthetic.yaml` + `scripts/make_synthetic_cohort.py`.
Per channel: 1/f background (RMS 6 µV) + five band-limited oscillations (Gaussian-shaped spectra,
centres 2.5/6/10/20/36 Hz) scaled by montage-region profile (posterior alpha ×2, frontal theta ×1.3…),
a 20 % all-channel common component, a log-normal per-subject gain (sd 0.15). Six **artificial**
archetypes: 0 reference; 1 frontal theta ×2.5/delta ×1.5; 2 alpha ×0.5, beta ×1.8; 3 right-lateralised
alpha (log R/L 0.7); 4 lagged (12 ms) frontal–parietal alpha coupling; 5 beta ×1.5/gamma ×2 + lagged
temporal–occipital theta coupling. Artifacts (all recorded per subject in `metadata.csv`): blinks
8/min on Fp (×1.0) and other F (×0.4) channels, 120 µV Gaussian bumps; muscle bursts 2/min, 20–45 Hz,
25 µV on T* channels; one flat or ×8-noisy bad channel in 25 % of subjects; 50 Hz mains at 2 µV.
Output EDF (int16, via edfio) with FIF fallback; fixed `meas_date` so files are byte-identical per seed.
Per-subject seed = sha256(cohort_seed, archetype, index). Schema extended with typed `CouplingConfig`
and a cross-field validator (bands consistent, unique archetype names, no unknown band references).

**Tests**: `tests/test_synthetic.py` (23): shapes/ranges on 8/19/32 ch; same seed → identical arrays;
archetype_1 frontal theta > 2× reference; archetype_2 alpha < 0.5× and beta > 1.5×; archetype_3
right/left posterior alpha ratio > 1.6 (reference 0.7–1.4); archetype_4 Fz–Pz lagged alpha correlation
> reference + 0.2; occipital alpha > 2× frontal; artifacts injected and detectable (Fp1 ptp > 2× Pz,
50 Hz line > 10× neighbour, flat std < 0.1 / noisy std > 3× median); cohort files load with MNE at
the right rate/channels/duration and are byte-identical on re-run; 12 subjects → 12 distinct hashes
and seeds; FIF fallback round-trips; metadata columns present.

**Evidence**
```
> pytest                                   92 passed in 26.30s  (23 new)
> make_synthetic_cohort --montage std19_1020 --out data/raw/synthetic_std19
  cohort: 60 subjects, 19 channels, 34.6 MB ; generated 60 subjects in 10.2 s
> make_synthetic_cohort --montage std32_1010 --subjects-per-archetype 3 --duration 30 --out data/raw/synthetic_std32_small
  cohort: 18 subjects, 32 channels, 8.8 MB ; 3.4 s
> make_synthetic_cohort --montage test8 --subjects-per-archetype 2 --duration 20 --out data/raw/synthetic_test8
  cohort: 12 subjects, 8 channels, 1.0 MB ; 1.2 s
  repository data size now 44.6 MB (budget: warn 150, fail 200)
```

**Decisions/assumptions**: FIF fallback writes float32 (`fmt="single"`), not int16 — MNE's `short`
format needs calibration factors and rounded volt-scale data to zero (caught by a test). Flat bad
channel is applied last so it carries no mains or oscillation (also caught by a test). The 32-channel
and 8-channel cohorts are deliberately small (3×30 s, 2×20 s per archetype) to keep the session
under budget; the generator itself is size-agnostic.

**Honesty note**: these archetypes are separable by construction. Any classifier score on them is a
plumbing check, never evidence about psychiatry.

---

## WU-06 — Loader and validator — ✅ done — 2026-10-12 (commit `fe82cc5`)

**Built**: `src/qeeg_pipeline/data/loader.py`: `load_recording` (EDF/BDF/FIF, CSV with a JSON sidecar
giving `sfreq`/`units`/optional `ch_names`), returning the file's **actual** channels, rate and
duration (logged); `validate_recording` collects every failing rule rather than stopping at the first:
ambiguous names, missing channels beyond `max_missing_channels`, extra EEG channels (allowed only with
`allow_channel_reduction`, then logged as a reduction), auxiliary channels (EOG/ECG/EMG/trigger/ref)
always dropped and logged, sampling rate vs an expected rate, minimum duration, NaN/inf, flat-channel
fraction, implausible amplitude (> 5000 µV), signal too small (unit error), content hash for
duplicate detection; `align_to_montage` picks, renames, reorders and positions channels, adding
allowed-missing ones as zero signals marked bad; `build_subjects_table` writes `subjects.csv` and
`rejected.csv` (with reasons). Scripts: `build_subjects_table.py`, `plot_synthetic_spectra.py`.

**Tests**: `tests/test_loader.py` (22). Corrupt fixtures each rejected with the right reason:
missing channel (names it), NaN block (names channel), wrong rate in sidecar (file says 500,
expected 250), too short, flat fraction, millivolt amplitude, wrong units, 32→19 without permission;
plus accepted-with-reduction, aux dropping, alias/case mapping, and a cohort table test where a
byte-identical copy, a short file and an unreadable file land in `rejected.csv` while valid ones
land in `subjects.csv` with disjoint paths.

**Evidence**
```
> pytest --cov=qeeg_pipeline                  114 passed in 30.52s ; TOTAL 994 stmts 93%
> build_subjects_table --raw-dir data/raw/synthetic_std19        -> 60 valid, 0 rejected
> build_subjects_table --raw-dir data/raw/synthetic_std32_small  -> 18 valid, 0 rejected
> build_subjects_table --raw-dir data/raw/synthetic_test8        -> 12 valid, 0 rejected
  (first run of test8 at 20 s: 12/12 rejected "duration 20.0 s shorter than minimum 30 s" -
   the validator doing its job; cohort regenerated at 40 s)
> plot_synthetic_spectra -> reports/synthetic/SYNTHETIC_spectra_by_archetype_{std19_1020,std32_1010,test8}.png
```

**Fixed along the way**: rejected rows carried the absolute path instead of the relative one
(dict-merge order; caught by the table test); `metadata.csv` was being treated as a CSV recording
(now known table names are skipped with a log line, never silently).

---

## WU-07 — Filtering and resampling — ✅ done — 2026-10-12

**Built**: `preprocessing/base.py` (`StepLog`, `PreprocessingError`), `preprocessing/filtering.py`:
notch at mains + harmonics below Nyquist → zero-phase FIR band-pass (MNE "auto" transition bands
reproduced in `fir_transition_bandwidths` and logged, with FIR length) → resample to `target_fs`.
Operates on continuous data, never mutates the input. **Docs**: `docs/preprocessing.md` §1.
**Tests**: `tests/test_filtering.py` (10).

**Evidence**
```
tests/test_filtering.py: 10 passed
 - 50 Hz tone power after notch-only (0.5-110 Hz band) < 2 % of before; alpha 8-12 Hz within 15 %
 - full 1-45 Hz default: 50 Hz < 2 %, alpha within 15 %, FIR 'zero' phase, 1 Hz / 11.25 Hz transitions at 250 Hz
 - 250->200, 500->250, 250->250: output sfreq == target_fs, duration preserved to 10 ms
 - band-pass edge above Nyquist -> ValueError naming Nyquist
```

## WU-08 — Bad-channel detection and interpolation — ✅ done — 2026-10-12

**Built**: `preprocessing/bad_channels.py`: `detect_bad_channels` (flat: std < 0.1 µV; noisy: robust z
of log std > 5 **and** ≥ 3× median std, or high-frequency share z > 5 **and** ≥ 2× median; uncorrelated:
median |r| with 4 nearest electrodes by montage 3-D distance < 0.1, flat neighbours excluded; channels
marked bad on load always included; every channel's metrics kept), `interpolate_bad_channels`
(spherical splines, `max_interpolate` = 3, rejection above with names and reasons).
**Tests**: `tests/test_bad_channels.py` (13).

**Evidence**
```
tests/test_bad_channels.py: 13 passed
 - injected flat / x10-noisy / unrelated-noise channel each found with the right reason on 8, 19, 32 ch
 - repaired channels: r > 0.15 with truth and >= 0.6 x their neighbours' r (synthetic ceiling ~0.3)
 - smooth spatial field: zeroed channel recovered with r > 0.95 on all three montages (mechanism check)
 - 5 clean subjects x 19 ch: 0/95 flagged (<= 5 % required)
 - 4 flat channels -> PreprocessingError "exceed max_interpolate=3"
Full suite: 136 passed in ~22 s
```

**Decisions**: D-009 — calibrating the detector exposed that the synthetic background was spatially
independent (neighbour r ≈ 0.13 vs 0.5–0.9 in real EEG). `common_fraction` (0.3) now applies to the
background too; the three cohorts, subjects tables and spectra plots were regenerated (sizes unchanged,
46.0 MB on disk). Ratio guards were added because on homogeneous data the MAD is tiny and a channel 30 %
louder reached z > 5.

**Limitation (honest)**: interpolation quality can only be judged properly on real EEG; the synthetic
cohort caps it at the common-variance share.

---

## WU-09 — ICA with a logged decision rule — ✅ done — 2026-10-12 (commit `424b748`)

**Built**: `preprocessing/ica.py`. ICA fitted on a 1 Hz high-passed copy with `n_components = rank`
(`estimate_rank` = min(SVD rank, channels − interpolated − 1 for average reference)), method picard
with `extended=True, ortho=False` (reproduces extended infomax, which ICLabel was trained on), applied
to the kept data. Rule: eye if |r| with the frontal `Fp*` proxy ≥ 0.5; ICLabel second opinion
(artifact label with p ≥ 0.8) when `mne-icalabel` imports, otherwise a loud warning and the correlation
rule alone; strongest evidence first; cap `max_components_removed` = 3. Every component logged
(index, |r|, label, probability, explained variance, flagged-by, verdict, reason). New pinned
dependency `python-picard==0.8.2` (the config already named picard; it was simply not installed).
**Docs**: `docs/preprocessing.md` §4. **Tests**: `tests/test_ica.py` (8).

**Evidence**
```
tests/test_ica.py: 8 passed
 - 30 blinks/min subjects on 8, 19, 32 ch: Fp 0.5-4 Hz power after ICA < 50 % of before; O1 alpha within 25 %
 - 1 <= components removed <= 3; every decision has a reason starting "removed:" or "kept"
 - same seed twice -> identical removed set and identical output (atol 1e-12)
 - cap=1 -> at most one removed, surplus logged "kept (cap ...)"; enabled=false -> data untouched, dec=None
 - average reference -> rank 18 of 19; one interpolated (linear combination) -> rank <= 17 and n_components <= 17
 - montage without Fp -> WARNING "no Fp channel for an EOG proxy" and proxy falls back to the first channel
ICLabel ran in all tests (second opinion available); it warns that data is 1-45 Hz not 1-100 Hz (documented).
```

## WU-10 — Re-reference, epoching and rejection — ✅ done — 2026-10-12 (commit `a4b5dda`)

**Built**: `preprocessing/epoching.py`: `rereference` (average / none / channel), `make_epochs`
(fixed windows, overlap, peak-to-peak and flat rejection with per-epoch reasons, exclusion below
`min_clean_epochs_per_subject` with the count in the message), `expected_epoch_count` (in samples,
as MNE counts), `epochs_to_array_uv`. **Decision D-010**: reference is applied before ICA.
**Tests**: `tests/test_epoching.py` (13).

**Evidence**
```
tests/test_epoching.py: 13 passed
 - average reference: channel mean |.| < 1e-12 at every sample; 'Cz' reference zeroes Cz; 'none' unchanged; unknown -> error
 - counts: 60 s/2 s/0 -> 30; overlap 1 s -> 59; 61 s -> 30; 10 s/4 s/2 s -> 4; 1 s -> 0 ; measured == arithmetic on 8/19/32 ch
 - 12 blinks/min, ptp > 120 µV: every blink epoch dropped, every drop cites an F* channel, <= 2 non-blink drops
 - 4 s flat segment -> those two epochs dropped
 - 15 s subject -> PreprocessingError "only 7 clean epochs (< min_clean_epochs_per_subject=10); subject excluded"
```

---

## WU-11 — Preprocessing orchestrator and QC report — ✅ done — 2026-10-12 (commits `eefa1e2`, `2d27c12`)

**Built**: `preprocessing/pipeline.py`: `preprocess_recording` (load → validate → align → filter →
bad channels → reference → ICA → epochs; never raises for a bad recording, the `QCRecord` carries
`status: rejected`, the stage and the reason), `save_processed`/`load_processed` (int16 + per-file
scale; precision = max|x|/32767 ≈ 0.005 µV; montage name, channel list, channel hash, config hash,
sampling rate, epoch length, kept indices, reference, format version stored in the file),
`preprocess_cohort` (`qc_summary.csv` / `.json`). Per-subject QC JSON: step logs, every ICA decision,
interpolated channels with reasons, epoch drop reasons, per-step timings, mean PSD before (after
filtering) and after (after ICA). `scripts/preprocess_cohort.py` + before/after PSD and QC overview
plots. **Tests**: `tests/test_pipeline.py` (9).

**Evidence — tests**
```
tests/test_pipeline.py: 9 passed
 - end-to-end on 8/19/32 ch: status ok, sfreq_out == 250, average reference, 20/20 epochs, n_components <= ch-1,
   steps == [filter_and_resample, bad_channels, rereference, ica, epoching], npz shape (kept, ch, 500),
   channel_hash/config_hash/montage stored, finite, µV-scale
 - two runs -> byte-equal epoch arrays and identical ICA removals
 - int16 round trip error < max/32767
 - unreadable file -> rejected at 'load' with a QC JSON; min_clean_epochs=1000 -> rejected at 'epoching'
   with ICA info retained (shows how far it got)
 - cohort runner: summary has no missing values for processed subjects; qc_summary.json counts correct
 - no literal 19/32 in src/qeeg_pipeline/preprocessing
Full suite: 167 passed in 80 s, coverage 93 % (1500 statements)
```

**Evidence — whole synthetic cohorts (fixed detector, D-011)**
```
cohort                  subjects ok/total  epochs kept (mean)  interpolated subj  ICA removed (mean)  time
synthetic_std19 (19ch)       60/60          1800 (30.0, 0 dropped)      19               1.0        257 s*
synthetic_std32_small        18/18           270 (15.0, 0 dropped)       1               1.1        102 s
synthetic_test8 (8ch)        12/12           240 (20.0, 0 dropped)       2               1.0         20 s
* ran concurrently with another job; 174 s when alone (~2.9 s per 60 s recording, ICA dominates)
cross-check vs generator metadata (std19): injected bad channels found 19/19, extra interpolations 0/60
ICA removals (std19): |r| with Fp proxy median 0.97, min 0.89; ICLabel agreed 'eye blink' 50/60, said 'brain' 10/60;
                      no kept component was labelled 'eye blink' with p > 0.8
before the D-011 fix: 53/60 (7 rejected: 4 temporal channels flagged by whole-recording HF share on muscle bursts)
plots: reports/preprocessing/SYNTHETIC_before_after_psd_<montage>.png, SYNTHETIC_qc_overview_<montage>.png
summaries: reports/preprocessing/SYNTHETIC_qc_summary_<cohort>.{csv,json}
```

**Parameter choices and why** (synthetic_dev; all in `configs/profiles/synthetic_dev.yaml`): 1–45 Hz
band-pass + 50 Hz notch (Master Prompt default, India mains); target 250 Hz; bad-channel thresholds
flat 0.1 µV, noisy z > 5 and ≥ 3× median, HF z > 5 and ≥ 2× median, neighbour r < 0.1, max 3
interpolated; average reference; ICA picard (extended) on 1 Hz high-passed copy, rank components,
eye |r| ≥ 0.5, ICLabel p ≥ 0.8, cap 3; 2 s epochs, ptp > 250 µV, flat < 0.1 µV, min 10 clean epochs.
These are development values; none is a research choice for the real dataset.

**Observations (honest)**: with blinks removed by ICA the 250 µV peak-to-peak rule never fired on
synthetic data (0 epochs dropped anywhere); the rejection path is exercised by tests, not by the
cohort. ICLabel's 10/60 'brain' labels on a component with |r| ≥ 0.89 to the Fp proxy show why the
correlation rule is primary and ICLabel is a second opinion on this data. The before/after PSD drop
across all frequencies is the average reference removing the generator's common component, not
over-cleaning.

---

### Checkpoint 2 (after WU-11) — 2026-10-12

- **Solid**: the whole chain runs on 8/19/32 channels from the same code and config; every rejection
  carries a reason; processed files carry montage/config hashes; determinism holds end to end.
- **Shaky**: default suite now takes 80 s (budget ~120 s) — ICA tests dominate; mark the heaviest as
  `slow` if it grows. ICLabel on 1–45 Hz data warns every call (documented). Interpolation quality
  and the epoch-rejection path are only weakly exercised by synthetic data.
- **Changed because of evidence**: D-009 (synthetic spatial correlation), D-010 (reference before ICA),
  D-011 (windowed-median channel statistics).
- Disk: 92.8 MB tracked data (raw 46 + processed 46 + reports 1); budget warn 150 / fail 200.
- Hard-coded count scan: `pytest tests/test_montage.py::test_no_hard_coded_channel_count_in_code` and
  the preprocessing-specific scan both pass.

---

## WU-12 — Spectral features — ✅ done — 2026-10-12
**Built**: `features/spectral.py` (`compute_spectral`): Welch PSD (Hann, `psd.window_s` = 1 s in the dev
profile → 1 Hz resolution, 3 segments per 2 s epoch), absolute band power (trapezoid), relative power
(sums to 1 across bands), peak frequency in `peak_frequency_range_hz` (7–13 Hz), band ratios
(theta/beta), asymmetry = log(right) − log(left) alpha power per montage homologous pair, regional mean
band power per montage region. Per-channel output (epochs, channels, 2·bands+1+ratios); pair and
regional arrays separate; both skipped with a logged warning if the montage lacks pairs/regions.
`features/registry.py` + `scripts/make_feature_dictionary.py` → `docs/feature_dictionary.md`.
**Evidence** (`tests/test_features_families.py`, spectral part, 8 tests): 10 Hz sine → peak 10 ± 1 Hz,
rel alpha > 0.8, relative powers sum to 1 (1e-5); 6 Hz sine → theta/beta > 5; identical O1/O2 → asymmetry 0;
O2 at 2× amplitude → log(4) ± 0.05; bare montage → pairs/regional shape (n, 0) with two warnings; explicit
pair list honoured; wrong channel count → ValueError; every produced name matches a registry pattern.

## WU-13 — Connectivity — ✅ done — 2026-10-12
**Built**: `features/connectivity.py` (`compute_connectivity`): one interface, measure from config
(`wpli` default; `coh`, `plv`), `mne_connectivity.spectral_connectivity_time` multitaper per epoch with
n_cycles = 0.5·f (0.5 s windows that fit a 2 s epoch); output (epochs, bands, ch, ch), symmetrised,
diagonal = config (0), clipped to [0, 1], timing per epoch in the info dict. Volume-conduction
rationale in the module docstring (and §4 of docs/preprocessing.md for the ICA context).
**Evidence** (6 tests): shapes/symmetry/range/diagonal on 8/19/32 ch; two channels sharing a 15 ms-lagged
10 Hz source → alpha wPLI 0.93 vs 0.48 for independent channels (coh: contrast ≥ 0.3 and independent
< 0.35; plv 0.83 vs 0.40); unknown/null measure → clear errors.
**Honesty note**: wPLI and PLV are biased upward on 2 s epochs (independent pairs ≈ 0.4–0.5), so
absolute values are not comparable across epoch lengths; contrasts are. Documented in the registry.

## WU-14 — Nonlinear features — ✅ done — 2026-10-12
**Built**: `features/nonlinear.py`: vectorised Hjorth activity/mobility/complexity; antropy sample
entropy (order 2, r = 0.2·sd) and Higuchi FD (kmax 10); constant or too-short signals → defaults (0 / 1)
counted in `n_undefined_set_to_default`, never NaN; per-epoch runtime reported.
**Evidence** (5 tests): sine → activity 0.5, complexity 1.00 ± 0.02, mobility ≈ 2π·10/fs (5 %);
white noise vs sine: SampEn higher by > 0.5, Higuchi FD higher by > 0.3, complexity ≈ 1.2–1.3 vs 1.0;
constant channel → SampEn 0, FD 1, counted; 15-sample epochs → no crash; names in registry.
Full suite after WU-12..14: 196 passed (84 s), coverage 94 %.

---

## WU-15 — Feature assembly and graph tensors — ✅ done — 2026-10-12 (commit `ad197c3`)
**Built**: `features/assembly.py`: `extract_subject_features` → (a) flat per-epoch matrix with names
(`<channel>__<feature>` + pairs + regional + global connectivity per band), (b) node features
(epochs, channels, F) = spectral per-channel + nonlinear + per-channel connectivity strength per band,
(c) adjacency (epochs, bands, ch, ch) via `build_adjacency` (none / threshold / top-k symmetrised with max,
optional self-loops), (d) processed epochs read lazily from the processed file (not duplicated on disk).
Artifacts carry montage name + channel hash, `preprocess_config_hash`, `features_config_hash`,
`feature_set_version`, `synthetic`; `check_compatible` refuses any mismatch. `FeatureScaler.fit(x, ids,
train_subjects)` **raises** if any row belongs to a subject outside the training list; it records the
subjects it was fitted on and round-trips to JSON. `subject_table` = per-subject means for the classical
baselines. `extract_cohort_features` writes `features/<sid>_features.npz`, `features_index.csv`,
`subject_table.csv`, `features_summary.json`; `scripts/extract_features.py` adds the Gate D plots.
**Tests**: `tests/test_assembly.py` (21; shapes on 8/19/32 ch, hashes checked and refused, scaler
leakage refusal, sparsification, cohort runner, disabled family changes shapes and hash).

**Evidence**
```
tests/test_assembly.py: 21 passed (but 222 s - see below)
 - node (epochs, ch, 2*5+1+1 spectral + 5 nonlinear + 5 strength = 21); conn/adjacency (epochs, 5, ch, ch)
 - flat width = ch*21 + pairs + regions*5 + 5 ; all finite ; round trip byte-equal
 - 19-ch processed file into a 32-ch montage -> "processed with montage 'std19_1020' ... not 'std32_1010'"
 - scaler fit with a validation subject in the rows -> "scaler fit refused: subjects ['s3'] are not in the training set"
 - top-k 2 on 6 nodes: symmetric, 2..4 edges per node; threshold 0.5: no edge in (0, 0.5)
one real subject (30 epochs, 19 ch): spectral 0.03 s, nonlinear 0.3 s (+10.9 s one-off numba JIT),
connectivity 23.3 s (780 ms/epoch, mne multitaper, 45 freqs)  -> connectivity is 99 % of the cost
```
**Problem found**: 780 ms/epoch connectivity makes the 60-subject cohort ~25 min and the test suite
unusable. Resolution: a vectorised Welch-segment ``fft`` backend (same wPLI/coh/PLV definitions) added
beside the ``mne`` reference behind ``connectivity.backend``, with a parity test (see D-012 below).

**WU-15 addendum (after D-012)**: with the `fft` backend the std19 cohort extracts in 27.0 s
(0.46 s/subject, 456 flat features; std32: 0.75 s/subject, 758 features). Feature files store
connectivity as float16 and rebuild adjacency on load (file version 2); extraction rounds `conn` to the
same precision so in-memory and reloaded adjacency are identical. Disk after extraction: 117 MB.
Gate D plots: `reports/features/SYNTHETIC_{bandpower,connectivity,nonlinear}_by_archetype_<montage>.png`.

---

### Checkpoint 3 (after WU-15) — 2026-10-12

- **Solid**: four feature artifacts per subject with hashes checked; scaler that refuses non-training
  subjects; registry-driven dictionary; whole cohorts extract in < 30 s.
- **Shaky / honest**: per-epoch wPLI on 2 s epochs is estimator-noise dominated (I-008); synthetic
  archetypes are trivially separable in band power (the plots make that obvious), so Block E scores
  are plumbing checks only. The `mne` backend remains the reference but is 50× slower.
- **Suite**: default 207 tests / 71 s; full 212 / 121 s; 32-channel ICA/pipeline/assembly cases are
  `slow` (I-007 applied). Hard-coded count scan passes (tokenizer, 19 and 32, src+scripts+tests).
- Disk 117 MB (warn 150). Budget note: Block E checkpoints must stay small (int8/float16 where sensible,
  prune non-best epochs).

---

## WU-16 — Labels and subject-level splits — ✅ done — 2026-10-12 (commit `b4a2065`)
**Built**: `training/labels.py` — `FileLabels` (exercised), `RuleLabels` (first-match rules with ops
> ≥ < ≤ ==, default class, match counts, `status: VERIFIED` check on the rules file; ships with NO rules
pending D-003), `ClusterLabels` (k-means on standardised features, `fit` on training subjects only,
placeholder names `cluster_k`), `encode`, `class_distribution`. `training/splits.py` — stratified held-out
test (≥ 1 per class), `StratifiedKFold` over subjects, tiny-class rule (refuse < `min_subjects_per_class`;
plain KFold + note when a class has fewer dev subjects than folds), JSON save/load, `check_no_leakage`
(test∩dev, train∩val, fold coverage, epoch subjects, duplicate content across splits), `shuffle_labels`.
Config: `model.class_names` (dev profile names the placeholder archetypes), `train.label_*`, split rules.
**Tests**: `tests/test_labels_splits.py` (8) — including the automated leakage test that fails on a test
subject inside a fold, a subject in train and val, an epoch from an unknown subject, and a duplicate
recording across the test/dev boundary. Splits are byte-identical for the same seed and differ for another.

## WU-23 — Evaluation — ✅ done — 2026-10-12 (commit `6e94c62`)
**Built**: `evaluation/metrics.py` — subject-level accuracy, macro and per-class P/R/F1, confusion, OvR
ROC-AUC (reported as `None` when a class is absent rather than guessed), log loss, multiclass Brier, ECE
with a reliability curve, **mean model confidence** (labelled as such everywhere), epoch→subject
aggregation (mean probability default, majority vote option), `fold_summary` (mean ± sd, per-class
means, summed confusion), percentile `bootstrap_ci`, `TemperatureScaler` (grid-fitted on validation
logits only; argmax unchanged), `chance_macro_f1` for the shuffle control.
**Tests** (5 in `tests/test_metrics_baselines.py`): hand-computed 6-subject example (acc 5/6, F1s 0.8 /
2/3 / 1, confusion totals 6); perfectly calibrated toy → ECE 0, 99 %-confident/70 %-right → ECE 0.29;
temperature > 1 on over-confident logits and NLL falls; aggregation rules; CI contains the point estimate.

## WU-17 — Classical baselines — ✅ done — 2026-10-12 (commits `2bc0f22`, fix above)
**Built**: `training/baselines.py` (logreg / RF / HistGB, balanced class weights, `FeatureScaler` fitted
on the fold's training subjects, full metrics per fold, one held-out test fit on all development subjects
with a bootstrap CI), `scripts/run_baselines.py` (run folder with config, git, splits, class balance,
results; shuffle-label control; `reports/models/SYNTHETIC_baselines_<cohort>.md`).
**Tests** (2): separable blobs → CV macro-F1 > 0.8 and shuffled ≈ chance; an instrumented `FeatureScaler.fit`
proves every fit saw exactly the fold's training subjects (never val/test), and the final fit saw dev only.

**Evidence — synthetic_std19 (60 subjects, 456 features, test 12, 3 stratified folds), SYNTHETIC — PLUMBING CHECK ONLY**
```
model   CV macro-F1      CV acc  CV ECE  test macro-F1 [95% CI]  test acc  shuffled-label CV macro-F1
logreg  0.978 ± 0.038    0.979   0.052   1.000 [1.00, 1.00]      1.000     0.100 ± 0.084
rf      0.978 ± 0.038    0.979   0.280   1.000 [1.00, 1.00]      1.000     0.126 ± 0.047
gb      0.670 ± 0.153    0.708   0.186   0.911 [0.67, 1.00]      0.917     0.097 ± 0.014
chance macro-F1 0.167   (run experiments/baselines-synthetic_std19-20261012-062725-4d2b45)
```
The archetypes are separable by construction, so ~1.0 is the expected sanity result; the shuffled control
at 0.10–0.13 (chance 0.167) is the leakage evidence. HistGB's first run scored 0.047 because sklearn's
default `min_samples_leaf=20` cannot split ~32 training subjects (kept in `experiments/...-062339-83be6f`
for the record); fixed with leaf 2 / depth 3, now 0.67 ± 0.15 — a weak learner on 32 subjects × 456
features, reported as is.

## WU-18..21 — CNN, GCN, Transformer, fusion — ✅ done — 2026-10-12 (commit `242965f`)
**Built**: `models/cnn.py` (depthwise temporal conv + 1×1 channel mixing, N blocks with BN/GELU/pool/
dropout, adaptive pooling → embedding, optional head), `models/gcn.py` (dense Kipf GCN with self-loop
normalisation, band combination, mean/attention pooling exposing node importance; `PyGGCNLayer` parity
variant), `models/transformer.py` (patch or channel tokens, sinusoidal/learned positions, pre-norm
encoder exposing last-layer attention), `models/fusion.py` (`FusionModel` over any branch subset, branch
dropout keeping ≥ 1 branch per sample, per-branch embeddings/extras; `build_model` from config and data
dimensions). Decision D-013: dense GCN is the default implementation; PyG is optional.
**Tests**: `tests/test_models.py` (32) on 8/19/32 ch — forward/backward, tiny-batch overfit (< 0.1 loss)
for every branch, determinism, GCN permutation invariance (mean and attention pooling), PyG parity
(max |Δ| < 1e-5), attention rows sum to 1, no hard-coded sequence length (750-sample epoch works with
sinusoidal positions; learned positions refuse with a clear error), every branch subset builds and its
loss falls, branch dropout never zeroes all branches. Parameter counts (dev profile, 8 ch): CNN 20.5k,
GCN 3.0k, Transformer 33k, fusion MLP 6.6k → 63k total.

---

## WU-22 — Training engine — ✅ done — 2026-10-12 (commit `e090da3`)
**Built**: `training/data.py` (`load_subject_arrays`, `Standardiser` — per-channel z-score of raw
epochs and per-feature z-score of node features, fitted on training subjects only and refusing anything
else; `EpochDataset` with subject per epoch and subject-level class counts), `training/trainer.py`
(`Trainer`: class-weighted CE, AdamW/Adam/SGD + cosine from config, grad clipping, AMP only on CUDA,
seeded `DataLoader`, early stopping on a **subject-level** validation metric (`train.monitor`, default
macro-F1), per-epoch JSONL log, best + last checkpoints; `checkpoint_metadata` with montage name,
ordered channels, channel hash, sampling rate, epoch length, n_times, n_node_features, bands, feature-set
version, preprocess/features/config hashes, class names, branches, standardiser, seed, git;
`load_checkpoint` rebuilds the model from its own metadata and **refuses another montage or feature
version**; resume from `*_last.pt`; `run_cross_validation` trains per fold, fits a temperature on each
fold's validation logits, then fits ONCE on all development subjects for the median best epoch count and
evaluates the held-out test subjects once, raw and temperature-scaled, with a bootstrap CI).
**Tests**: `tests/test_trainer.py` (4; the CV-runner case is `slow`) on the shared tiny cohort
(`tests/conftest.py`: test8, 3 archetypes × 4 subjects × 32 s, preprocessed + featurised once per session).

**Evidence**
```
tests/test_trainer.py: 4 passed (31.7 s incl. the 25 s fixture build)
 - standardised epochs/node features have |mean| < 0.05; fit on a non-training subject -> FeatureArtifactError
 - 3-epoch run writes t_best.pt, t_last.pt, t_history.jsonl; metadata lists montage, channels, hashes,
   standardiser.fitted_on_subjects == the fold's training subjects
 - reload -> identical logits (atol 1e-5); load on std19_1020 -> CheckpointError "refusing to run on 'std19_1020'"
 - same seed twice -> identical val probabilities (1e-4) and losses; resume from epoch 2 reproduces the first 2 rows
 - CV runner: fold checkpoints' train_subjects == fold.train (never val/test); final model's == dev only
```
**Known limitation**: `torch.use_deterministic_algorithms(warn_only=True)` — repeat-run equality is
asserted to 1e-4 on CPU; GPU runs may differ at that level.

## WU-24 — Experiment runner and ablations — ✅ done — 2026-10-12 (commit `9e2462a`)
**Built**: `scripts/run_experiments.py` — one command: baselines (+ shuffled control), feature-family
ablation (logreg on spectral / +connectivity / +nonlinear columns of the same table), every single branch,
every pair, the full fusion model, the fusion shuffled-label control, and a 19→32-channel robustness
run of the fusion model on `synthetic_std32_small`; all on the same subject-level folds; writes
`comparison.csv`, `reports/models/SYNTHETIC_comparison_<cohort>.{csv,png}`,
`SYNTHETIC_calibration_fusion_<cohort>.png` and `SYNTHETIC_results_<cohort>.md` headed
"SYNTHETIC – PLUMBING CHECK ONLY"; prunes resume-only `*_last.pt` after a successful run.
A `--quick` smoke mode (3 epochs) ran first (3.3 min).

**Evidence — full run `experiments-synthetic_std19-20261012-075704-9cd97a`, 9.7 min on CPU (6 cores)**
```
model                              CV macro-F1     CV ECE   test macro-F1 [95% CI]   test ECE raw->T   params
baseline logreg                    0.978 ± 0.038   0.052    1.000 [1.00, 1.00]       0.043
baseline rf                        0.978 ± 0.038   0.280    1.000 [1.00, 1.00]       0.184
baseline gb                        0.670 ± 0.153   0.186    0.911 [0.67, 1.00]       0.086
logreg, shuffled labels            0.100 ± 0.084                                               (chance 0.167)
features: spectral                 0.978 ± 0.038            1.000
features: spectral+connectivity    1.000 ± 0.000            1.000
features: +nonlinear               0.978 ± 0.038            1.000
cnn                                0.865 ± 0.234   0.202    1.000 [1.00, 1.00]       0.165 -> 0.139   23.3k
gcn                                0.939 ± 0.063   0.301    0.733 [0.60, 0.91]       0.147 -> 0.105    5.5k
transformer                        0.943 ± 0.056   0.318    0.911 [0.67, 1.00]       0.284 -> 0.317   44.3k
cnn+gcn                            0.981 ± 0.033   0.189    1.000 [1.00, 1.00]       0.063 -> 0.085   28.4k
cnn+transformer                    0.877 ± 0.167   0.183    1.000 [1.00, 1.00]       0.093 -> 0.099   67.1k
gcn+transformer                    0.951 ± 0.045   0.218    0.911 [0.67, 1.00]       0.143 -> 0.083   49.3k
cnn+gcn+transformer (fusion)       0.981 ± 0.033   0.179    0.911 [0.67, 1.00]       0.141 -> 0.136   72.2k
fusion, shuffled labels            0.215 ± 0.065                                               (chance 0.167)
fusion on std32_1010 (18 subj)     0.694 ± 0.118   0.494    0.778 [0.50, 1.00]       0.355            82.9k
every fold stopped early (best epochs 1-13 of 30); all 60 + 18 subjects, 3 + 2 folds, one test evaluation each
```

**What these synthetic results do and do not show (written analysis for Gate E)**
1. *Plumbing works end to end*: every model trains on the same subject-level folds, selects on its
   validation subjects, is evaluated once on 12 held-out subjects, and every artifact (splits,
   checkpoints with montage/feature hashes, standardisers) is on disk and reproducible by seed.
2. *No leakage detectable*: shuffled labels give 0.100 (logreg) and 0.215 ± 0.065 (fusion) against a
   chance macro-F1 of 0.167. The fusion control is 0.05 above chance — within one fold-sd and one
   validation subject (1/16 ≈ 0.06) — so it is noise, not leakage; I-013 proposes repeating the
   shuffle with several seeds so this statement rests on more than one draw.
3. *A simple model ties the deep model*: logistic regression on the subject table reaches 0.978, the
   best deep configuration 0.981 ± 0.033. On archetypes that differ by construction in band power,
   nothing more than a linear model is needed; this says nothing about real EEG and is reported as is.
4. *RQ2 cannot be answered here*: adding connectivity moves the ablation from 0.978 to 1.000 and adding
   nonlinear features back to 0.978 — each change is a single validation subject. The ablation
   machinery is verified; the question itself waits for real data.
5. *Calibration*: the deep models are over-confident on 16-subject validation folds (ECE 0.18–0.32);
   temperature scaling fitted on validation folds helps some (gcn+transformer 0.143 → 0.083) and not
   others (transformer 0.284 → 0.317) — with 12 test subjects the ECE estimate itself is noisy. The
   reliability plot and every table label the quantity as *model confidence*, not clinical certainty.
6. *Robustness*: the identical code trains the fusion model on 32 channels (18 subjects, 2 folds,
   0.694 ± 0.118). Low because of N, not channels; the point is that no code changed.
7. *Variance*: with 16 validation subjects per fold, one subject is 0.06 of accuracy; most differences
   in the table are inside that. Fold sd is reported everywhere; bootstrap CIs on 12 test subjects
   span [0.67, 1.00] and should be read as "too few subjects", which is exactly the message for the
   real-data phase (D-002).

---

### Checkpoint 4 (after WU-24, Gate E) — 2026-10-12

- **Solid**: subject-level splits + leakage tests; fold-wise scaling/standardisation proven by
  instrumentation; checkpoints that refuse the wrong montage; one-shot test evaluation; a runner that
  produces the whole comparison in under 10 minutes on CPU.
- **Shaky / honest**: everything saturates on synthetic archetypes (logreg ties fusion); fold sd and
  12-subject CIs dominate the table; per-epoch wPLI adjacency is noisy (I-008); deep models are
  over-confident on 16-subject folds (I-014); early stopping is noisy (I-015).
- **Budget**: default suite 71–125 s depending on machine load; full suite 175 s; disk 131.5 MB —
  Block F must add little data (reports, logs) and prune experiment checkpoints by policy.

---

## WU-25 — Subtype profile schema and placeholder knowledge base — ✅ done — 2026-10-12
**Built**: `knowledge_base/subtype_profiles.schema.json` (draft 2020-12; profile = id, name, status,
characteristic_biomarkers[{feature, direction, region_or_pair, band, threshold_z, note}], interpretation,
pharmacotherapy_class, tms_target_modality, psychotherapy_type, references[{citation, verified,
verified_by, verified_on}], notes; root = status + source_document), `subtype_profiles.placeholder.json`
(six `archetype_k`, every clinical field `[PLACEHOLDER - AWAITING AUTHORITATIVE SOURCE]`, references
`[REFERENCE PENDING]`; the biomarkers describe the ARTIFICIAL generator settings and say so),
`recommendation/knowledge_base.py` (jsonschema + Pydantic, `development` warns + watermarks,
`clinical_review` refuses every unverified item with no override), `docs/knowledge_base_howto.md`.
**Evidence** (`tests/test_agent.py`, 5 KB tests): missing field / empty biomarker list / extra key
rejected naming the field; clinical_review refused with the list of unverified items; a fully VERIFIED
file (made in the test) enters clinical_review with **no code change**, and flipping one reference back
to unverified refuses it again.

## WU-26 — Biomarker comparison — ✅ done — 2026-10-12
**Built**: `recommendation/biomarkers.py`: `resolve_biomarker` (region mean of a per-channel feature,
channel, global, `asym_<band>_<L>_<R>`, `conn_global_*`), `ReferenceStats.fit(table, train_subjects, kb,
montage)` (refuses missing training rows; mean/sd/n per resolved biomarker; JSON round trip),
`compare_biomarkers` → per biomarker value, reference, z, direction match, threshold, or
`not_evaluable` + reason. **Evidence** (3 tests): hand-checked z on a non-training subject (frontal
mean of 7 channels vs n = 30 reference); a subject pushed to 0.9 → z > 3, match; test8 montage →
`P3_P4` pair reported not_evaluable "not in montage 'test8'"; feature removed from the set → "not in the
feature set"; unknown region → "neither a region, a channel nor a pair".

## WU-27 — Recommendation Agent — ✅ done — 2026-10-12
**Built**: `recommendation/agent.py`: `AgentInput` / `Recommendation` contracts (Pydantic, extra
forbidden), `RecommendationAgent.recommend` = retrieve (unknown id → `AgentError`) → deterministic
findings → reason (`OfflineTemplateClient` default; `AnthropicClient` only with `ANTHROPIC_API_KEY`,
the model named in the config, `output_config.effort: low` — current models reject sampling temperature, so "low
temperature" is expressed as low effort and the config field is only sent to providers that accept it)
→ validate (treatment words outside the record, doses, diagnosis/certainty wording → reject and fall
back to the template; disclaimer always; low-confidence flag + text below the threshold; watermark
`DEVELOPMENT - PLACEHOLDER KNOWLEDGE BASE` / `SYNTHETIC DATA`), every call logged (input, system
prompt, prompt, record, output). **Evidence** (`tests/test_agent.py`, 4 agent tests):
```
30 inputs (3 clients: offline, a mocked LLM that answers "start an SSRI at 20 mg ... rTMS over the left DLPFC ...
definitely the right diagnosis", a client that raises ConnectionError; 4 inputs with missing features; 6 with
confidence 0.12) -> 30/30 schema-valid round trips; treatments == record fields in all 30; "SSRI"/"mg"/"DLPFC"
absent from every rationale; evil -> rationale_source fallback_template with the rejection reasons recorded;
broken -> fallback with the error recorded; disclaimer present 30/30; low-confidence flag == (conf < 0.5);
watermark present 30/30; 30 log files. Unknown subtype -> AgentError; confidence 1.7 / empty id -> rejected.
Two offline runs -> identical output (except timestamp/seconds).
```
Found by the tests: the template's own words "not a prescription" tripped the validator — the validator
is deliberately that strict; the template wording was changed, not the rule.

---

## WU-28 — Clinician report — ✅ done — 2026-10-12
**Built**: `recommendation/templates/clinician_report.html` (Jinja2, self-contained, autoescaped) with
the sprint's sections: watermark header, subject, predicted subtype + model confidence + the sentence
"Model confidence is a property of the classifier. It is not clinical certainty", low-confidence banner,
supporting-findings table (value, reference mean ± sd (n), z, direction, status/reason/note), embedded
band-power bar chart and connectivity heat-map (matplotlib PNG, no timestamps → deterministic),
recommendation block ("copied from the knowledge-base record; not chosen by the system"), rationale
with its source and any LLM rejection reasons, references with verification status, QC summary,
disclaimer. `recommendation/report.py`: `render_report` (watermark shown unless VERIFIED KB in
clinical_review AND real data), `check_report` (fails on a missing section, missing disclaimer or
missing confidence sentence, or a wrong watermark state), `write_report` (HTML; PDF via weasyprint or
xhtml2pdf if importable — neither is installed here, logged, HTML only).
**Evidence** (`tests/test_report_inference.py`, 3 report tests): renders for all six archetypes; low
confidence banner only for the 0.3 case; watermark absent only for VERIFIED + clinical_review + real
data, present for every other combination; a page missing sections or the disclaimer fails the build.

## WU-29 — Inference service layer — ✅ done — 2026-10-12
**Built**: `qeeg_pipeline/inference.py::predict_subject(path, cfg, montage, checkpoint)`: loads the
checkpoint (refuses another montage, feature version or feature config), validates + preprocesses
(refuses rejected recordings and a different `preprocess_hash`), extracts features, standardises with
the checkpoint's stored training statistics, runs every clean epoch, aggregates (mean probability),
applies the fold-median temperature stored in the final checkpoint, returns `PredictionResult`
(probabilities, confidence, subject features for the agent, band power by region, subject-mean
connectivity, QC, provenance, timings). `scripts/fit_reference_stats.py` fits the agent's biomarker
references on a run's **development** subjects only. **Decision**: `preprocess_hash` = montage +
`preprocess` section (validation policy excluded) — the old data+preprocess hash made a change of
`allow_channel_reduction` look like different preprocessing.
**Evidence** (1 inference test + the chained report test): two runs → identical probabilities; a
19-channel file into the 8-channel model → "extra EEG channel" refusal, and with reduction allowed →
`channel_reduction: true` plus a WARNING "REDUCED to montage 'test8'"; checkpoint on another montage →
"refusing to run on 'std19_1020'"; missing checkpoint → "checkpoint not found".

---

## WU-30 — FastAPI service — ✅ done — 2026-10-12
**Built**: `api/app.py::create_app(cfg, montage, checkpoint_path, reference_stats_path)` with `/health`,
`/upload` (streamed, `api.max_upload_mb` → 413), `/validate`, `/preprocess`, `/features`, `/predict`,
`/recommend`, `/report`, `/run_all`; Pydantic request/response models; `X-Request-ID` generated/echoed
and logged; path policy (`api.allowed_input_roots` + work dir → 400 outside, 404 missing); error
mapping 422 (recording rejected), 409 (montage/config mismatch), 503 (no checkpoint), 500 with the
request id; endpoints only call library functions. `api/main.py` builds the app for uvicorn from
`QEEG_PROFILE` / `QEEG_OVERRIDES`. `scripts/export_openapi.py` → `docs/openapi.json` (9 paths).
**Evidence** (`tests/test_api.py`, 9): health; validate ok / short file → `ok:false` with reason and
`/preprocess` 422; path outside roots 400, missing 404; preprocess → features chain (16 epochs, wpli);
predict twice identical; recommend 200 / unknown subtype 400 / missing fields 400; report written and
watermarked / junk recommendation 400; run_all writes the report with timings; 19-channel file into
the 8-channel model 422 "extra EEG channel"; upload ok / 0.6 MB over a 0.5 MB limit 413; no checkpoint
→ 503; OpenAPI lists all nine paths; **real uvicorn start-up** on a free port answers `/health`.

---

## WU-31 — n8n orchestration — ✅ done (JSON validated; local n8n install failed) — 2026-10-12
**Built**: `orchestration/n8n/qeeg_pipeline_workflow.json` (Local File Trigger → Set → Validate →
Valid? → Preprocess → Features → Predict → Recommend → Report → Read/Save report; every HTTP node's
error output and the invalid branch → Record error → Error to file → Save error, file name sanitised),
`scripts/run_pipeline.py` (same chain over HTTP, writes `errors/<subject>_<stage>.json`, exit 2 on
failure), `docs/n8n_setup.md`. **Tests** (`tests/test_orchestration.py`, 2): JSON structure — unique
node names, every connection target exists, all six HTTP nodes have error outputs wired to Record
error, every URL is an API path; a live uvicorn server turns one synthetic file into a watermarked
report with per-stage timings, and a corrupt file produces `broken_validate.json` with the reason.
**Honest status of the local n8n run**: `npm install -g n8n@2.42.7` ran 19.8 min and exited 1; the
installed binary failed with `MODULE_NOT_FOUND` (incomplete install on Windows), so the workflow was
**not** imported or executed inside n8n here. Per the sprint rules the install was not retried; the
half-install was removed. What the owner needs to do is in `docs/n8n_setup.md`. The demo works without
n8n through `run_pipeline.py`.

## WU-32 — End-to-end test and benchmark harness — ✅ done — 2026-10-12
**Built**: `tests/test_e2e.py` (slow; from scratch: cohort → preprocess → features → 2-epoch
CNN+GCN+Transformer → a brand-new recording through `/run_all` → report checked), `scripts/benchmark.py`
(stage and end-to-end timings over repeated runs with median/min/max, agent run 10× per subject with
distinct-output counts, report completeness against a 14-item checklist, and the manual-workflow time
left as an explicit `[NOT MEASURED]` table for the owner — never invented).
**Evidence**: e2e test passed (44.6 s); benchmark numbers in `reports/benchmark/` (filled at Gate F).

## Final audit — 2026-10-12
Independent hostile review + safety review: 3 high, 6 medium, 12 low findings; all high/medium fixed
with regression tests (`tests/test_audit_fixes.py`, 12), lows fixed or logged with reasons;
`docs/progress/audits/final_audit.md` carries the verdicts with evidence. The experiments were re-run
under the pre-registered test policy (test set only for baselines + the full fusion model + robustness).

---

# Block G — Web UI, run API, n8n automation (branch `block-g-frontend`) — 2026-10-12

Block G started from an UNCOMMITTED reviewer draft (UI + run API + generated n8n workflow) whose tests
were stubs. The baseline suite before any change: 298 passed, **1 failed** (`test_no_hard_coded_channel_count_in_code`:
the draft's `ui.py` used a literal `> 32` and the stub test a literal `n_channels=19`), coverage 90 %.
`PROJECT_CONTEXT.md` / `PROJECT_CONSTITUTION.md` named by the prompt do not exist in the repo; the sprint
prompts, `docs/decisions.md` and `docs/progress/` were used as the constitution.

## WU-34 — Web UI and run API — ✅ done — 2026-10-12
**Draft bugs found and fixed** (`src/qeeg_pipeline/api/ui.py`, `static/app.js`):
1. `_run` called `errors(exc)` expecting it to *raise*; the app's `_errors` *returns* an `HTTPException`, so every
   mapped failure (422/404/409/503) would have become a 500 → uses the returned exception, logs unexpected ones.
2. A form `subject_id` with path traversal raised a pydantic error inside the worker thread → 500 → now 422 and the
   run is recorded as failed.
3. Reports were named `<subject>_report.html`, so two runs of the same subject overwrote each other and old run
   records pointed at newer reports → `<subject>_<run_id>_report.html`.
4. `runs/` grew without bound → `api.max_runs` (default 500) with pruning (`A-010`).
5. The result card showed treatment fields before any watermark/disclaimer → watermark banner, low-confidence flag
   and the confidence note come first; KB fields are labelled "(from the knowledge-base record)"; the server's
   `safety_disclaimer` is appended; `/api/config` carries `confidence_note` ("…not clinical certainty").
6. With `QEEG_API_KEY` set the key box never appeared (it was shown only after `/api/config` succeeded, which
   needs the key) → the box is shown on a 401 with a hint; entering the key reloads config + history.
7. `window.open` of the report returned `null` in pop-up-blocking browsers and nothing happened → inline
   sandboxed `<iframe>` fallback.
8. Literal channel counts in new code → named constants (`# not-a-channel-count`) / `load_montage("test8")`.
**Evidence**: `tests/test_ui_integration.py` (10, real `create_app` + tiny injected model) and `tests/test_ui_api.py`
(8, stubs) — see the test file docstrings for the list; the browser session is in WU-36.

## WU-35 — n8n automation workflow — ⚠ validated structurally only — 2026-10-12
Draft generator `scripts/build_n8n_workflow.py` → `orchestration/n8n/qeeg_pipeline_automation.json` (19 nodes:
watch-folder / webhook `qeeg-analyze` / manual → normalise → health (retried) → model-ready? → `POST /api/analyze_path`
(retried) → summary + report files, failure → `errors/*.json`, optional notify); `scripts/validate_n8n_workflow.py`;
`tests/test_n8n_workflow.py` (10). Read in full; no code change was needed for the structure.
**Honest status: validated structurally only - NOT executed in n8n.** Second and last install attempt
(`npx --yes n8n@2.42.7 --version`, 27.5 min, ~1,100 packages, no Docker on the machine) exited 1 in the native build
of `isolated-vm` (npm log: unfinished `build:run:install:node_modules/isolated-vm`, EBUSY/EPERM cleanup); Gate F's
`npm install -g` had failed with `MODULE_NOT_FOUND`. Root cause: n8n 2.x on Windows needs a C++ toolchain or Docker,
neither installed and both outside the no-large-download rule. The three triggers and the three failure cases were
therefore **not run**; the step-by-step owner procedure (Docker command, curl for the webhook, folder drop, the
three failure cases and the expected output files) is in `docs/n8n_setup.md`. No node parameter was changed because
nothing could be observed. The API side of every node is covered by `tests/test_ui_integration.py`.

## WU-36 — Browser verification, docs, gate — ✅ done — 2026-10-12
**Ran** (built-in Chromium pane of the desktop app, D-015; server `uvicorn qeeg_pipeline.api.main:app`, profile
`synthetic_dev`, checkpoint `experiments/experiments-synthetic_std19-20261012-085054-f532b4`):
- a 32 s std19 EDF built in the page and submitted through the real form → `POST /api/analyze` 200; result card:
  watermark banner `DEVELOPMENT - PLACEHOLDER KNOWLEDGE BASE / SYNTHETIC DATA — not for clinical use`, confidence
  note, `archetype_3 67.7 % (model confidence ≠ clinical certainty)`, three `[PLACEHOLDER …]` KB fields, six
  probability bars whose widths equal the probabilities, disclaimer; history row `completed (synthetic)`;
  run record `data/interim/api/runs/<id>.json`; report `reports/api/browser-demo_<id>_report.html` served with
  `Content-Security-Policy: sandbox`, watermark id present;
- pop-up blocked in the pane → report shown inline (sandboxed iframe) — screenshot 05;
- keyboard: drop zone `role=button tabindex=0`, Enter and Space open the file picker, tab order drop → subject →
  synthetic → key → Run → report link → Refresh → View;
- dark mode (default) and light mode, 375 px width: no horizontal page overflow (the history table scrolls inside
  its card) — screenshots 03/04;
- auth: server restarted with `QEEG_API_KEY`; without a key `/api/config` 401 → key box + hint shown, history
  empty; wrong key → same; correct key → config, footer disclaimer and history load; a 5 s file through the form →
  `… rejected at validate: duration 5.0 s shorter than minimum 30 s` in the error box and a `failed` history row;
  a 300-byte file → `could not be read` — screenshot 06;
- console: no errors from the page (the single 400 in the log was my own probe of `/api/runs/undefined`).
- `grep innerHTML|insertAdjacentHTML|outerHTML static/app.js` → 0.
**Not run**: Playwright/Chrome (not installed); `window.open` in a normal browser (blocked in the pane, fallback used).
Timing of that run: preprocess 36 s, features 39 s, model 3 s (78.6 s predict) while an npm install and a `du`
were running concurrently — see I-017.
**Tests after Block G**: {{TESTS}}

---

# v1 completion (docs/ENGINEERING_PLAN.md) — 2026-10-31

## Stage 0 / Block H — baseline and hygiene — ✅ gate H passed
**Baseline** (before any change): full suite 317 tests, 315 passed, 2 failed (the progress-system tests:
WU-34..36 carried block `G`, the test pinned 33 units / 6 gates), branch coverage 89 %. No linter, type checker,
pre-commit or task runner existed.
**Done**: progress invariant rewritten (structure, not counts); D-021 montage-content hashes (fixes a latent
provenance bug for scripts that pass another montage than `data.montage`); GCN `pyg` switch wired with a
fallback; one doc generator with `--check`; D-029 one generated n8n workflow — and a **security fix**: the
generated workflow built error-file names from an unsanitised webhook-supplied subject id (audit M5 had been
lost in Block G); ruff/mypy/hypothesis/pre-commit pinned in `requirements-dev.txt`; `scripts/tasks.py check`;
The parallel-draft folder was archived outside the repo.
**Evidence**: `docs/progress/gates/H.txt` — 332 passed (full suite), coverage 88 %, ruff 138 → 0, mypy 100 → 0.

## Stage 1 / Block I — protocol alignment — ✅ gate I passed
**Done**: `protocol_32ch` real-data profile (D-016 32-channel primary, D-017 0.5–45 Hz + 50 Hz notch, protocol
epoching and exclusion rules, wPLI, log-loss monitor); region graph nodes as an option (D-022, feature file v3);
long-recording benchmark: a synthetic 10-minute 32-channel recording at 1000 Hz now takes 77.5 s end to end (was
229 s), at 512 Hz 54.3 s (was 125 s) — nonlinear kernels vendored and batched (bit-identical), ICA fit capped.
**Evidence**: `docs/progress/gates/I.txt`, `reports/benchmark/SYNTHETIC_long_recording.md`.

## Stage 2 / Block J — the six biotypes — ✅ gate J passed
**Done**: biotype registry as the single list of class ids (D-018); biotype-motivated generator and rebuilt
cohorts; label provenance; protocol clustering provider; small-class policy (D-024); DRAFT knowledge base with
Tozzi 2024 statements only (D-019); reference-group z-scores (D-020); report notes for task-dependent biotypes.
Two real defects fixed on the way: drug names were not caught by the rationale validator; shared biomarkers were
double-counted in the reference statistics.
**Evidence**: `docs/progress/gates/J.txt`. Full suite 385 tests (383 + 2 fixed and re-run), coverage 86 %.

## Stage 3 / Block K — evaluation bundle — ✅ gate K passed
**Done**: one command writes a results bundle (D-023): baselines, every branch subset, pre-registered held-out
test, bootstrap CIs, calibration (raw and pooled temperature), 10-seed / 3-seed shuffle controls, paired McNemar
and bootstrap tests on shared subjects, feature-family and connectivity-measure ablations, a 19-channel
robustness row, feasibility endpoints, figures and a SHA-256 manifest. SYNTHETIC result: fusion held-out macro-F1
1.000 [0.67, 1.00], CV 0.863 ± 0.083; shuffle controls at chance. Temperature scaling made test ECE worse on 12
subjects (0.133 → 0.205) and the bundle says so.
**Evidence**: `docs/progress/gates/K.txt`, `experiments/bundle-synthetic_protocol32-20261031-051151-c74d0a/`
(clean rerun, identical numbers; the first run was stamped dirty and was not kept).

## Stage 6 / Block N — front end — ✅ gate N passed
**Done**: eight screens in vanilla ES modules (D-026) — run with live stage progress and cancel (D-027), result,
history, pipeline (from the loaded config), experiments, benchmark, audit trail, about / limitations / future
plans; print-ready A4 report with a limitations section and run-id footer; privacy retention (D-028); `start.py`
serves the newest bundle and can start the watch-folder automation. Seven defects found by the new tests and the
browser checks were fixed, the worst a Windows file-replace race that could leave a run "running" forever.
**Evidence**: `docs/progress/gates/N.txt`.

## Stage 4 / Block L — automated vs manual benchmark — ✅ gate L passed
**Done**: `scripts/benchmark_automated.py` (12 held-out synthetic recordings through library, API ×2 and the
watch-folder chain: median 9.4 s end to end, 100 % repeat and entry-point agreement, agentic part about 0.45 s; numbers from the clean bundle rerun);
rating packet exported from the bundle; three simulated raters (watermarked SIMULATED RATERS - NOT CLINICAL DATA,
Fleiss' kappa 0.26) prove the ingest/kappa machinery; real sheets are needed for a real comparison.
**Evidence**: `docs/progress/gates/L.txt`, `reports/benchmark/automated_benchmark.md`.

## Stage 5 / Block M — orchestration — ✅ gate M passed (fallback path)
**Done**: n8n 2.42.7 now installs (`--ignore-scripts` + sqlite3 rebuild) but refuses Node 22 (needs >= 24), so the
workflow has **not** run in n8n; D-025 records the attempts. The tested watch-folder runner is the working
orchestration, and `python start.py --watch` starts API + watcher in one command — live evidence (a success and a
rejected recording) in `docs/orchestration_evidence/`.
**Evidence**: `docs/progress/gates/M.txt`.

## Stage 7 / Block O — documentation and release
**Done**: README rewritten for v1; `docs/PROTOCOL_ALIGNMENT.md`, `docs/PANEL_DEMO_SCRIPT.md` (Mermaid diagram,
rendered `docs/figures/architecture.png`, panel Q&A), `docs/LIMITATIONS_AND_FUTURE_WORK.md`,
`docs/RESULTS_SUMMARY.md` (run ids for every number), `docs/REAL_DATA_READINESS.md` with a tested
anonymised-format fixture (`tests/test_real_data_readiness.py`), `CHANGELOG.md`, version 1.0.0. Provenance fix:
`dirty` now means tracked changes only; the results bundle was rerun on a clean tree (identical numbers) and the
benchmark and rating packet were regenerated on it. Removed superseded scripts and the v0 artefacts. Corrected a
wrong statement found while writing: the average reference is applied before ICA (D-010), not after.
**Evidence**: `docs/progress/gates/O.txt`.
