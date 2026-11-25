# Changelog

All notable changes to this project. Versions follow semantic versioning; the project is a research prototype,
and every number below comes from synthetic recordings.

## [Unreleased] - ICMR integration

### Added
- Landing page built around analysing your own recording: drop zone, automatic validation with a recording summary, real
  upload progress, study samples beside it; initial loading screen; Advanced dropdown menu.
- Live processing stages from real backend callbacks (validation, filtering, artefact handling, epoching, features, model,
  interpretation, report); cancel between preprocessing steps; retry; recovery of a running analysis after a reload; one
  submission at a time; reconnect after a dropped connection.
- Signal excerpt per run (D-045), `GET /api/runs/{id}/signal`, an EEG signal tab in results and a signal figure in the report.
- Reliability table with seven separate questions, calibration plot, held-out intervals, stability charts; each finding says
  where, why it is reported and its limitations; absolute band power; band shading on spectra.

### Fixed
- Uploads were limited to 50 MB, below the size of 54 of the study recordings: now 500 MB.
- The EEG scale bar was drawn at half the height of the traces' scale; raw traces could drift out of view.

- Evidence layer (`evidence.py`, D-044): per-recording observations against the study's development participants (leave-self-out),
  distributions, lobe evidence, largest single-feature differences with the multiple-comparison caveat, review considerations
  triggered by facts of the run, and a validation summary read from the artifacts. New `GET /api/validation` and
  `GET /api/runs/{id}/evidence`.
- The report is now an 11-section analysis report with spectrum, distribution and labelled connectivity figures.
- Second UI redesign: one light theme, compact server notice, three separate statuses (pipeline, model, scientific validation),
  linear analysis steps, result tabs with deep links, labelled matrices with legends, titled spectrum axes, an EEG scale bar,
  Cluster Validation page.

### Fixed
- PDF export failed when the Edge launcher exited before the file was written: the app now waits for the finished file.
- The embedded report had lost its formatting (the app's style policy applied to the frame); the report is now served with its
  own strict policy (no scripts, no external loads).
- A single-region lobe group showed connectivity 0.00 within itself; it is now "not defined".
- The About text described the served ICMR model as trained on synthetic data.
- Unvalidated clusters were worded as "subtypes" on screen and in the report.

- ICMR data set onboarding: read-only inventory and content-hash de-duplication with a conservative ownership rule
  (`scripts/prepare_icmr.py`), recordings read in place, resumable `prepare`, Stroop (E-Prime) measures as an independent
  check (D-038 to D-041).
- Exploratory subtype discovery for unlabelled data (`training/subtypes.py`): test set drawn first, k chosen on
  development subjects with a reproducible validity test, generated DRAFT registry and knowledge base (D-039, D-042).
- UI: Overview page, sample-recording picker, raw-vs-cleaned spectrum, region-by-region connectivity heat map.
- Results and handover documents: `docs/ICMR_RESULTS.md`, `docs/HANDOVER.md`.
- PDF export of the clinician report through a locally installed Edge / Chrome / Chromium (offline, on demand,
  `GET /api/runs/{id}/report.pdf`, Download PDF button); a clear 501 message when no browser exists.
- n8n executed live on Node.js 24 (webhook success, webhook and watch-folder failures); evidence in
  `docs/orchestration_evidence/`; two generator defects found by running it (workflow id, `triggerOn`) and fixed.
- A server-driven DATA-DERIVED banner on every page, louder when the cluster structure is not validated.
- UI redesign (research-application look, navy/teal/off-white palette, light and dark): five primary screens (Overview, New
  Analysis, Recordings, Results, Reports) plus Advanced; a signal viewer (raw and preprocessed EEG, channels, window, scale);
  a file check before analysis; result tabs; a scientific-status list computed from the bundle. New endpoints
  `GET /api/recordings`, `/api/recordings/{id}`, `/api/recordings/{id}/signal`, `POST /api/validate_upload`; capability map in
  `docs/UI_CAPABILITY_MAP.md`.

### Changed
- Treatment fields of the knowledge-base record are no longer shown in the UI or the report, and the template rationale no longer
  restates them; the interpretation layer explains EEG features only.
- The disk-budget guard reports, but no longer limits, real-data folders (`ICMR/`, `data/datasets`, `ds_*` derived folders).
- The subtype validity test is reproducible: exact seeded null draws and split-half r averaged over 50 splits (D-042).
- Amplitude plausibility is judged after a 0.5 Hz high-pass (DC offsets); epochs are capped at 150 clean per recording;
  ICA removal cap and per-class ICLabel thresholds are configurable.

### Result (honest)
- No subtype structure passed the validity checks; the deep fusion model did not beat simple baselines on held-out
  data; scores reflect re-learning the clustering, not clinical truth.

## [1.0.0] - 2026-10-31 - minor-project-v1.0

The completed minor project: protocol-aligned, six-biotype, evaluated, operable and documented.

### Added
- **Protocol alignment** (Stage 1): `protocol_32ch` real-data profile (32 channels, 0.5-45 Hz + 50 Hz notch,
  AIIMS epoching and exclusion rules, wPLI, log-loss early stopping); region graph nodes as an option;
  long-recording benchmark (10-minute 32-channel recordings: 77.5 s at 1000 Hz, 54.3 s at 512 Hz).
- **Six Tozzi 2024 biotypes** (Stage 2): biotype registry as the single list of class ids; biotype-motivated
  synthetic generator and cohorts; label provenance; hierarchical-clustering label provider with the protocol's
  validation checks; small-class policy; DRAFT knowledge base with source statements and page numbers;
  biomarker z-scores against a named reference group; task-dependence note in reports.
- **Results bundle** (Stage 3): baselines, every branch subset, pre-registered held-out test, bootstrap CIs,
  raw and calibrated ECE, multi-seed shuffle controls, paired McNemar and bootstrap tests, feature-family and
  connectivity ablations, 19-channel robustness row, feasibility endpoints, SHA-256 manifest.
- **Benchmark** (Stage 4): automated timing / repeat-consistency / entry-point agreement benchmark; blinded
  rating packet export, ingest and simulated raters (watermarked); Cohen's and Fleiss' kappa.
- **Orchestration** (Stage 5): watch-folder runner equivalent to the n8n workflow; `start.py --watch`.
- **Front end** (Stage 6): eight screens (run with live stage progress and cancel, result, history, pipeline,
  experiments, benchmark, audit trail, about / limitations / future plans); print-ready A4 report;
  asynchronous runs; privacy retention.
- **Documentation** (Stage 7): protocol alignment, panel demo script with architecture diagram, limitations and
  future work, results summary, real-data readiness with a tested anonymised-format fixture.
- Development tooling: ruff, mypy, hypothesis, local pre-commit hooks, `scripts/tasks.py check`, JS unit tests.

### Changed
- The 19-channel development profile is no longer the default; `start.py` serves the newest results bundle
  with the profile it was trained with.
- p-values are printed to four decimals everywhere so documents and UI agree.
- The served fusion checkpoint of the current results bundle is committed (all other checkpoints stay git-ignored)
  so `python start.py` works from a fresh clone.
- Run provenance: `dirty` now means uncommitted changes to tracked files (the run's own new folder made every run
  "dirty" before).

### Fixed
- Reference statistics counted a biomarker shared by two records twice.
- The rationale validator did not reject drug or therapy names (for example "venlafaxine").
- The generated n8n workflow wrote error files under an unsanitised, webhook-supplied subject id.
- Preprocessing and feature hashes followed the configured montage instead of the one actually used.
- A run record could stay "running" forever on Windows when the UI polled it during a write.
- A genuine `TypeError` inside prediction was silently retried by the run layer.

### Removed
- The placeholder knowledge base, the hand-written stage-wise n8n workflow, three single-purpose doc
  generators (now `scripts/gen_docs.py`) and `docs/real_data_checklist.md` (now `docs/REAL_DATA_READINESS.md`).

### Known limitations
- No real recordings, labels, normative controls or clinician review yet.
- n8n 2.42.7 needs Node.js 24; the workflow has not run in n8n on the development machine.
- The manual-rating comparison has run only with simulated raters.

## [0.1.0] - 2026-10-12

Synthetic build sprint (blocks A-G): configuration, montages, synthetic generator, loader and validator,
preprocessing with logged ICA decisions, spectral / connectivity / nonlinear features, CNN + GCN + Transformer
fusion model with subject-level training and evaluation, recommendation agent with a placeholder knowledge
base, clinician report, FastAPI service, first web UI and run API, n8n workflow export.
