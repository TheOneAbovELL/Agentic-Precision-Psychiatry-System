# Agentic Precision-Psychiatry Recommendation System on Multi-Branch qEEG Subtyping: A Feasibility Study

Minor project (B.Tech AI & ML, 3rd year), version 2.0 - the final build for the corrected problem statement. A
resting-state qEEG pipeline that validates and preprocesses 32-channel (or any confirmed cap) EEG, maps it onto
68 cortical regions, extracts spectral, connectivity and nonlinear features at those cortical nodes, estimates one
of the six depression/anxiety biotypes of Tozzi et al. (*Nat Med* 2024) with a 1D-CNN + GCN + Transformer fusion
model, relates the output to HAM-A and MADRS, and produces a clinician report whose recommendation text
(pharmacotherapy class, TMS target/modality, psychotherapy type) is retrieved from a controlled knowledge base.

> **Decision support for clinician review, never a diagnosis or a prescription.** The model never chooses a
> treatment: the knowledge-base record is copied before any language model runs, and a rationale that names a
> treatment is rejected. Model confidence is not clinical certainty. The server watermarks every output while the
> knowledge base is not clinically verified or the data are synthetic.

> **Status.** Everything runs end to end and is evaluated **on synthetic recordings** generated from this
> project's assumptions. The knowledge base is a **DRAFT** (Tozzi 2024 statements only, no clinician sign-off).
> Real recordings plug in **without code changes**: [docs/DATA_INTEGRATION_GUIDE.md](docs/DATA_INTEGRATION_GUIDE.md).

![architecture](docs/figures/architecture.png)

## Start everything with one command

```bash
python start.py
```

[start.py](start.py) finds a Python with the project installed, picks the served model (`experiments/ACTIVE`,
else the newest results bundle), starts the FastAPI server, waits for `/health` and opens the web UI. Stop it with
Ctrl+C.

| Situation | Command |
|---|---|
| no virtual environment yet | `python start.py --install` |
| **new data set** (recordings + participant sheet in `data/datasets/<name>/`) | `python start.py --train <name>` |
| no trained model yet (synthetic demonstration) | `python start.py --setup` (synthetic protocol cohort + full results bundle) |
| a cap with no cortical operator yet | `python start.py --setup-anatomy` (one-time fsaverage template, ~430 MB) |
| also analyse files dropped into a folder | `python start.py --watch` (default `data/watched`) |
| key-protected mode | `python start.py --api-key my-secret` |
| see the plan without starting | `python start.py --check` |

Other flags: `--run experiments/<bundle>`, `--profile`, `--port`, `--host`, `--no-model`, `--no-browser`, `--reload`.

## New data: no code changes

```bash
python scripts/onboard_dataset.py new   aiims_patna_2027   # folder with templates
# copy recordings into data/datasets/aiims_patna_2027/recordings/, fill participants.csv (IDs only)
python scripts/onboard_dataset.py check aiims_patna_2027   # readiness report: READY TO TRAIN / INFERENCE ONLY / BLOCKED
python scripts/onboard_dataset.py train aiims_patna_2027   # trains, evaluates, becomes the served model
```

The same steps are buttons under **Advanced → System Information → Data sets**. The cap is matched to an existing montage or a montage is
generated from the channel names; recorded EOG (also bipolar, TDBRAIN-style) feeds the ICA eye rule; the
participant sheet is the Appendix-1 form as a validated table. Details and fixes for every message:
[docs/DATA_INTEGRATION_GUIDE.md](docs/DATA_INTEGRATION_GUIDE.md).

## ICMR data set (unlabelled)

The ICMR resting-EEG recordings (31 channels, 1000 Hz, about 12 minutes, no diagnosis or rating-scale labels) are read in
place from `ICMR/` and never modified. The steps below rebuild everything, about 1.5 hours on a laptop CPU:

```bash
python scripts/prepare_icmr.py              # read-only inventory, de-duplication, participant sheet (data/datasets/icmr/)
python scripts/onboard_dataset.py train icmr  # preprocess, features, subtype discovery, models, results bundle
python start.py                              # serves the model named in experiments/ACTIVE
```

Because there are no clinical labels, the subtypes are **data-derived** (hierarchical clustering of the EEG features),
not diagnoses. On this data set no number of subtypes passed the validity checks, so every subtype is shown as
unconfirmed, and a high classifier score only means the network re-learns the clustering. The **Overview** screen states the
research status; **Advanced → Cluster Validation** shows the method, the table over k, the data audit, held-out results and
shuffled-label controls; **New Analysis** has the study-recording picker.
Results and limitations: [docs/ICMR_RESULTS.md](docs/ICMR_RESULTS.md) · handover and demo: [docs/HANDOVER.md](docs/HANDOVER.md).

## The pipeline

| Stage | Protocol setting (profile `protocol_32ch`) |
|---|---|
| Load and validate | EDF, BDF, GDF, BrainVision, EEGLAB, FIF, CSV; BIDS channel types; channels mapped to the montage by name; rate and length read from the file |
| Filter | zero-phase FIR band-pass 0.5-50 Hz, 50 Hz notch (+ harmonics), resampled to 250 Hz |
| Bad channels | flat / noisy / uncorrelated detection, spherical-spline interpolation (at most 12.5 % of channels) |
| Reference | common average |
| ICA | Picard (extended), fitted on a 1 Hz high-passed copy; components removed by correlation with the **recorded EOG** (Fp proxy if none) and by **ICLabel** (eye, muscle, heart, line, channel noise, p >= 0.8); every decision logged |
| Epochs | 2 s, peak-to-peak > 200 µV rejected, >= 40 clean epochs required |
| Cortical nodes | template **eLORETA** (fsaverage, 3-layer BEM) onto the **68 Desikan-Killiany cortical regions**; subcortical structures excluded |
| Features | band power, ratios, frontal and regional asymmetry, lobe summaries, wPLI connectivity, Hjorth, sample entropy, Higuchi FD - at the cortical nodes |
| Model | 1D-CNN (time series) + GCN (cortical connectivity graph) + Transformer (context), fused; compared with every single branch and three classical baselines on subject-level splits |
| Recommendation | knowledge-base record retrieved for the predicted subtype; biomarker z-scores against a named reference group |
| Evaluation | accuracy, precision, recall, (macro) F1, per-class, confusion, ROC-AUC, calibration (ECE, temperature), shuffled-label controls, paired tests, HAM-A / MADRS associations |
| Orchestration | n8n 2.x workflow (watch folder, webhook, manual) and the equivalent tested watch-folder runner |

## The web UI

`python start.py` opens `http://127.0.0.1:8000/`. **The first screen is for analysing your own EEG recording**: drop a file
(or pick a study sample), read the automatic recording check (format, duration, sampling rate, channels matched), press
**Analyse Recording**, follow the live processing stages, and read the result.

* **Result** - the main observation first; raw and preprocessed EEG traces; findings with where they are, why they are
  reported and what limits them; spectra with frequency bands; labelled connectivity matrices; cortical map; a reliability
  table that keeps seven questions apart (signal quality, model score, calibration, cluster assignment, cluster stability,
  independent validation, clinical validity); held-out intervals and a calibration plot; review considerations.
* **Recordings**, **Results**, **Reports** (11 sections, HTML and PDF).
* **Advanced** menu - Signal Explorer, Preprocessing Details, Spectral and Connectivity Analysis, Feature Explorer, Model
  Evaluation, Subtype Discovery, Research Methodology, System Information.

Uploads up to 500 MB. The uploaded file is deleted after the run; a 60 s signal excerpt stays with the result so it can be
inspected (D-045). Observations compare a recording with the study's own development participants, which are not healthy
controls (D-044). Nothing is called abnormal, no diagnosis is given and no treatment is recommended. Architecture:
[docs/APPLICATION_ARCHITECTURE.md](docs/APPLICATION_ARCHITECTURE.md) · where everything lives:
[docs/UI_CAPABILITY_MAP.md](docs/UI_CAPABILITY_MAP.md). Plain ES modules, no build step, works offline (D-026).

## Reproduce the results

```bash
python scripts/build_cohort.py --profile synthetic_protocol32 --cohort synthetic_protocol32 --prune-raw
python scripts/build_cohort.py --profile synthetic_dev --cohort synthetic_std19_small --subjects-per-class 4 --prune-raw
python scripts/run_experiments.py --profile synthetic_protocol32 --cohort synthetic_protocol32 \
    --robustness-cohort synthetic_std19_small --robustness-profile synthetic_dev
python scripts/benchmark_automated.py --bundle experiments/<bundle>
```

The bundle folder holds `RESULTS.md`, `bundle.json`, figures and a SHA-256 manifest. The numbers quoted in the
documents, with the runs they come from, are in [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md).

## Development

```powershell
python -m venv $env:USERPROFILE\.venvs\eeg-minor        # short path: Windows path-length limit
& $env:USERPROFILE\.venvs\eeg-minor\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-optional.txt -r requirements-dev.txt -e .
python scripts/tasks.py check      # lint, typecheck, generated docs, n8n workflow, UI guard, JS tests, fast tests
python scripts/tasks.py test-all   # every test including the slow end-to-end ones, with coverage
```

The channel count is never hard-coded: every shape comes from a montage YAML in `configs/montages/` (a test scans
the code for bare channel counts); the cortical node set comes from the operator file in `configs/cortical/`.

## Repository layout

| Folder | Purpose |
|---|---|
| `configs/` | stage configs, montages, cortical operators, profiles (`protocol_32ch` real data, `synthetic_protocol32`, `synthetic_dev`; generated `ds_<name>` per data set) |
| `src/qeeg_pipeline/` | `data` (loader, participant sheet), `preprocessing`, `cortical.py`, `features`, `models`, `training`, `evaluation`, `recommendation`, `onboarding.py`, `api` (+ `static/` UI), `biotypes.py`, `inference.py` |
| `knowledge_base/` | biotype registry, DRAFT knowledge base and its schema |
| `data/datasets/` | drop-in data sets (git-ignored: patient data are never committed) |
| `scripts/` | one command per stage, onboarding, results bundle, benchmarks, rating harness, watch-folder runner, n8n launcher, doc generators, task runner |
| `orchestration/n8n/` | generated n8n workflow export |
| `experiments/`, `benchmark/`, `reports/` | results bundles, rating packets, generated reports (all SYNTHETIC-labelled); checkpoints are git-ignored except the served fusion checkpoint of the current bundle, so a fresh clone starts without retraining |
| `tests/` | unit, property, integration, end-to-end, regression and UI tests; `tests/js/` for the UI helpers |
| `docs/` | decisions, guides, progress records and the documents below |

## Documentation

- **New data:** [docs/DATA_INTEGRATION_GUIDE.md](docs/DATA_INTEGRATION_GUIDE.md) · participant sheet: [docs/participants_data_dictionary.md](docs/participants_data_dictionary.md)
- EEG replication of the six fMRI biotypes (branch `biotype-replication`, decision D-046): [protocol](docs/biotype_replication/BIOTYPE_PROTOCOL.md) · [work log](docs/biotype_replication/WORK_LOG.md) · [what to do when MODMA / TDBRAIN arrive](docs/biotype_replication/DATASET_INTAKE_CHECKLIST.md) · [sample-size study](docs/biotype_replication/power_analysis.md)
- Panel: [docs/PANEL_DEMO_SCRIPT.md](docs/PANEL_DEMO_SCRIPT.md) · results: [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md) · limitations and future work: [docs/LIMITATIONS_AND_FUTURE_WORK.md](docs/LIMITATIONS_AND_FUTURE_WORK.md)
- Protocol: [docs/PROTOCOL_ALIGNMENT.md](docs/PROTOCOL_ALIGNMENT.md) · real data: [docs/REAL_DATA_READINESS.md](docs/REAL_DATA_READINESS.md)
- ICMR: [docs/ICMR_RESULTS.md](docs/ICMR_RESULTS.md) · [docs/HANDOVER.md](docs/HANDOVER.md) · UI map: [docs/UI_CAPABILITY_MAP.md](docs/UI_CAPABILITY_MAP.md)
- Decisions: [docs/decisions.md](docs/decisions.md) · engineering plan: [docs/ENGINEERING_PLAN.md](docs/ENGINEERING_PLAN.md) · changes: [CHANGELOG.md](CHANGELOG.md)
- Configuration: [docs/configuration.md](docs/configuration.md) · every option: [docs/config_reference.md](docs/config_reference.md) · montages: [docs/montage_upgrade.md](docs/montage_upgrade.md)
- Preprocessing: [docs/preprocessing.md](docs/preprocessing.md) · features: [docs/feature_dictionary.md](docs/feature_dictionary.md) · knowledge base: [docs/knowledge_base_howto.md](docs/knowledge_base_howto.md)
- API: [docs/openapi.json](docs/openapi.json) · n8n and the watch-folder runner: [docs/n8n_setup.md](docs/n8n_setup.md)
- Progress: [docs/progress/STATUS_DASHBOARD.md](docs/progress/STATUS_DASHBOARD.md) · [PROGRESS.md](docs/progress/PROGRESS.md) · gates: [docs/progress/gates/](docs/progress/gates/)

`python scripts/check_docs.py` verifies that every link and referenced path exists.
