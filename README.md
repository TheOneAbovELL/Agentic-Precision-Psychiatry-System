# Agentic Precision-Psychiatry Recommendation System on Multi-Branch qEEG Subtyping: A Feasibility Study

Minor project (3rd-year engineering), version 1.0. A resting-state qEEG pipeline that validates and
preprocesses a 32-channel EEG recording, extracts spectral, connectivity and nonlinear features, estimates one of
the six depression/anxiety biotypes of Tozzi et al. (*Nat Med* 2024) with a 1D-CNN + GCN + Transformer fusion
model, and produces a clinician report whose recommendation text is copied from a controlled knowledge base.

> **Decision support for clinician review, never a diagnosis or a prescription.** The model never chooses a
> treatment: the knowledge-base record is copied before any language model runs, and a rationale that names a
> treatment is rejected. Model confidence is not clinical certainty. The server watermarks every output while the
> knowledge base is not clinically verified or the data are synthetic.

> **Status.** Everything runs end to end and is evaluated **on synthetic recordings** generated from this
> project's assumptions. The knowledge base is a **DRAFT** (Tozzi 2024 statements only, no clinician sign-off).
> Real AIIMS Patna recordings, labels, normative controls and clinician review are still to come:
> [docs/REAL_DATA_READINESS.md](docs/REAL_DATA_READINESS.md).

![architecture](docs/figures/architecture.png)

## Start everything with one command

```bash
python start.py
```

[start.py](start.py) finds a Python with the project installed, picks the newest results bundle under
`experiments/` (checkpoint, reference statistics, montage and profile), starts the FastAPI server, waits for
`/health` and opens the web UI. Stop it with Ctrl+C.

| Situation | Command |
|---|---|
| no virtual environment yet | `python start.py --install` |
| no trained model yet | `python start.py --setup` (synthetic protocol cohort + full results bundle, about 25 min on CPU) |
| also analyse files dropped into a folder | `python start.py --watch` (default `data/watched`) |
| key-protected mode | `python start.py --api-key my-secret` |
| see the plan without starting | `python start.py --check` |

Other flags: `--run experiments/<bundle>`, `--profile`, `--port`, `--host`, `--no-model`, `--no-browser`, `--reload`.

## The web UI

Eight screens at `http://127.0.0.1:8000/`: **Run** (upload or a file on the server, live stage progress,
cancel), **Result** (server-driven banners, biotype, confidence, findings against the reference group, the
record's text with its source statements, QC, provenance, sandboxed report with print and download),
**Results** (history), **Pipeline** (the loaded configuration's parameters), **Experiments** (the results
bundle), **Benchmark** (automated vs manual), **Audit** (who ran what with which model and knowledge base) and
**About** (limitations and future plans). Plain ES modules, no build step, works offline (D-026).

## Reproduce the results

```bash
python scripts/build_cohort.py --profile synthetic_protocol32 --cohort synthetic_protocol32
python scripts/build_cohort.py --profile synthetic_dev --cohort synthetic_std19_small --subjects-per-class 4
python scripts/run_experiments.py --profile synthetic_protocol32 --cohort synthetic_protocol32 \
    --robustness-cohort synthetic_std19_small --robustness-profile synthetic_dev
python scripts/benchmark_automated.py --bundle experiments/<bundle>
python scripts/manual_rating_template.py export --bundle experiments/<bundle>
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
the code for bare channel counts). Parameters live in `configs/` with profiles in `configs/profiles/`.

## Repository layout

| Folder | Purpose |
|---|---|
| `configs/` | stage configs, montages, profiles (`protocol_32ch` real data, `synthetic_protocol32`, `synthetic_dev`) |
| `src/qeeg_pipeline/` | `data`, `preprocessing`, `features`, `models`, `training`, `evaluation`, `recommendation`, `api` (+ `static/` UI), `biotypes.py`, `inference.py` |
| `knowledge_base/` | biotype registry, DRAFT knowledge base and its schema |
| `scripts/` | one command per stage, results bundle, benchmarks, rating harness, watch-folder runner, doc generators, task runner |
| `orchestration/n8n/` | generated n8n workflow export |
| `experiments/`, `benchmark/`, `reports/` | results bundles, rating packets, generated reports (all SYNTHETIC-labelled); checkpoints are git-ignored except the served fusion checkpoint of the current bundle (369 KB, SHA-256 in its manifest), so a fresh clone starts without retraining |
| `tests/` | unit, property, integration, end-to-end, regression and UI tests; `tests/js/` for the UI helpers |
| `docs/` | decisions, guides, progress records and the documents below |

## Documentation

- Panel: [docs/PANEL_DEMO_SCRIPT.md](docs/PANEL_DEMO_SCRIPT.md) · results: [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md) · limitations and future work: [docs/LIMITATIONS_AND_FUTURE_WORK.md](docs/LIMITATIONS_AND_FUTURE_WORK.md)
- Protocol: [docs/PROTOCOL_ALIGNMENT.md](docs/PROTOCOL_ALIGNMENT.md) · real data: [docs/REAL_DATA_READINESS.md](docs/REAL_DATA_READINESS.md)
- Decisions: [docs/decisions.md](docs/decisions.md) · engineering plan: [docs/ENGINEERING_PLAN.md](docs/ENGINEERING_PLAN.md) · changes: [CHANGELOG.md](CHANGELOG.md)
- Configuration: [docs/configuration.md](docs/configuration.md) · every option: [docs/config_reference.md](docs/config_reference.md) · montages: [docs/montage_upgrade.md](docs/montage_upgrade.md)
- Preprocessing: [docs/preprocessing.md](docs/preprocessing.md) · features: [docs/feature_dictionary.md](docs/feature_dictionary.md) · knowledge base: [docs/knowledge_base_howto.md](docs/knowledge_base_howto.md)
- API: [docs/openapi.json](docs/openapi.json) · n8n and the watch-folder runner: [docs/n8n_setup.md](docs/n8n_setup.md)
- Progress: [docs/progress/STATUS_DASHBOARD.md](docs/progress/STATUS_DASHBOARD.md) · [PROGRESS.md](docs/progress/PROGRESS.md) · gates: [docs/progress/gates/](docs/progress/gates/)

`python scripts/check_docs.py` verifies that every link and referenced path exists.
