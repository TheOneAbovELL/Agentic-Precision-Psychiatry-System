# Agentic Precision-Psychiatry Recommendation System on Multi-Branch qEEG Subtyping

Minor project (3rd-year engineering). An n8n-orchestrated research pipeline that takes an N-channel
resting EEG recording, preprocesses it, extracts qEEG features, classifies it with a
1D-CNN + GCN + Transformer fusion model, and turns the prediction into a structured, explainable
report through a controlled-knowledge-base Recommendation Agent.

> **Safety boundary.** Every output is *AI-generated clinical decision support for qualified
> clinician review*. The system does not diagnose or prescribe; the LLM never chooses a treatment;
> model confidence is not clinical certainty; placeholder and synthetic outputs are always watermarked.

> **Status.** The whole pipeline runs end to end **on synthetic data** (a build sprint). The real
> dataset, the montage, the label source and the six-subtype knowledge base are open decisions —
> see [docs/progress/OPEN_QUESTIONS.md](docs/progress/OPEN_QUESTIONS.md) and
> [docs/real_data_checklist.md](docs/real_data_checklist.md). The six "archetypes" used here are
> artificial and are **not** clinical subtypes.

## Architecture

```
                 ┌──────────────── n8n (orchestration only) ───────────────┐
 EEG file ──► watched folder ──► HTTP calls, one per stage ──► report saved │ error branch → errors/
                 └──────────────────────────────────────────────────────────┘
                                          │ FastAPI (src/qeeg_pipeline/api)
   /validate ─► /preprocess ─► /features ─► /predict ─► /recommend ─► /report
       │             │             │            │             │            │
   loader        filter, bad    spectral +   checkpoint   KB lookup    Jinja2 HTML
   + montage     channels,      connectivity  (montage     (determin.)  + charts,
   mapping       ICA (logged    + nonlinear   hash         + biomarker  watermark,
                 rule), ref,    → node feats, checked)     z-scores     disclaimer
                 epochs, QC     adjacency     CNN+GCN+     + rationale
                                              Transformer  (template /
                                              → subject    LLM, validated)
                                              probability
```

Separation of concerns: evidence (knowledge base) → model prediction → agent reasoning → generated
recommendation, with JSON contracts between stages. The channel count is **never hard-coded**: every
shape comes from a montage file (`configs/montages/`, 19- and 32-channel layouts ship; a tokenizer
scan in the tests fails on a bare literal 19 or 32).

## Start everything with one file

```bash
python start.py
```

[start.py](start.py) is the launcher: it finds a Python that has the project installed (this one, then
`%USERPROFILE%\.venvs\eeg-minor`, `.venv`, `venv`), picks the newest trained run under `experiments/` with
its reference statistics and its montage, starts the FastAPI server, waits for `/health` and opens the web
UI in the browser. It needs nothing but the standard library to do that. Stop it with Ctrl+C.

| First run | What to type |
|---|---|
| no virtual environment yet | `python start.py --install` (creates it and installs the requirements) |
| no trained model yet | `python start.py --setup` (synthetic cohort → preprocessing → features → training → reference stats, ~15 min on CPU, then starts) |
| want the key-protected mode | `python start.py --api-key my-secret` |
| port 8000 taken | `python start.py --port 8100` |
| see the plan without starting | `python start.py --check` |

Other flags: `--run experiments/<run>` (serve a specific run), `--no-model` (page loads, analysis
unavailable), `--no-browser`, `--host 0.0.0.0`, `--profile`, `--reload`.

## Manual setup (same thing, step by step; Windows, CPU-only, Python 3.11+)

```powershell
python -m venv $env:USERPROFILE\.venvs\eeg-minor        # keep venvs at short paths (Windows path limit)
& $env:USERPROFILE\.venvs\eeg-minor\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-optional.txt -e .
pytest                                                  # fast suite (~2 min); pytest -m "slow or not slow" for everything
```

## Demo 1 — the synthetic research run (one command each stage, ~15 min on CPU)

```bash
python scripts/make_synthetic_cohort.py --montage std19_1020 --out data/raw/synthetic_std19
python scripts/build_subjects_table.py --raw-dir data/raw/synthetic_std19 --montage std19_1020
python scripts/preprocess_cohort.py --cohort synthetic_std19 --montage std19_1020
python scripts/extract_features.py --cohort synthetic_std19 --montage std19_1020
python scripts/run_experiments.py --cohort synthetic_std19        # baselines, branches, pairs, fusion, controls, ablations
python scripts/fit_reference_stats.py --run experiments/<run> --cohort synthetic_std19
```

Outputs: `reports/models/SYNTHETIC_results_synthetic_std19.md` (comparison table), plots, and a full
run folder under `experiments/<run>/` (config, git hash, splits, metrics, checkpoints).
Switch to 32 channels by changing `--montage std32_1010` (and `--cohort synthetic_std32_small`): no code changes.

## Demo 2 — one file to a clinician report

```bash
set QEEG_OVERRIDES=api.checkpoint_path=experiments/<run>/cnn+gcn+transformer_final_best.pt;api.reference_stats_path=experiments/<run>/reference_stats.json
uvicorn qeeg_pipeline.api.main:app --port 8000
python scripts/run_pipeline.py --file data/raw/synthetic_std19/sub-001.edf --synthetic
```

The report lands in `reports/pipeline/sub-001_report.html` (watermarked `DEVELOPMENT - PLACEHOLDER
KNOWLEDGE BASE / SYNTHETIC DATA`). With n8n installed, import
`orchestration/n8n/qeeg_pipeline_automation.json` and drop a file into the watched folder
([docs/n8n_setup.md](docs/n8n_setup.md)). `curl` examples:

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/validate -H "Content-Type: application/json" -d "{\"path\": \"data/raw/synthetic_std19/sub-001.edf\"}"
curl -s -X POST http://127.0.0.1:8000/run_all  -H "Content-Type: application/json" -d "{\"path\": \"data/raw/synthetic_std19/sub-001.edf\", \"synthetic\": true}"
```

## Run the UI (clinician-facing web page on the same server)

```bash
set QEEG_OVERRIDES=api.checkpoint_path=experiments/<run>/cnn+gcn+transformer_final_best.pt;api.reference_stats_path=experiments/<run>/reference_stats.json
uvicorn qeeg_pipeline.api.main:app --port 8000
```

Open `http://127.0.0.1:8000/`: drop an EDF/FIF/CSV recording on the page, press **Run pipeline**, and the
result card shows the predicted subtype, the model confidence (labelled as *not* clinical certainty), the
placeholder knowledge-base fields, the class-probability bars and a link to the full clinician report; the
run history lists every run (failed ones too). The watermark (`DEVELOPMENT - PLACEHOLDER KNOWLEDGE BASE /
SYNTHETIC DATA`) and the synthetic flag are decided by the server, never by the browser. Set `QEEG_API_KEY`
on the server to require an `X-API-Key` header on every `/api/*` and stage endpoint (the page then shows a
key field; `/`, `/health` and `/static/*` stay public). Screenshots: `docs/progress/ui/`. The same run API
(`POST /api/analyze`, `POST /api/analyze_path`, `GET /api/runs...`) drives the n8n automation workflow
([docs/n8n_setup.md](docs/n8n_setup.md)).

## Repository layout

| Folder | Purpose |
|---|---|
| `configs/` | One YAML per stage; `montages/` (channel layouts); `profiles/` (overlays). Every parameter is set here (a few engineering defaults exist in the schema, see `docs/configuration.md`). |
| `src/qeeg_pipeline/` | `data` (synthetic generator, loader/validator), `preprocessing`, `features`, `models`, `training`, `evaluation`, `recommendation` (knowledge base, biomarkers, agent, report), `api`, `inference.py` |
| `knowledge_base/` | JSON schema + the placeholder profile file (to be replaced from the authoritative source) |
| `scripts/` | One command per stage, plus `run_pipeline.py`, `benchmark.py`, `status.py`, `check_docs.py` |
| `orchestration/n8n/` | Exported, version-controlled n8n workflow |
| `experiments/<run>/` | Reproducible runs (config, git, splits, metrics; checkpoints git-ignored) |
| `data/`, `reports/` | Data (git-ignored except metadata) and generated reports/plots (all SYNTHETIC-labelled) |
| `tests/` | Unit, shape (8/19/32 channels), determinism, leakage, schema, integration and end-to-end tests |
| `docs/` | Decisions, progress board, assumptions, improvements, per-stage notes, dictionaries, guides |

## Documentation

- Progress board: [docs/progress/STATUS_DASHBOARD.md](docs/progress/STATUS_DASHBOARD.md) · log: [PROGRESS.md](docs/progress/PROGRESS.md) · final report: [FINAL_REPORT.md](docs/progress/FINAL_REPORT.md)
- Decisions: [docs/decisions.md](docs/decisions.md) · assumptions: [ASSUMPTIONS.md](docs/progress/ASSUMPTIONS.md) · improvements: [IMPROVEMENTS.md](docs/progress/IMPROVEMENTS.md) · open questions: [OPEN_QUESTIONS.md](docs/progress/OPEN_QUESTIONS.md)
- Configuration: [docs/configuration.md](docs/configuration.md) · every option: [docs/config_reference.md](docs/config_reference.md)
- Montages and the channel-agnostic contract: [docs/montage_upgrade.md](docs/montage_upgrade.md)
- Preprocessing choices (plain-language notes): [docs/preprocessing.md](docs/preprocessing.md)
- Feature dictionary: [docs/feature_dictionary.md](docs/feature_dictionary.md)
- Knowledge base how-to: [docs/knowledge_base_howto.md](docs/knowledge_base_howto.md)
- API: [docs/openapi.json](docs/openapi.json) · n8n: [docs/n8n_setup.md](docs/n8n_setup.md)
- Real-data checklist: [docs/real_data_checklist.md](docs/real_data_checklist.md)
- Audits: [docs/progress/audits/](docs/progress/audits/) · gates: [docs/progress/gates/](docs/progress/gates/)

`python scripts/check_docs.py` verifies every link and referenced path above exists.
