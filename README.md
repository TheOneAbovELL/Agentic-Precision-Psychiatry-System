# Agentic Precision-Psychiatry Recommendation System on Multi-Branch qEEG Subtyping

Minor project (3rd-year engineering). An n8n-orchestrated research pipeline:

```
19-channel EEG file -> validate -> preprocess -> qEEG features -> CNN+GCN+Transformer subtype
                    -> knowledge-base lookup + LLM rationale -> clinician report (HTML/PDF)
```

> **Safety boundary.** All output is *AI-generated clinical decision support for qualified
> clinician review*. The system does not diagnose or prescribe. Model confidence is not
> clinical certainty.

## Status

Phase 0 (setup). Open decisions are listed in [docs/decisions.md](docs/decisions.md).
Nothing past Phase 0 runs yet.

## Setup (Windows, CPU-only)

The virtual environment lives **outside** OneDrive (see decision D-005) so OneDrive does not
try to sync ~1.5 GB of PyTorch files:

```powershell
python -m venv $env:USERPROFILE\.venvs\eeg-minor
& $env:USERPROFILE\.venvs\eeg-minor\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest            # Phase 0 gate: core imports + seeding + tiny GCN forward pass
```

## Layout

| Folder | Purpose |
|---|---|
| `configs/` | One YAML per stage. All parameters live here; no magic numbers in code. |
| `data/{raw,interim,processed,metadata}` | Data (git-ignored except metadata). `raw/` is read-only. |
| `preprocessing/`, `features/` | EEG cleaning and qEEG feature extraction |
| `models/`, `training/`, `evaluation/` | Baselines, branch models, fusion, CV, metrics, calibration |
| `recommendation/` | Knowledge base, Recommendation Agent, report generation |
| `api/` | FastAPI service, one endpoint per stage |
| `orchestration/n8n/` | Exported n8n workflow JSON |
| `experiments/<run_id>/` | Config, commit hash, splits, metrics, checkpoint per run |
| `reports/` | Generated clinician reports and benchmark outputs |
| `tests/` | Unit, integration and leakage tests |
| `docs/` | `decisions.md`, `improvements.md`, data dictionary, phase notes, sources |

## How to run each stage

Filled in as each phase lands.
