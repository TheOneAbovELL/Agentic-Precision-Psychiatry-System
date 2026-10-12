# Agentic Precision-Psychiatry Recommendation System on Multi-Branch qEEG Subtyping

Minor project (3rd-year engineering). An n8n-orchestrated research pipeline. The channel count is
NOT hard-coded: it comes from a montage file (19- and 32-channel layouts ship; see docs/montage_upgrade.md).

```
N-channel EEG file  -> validate -> preprocess -> qEEG features -> CNN+GCN+Transformer subtype
                    -> knowledge-base lookup + LLM rationale -> clinician report (HTML/PDF)
```

> **Safety boundary.** All output is *AI-generated clinical decision support for qualified
> clinician review*. The system does not diagnose or prescribe. Model confidence is not
> clinical certainty.

## Status

Synthetic build sprint in progress: see [docs/progress/STATUS_DASHBOARD.md](docs/progress/STATUS_DASHBOARD.md).
Blocks A–C (foundation, synthetic data layer, preprocessing) are done; models and the agent follow.
Open decisions are listed in [docs/decisions.md](docs/decisions.md) and
[docs/progress/OPEN_QUESTIONS.md](docs/progress/OPEN_QUESTIONS.md).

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
