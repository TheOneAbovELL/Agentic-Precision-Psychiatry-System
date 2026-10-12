# n8n orchestration — setup and test

n8n only orchestrates. Every stage is an HTTP call to the FastAPI service; no EEG or ML logic lives in
the workflow. The exported workflow is version-controlled at
`orchestration/n8n/qeeg_pipeline_workflow.json`. The same chain runs without n8n through
`scripts/run_pipeline.py`, so the demo works even if n8n is not installed.

## 1. Start the API

```bash
set QEEG_OVERRIDES=api.checkpoint_path=experiments/<run>/cnn+gcn+transformer_final_best.pt;api.reference_stats_path=experiments/<run>/reference_stats.json
uvicorn qeeg_pipeline.api.main:app --host 127.0.0.1 --port 8000
```

(`<run>` is the latest `experiments/experiments-synthetic_std19-*` folder; `reference_stats.json` is
written by `scripts/fit_reference_stats.py`.) Check `http://127.0.0.1:8000/health` — `checkpoint_loaded`
must be true. The API only reads files under `api.allowed_input_roots` (default `data/`), so the watched
folder must be inside `data/` (default `data/watched`).

## 2. Install and start n8n (Node 18+)

```bash
npx n8n
```

The first run downloads n8n (several hundred MB) and opens `http://localhost:5678`. Set these
environment variables before starting so the workflow finds the API and the folders (defaults in
brackets):

| Variable | Meaning |
|---|---|
| `QEEG_API_URL` | FastAPI base URL [`http://127.0.0.1:8000`] |
| `QEEG_WATCHED_FOLDER` | folder the file trigger watches [`data/watched`] — use an absolute path |
| `QEEG_REPORTS_FOLDER` | where finished reports are copied [`reports/n8n`] |
| `QEEG_ERRORS_FOLDER` | where the error branch writes `{stage, file, detail}` JSON [`errors`] |
| `N8N_BLOCK_ENV_ACCESS_IN_NODE` | must be `false` so `$env.*` works in expressions |

## 3. Import the workflow

Workflows → Import from file → `orchestration/n8n/qeeg_pipeline_workflow.json` → Save → Activate.

Nodes: **Watch folder** (Local File Trigger, event `add`) → **Set request** (path, subject id from the
file name, base URL) → **Validate** → **Valid?** → **Preprocess** → **Features** → **Predict** →
**Recommend** → **Report** → **Read report** → **Save report**. Every HTTP node has its error output wired
to **Record error** → **Error to file** → **Save error**, and an invalid recording (`ok: false`) takes the
same branch, so a failing stage and file always end up as `errors/<subject>_<stage>.json`.

## 4. Test it

1. Copy a recording into the watched folder, e.g. `copy data\raw\synthetic_std19\sub-001.edf data\watched\`.
2. Within a few seconds the execution appears under Executions; `reports/n8n/sub-001_report.html` is written.
3. Error branch: copy a corrupt file (`echo junk > data\watched\broken.edf`); `errors/broken_validate.json`
   appears with the reason.

## 5. Without n8n (the same chain)

```bash
python scripts/run_pipeline.py --file data/raw/synthetic_std19/sub-001.edf --synthetic
```

prints a JSON summary with per-stage timings and copies the report to `reports/pipeline/`. A failure
writes `errors/<subject>_<stage>.json` and exits with code 2.

## What was achieved in this session

The workflow JSON was written and validated structurally (all node names unique, every connection
target exists, every HTTP node has an error output wired, every URL matches an API path — see
`tests/test_orchestration.py`). `scripts/run_pipeline.py` was run end to end against a live server.
Whether n8n itself was started locally is recorded in `docs/progress/PROGRESS.md` (WU-31).
