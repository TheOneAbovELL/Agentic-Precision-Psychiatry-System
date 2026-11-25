# Application architecture (final build)

Everything runs on one computer. No external service, no paid API; the browser talks only to the local server.

```
Browser (plain ES modules, one light theme, content-security policy: scripts and styles from this app only)
  Landing / Analyse EEG ─ upload or sample ─► /api/validate_upload ─► /api/analyze | /api/samples/{id}/analyze
  Processing screen ◄── polls /api/runs/{id} (real stages; cancel, retry, recovery after reload)
  Results ─► /api/runs/{id}  /evidence  /signal  /report  /report.pdf
  Recordings ─► /api/recordings  /{id}  /{id}/signal          Advanced ─► /api/validation  /overview  /experiments ...
        │
FastAPI server (api/app.py, api/ui.py, api/recordings.py, api/signals.py, api/datasets.py)
        │  one worker queue; run records and signal excerpts under data/interim/api (git-ignored)
Pipeline
  data/loader ─► preprocessing/pipeline (validate ─► filter ─► artefacts ─► epochs) ─► features (cortical projection,
  spectral, connectivity, nonlinear) ─► models (CNN + GCN + Transformer) ─► recommendation (record, rationale rules)
  ─► evidence.py + study.py (observations against development participants, validation summary) ─► recommendation/report
        │
Study artefacts: experiments/<bundle>/ (checkpoint, results, splits) · data/processed/<cohort>/ (features, discovery)
Automation: n8n workflow or the watch-folder runner call the same analysis endpoint.
```

## Processing stages shown to the user
Each is a real callback from the backend, not a timer: load the trained model, recording validation, filtering and resampling,
artefact handling (bad channels, reference, ICA), epoching and rejection, feature extraction and connectivity, model inference,
interpretation record, result and report preparation. No percentage is invented; upload progress is the number of bytes sent.

## What is stored for a run
| Item | Kept | Where |
|---|---|---|
| Uploaded recording | No: deleted after the run (unless `api.keep_uploads`) | `data/interim/api/uploads/` |
| Original file name | No | |
| Run record (QC, features of the run, model output, provenance, input SHA-256) | Yes, newest `api.max_runs` | `data/interim/api/runs/` |
| Signal excerpt (first `api.signal_excerpt_s` = 60 s, raw and processed) | Yes, removed with its run record; 0 turns it off | `data/interim/api/signals/` |
| Report | Yes | `reports/` |

All of these folders are ignored by git. They hold participant-derived data: treat the computer accordingly.

## Limits
Upload limit `api.max_upload_mb` = 500. The recording is read into memory for validation and analysis. One analysis runs at a
time (`api.max_concurrent_runs`). The server listens on 127.0.0.1; set `QEEG_API_KEY` before exposing it, and note that with a
key the in-page report preview is unformatted (the downloads are complete).
