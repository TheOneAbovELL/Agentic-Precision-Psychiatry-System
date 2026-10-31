# Orchestration evidence (v1 Stage 5)

- `n8n_attempt_2026-10-31.txt` - n8n 2.42.7 installed but refuses Node 22.19 (needs >= 24); the workflow was
  NOT executed in n8n. See docs/n8n_setup.md and decision D-025.
- `watch_demo_success_summary.json` - `python start.py --watch data/watched_demo` with
  `QEEG_OUTPUT_FOLDER=reports/watch_demo`; a synthetic recording copied in as "Patient 25.edf" was analysed
  (subject id sanitised to Patient_25), the watermarked report and this summary were written.
- `watch_demo_rejected_recording_error.json` - a corrupt file dropped into the same folder: failure record at
  stage `analyze`, HTTP 422 from the API, not retried.
All data are synthetic.
