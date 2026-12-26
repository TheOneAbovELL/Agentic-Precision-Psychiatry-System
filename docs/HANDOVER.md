# Handover - qEEG decision support, ICMR edition

Branch `main` (this work was done on `icmr-integration`, since merged). Results and limitations: [ICMR_RESULTS.md](ICMR_RESULTS.md). Decisions: D-038 to D-041 in
[decisions.md](decisions.md).

## Start

```powershell
cd "C:\Users\omjee\OneDrive\Desktop\Minor Project"
python start.py
```

`start.py` finds the project's Python, serves the model marked in `experiments/ACTIVE` (the ICMR bundle) and opens
http://127.0.0.1:8000/. If it cannot find the environment, use
`C:\Users\omjee\.venvs\eeg-minor\Scripts\python.exe start.py`.

Rebuild the ICMR model from the untouched source folder (about 1.5 hours on a laptop CPU, resumable):

```powershell
python scripts/prepare_icmr.py
python scripts/onboard_dataset.py train icmr
```

## Demo files

| File | Use |
|---|---|
| `ICMR/icmr4.edf` | a real recording of ICMR4, a **held-out test** participant (never used to fit the clustering). Use it in place; do not copy or share it (participant data). Measured: 150 clean epochs, QC ok, about 45 s; the model answers `cluster_0` at about 0.80 confidence, the same as its data-derived label (a match only shows the model repeats the clustering it learned). |
| `data/demo/SYNTHETIC_demo_31ch.edf` | generated 31-channel, 150 s recording, safe to show or share, flagged SYNTHETIC in every output; create it with `python scripts/make_demo_recording.py`. Measured: QC ok, about 25 s. The prediction means nothing. |

## Demo (about 10 minutes; every step below was run end to end)

Start: `python start.py` (the page is served about 8 s after launch on this laptop; it serves the model in `experiments/ACTIVE`).
Server-side time for one analysis of ICMR4 is about 25-30 s; the report and its PDF take about 2 s.

1. **Overview** (1 min): the first screen is the analysis itself. Point at the drop zone, then at **Research status** below:
   pipeline, model and scientific validation are three separate statements. Say the third one: *not established*.
2. **Analyse** (2 min): drop `data/demo/SYNTHETIC_demo_31ch.edf` (flagged as synthetic automatically) or your own file, show
   the recording check, press *Analyse Recording*; or choose sample ICMR4 (held out). Narrate the live stages (artefact
   handling is the longest).
3. **Result → Summary** (1 min): the main observation, what was analysed and measured, the exploratory model output, how
   reliable it is, review considerations, and *no clinical diagnosis*.
4. **EEG signal** (1 min): raw, then *After preprocessing*; change the window and channels.
5. **Evidence tabs** (3 min): *Findings & evidence*, *Spectral*, *Connectivity*, then *Reliability & model*: the seven
   questions, the calibration plot and the comparison with the baselines.
6. **Reports** (1 min): the watermarked 11-section report and *Download PDF*.
7. **Advanced → Subtype Discovery** (1 min): method, candidate k, stability and separation charts, held-out results,
   shuffled-label controls, limitations.

Optional automation: `powershell -ExecutionPolicy Bypass -File scripts\n8n_local.ps1 -Import` starts n8n (portable Node 24)
on the same app; see [n8n_setup.md](n8n_setup.md).

## What to say about the science

* The ICMR data has no clinical labels, so subtypes are discovered by clustering and **none passed validation**.
* A high classifier score here only shows the network re-learns the clustering (circularity).
* The deep fusion model (macro-F1 0.65 on held-out data) did not beat simple baselines (0.85-0.92): reported as is.
* Behavioural (Stroop) differences between the two groups are exploratory and uncorrected.
* The tool supports clinician review. It never diagnoses and never selects a treatment.

## Files that matter

| Path | Purpose |
|---|---|
| `scripts/prepare_icmr.py` | Read-only inventory, de-duplication, participant sheet (writes only `data/datasets/icmr/`) |
| `src/qeeg_pipeline/training/subtypes.py` | Exploratory subtype discovery and generated registry / DRAFT knowledge base |
| `src/qeeg_pipeline/onboarding.py` | `check`, `prepare`, `train` for any data set folder |
| `src/qeeg_pipeline/api/ui.py` | UI API including `/api/overview`, `/api/samples` |
| `experiments/bundle-ds_icmr-20261124-183206-e55523/` | Results bundle of the served model |
| `data/datasets/icmr/DATASET_AUDIT.md` | Audit notes, exclusions (git-ignored: contains participant ids) |

Raw EEG, processed data and generated per-dataset configuration are git-ignored; the `ICMR/` folder was never modified.
