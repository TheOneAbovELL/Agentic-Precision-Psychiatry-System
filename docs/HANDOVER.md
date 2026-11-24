# Handover - qEEG decision support, ICMR edition

Branch `icmr-integration`. Results and limitations: [ICMR_RESULTS.md](ICMR_RESULTS.md). Decisions: D-038 to D-041 in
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
Measured server-side times for one full pass (launch, overview, analyse ICMR4, inspect signal, result, report, PDF): launch to
ready 8 s, analysis 29 s, signal windows 0.1-0.2 s, report plus PDF 1.7 s, 40 s in total; add your own clicking and talking time.

1. **Overview** (1 min): the lede, the four live facts (157 recordings analysed, 31 channels at 250 Hz, 68 cortical regions,
   1,565 features per recording) and the **Scientific status** box. Read it first: exploratory clusters, no validated
   structure, the deep model did not beat the baselines, agreement is not validity, Stroop is not event-locked, research prototype.
2. **New Analysis** (2 min): pick ICMR4 (held-out test) in the sample picker, press *Analyse this recording*; the stages advance
   (preprocess about 27 s, features about 5 s, model and report under 1 s). *Inspect it first* opens the recording.
3. **Recordings → ICMR4** (2 min, before or after): raw EEG traces, switch to *After preprocessing*, change channels, window
   and scale; open *Preprocessing details* (ICA components removed, interpolated channels, epochs kept).
4. **Results → Summary** (2 min): the model-predicted assignment to an exploratory cluster, what the three terms mean (cluster,
   model assignment, clinical diagnosis: none), probabilities, and the care list. Then the tabs: *Signal quality* (raw vs cleaned
   spectrum), *Features* (68-region map), *Connectivity*, *Interpretation* (supporting features, no treatment text), *Details*.
5. **Reports** (1 min): *View* the watermarked, sandboxed report, *Download PDF* (printed by the local Edge/Chrome, offline).
6. **Advanced** (1 min, optional): Subtype discovery table (no k validated), Model evaluation (baselines 0.85-0.92 vs fusion
   0.65 on 39 held-out participants), Workflow status, System information (how a new data set is dropped in and the served model switched).

Optional automation: `powershell -ExecutionPolicy Bypass -File scripts
8n_local.ps1 -Import` starts n8n (portable
Node 24) on the same app; see [n8n_setup.md](n8n_setup.md).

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
