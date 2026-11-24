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

## Demo (about 10 minutes; every step below was run end to end, timings measured)

Start: `python start.py` (usually under a minute until the page opens; it serves the model in `experiments/ACTIVE`).

1. **Overview** (1 min): data audit (297 files, 168 unique recordings, 163 participants), the subtype-discovery table
   (no k validated: say so first), model comparison with the shuffled-label controls, the Stroop check. The
   DATA-DERIVED banner is on every page.
2. **Sample recordings** on the same page (2 min): choose ICMR4 (held-out test) and press *Analyse this recording*.
   Live stages: preprocess about 27 s, features about 5 s, model and report under 1 s.
3. **Result** page (3 min): data-derived subtype and model confidence (a probability, not certainty), findings against the
   training reference, the 68-region cortical map, data quality, raw-vs-cleaned spectrum, region-by-region connectivity
   heat map, provenance hashes.
4. **Show clinician report** (1 min): the watermarked, sandboxed report (DRAFT knowledge base, treatment fields
   UNVERIFIED, disclaimer). *Download PDF* prints it with the local Edge/Chrome (offline); without a
   browser it says so and the HTML report can be printed to PDF from its own tab.
5. **Run** page (1 min, optional): analyse `data/demo/SYNTHETIC_demo_31ch.edf` by server path, to show the synthetic flag.
6. **Datasets** and **Models** (1 min): how a new data set is dropped in, checked and trained without code changes, and how
   the served model is switched.
7. **About**: limitations.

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
