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

## Demo (about 10 minutes)

1. **Overview** tab: data audit (297 files, 168 unique recordings, 163 participants), the subtype-discovery table
   (no k validated: say so first), model comparison with the shuffled-label controls, the Stroop check.
2. Same tab, **Sample recordings**: choose a held-out test participant (for example ICMR4) and press *Analyse this
   recording*. It takes about a minute and shows live stage progress.
3. **Result** page: predicted data-derived subtype with model confidence (a probability, not certainty), supporting
   findings against the training reference, cortical-region map, data quality, raw-vs-cleaned spectrum, region-by-region
   connectivity heat map, provenance hashes.
4. **Show clinician report**: the watermarked HTML report (DRAFT knowledge base, no treatment claim).
5. **Datasets** and **Models** tabs: how a new data set is dropped in and trained without code changes.
6. **About** tab: limitations.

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
