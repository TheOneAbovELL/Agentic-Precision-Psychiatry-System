# Final report — synthetic build sprint, 2026-10-12

## 1. Summary

A complete, tested implementation of the minor project's core idea now exists and runs end to end on
locally generated synthetic EEG: N-channel recording → validation → preprocessing (filter, bad channels,
ICA with a logged rule, reference, epochs, QC) → qEEG features (spectral, connectivity, nonlinear) →
1D-CNN + GCN + Transformer fusion with subject-level cross-validation and a held-out test →
Recommendation Agent (deterministic knowledge-base lookup, biomarker z-scores, template or LLM
rationale, strict validation) → watermarked clinician report, served by FastAPI and orchestrated by an
n8n workflow (or the equivalent script). Nothing in the code assumes a channel count: the same code
ran on 8-, 19- and 32-channel montages. Every stage is driven by YAML config, every run is reproducible
from its saved config, seed, split and commit, and every artifact carries montage/preprocessing/feature
hashes that are checked before use. The knowledge base is an explicit placeholder; `clinical_review`
mode refuses it. 33 work units, 6 gates, 296 tests, two one-command demos. The real dataset, montage,
labels and subtype source remain open decisions for the owner.

## 2. Evidence

| Item | Value |
|---|---|
| Tests (default suite) | 289 passed, ~2–4 min depending on machine load |
| Tests (full, incl. slow) | **296 passed**, coverage **92 %** of 4 119 statements (`pytest -m "slow or not slow" --cov`) |
| Montages exercised | test8 (8 ch), std19_1020 (19), std32_1010 (32) — shape tests parametrised over all three |
| Hard-coded count scan | tokenizer scan for bare `19`/`32` over `src/`, `scripts/`, `tests/`: pass |
| Synthetic cohorts | 60 × 19 ch × 60 s, 18 × 32 ch × 30 s, 12 × 8 ch × 40 s (46 MB raw); all 90 pass validation, preprocessing and feature extraction |
| Whole experiment run | 9.4 min on a 6-core CPU: 3 baselines, 3 ablations, 7 branch sets, 2 shuffle controls, 1 robustness run |
| End-to-end per recording | median 3.8 s (preprocess 3.0 s, features 0.3 s, model 0.01 s, agent 0.00 s, report 0.4 s) |
| Repeat-run consistency | identical predictions and confidences on 3 repeats × 5 subjects; agent 10/10 identical outputs per subject |
| Report completeness | 14-item checklist: 15/15 reports pass every item |
| Disk | ~128 MB tracked (raw 46, processed 46, features 24, experiments ≈ 10 after pruning, reports 4) — budget 200 MB |
| Clean clone | see `docs/progress/gates/F.txt` |

| Gate | Result | Evidence file |
|---|---|---|
| A Foundation | pass | `docs/progress/gates/A.txt` |
| B Data layer | pass | `gates/B.txt` |
| C Preprocessing + mid-session audit | pass | `gates/C.txt`, `audits/mid_session_audit.md` |
| D Features | pass | `gates/D.txt` |
| E Models | pass | `gates/E.txt` |
| F Agent/serving/orchestration + final audit + safety review | pass | `gates/F.txt`, `audits/final_audit.md` |

## 3. What the synthetic results do and do not show

They check plumbing only. The six archetypes differ by construction in band power, lateralisation and
coupling, so a linear model separates them: logistic regression reaches 0.978 ± 0.038 CV macro-F1 and
the full fusion model 0.981 ± 0.033 — a tie, reported as such. The held-out test (12 subjects) was
evaluated only for the baselines and the pre-registered fusion model: fusion 0.778 [0.45, 0.83],
logistic regression 1.000 [0.67, 1.00]; with 12 subjects the interval is the message. Shuffled-label
controls sit at 0.100 (logreg) and 0.215 ± 0.065 (fusion) against chance 0.167, which is what "no
leakage" looks like with one draw per control. The feature-family ablation moves within one validation
subject, so RQ2 cannot be answered on this data. The 32-channel robustness run (18 subjects) proves the
code, not the score. Deep models are over-confident on 16-subject folds (ECE 0.18–0.32); temperature
scaling fitted on validation folds helps inconsistently. **None of this says anything about psychiatry,
about real EEG, or about the six real subtypes**, and every file that carries these numbers is labelled
SYNTHETIC.

## 4. Design decisions (the ten that matter most; full log in `docs/decisions.md`)

1. **Montage file as the single source of truth** (D-007/A-005): channels, aliases, pairs, regions, status; every shape derived from it; a tokenizer scan guards the rule.
2. **Synthetic-only data with artificial archetypes** (D-008/D-009): a common spatial component was added after calibrating the bad-channel detector showed neighbour correlations far below real EEG.
3. **Reference before ICA** (D-010), ICA components = rank (channels − interpolated − 1), picard set to extended-infomax so ICLabel's second opinion applies; every component decision logged.
4. **Windowed-median channel statistics** (D-011) so transient muscle bursts are epoch problems, not bad channels (found by a cohort run that rejected two healthy subjects).
5. **Vectorised FFT connectivity beside the MNE reference** (D-012): 500× faster; per-epoch wPLI on 2 s epochs documented as estimator-noise dominated (I-008).
6. **Dense GCN by default, PyG as a parity variant** (D-013).
7. **Stage-scoped `preprocess_hash`** (montage + preprocess section) so validation policy cannot invalidate processed data, while any signal-shaping change does.
8. **Pre-registered test policy**: the held-out set is evaluated only for the baselines and the full fusion model; everything else is CV-only (final audit M3).
9. **Treatments are copied verbatim from the record before any LLM call**; the LLM writes only the rationale, which is validated for foreign treatment terms, doses, stimulation parameters and diagnosis/certainty wording, with a deterministic template fallback; the API re-verifies posted recommendations against its own knowledge base.
10. **Two modes with no override**: `development` watermarks everything; `clinical_review` is refused by both the loader and the model's own validator unless every item is VERIFIED. Watermarks are decided server-side and synthetic files carry a header mark the pipeline reads.

## 5. Assumptions still unconfirmed

- **Montage**: 19-channel 10-20 vs 32-channel 10-10 (both shipped as ASSUMED; the real cap's list is needed).
- **Sampling rate and file format** of the real recordings (the loader reads them; `target_fs` is a config choice).
- **Mains frequency** (50 Hz assumed).
- **Label source** (D-001) — rule-based labels from qEEG thresholds are circular with a qEEG classifier; stated, not solved.
- **The six-subtype source** (D-003) — the knowledge base is entirely placeholder.
- **Dataset** (D-002) — TDBRAIN recommended (needs the owner's ORCID + DUA); Mumtaz for development; no dataset covers anxiety well.
- **Python 3.13** instead of 3.11; **deadline and deliverables** unconfirmed.

## 6. Improvements found (classified; full table in `docs/progress/IMPROVEMENTS.md`)

| Class | Items | Recommendation |
|---|---|---|
| safe-local, adopted | I-003 single improvements log, I-004 one agent per working tree, I-007 slow markers, I-009 HistGB leaf size (0.047 → 0.67 macro-F1 on 32 training subjects) | done |
| safe-local, ideas | I-001 move the repo out of OneDrive, I-005 artifact targets from montage regions, I-010 numba cache, I-011 parallel preprocessing (ICA is 85 % of time), I-013 multi-seed shuffle control, I-016 `/report_html` for remote n8n | do I-011 and I-013 first; cheap and they strengthen evidence |
| changes-results (separate experiment) | I-002 train CNN/Transformer on raw epochs to soften label circularity, I-006 ICA on a 1–100 Hz copy for ICLabel, I-008 subject-level adjacency / longer epochs for wPLI, I-012 a "hard" synthetic cohort, I-014 pooled-logit temperature + label smoothing, I-015 log-loss early-stopping monitor | run I-008 and I-014 on the real data; I-012 before the next synthetic comparison |
| changes-scope | none proposed beyond the open decisions | — |

## 7. Risks

- **Scientific**: label circularity (D-001); few subjects per class makes most model differences unresolvable (one validation subject = 0.06 accuracy on 16-subject folds); per-epoch wPLI noise; over-confident deep models.
- **Data**: no public dataset ships six-subtype labels; Mumtaz is 34 MDD subjects; TDBRAIN needs an agreement and has multi-session subjects (handled by the loader's session rule); no anxiety coverage.
- **Safety**: all seven safety checks pass with evidence, but only within this codebase — an LLM provider other than the offline template is untested live (no key supplied); the validator is lexical and should be reviewed by the guide when real treatment text exists.
- **Schedule**: the real-data phase cannot start until the four owner inputs arrive; preprocessing 60 recordings takes ~3 min and the model suite ~10 min on this laptop, so iteration will be fast once they do.
- **Engineering**: n8n could not be installed here (npm install failed after 20 min); the workflow JSON is validated structurally and the script path is proven, but an actual n8n execution is still owed. The repo lives in OneDrive (I-001).

## 8. Needed from the owner (priority order)

1. The authoritative six-subtype source into `docs/sources/` (biomarkers with thresholds, treatment mappings, references) — unblocks WU-25's real content and labels.
2. Montage confirmation with the guide (channel list) — unblocks a CONFIRMED montage and valid checkpoints.
3. Dataset decision and access (register for TDBRAIN; or confirm Mumtaz-only with its 6-per-class limitation stated).
4. Label-source decision (A/B/C in D-001).
5. Deadline, review dates, deliverables; Python 3.13 OK?; LLM provider and key (for a live rationale test).
6. Optional: a tiny real EEG file (< 5 MB) in `tests/fixtures/real/` for header quirks; a manual-workflow timing with a clinician (RQ4).

## 9. Next session plan (first ten steps once data and source are fixed)

1. Put the subtype source in `docs/sources/`; fill `knowledge_base/subtype_profiles.json` with the guide; validate in `clinical_review`.
2. Read the real files' channels/rate/format with the loader; write the CONFIRMED montage YAML; add it to the montage tests.
3. `metadata.csv` with `subject_id`/`session`; `build_subjects_table`; review `rejected.csv`.
4. Choose real preprocessing values in a dataset profile with the guide; run `preprocess_cohort`; review QC plots; log decisions.
5. Decide epoch length and connectivity policy for real data (I-008); extract features; check band edges against the source.
6. Implement the chosen label provider (rules file or clustering) and report label noise and class counts.
7. `run_baselines` with the shuffle control (multi-seed, I-013) before any deep model.
8. `run_experiments` over several seeds; keep the pre-registered test policy; add I-014 calibration.
9. `fit_reference_stats`; serve; run `run_pipeline.py` and the n8n workflow on a real file; benchmark with the clinician's manual times.
10. Write up RQ1–RQ5 from the real-data tables only, with limitations, the safety boundary and the label-circularity statement.
