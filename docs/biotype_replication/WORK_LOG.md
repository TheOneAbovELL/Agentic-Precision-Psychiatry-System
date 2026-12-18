# Work log: EEG replication of the six fMRI biotypes (before data access)

Branch `biotype-replication` (from `main` at `fa956d9`). Nothing pushed or merged. ICMR files were not opened by this work; ICMR is
only used for a code check by existing profile and a pre-built cortical operator.

## 1. What was built (all tested)

| Piece | File | What it does |
| --- | --- | --- |
| Locked protocol | `configs/biotype_protocol.yaml`, `circuits/protocol.py` | circuits, node sets, the 41-measure crosswalk, biotype definitions, assignment parameters, gates; validated and hashed |
| Network nodes and resting scores | `circuits/scores.py` | wPLI and orthogonalised amplitude-envelope correlation, pooled over epochs, per circuit / band / node pair |
| Task scores | `circuits/task_scores.py`, `task_pipeline.py` | cue-locked source power change and theta wPLI per MODMA emotion block; cue-locked trials cleaned like any recording |
| Harmonisation | `circuits/harmonize.py` | ComBat (own implementation), site variance fraction, z-scoring against site controls with a flagged fallback |
| Assignment | `circuits/assign.py` | probabilities for six biotypes, identifiability-aware hard labels, unresolved with plausible alternatives |
| Validation gates | `circuits/validation.py` | ICC reliability, descriptive effect sizes, stability (ARI), cross-dataset sign check, clinical association with FDR |
| Simulators | `circuits/simulate.py` | planted-coupling region signals; six-biotype profile cohorts with site shifts |
| Evidence report | `circuits/report.py`, `GET /api/biotype_protocol` | what each biotype needs, what each dataset can supply |
| Pipeline bridge | `circuits/pipeline.py` | recording file to circuit scores through the existing preprocessing and cortical projection |
| Cohort runner | `circuits/cohort.py`, `scripts/biotype_run_cohort.py` | a CSV manifest to scores (resumable, failures listed), ComBat, z-scores, assignments, descriptive gates and a report |
| Readers and intake | `circuits/readers.py`, `intake.py`, `scripts/biotype_intake_check.py` | MODMA `.mat` / `.raw`, TDBRAIN header and participants; checks files against the protocol's assumptions |
| New caps | `configs/montages/{tdbrain_26ch,modma_128ch}.yaml`, `configs/cortical/*`, `configs/profiles/biotype_*.yaml` | montages, brain-projection operators (68 regions), cleaning profiles |
| Studies | `scripts/biotype_power_analysis.py`, `scripts/biotype_smoke_test.py` | sample-size simulation; end-to-end run on a synthetic recording |

Tests: `tests/test_circuits.py` (27) and `tests/test_circuits_io.py` (11, three slow) plus one API test. Ruff and mypy are clean on all new code.
Full-suite result: see section 5.

## 2. Findings that changed the design

**Forced assignment (found by simulation, fixed before any real data).** The first assignment rule marked a biotype "consistent" when
defining circuits exceeded 0.5 sd and the others did not, and otherwise assigned the nearest prototype (the paper assigns by profile
similarity). In the sample-size study **94% of simulated healthy controls received a biotype label**, because with three noisy circuits and a
0.5 sd cutoff most people exceed it on some circuit by chance. Replacement: posterior probabilities with the paper's proportions as the
prior, a label only at probability >= 0.5 with all defining circuits measured, otherwise "unresolved". Controls are now labelled in
about 9% (TDBRAIN-like) to 15% (MODMA-like, 29 controls) of simulations. Regression test: `test_planted_biotypes_are_recovered_and_healthy_controls_are_almost_never_labelled`.

**Consequence for what can be claimed.** At an assumed defining deviation of 0.75 sd with unit noise, the share of true biotype-1 members
that receive the correct label with TDBRAIN-like data is 26% (effect 0.5 sd) to 71% (effect 1.2 sd); for biotype 2 it is 9% to 25%.
Precision when a label is given is 0.4 to 0.8. So individual labels will often be "unresolved"; group-level statements are the dependable output.
(`power_analysis.md`; this simulation assumes real biotypes look like their sign pattern; it is about detectability, not truth.)

**Correction to the earlier plan.** The plan said biotype 5 (NTCC-CA-) needs a non-conscious threat task. The paper's biotype is defined by
reduced **conscious** threat connectivity and reduced cognitive-control activation. MODMA's fear block can approximate the first part;
the Go/NoGo part is still missing. The non-conscious threat measures (NTN) belong to no biotype's definition; they only matter for the
"no dysfunction" biotype, which is therefore assessed over all circuits except NTN (stated in the protocol).

**Dataset facts established from the papers.** TDBRAIN: 26 channels, 500 Hz, BrainVision, eyes open and closed in separate files, task
behaviour but **no task EEG**, 30% of outcome labels blinded by the owners. MODMA: 128-channel EGI net, 250 Hz, recorded against Cz, resting
5 min eyes closed (`.mat`, 129 signals) and a dot-probe task in three blocks (fear, sad, happy, about 160 trials each; `.raw`, marks
`*fix, *cue, *isi, *dot, *wrp`), file prefixes 0201 (MDD) and 0203 (controls). The earlier plan expected TDBRAIN task EEG; that was wrong.

## 3. Issues and errors met

| Issue | Cause | Resolution |
| --- | --- | --- |
| Test failed: label "AC-" vs "AC−" | registry uses a typographic minus | compared after normalising the sign |
| Test failed: age dtype | test assumed float | accepted int or float |
| `pypdf` missing under isolated Python | `-I` ignores user packages | used the normal interpreter on the saved file (untrusted content, read as data) |
| Authors' code has no licence | repository shows none | structure of the 41 measures read, nothing copied; every circuit is re-defined here |
| Paper's supplement (region-to-circuit table, centroids) not accessed | 9.5 MB PDF not fetched | circuits defined from region names in the authors' ROI file names and the paper text; listed as deviations |
| MODMA site refuses automated reads (HTTP 412) | site policy | details taken from the dataset paper; everything unconfirmed is checked at intake |
| Guide says TDBRAIN horizontal eye pair is HPHL/HPHR, paper says HOHL/HNHR | inconsistent sources | template uses the paper's names; intake lists the real ones |
| Outdated onboarding test (exact TDBRAIN cap now stored) | this work added the matching montage | test given an unseen channel set; behaviour of onboarding unchanged |

## 4. Assumptions that must be confirmed from the real files (all listed in `DATASET_INTAKE_CHECKLIST.md`)

MODMA `.mat` variable layout and unit scale; channel names E1-E128; dot-probe cue marks (`fcue`/`scue`/`hcue`); TDBRAIN eye-channel names and
`participants.tsv` columns; clinical scale columns in MODMA. The MODMA net aligns to the template head within 6.3 mm median
(18 mm maximum), under the code's 10 mm limit; TDBRAIN within 2.7 mm.

## 5. Verification record

- Planted-effect recovery: wPLI separates a lagged coupling (about 0.5 or more) from uncoupled pairs and ignores zero-lag mixing (below 0.25);
  the default-mode score rises when default-mode pairs are coupled and the attention score does not move; orthogonalised envelope correlation
  also rises. ComBat removes a site effect (share of variance from site above 0.3 before, below 0.05 after) and keeps a protected group effect.
- End-to-end on a synthetic recording (ICMR cap, 150 s, existing preprocessing): 75 epochs kept, scores finite and deterministic, about
  2 s for scoring after cleaning; a synthetic 26-channel 500 Hz recording runs through the new TDBRAIN profile; synthetic task trials
  run through the MODMA-style event pipeline (slow tests).
- Split-half check on that recording (37 epochs per half): maximum difference in circuit score 0.14 (wPLI), 0.06 (envelope correlation).
  Short recordings give noisy scores; this is what gate G1 will quantify on TDBRAIN.
- **Full test suite (all tests including the 12 slow ones, 2026-12-18):** 496 passed, 1 failed on the first run; the failure was
  `tests/test_onboarding.py::test_generated_montage_gets_its_cortical_operator`, caused by this work. The test used TDBRAIN's exact 26-channel list as an
  example of an unseen cap and expected onboarding to generate a montage; an exact match now exists (`tdbrain_26ch`), so onboarding correctly reuses it.
  The test now uses 25 of those channels (an unseen cap); all 7 onboarding tests pass. Three further tests were added after that run started
  (two cohort-analysis tests, one slow manifest run) and pass. Total: the earlier 461 plus 39 new = 500 tests, all passing. Statement coverage 83%
  (unchanged). Ruff and mypy are clean on all new code; `ruff check .` still reports 12 earlier findings (11 in `thesis/tools`, 1 line length in
  `recommendation/report.py`), none from this work. 18 JavaScript tests were not part of this run.

## 6. What is blocked on the datasets

Real-data cleaning and scoring, G1 (reliability and the measure choice), ComBat on real sites, G2-G5, the single ICMR run (G6), the biotype
section of the report in the application, and the thesis / presentation changes. Nothing in this log depends on any real result.
