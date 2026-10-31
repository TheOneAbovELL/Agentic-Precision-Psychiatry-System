# Limitations and future work

This build is a feasibility study of the software: can a resting-state qEEG pipeline, a multi-branch classifier
and a controlled recommendation step be built, evaluated and operated end to end? It is **decision support for
clinician review**, never a diagnosis or a prescription. The limits below are also shown in the UI (About
screen) and in every report (section 9).

## Limitations

### Data
- **Every number comes from synthetic recordings.** The generator builds each biotype from this project's own
  assumptions about how the fMRI circuits might appear in EEG (`configs/synthetic.yaml`). High scores show that
  the pipeline and the evaluation work; they show nothing about patients. The held-out set is 12 subjects, so
  even a perfect score has a 95 % interval reaching down to 0.67.
- No real recording, no ethics approval for patient data and no clinician rating has been used.
- No normative healthy-control database: biomarker z-scores use a named group of training subjects (D-020).

### The biotypes
- Tozzi et al. 2024 defined the six biotypes from fMRI. Three defining circuits (negative affect, positive
  affect, cognitive control) are task-evoked; resting EEG does not measure them. The report flags predictions
  of task-dependent biotypes.
- The source reports that task-free scores alone did not separate the biotypes better than a null model
  (p. 2082). An EEG-only classifier of these biotypes is therefore a hypothesis to test, not an established
  method.
- The smallest biotype (NTCC−CA−, 15 of 801 in the source) would be hard to learn from a real cohort of
  realistic size; the small-class policy (D-024) refuses, drops or merges it and says so.

### The knowledge base
- Status DRAFT. Its treatment statements are limited to the source's reported results with page numbers
  (I-CARE P = 0.037 and P = 0.002; venlafaxine P = 0.034). These are exploratory subgroup findings from one
  study. The source has no TMS data; that field says so. Every other field is marked
  `[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]`. Only a VERIFIED knowledge base in `clinical_review` mode
  removes the watermark.

### The model and its evaluation
- Small cohorts make cross-validation noisy (fold-to-fold sd 0.03–0.16 macro-F1) and calibration unreliable:
  on 12 test subjects, temperature scaling made the expected calibration error worse (see
  [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md)).
- Model confidence is the classifier's probability for its predicted class, not clinical certainty.
- Source localisation (sLORETA) and task-based markers (ERN) from the AIIMS protocol are not implemented
  ([PROTOCOL_ALIGNMENT.md](PROTOCOL_ALIGNMENT.md)).

### Operations
- n8n has not executed the workflow on the development machine (n8n 2.42.7 needs Node.js 24; the machine has
  Node 22). The tested watch-folder runner performs the same chain (D-025, [n8n_setup.md](n8n_setup.md)).
- The manual-rating comparison has run only with simulated raters, watermarked as such.
- Single-workstation design: no user accounts, no encryption at rest, run records without a retention period
  (D-028). These are required before any patient data.
- The repository lives in a OneDrive-synced folder; moving it out is recommended (I-001).

## Future work

Section 9 of the project brief places these in the **major project**. None of them is built here.

| Item | What it would add | Needs |
|---|---|---|
| **Validation against psychiatrists (Cohen's kappa)** | AIIMS Patna psychiatrists rate the same recordings independently; agreement system vs each rater and between raters, with Cohen's / Fleiss' kappa and confidence intervals. The export, ingest and kappa code exist (`scripts/manual_rating_template.py`, `evaluation/agreement.py`) | ethics approval, real recordings, rater time, a pre-registered analysis plan |
| **Explanation agent** | explains which features, regions and connections drove a prediction, in terms a clinician can check | a validated model first; attribution methods tested for stability |
| **Retrieval-augmented evidence (RAG)** | retrieves and cites published evidence per statement instead of a fixed record | a curated corpus, citation checking, clinician sign-off of every retrieved claim |
| **Feedback and outcome agent** | records the clinician's decision and the patient's outcome for audit and re-evaluation | outcome data, governance, consent |
| **Real-data study** | AIIMS protocol recordings (32 channels, 512 Hz), normative controls, labels from the protocol's hierarchical clustering (D-001), clinician-verified knowledge base | data, ethics, clinician review |

Engineering improvements that do not change the scope are listed in
[docs/progress/IMPROVEMENTS.md](progress/IMPROVEMENTS.md).
