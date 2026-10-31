# Protocol alignment

How the final build maps to its three sources: the **corrected problem statement** (the project's protocol,
2026-10-31, the primary source), the AIIMS Patna EEG protocol (`normal protocol.pdf`, kept outside the repository)
and Tozzi et al., *Nat Med* 2024;30:2076–2087 (doi:10.1038/s41591-024-03057-9). Every row says whether the build
**matches**, **deviates** (with the reason and the decision record), or **does not cover** the item. The real-data
profile is [`configs/profiles/protocol_32ch.yaml`](../configs/profiles/protocol_32ch.yaml); the synthetic stand-in
is [`configs/profiles/synthetic_protocol32.yaml`](../configs/profiles/synthetic_protocol32.yaml).

## Acquisition and participants (problem statement, section 9)

| Item | This build | Status |
|---|---|---|
| 32-channel (or clinically confirmed) cap, 10–20 / 10–10 placement | `std32_1010` montage; any other cap is matched or generated from the channel names by onboarding (D-036); channel count only from the montage YAML (D-016). The exact cap is not confirmed yet, so the montage stays `ASSUMED` | matches; layout to confirm |
| 1000 Hz, 10 minutes, eyes closed | rate and length read from every file, never assumed; resampled to 250 Hz. 10-minute recordings at 1000 Hz and 512 Hz benchmarked ([benchmark](../reports/benchmark/SYNTHETIC_long_recording.md)); training uses a seeded 60 epochs per subject, evaluation all (D-035) | matches |
| Impedance < 10 kΩ, quiet room, forehead ground, reference scheme | acquisition practice of the EEG department; the pipeline re-references to the average | outside the software |
| Subject-level separation of training, validation and test | every split is by subject (and session); leakage checks and shuffled-label controls in every bundle | matches |
| Appendix-1 Sociodemographic and Clinical Profile Sheet | `participants.csv` with every section A–F as validated columns; Participant ID only, identifying columns refused (D-034, [data dictionary](participants_data_dictionary.md)) | matches |
| HAM-A and MADRS "for characterising subtypes and relating model output to clinical presentation" | totals validated (0–56, 0–60); every results bundle relates them to out-of-sample predictions (by predicted subtype and by reference label, Kruskal–Wallis, Spearman with class probabilities); entered scales appear in the run's report; never model inputs, no severity bands (D-034) | matches |
| Sample size to be assessed once the data are known; cross-validation for a limited sample | stratified subject-level CV, a held-out test set evaluated once, bootstrap CIs, small-class policy (D-024) | matches |

## Preprocessing (problem statement)

| Step | This build | Status |
|---|---|---|
| Import with standard 10–20 channel locations | positions from MNE's `colin27_1005` template by channel name (aliases T3/T7 etc.) | matches |
| Zero-phase FIR band-pass 0.5–50 Hz | yes (D-032) | matches |
| 50 Hz notch | yes, with harmonics below Nyquist of the input rate | matches |
| Detection and interpolation of bad channels | flat / noisy / high-frequency / low neighbour correlation, spherical-spline interpolation, at most 12.5 % of channels, else the recording is rejected | matches |
| Downsampling (e.g. to 250 Hz) | 250 Hz | matches |
| Re-referencing to the common average | yes, before ICA (D-010; equivalent to after) | matches |
| ICA with automated ICLabel classification (eye, muscle, heart) | Picard (extended) on a 1 Hz high-passed copy; ICLabel classes eye blink, muscle, heart beat, line noise, channel noise at p ≥ 0.8, plus correlation with the **recorded EOG** (VEOG/HEOG or bipolar derivations; the Fp channels only when no EOG was recorded); at most 4 removed; every decision logged | matches |
| Fixed-length epochs (e.g. 2 s) with rejection of high-amplitude epochs | 2 s, peak-to-peak > 200 µV dropped (the AIIMS ±100 µV) | matches |
| Quality control | QC record per recording (stage, reason, interpolated channels, ICA decisions, epochs kept, PSD before/after); recordings with < 40 clean epochs excluded (AIIMS rule) | matches |

## Cortical nodes, features and model

| Item | This build | Status |
|---|---|---|
| Sensor signals mapped to a cortical parcellation, only cortical nodes retained, subcortical excluded | template eLORETA (fsaverage, 3-layer BEM, fixed orientation) onto the 68 Desikan-Killiany cortical regions; one committed operator per montage (D-033). A template head, not individual MRIs | matches (template anatomy) |
| Cortical nodes are the GCN's graph nodes and the basis for connectivity | yes: the graph has the 68 regions; wPLI connectivity between regions per band | matches |
| Spectral (band power, ratios, frontal alpha asymmetry), connectivity, nonlinear (entropy, Hjorth) at cortical nodes | absolute / relative power, theta/beta, alpha peak, left–right asymmetry for every homologous region pair (incl. the rostral middle frontal = DLPFC pair), lobe means; wPLI (coherence, PLV in the ablation); Hjorth, sample entropy, Higuchi FD - all on the regions | matches |
| AIIMS: sLORETA source localisation | eLORETA by default (same LORETA family; its authors report exact localisation of single sources without noise); `features.cortical.method: sLORETA` switches | matches in kind |
| AIIMS: ERN (error-related negativity) | needs a task recording; this build is resting-state only | not covered |
| 1D-CNN + GCN + Transformer fused before classification | yes; compared with each single branch (and in `full` scope every pair) and three baselines, paired tests | matches |
| Classification metrics, ROC-AUC, calibration distinguished from clinical certainty | accuracy, macro precision / recall / F1, per class, confusion, ROC-AUC, ECE / Brier / log loss, temperature scaling; "model confidence is not clinical certainty" on every screen and report | matches |
| AIIMS: hierarchical clustering (1 − r, Ward) with elbow / silhouette / MVN null / split-half | implemented as a label provider (`training/clustering.py`); labels from it are `cluster_derived` and must be mapped to biotypes by clinicians (never automatic) | implemented |

## Recommendation, orchestration

| Item | This build | Status |
|---|---|---|
| Controlled knowledge base: subtype → pharmacotherapy class, TMS target/modality, psychotherapy type, retrieved not generated | the record of the predicted subtype is retrieved and copied before any language model runs; a rationale naming a treatment is rejected; DRAFT content is watermarked and refused in `clinical_review` mode | matches |
| Evidence grounding | each record carries the source statements with page numbers; biomarker expectations are evaluated against the subject (z-scores vs a named reference group) | matches (static evidence base) |
| End-to-end orchestration with n8n | generated workflow (watch folder, webhook, manual) executed by n8n 2.42.7 on Node.js 24 (D-037); the tested watch-folder runner is the second path | matches |
| Output framed as decision support for clinician review | disclaimer on every report, screen and API response; watermark until a VERIFIED knowledge base in clinical_review mode on non-synthetic data | matches |

## Biotypes (Tozzi 2024)

| Source item | This build | Status |
|---|---|---|
| Six biotypes: DC+SC+AC+ (n = 169), AC− (161), NSA+PA+ (154), CA+ (258), NTCC−CA− (15), DXSXAXNXPXCX (44) | the registry [`knowledge_base/biotypes.yaml`](../knowledge_base/biotypes.yaml) is the only list of class ids (D-018) | matches |
| Defined from fMRI circuit scores, task-free (D, S, A) and task-evoked (N, P, C) | each biotype records its circuits and a resting-EEG recoverability (plausible, partial, task-dependent); the report flags task-dependent predictions | adapted, unvalidated |
| Task-free scores alone did not separate the biotypes better than a null model (p. 2082) | stated in the About screen, the report limitations and [LIMITATIONS_AND_FUTURE_WORK.md](LIMITATIONS_AND_FUTURE_WORK.md) | stated |
| Treatment findings: I-CARE better for DC+SC+AC+ (P = 0.037), worse for AC− (P = 0.002); venlafaxine better for CA+ (P = 0.034); no TMS data | the DRAFT knowledge base contains only these statements with page numbers; everything else is `[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]` (D-019) | matches, DRAFT |
| Comparison against healthy controls | z-scores against a named reference group (D-020); `reference_group` in `dataset.yaml` once controls are in a data set | deviates until controls exist |

## What changes when the real data arrive

Nothing in the code: put the recordings and the participant sheet into a data set folder, check, train
([DATA_INTEGRATION_GUIDE.md](DATA_INTEGRATION_GUIDE.md)). People still have to confirm the cap layout, provide the
labels (or decide on clustering), recruit normative controls and verify the knowledge base
([REAL_DATA_READINESS.md](REAL_DATA_READINESS.md)).
