# Results summary (SYNTHETIC)

> Every number on this page comes from **synthetic recordings** generated from this project's assumptions
> (`configs/synthetic.yaml`). They show that the pipeline, the evaluation and the operations work. They are not
> findings about EEG, biotypes, patients or treatment.

## Where the numbers come from

| Source | Run id | Command |
|---|---|---|
| Results bundle | `bundle-synthetic_protocol32-20261031-051151-c74d0a` (git `de5110b`, clean tree, config `3ea45fd8d6ab`, 14.7 min on CPU) | `python scripts/run_experiments.py --profile synthetic_protocol32 --cohort synthetic_protocol32 --robustness-cohort synthetic_std19_small --robustness-profile synthetic_dev` |
| Automated benchmark | `reports/benchmark/automated_benchmark.json` (on the bundle above) | `python scripts/benchmark_automated.py --bundle experiments/bundle-synthetic_protocol32-20261031-051151-c74d0a` |
| Simulated raters | `benchmark/rating_packet_bundle-synthetic_protocol32-20261031-051151-c74d0a/results_simulated.json` | `scripts/manual_rating_template.py export` then `simulate --raters 3 --accuracy 0.6` |
| Long recordings | `reports/benchmark/SYNTHETIC_long_recording.json` | `python scripts/benchmark_long_recording.py` |

The bundle's `manifest.json` lists the SHA-256 of every file. A second run of the same command (on a working tree
with unrelated UI edits) produced identical numbers in every table below.

## Cohort

48 subjects, six biotype classes with 8 each, 32 channels (`std32_1010`), 100 s at 250 Hz, labels from the
generator (`label_provenance: synthetic_generator`). 12 subjects (2 per class) are held out; the other 36 are used
for 3-fold cross-validation. Robustness row: 24 subjects on 19 channels.

## Primary endpoint

| Model | Held-out macro-F1 [95 % bootstrap CI] | Chance |
|---|---|---|
| Fusion (1D-CNN + GCN + Transformer) | **1.000 [0.67, 1.00]** | 0.167 |

The interval is wide because the test set has 12 subjects; its lower bound is the informative number. A perfect
score reflects how separable the generator made the classes.

## Model comparison

| Model | CV macro-F1 ± sd | CV AUC | Held-out macro-F1 [95 % CI] |
|---|---|---|---|
| Logistic regression | 0.620 ± 0.110 | 0.850 | 0.778 [0.47, 0.83] |
| Random forest | 0.765 ± 0.129 | 0.939 | 1.000 [0.67, 1.00] |
| Gradient boosting | 0.728 ± 0.103 | 0.950 | 0.778 [0.47, 0.83] |
| 1D-CNN | 0.707 ± 0.086 | 0.942 | (CV only) |
| GCN | 0.691 ± 0.150 | 0.889 | (CV only) |
| Transformer | 0.704 ± 0.050 | 0.908 | (CV only) |
| CNN + GCN | 0.750 ± 0.028 | 0.947 | (CV only) |
| CNN + Transformer | 0.841 ± 0.122 | 0.969 | (CV only) |
| GCN + Transformer | 0.896 ± 0.112 | 0.933 | (CV only) |
| **Fusion** | **0.863 ± 0.083** | 0.967 | **1.000 [0.67, 1.00]** |

Only the pre-registered models (fusion and the three baselines) were scored on the held-out subjects (D-023).

## Controls and paired tests

| Check | Result |
|---|---|
| Shuffled labels, logistic regression (10 seeds) | 0.126 ± 0.058 (chance 0.167): no sign of leakage |
| Shuffled labels, fusion (3 seeds) | 0.117 ± 0.057: no sign of leakage |
| Fusion vs best single branch (CNN), out-of-fold, n = 36 | McNemar p = 0.0625 (5 discordant); Δ macro-F1 0.175 [0.06, 0.27], bootstrap p = 0.0060 |
| Fusion vs random forest, held-out, n = 12 | no discordant pairs, p = 1.0: a difference was not shown |

## Calibration

The fusion model was under-confident on the held-out subjects (accuracy 1.00, mean confidence 0.87, ECE 0.133).
The temperature fitted on pooled out-of-fold predictions (2.48) softened the probabilities further and raised the
ECE to 0.205. With 12 subjects the calibration error is itself noisy; both values are reported rather than one
being chosen.

## Ablations (cross-validation)

| Ablation | CV macro-F1 ± sd |
|---|---|
| Spectral features only (logistic regression) | 0.635 ± 0.081 |
| + connectivity | 0.639 ± 0.081 |
| + nonlinear | 0.620 ± 0.110 |
| Connectivity measure for the GCN: wPLI / coherence / PLV | 0.691 ± 0.150 / 0.743 ± 0.164 / 0.746 ± 0.152 |
| Connectivity measure for logistic regression: wPLI / coherence / PLV | 0.620 / 0.617 / 0.617 |
| Fusion on 19 channels (24 subjects) | CV 0.529 ± 0.210, held-out 0.778 |

wPLI stays the default because it is robust to volume conduction on real scalp recordings; on synthetic data,
where volume conduction is only simulated, coherence and PLV give the GCN slightly higher but overlapping scores.

## Feasibility endpoints

| Endpoint | Result |
|---|---|
| Recordings completed end to end | 48 of 48 (100 %) |
| Excluded by QC | 0 % |
| Epochs rejected | 0 of 2400 |
| ICA components removed per recording (mean) | 1.02 |
| Recordings with interpolated channels | 11 of 48 (the generator injects bad channels) |
| Median preprocessing time per 100 s recording (ICA) | 11.1 s |
| 10-minute 32-channel recording, end to end | 77.5 s at 1000 Hz, 54.3 s at 512 Hz |

## Automated vs manual

| Measure | Automated pipeline (12 held-out recordings) | Manual raters |
|---|---|---|
| Time per recording, median | 9.4 s end to end (7.5-14.1 s); 8.9 s validation to classification, 5 ms recommendation, 440 ms report | 269 s (median of rater medians) - **SIMULATED** |
| Consistency | 100 % identical class on a repeat run (largest probability difference 0) | Fleiss' kappa 0.26 (fair) - **SIMULATED** |
| Same result through library, API and watch-folder chain | 100 % | - |
| Agreement of each rater with the automated output | - | 50 %, 67 %, 50 % (Cohen's kappa 0.40, 0.60, 0.40) - **SIMULATED** |

**SIMULATED RATERS - NOT CLINICAL DATA.** The rater accuracy (0.6) and reading time (about 4 minutes) are
parameters chosen to exercise the harness, not measurements. A real comparison needs rating sheets from
psychiatrists or EEG technicians for the exported packet.

## What these results do not show

Clinical validity, the accuracy of an EEG estimate of fMRI-defined biotypes, the value of the knowledge-base
statements for an EEG-derived biotype, or agreement with psychiatrists. See
[LIMITATIONS_AND_FUTURE_WORK.md](LIMITATIONS_AND_FUTURE_WORK.md).
