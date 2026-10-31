# SYNTHETIC - Results bundle `bundle-synthetic_protocol32-20261031-051151-c74d0a`

Synthetic classes were built from this project's assumptions; these numbers verify the pipeline and the evaluation design. They are not research findings about EEG, biotypes or treatment.

Cohort `synthetic_protocol32` · profile `synthetic_protocol32` · montage `std32_1010` (32 channels) · 48 subjects, 6 classes · labels: `synthetic_generator` · test 12 subjects · 3 folds · config `3ea45fd8d6ab` · git `857d82c1a1` · 14.7 min on CPU

## Primary endpoint

Fusion macro-F1 on the 12 held-out subjects: **1.000** [95 % CI 0.67, 1.00]; chance (guessing) 0.167, 1 / classes 0.167.

## Model comparison

| model | kind | CV macro-F1 ± sd | CV acc | CV AUC | CV ECE | test macro-F1 [95 % CI] | test acc | test ECE raw → calibrated |
|---|---|---|---|---|---|---|---|---|
| baseline:logreg | baseline | 0.620 ± 0.110 | 0.611 | 0.850 | 0.270 | 0.778 [0.47, 0.83] | 0.833 | 0.074 |
| baseline:rf | baseline | 0.765 ± 0.129 | 0.778 | 0.939 | 0.348 | 1.000 [0.67, 1.00] | 1.000 | 0.320 |
| baseline:gb | baseline | 0.728 ± 0.103 | 0.750 | 0.950 | 0.231 | 0.778 [0.47, 0.83] | 0.833 | 0.050 |
| cnn | branch | 0.707 ± 0.086 | 0.750 | 0.942 | 0.212 | (CV only) |  |  |
| gcn | branch | 0.691 ± 0.150 | 0.694 | 0.889 | 0.282 | (CV only) |  |  |
| transformer | branch | 0.704 ± 0.050 | 0.722 | 0.908 | 0.251 | (CV only) |  |  |
| cnn+gcn | pair | 0.750 ± 0.028 | 0.778 | 0.947 | 0.205 | (CV only) |  |  |
| cnn+transformer | pair | 0.841 ± 0.122 | 0.861 | 0.969 | 0.287 | (CV only) |  |  |
| gcn+transformer | pair | 0.896 ± 0.112 | 0.917 | 0.933 | 0.288 | (CV only) |  |  |
| cnn+gcn+transformer | fusion | 0.863 ± 0.083 | 0.889 | 0.967 | 0.241 | 1.000 [0.67, 1.00] | 1.000 | 0.133 → 0.205 |

## Controls

| control | seeds | mean macro-F1 ± sd | chance | leakage suspected |
|---|---|---|---|---|
| shuffled labels, logreg | 10 | 0.126 ± 0.058 | 0.167 | no |
| shuffled labels, fusion | 3 | 0.117 ± 0.057 | 0.167 | no |

## Paired comparisons

| comparison | where | n | McNemar p (discordant) | Δ macro-F1 [95 % CI] | bootstrap p |
|---|---|---|---|---|---|
| cnn+gcn+transformer vs cnn | out-of-fold (development subjects) | 36 | 0.0625 (5) | 0.175 [0.06, 0.27] | 0.0060 |
| cnn+gcn+transformer vs baseline:rf | held-out test (pre-registered models only) | 12 | 1.0000 (0) | 0.000 [0.00, 0.00] | 1.0000 |

Small samples: a non-significant comparison means a difference was not shown, not that the models are equal.

## Ablations (cross-validation only)

| ablation | model | CV macro-F1 ± sd | features |
|---|---|---|---|
| families: spectral | logreg | 0.635 ± 0.081 | 433 |
| families: spectral+connectivity | logreg | 0.639 ± 0.081 | 598 |
| families: spectral+connectivity+nonlinear | logreg | 0.620 ± 0.110 | 758 |
| connectivity: wpli | logreg | 0.620 ± 0.110 | |
| connectivity: wpli | gcn | 0.691 ± 0.150 | |
| connectivity: coh | logreg | 0.617 ± 0.109 | |
| connectivity: coh | gcn | 0.743 ± 0.164 | |
| connectivity: plv | logreg | 0.617 ± 0.109 | |
| connectivity: plv | gcn | 0.746 ± 0.152 | |

Robustness: the fusion model on `std19_1020` (24 subjects): CV macro-F1 0.529 ± 0.210, test 0.778

Biomarker reference statistics: training subjects of class 'no_dysfunction' (n = 6).

Figures: fig_comparison.png, fig_confusion_fusion_test.png, fig_reliability_fusion_test.png, fig_connectivity_ablation.png

Model confidence is the classifier's probability for its predicted class. It is not clinical certainty.
