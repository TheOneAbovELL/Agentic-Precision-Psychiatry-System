# SYNTHETIC - Results bundle `bundle-synthetic_protocol32-20261031-182750-0726ec`

Synthetic classes were built from this project's assumptions; these numbers verify the pipeline and the evaluation design. They are not research findings about EEG, biotypes or treatment.

Cohort `synthetic_protocol32` · profile `synthetic_protocol32` · montage `std32_1010` (32 channels) · 48 subjects, 6 classes · labels: `synthetic_generator` · test 12 subjects · 3 folds · config `fa31639a2e36` · git `f38db33fbc` · 21.3 min on CPU · nodes: cortical

## Primary endpoint

Fusion macro-F1 on the 12 held-out subjects: **1.000** [95 % CI 0.67, 1.00]; chance (guessing) 0.167, 1 / classes 0.167.

## Model comparison

| model | kind | CV macro-F1 ± sd | CV acc | CV AUC | CV ECE | test macro-F1 [95 % CI] | test acc | test ECE raw → calibrated |
|---|---|---|---|---|---|---|---|---|
| baseline:logreg | baseline | 0.678 ± 0.062 | 0.694 | 0.875 | 0.228 | 0.911 [0.53, 1.00] | 0.917 | 0.108 |
| baseline:rf | baseline | 0.746 ± 0.152 | 0.750 | 0.911 | 0.362 | 1.000 [0.67, 1.00] | 1.000 | 0.302 |
| baseline:gb | baseline | 0.711 ± 0.044 | 0.750 | 0.903 | 0.224 | 0.911 [0.55, 1.00] | 0.917 | 0.084 |
| cnn | branch | 0.754 ± 0.066 | 0.778 | 0.936 | 0.204 | (CV only) |  |  |
| gcn | branch | 0.579 ± 0.156 | 0.611 | 0.894 | 0.172 | (CV only) |  |  |
| transformer | branch | 0.778 ± 0.051 | 0.806 | 0.928 | 0.335 | (CV only) |  |  |
| cnn+gcn | pair | 0.813 ± 0.085 | 0.833 | 0.944 | 0.217 | (CV only) |  |  |
| cnn+transformer | pair | 0.796 ± 0.107 | 0.833 | 0.964 | 0.225 | (CV only) |  |  |
| gcn+transformer | pair | 0.813 ± 0.031 | 0.833 | 0.931 | 0.227 | (CV only) |  |  |
| cnn+gcn+transformer | fusion | 0.813 ± 0.031 | 0.833 | 0.961 | 0.193 | 1.000 [0.67, 1.00] | 1.000 | 0.134 → 0.214 |

## Controls

| control | seeds | mean macro-F1 ± sd | chance | leakage suspected |
|---|---|---|---|---|
| shuffled labels, logreg | 10 | 0.126 ± 0.054 | 0.167 | no |
| shuffled labels, fusion | 3 | 0.092 ± 0.070 | 0.167 | no |

## Paired comparisons

| comparison | where | n | McNemar p (discordant) | Δ macro-F1 [95 % CI] | bootstrap p |
|---|---|---|---|---|---|
| cnn+gcn+transformer vs transformer | out-of-fold (development subjects) | 36 | 1.0000 (5) | 0.021 [-0.10, 0.16] | 0.6650 |
| cnn+gcn+transformer vs baseline:rf | held-out test (pre-registered models only) | 12 | 1.0000 (0) | 0.000 [0.00, 0.00] | 1.0000 |

Small samples: a non-significant comparison means a difference was not shown, not that the models are equal.

## Ablations (cross-validation only)

| ablation | model | CV macro-F1 ± sd | features |
|---|---|---|---|
| families: spectral | logreg | 0.678 ± 0.062 | 880 |
| families: spectral+connectivity | logreg | 0.707 ± 0.086 | 1225 |
| families: spectral+connectivity+nonlinear | logreg | 0.678 ± 0.062 | 1565 |
| connectivity: wpli | logreg | 0.678 ± 0.062 | |
| connectivity: wpli | gcn | 0.579 ± 0.156 | |
| connectivity: coh | logreg | 0.641 ± 0.089 | |
| connectivity: coh | gcn | 0.580 ± 0.148 | |
| connectivity: plv | logreg | 0.641 ± 0.089 | |
| connectivity: plv | gcn | 0.617 ± 0.132 | |

Robustness: the fusion model on `std19_1020` (24 subjects): CV macro-F1 0.565 ± 0.261, test 0.778

## Clinical rating scales vs model output

SYNTHETIC: the scale values were drawn at random by the generator, so no association is expected; this section checks the software path only.

**HAM-A** (range 0-56), n = 48: median 17.0 [IQR 12.0-25.0]

| predicted subtype | n | median [IQR] | Spearman rho with P(class) (p) |
|---|---|---|---|
| DC+SC+AC+ | 8 | 18.0 [13.5-21.5] | 0.12 (0.4349) |
| AC− | 9 | 15.0 [12.0-20.0] | -0.08 (0.5896) |
| NSA+PA+ | 8 | 16.5 [12.8-26.5] | -0.07 (0.6492) |
| CA+ | 8 | 22.5 [16.2-28.8] | 0.22 (0.1373) |
| NTCC−CA− | 10 | 12.0 [10.2-25.0] | -0.20 (0.1721) |
| DXSXAXNXPXCX | 5 | 17.0 [13.0-22.0] | -0.19 (0.1965) |

Kruskal-Wallis across predicted subtypes: H = 3.55, p = 0.6158, epsilon² = 0.000 (6 groups, n = 48).

**MADRS** (range 0-60), n = 48: median 27.5 [IQR 20.8-36.5]

| predicted subtype | n | median [IQR] | Spearman rho with P(class) (p) |
|---|---|---|---|
| DC+SC+AC+ | 8 | 24.0 [20.5-31.5] | 0.07 (0.6491) |
| AC− | 9 | 27.0 [19.0-36.0] | 0.01 (0.9252) |
| NSA+PA+ | 8 | 26.5 [20.0-29.2] | 0.11 (0.4705) |
| CA+ | 8 | 25.5 [22.0-32.8] | -0.11 (0.4545) |
| NTCC−CA− | 10 | 30.0 [14.8-39.5] | 0.12 (0.4232) |
| DXSXAXNXPXCX | 5 | 39.0 [28.0-40.0] | 0.14 (0.3328) |

Kruskal-Wallis across predicted subtypes: H = 2.70, p = 0.7456, epsilon² = 0.000 (6 groups, n = 48).

Exploratory associations on out-of-sample predictions, no correction for multiple testing; an association is not evidence that a subtype explains symptom severity, and no association does not show its absence.


Biomarker reference statistics: training subjects of class 'no_dysfunction' (n = 6).

Figures: fig_comparison.png, fig_confusion_fusion_test.png, fig_reliability_fusion_test.png, fig_connectivity_ablation.png

Model confidence is the classifier's probability for its predicted class. It is not clinical certainty.
