# SYNTHETIC - Feasibility endpoints

## Primary endpoint

| model | held-out macro-F1 [95 % CI] | chance | n test subjects |
|---|---|---|---|
| cnn+gcn+transformer | 1.000 [0.67, 1.00] | 0.167 | 12 |

## Pipeline completion and quality control

| measure | value |
|---|---|
| recordings | 48 |
| completed end to end (validation, preprocessing, features) | 48 (100.0 %) |
| excluded by QC | 0 (0.0 %) |
| epoch rejection rate | 0.0 % (0 of 2400) |
| ICA components removed, mean per recording | 1.02 |
| recordings with interpolated channels | 11 |

## Median time per stage (seconds)

| stage | median | n |
|---|---|---|
| features.connectivity | 0.21 | 48 |
| features.nonlinear | 0.16 | 48 |
| features.spectral | 0.03 | 48 |
| preprocess.bad_channels | 0.09 | 48 |
| preprocess.epoching | 0.02 | 48 |
| preprocess.filter | 0.11 | 48 |
| preprocess.ica | 11.14 | 48 |
| preprocess.load_validate | 0.05 | 48 |
| preprocess.reference | 0.01 | 48 |

Every number comes from the files the pipeline wrote for this cohort; synthetic recordings say nothing about clinical feasibility on real patients.
