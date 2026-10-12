# SYNTHETIC – PLUMBING CHECK ONLY – model comparison on synthetic_std19

Synthetic archetypes are separable by construction; these numbers verify the pipeline (same subject-level
folds for every model, scaler/standardiser fitted on training subjects only, shuffled labels at chance).
The held-out test set is evaluated ONLY for the three baselines and the pre-registered full fusion model
(and the robustness run); single branches, pairs and feature ablations are compared on cross-validation
alone so the test set never informs model selection. They are **not** research results.

Run `experiments-synthetic_std19-20261012-085054-f532b4` · config hash `4fabdc8fafbb` · 60 subjects / 6 classes · test 12 · 3 folds · chance macro-F1 0.167 · total 9.4 min on CPU

| model | kind | CV macro-F1 ± sd | CV acc | CV ECE | test macro-F1 [95 % CI] | test acc | test ECE | params |
|---|---|---|---|---|---|---|---|---|
| baseline:logreg | baseline | 0.978 ± 0.038 | 0.979 | 0.052 | 1.000 [0.67, 1.00] | 1.000 | 0.043 |  |
| baseline:rf | baseline | 0.978 ± 0.038 | 0.979 | 0.280 | 1.000 [0.67, 1.00] | 1.000 | 0.184 |  |
| baseline:gb | baseline | 0.670 ± 0.153 | 0.708 | 0.186 | 0.911 [0.50, 1.00] | 0.917 | 0.086 |  |
| baseline:logreg (shuffled labels) | shuffled | 0.100 ± 0.084 | 0.104 | 0.560 | – (CV only) | – | – |  |
| features:spectral (logreg) | ablation | 0.978 ± 0.038 | 0.979 | 0.038 | – (CV only) | – | – |  |
| features:spectral+connectivity (logreg) | ablation | 1.000 ± 0.000 | 1.000 | 0.056 | – (CV only) | – | – |  |
| features:spectral+connectivity+nonlinear (logreg) | ablation | 0.978 ± 0.038 | 0.979 | 0.052 | – (CV only) | – | – |  |
| deep:cnn | deep | 0.865 ± 0.234 | 0.875 | 0.202 | – (CV only) | – | – | 23332 |
| deep:gcn | deep | 0.939 ± 0.063 | 0.938 | 0.301 | – (CV only) | – | – | 5511 |
| deep:transformer | deep | 0.943 ± 0.056 | 0.938 | 0.318 | – (CV only) | – | – | 44262 |
| deep:cnn+gcn | deep | 0.981 ± 0.033 | 0.979 | 0.189 | – (CV only) | – | – | 28389 |
| deep:cnn+transformer | deep | 0.877 ± 0.167 | 0.875 | 0.183 | – (CV only) | – | – | 67140 |
| deep:gcn+transformer | deep | 0.951 ± 0.045 | 0.958 | 0.218 | – (CV only) | – | – | 49319 |
| deep:cnn+gcn+transformer | deep | 0.981 ± 0.033 | 0.979 | 0.178 | 0.778 [0.45, 0.83] | 0.833 | 0.142 -> 0.137 | 72197 |
| deep:fusion (shuffled labels) | shuffled | 0.215 ± 0.065 | 0.208 | 0.300 | – (CV only) | – | – |  |
| deep:fusion on std32_1010 (18 subjects, 32 ch) | robustness | 0.694 ± 0.118 | 0.750 | 0.494 | 0.778 [0.26, 0.83] | 0.833 | 0.355 | 82935 |

Reading guide: 'shuffled' rows must sit near chance (leakage check); 'ablation' rows answer RQ2's
plumbing (does adding families change the table?); 'robustness' shows the same code on another montage.
'test ECE a -> b' is before -> after temperature scaling fitted on validation folds. Model confidence is a
property of the model, never clinical certainty.

Plots: SYNTHETIC_comparison_synthetic_std19.png, SYNTHETIC_calibration_fusion_synthetic_std19.png
