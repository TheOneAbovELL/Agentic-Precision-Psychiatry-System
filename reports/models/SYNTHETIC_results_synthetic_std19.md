# SYNTHETIC – PLUMBING CHECK ONLY – model comparison on synthetic_std19

Synthetic archetypes are separable by construction; these numbers verify the pipeline (same subject-level
folds for every model, scaler/standardiser fitted on training subjects only, one held-out test evaluation,
shuffled labels at chance). They are **not** research results and say nothing about psychiatry.

Run `experiments-synthetic_std19-20261012-075704-9cd97a` · config hash `fd86a368f31b` · 60 subjects / 6 classes · test 12 · 3 folds · chance macro-F1 0.167 · total 9.7 min on CPU

| model | kind | CV macro-F1 ± sd | CV acc | CV ECE | test macro-F1 [95 % CI] | test acc | test ECE | params |
|---|---|---|---|---|---|---|---|---|
| baseline:logreg | baseline | 0.978 ± 0.038 | 0.979 | 0.052 | 1.000 [1.00, 1.00] | 1.000 | 0.043 |  |
| baseline:rf | baseline | 0.978 ± 0.038 | 0.979 | 0.280 | 1.000 [1.00, 1.00] | 1.000 | 0.184 |  |
| baseline:gb | baseline | 0.670 ± 0.153 | 0.708 | 0.186 | 0.911 [0.67, 1.00] | 0.917 | 0.086 |  |
| baseline:logreg (shuffled labels) | shuffled | 0.100 ± 0.084 | 0.104 | 0.544 | –  | – | – |  |
| features:spectral (logreg) | ablation | 0.978 ± 0.038 | 0.979 | 0.038 | 1.000 [1.00, 1.00] | 1.000 | 0.046 |  |
| features:spectral+connectivity (logreg) | ablation | 1.000 ± 0.000 | 1.000 | 0.056 | 1.000 [1.00, 1.00] | 1.000 | 0.048 |  |
| features:spectral+connectivity+nonlinear (logreg) | ablation | 0.978 ± 0.038 | 0.979 | 0.052 | 1.000 [1.00, 1.00] | 1.000 | 0.043 |  |
| deep:cnn | deep | 0.865 ± 0.234 | 0.875 | 0.202 | 1.000 [1.00, 1.00] | 1.000 | 0.165 -> 0.139 | 23332 |
| deep:gcn | deep | 0.939 ± 0.063 | 0.938 | 0.301 | 0.733 [0.60, 0.91] | 0.750 | 0.147 -> 0.105 | 5511 |
| deep:transformer | deep | 0.943 ± 0.056 | 0.938 | 0.318 | 0.911 [0.67, 1.00] | 0.917 | 0.284 -> 0.317 | 44262 |
| deep:cnn+gcn | deep | 0.981 ± 0.033 | 0.979 | 0.189 | 1.000 [1.00, 1.00] | 1.000 | 0.063 -> 0.085 | 28389 |
| deep:cnn+transformer | deep | 0.877 ± 0.167 | 0.875 | 0.183 | 1.000 [1.00, 1.00] | 1.000 | 0.093 -> 0.099 | 67140 |
| deep:gcn+transformer | deep | 0.951 ± 0.045 | 0.958 | 0.218 | 0.911 [0.67, 1.00] | 0.917 | 0.143 -> 0.083 | 49319 |
| deep:cnn+gcn+transformer | deep | 0.981 ± 0.033 | 0.979 | 0.179 | 0.911 [0.67, 1.00] | 0.917 | 0.141 -> 0.136 | 72197 |
| deep:fusion (shuffled labels) | shuffled | 0.215 ± 0.065 | 0.208 | 0.300 | –  | – | – |  |
| deep:fusion on std32_1010 (18 subjects, 32 ch) | robustness | 0.694 ± 0.118 | 0.750 | 0.494 | 0.778 [0.50, 1.00] | 0.833 | 0.355 | 82935 |

Reading guide: 'shuffled' rows must sit near chance (leakage check); 'ablation' rows answer RQ2's
plumbing (does adding families change the table?); 'robustness' shows the same code on another montage.
'test ECE a -> b' is before -> after temperature scaling fitted on validation folds. Model confidence is a
property of the model, never clinical certainty.

Plots: SYNTHETIC_comparison_synthetic_std19.png, SYNTHETIC_calibration_fusion_synthetic_std19.png
