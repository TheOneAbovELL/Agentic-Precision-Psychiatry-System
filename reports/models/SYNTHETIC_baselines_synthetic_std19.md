# SYNTHETIC – classical baselines – synthetic_std19 – PLUMBING CHECK ONLY

These numbers come from synthetic archetypes that are separable by construction. They show that the
split/scale/train/evaluate machinery works and leaks nothing; they are not research results.

Run: `baselines-synthetic_std19-20261012-062725-4d2b45` · config hash `fd86a368f31b` · 60 subjects, 6 classes, test 12 subjects, 3 stratified folds · 456 features

| model | CV macro-F1 (mean ± sd) | CV accuracy | CV ECE | held-out test macro-F1 [95 % CI] | test accuracy | shuffled-label CV macro-F1 |
|---|---|---|---|---|---|---|
| logreg | 0.978 ± 0.038 | 0.979 | 0.052 | 1.000 [1.00, 1.00] | 1.000 | 0.100 ± 0.084 |
| rf | 0.978 ± 0.038 | 0.979 | 0.280 | 1.000 [1.00, 1.00] | 1.000 | 0.126 ± 0.047 |
| gb | 0.670 ± 0.153 | 0.708 | 0.186 | 0.911 [0.67, 1.00] | 0.917 | 0.097 ± 0.014 |

Chance macro-F1 for this class balance: 0.167. The shuffled-label control must sit near it; a
shuffled score far above chance would mean leakage.

Model confidence (mean top-class probability) is a property of the model, not clinical certainty.
