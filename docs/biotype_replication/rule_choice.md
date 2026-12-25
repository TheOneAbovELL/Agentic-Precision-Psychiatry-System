# Choosing the assignment rule (simulation)

Script: `scripts/biotype_rule_choice.py`. Run before any task data existed. All numbers come from simulated people whose
defining circuits are shifted as the biotype predicts; they say which rule detects such shifts best, not that they exist.

Fixed before the first run: every rule is set to give 10% of healthy people a biotype; the highest sensitivity averaged
over the five dysfunction biotypes wins; rules within 0.02 are equal and then the smaller change wins.

## Average over the three conditions and two sets of random draws

Share of patients found. In brackets, how often that label is right (200 patients for every 60 healthy people).

| rule | DC+SC+AC+ | AC- | NSA+PA+ | CA+ | NTCC-CA- | mean of five | mean without NTCC-CA- |
| --- | --- | --- | --- | --- | --- | --- | --- |
| higher threshold | 0.46 (0.80) | 0.12 (0.69) | 0.21 (0.81) | 0.20 (0.76) | 0.01 (0.81) | 0.201 | 0.249 |
| gate + threshold 0.5 | 0.43 (0.78) | 0.18 (0.66) | 0.30 (0.73) | 0.19 (0.76) | 0.03 (0.60) | 0.225 | 0.274 |
| healthy class | 0.49 (0.77) | 0.11 (0.72) | 0.25 (0.78) | 0.21 (0.76) | 0.01 (0.78) | 0.215 | 0.267 |
| healthy gate | 0.38 (0.80) | 0.17 (0.65) | 0.28 (0.73) | 0.17 (0.76) | 0.27 (0.22) | 0.250 | 0.247 |

## Mean of five, by condition

| rule | effect 0.8, correlation 0.0 | effect 1.2, correlation 0.0 | effect 1.2, correlation 0.3 |
| --- | --- | --- | --- |
| higher threshold | 0.128 | 0.238 | 0.237 |
| gate + threshold 0.5 | 0.148 | 0.278 | 0.248 |
| healthy class | 0.140 | 0.258 | 0.248 |
| healthy gate | 0.164 | 0.320 | 0.267 |
