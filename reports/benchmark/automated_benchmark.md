# SYNTHETIC - Automated pipeline benchmark

Bundle `bundle-synthetic_protocol32-20261030-222911-7c2f57` · profile `synthetic_protocol32` · montage `std32_1010` · 2026-10-31T05:05:58Z
Machine: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD · Windows-11-10.0.26300-SP0 · Python 3.13.3

| measure | value |
|---|---|
| recordings (held-out subjects) | 12 |
| end-to-end time per recording, median (min-max) | 9.3 s (7.7-13.8 s) |
| of which model part (validate, preprocess, features, classify), median | 8.8 s |
| of which agentic part: recommendation / report, median | 5 ms / 451 ms |
| repeat consistency (same input twice): identical class | 100 % (largest probability difference 0) |
| library vs API vs watch-folder: identical class | 100 % |
| watch-folder chain per recording, median | 9.4 s |

## Median time per stage (library call)

| stage | median s |
|---|---|
| features | 0.39 |
| load_checkpoint | 0.01 |
| model | 0.02 |
| preprocess | 8.98 |
| total | 9.46 |

## Per recording

| subject | class (library / API / repeat / watch) | API total s | watch s |
|---|---|---|---|
| sub-001 | dc_sc_ac_plus / dc_sc_ac_plus / dc_sc_ac_plus / dc_sc_ac_plus | 7.7 | 7.8 |
| sub-007 | dc_sc_ac_plus / dc_sc_ac_plus / dc_sc_ac_plus / dc_sc_ac_plus | 13.8 | 14.4 |
| sub-012 | ac_minus / ac_minus / ac_minus / ac_minus | 7.7 | 8.0 |
| sub-016 | ac_minus / ac_minus / ac_minus / ac_minus | 8.6 | 9.0 |
| sub-017 | nsa_pa_plus / nsa_pa_plus / nsa_pa_plus / nsa_pa_plus | 11.3 | 11.4 |
| sub-022 | nsa_pa_plus / nsa_pa_plus / nsa_pa_plus / nsa_pa_plus | 10.2 | 10.4 |
| sub-025 | ca_plus / ca_plus / ca_plus / ca_plus | 8.3 | 8.6 |
| sub-029 | ca_plus / ca_plus / ca_plus / ca_plus | 11.5 | 11.1 |
| sub-038 | ntcc_ca_minus / ntcc_ca_minus / ntcc_ca_minus / ntcc_ca_minus | 8.7 | 9.0 |
| sub-039 | ntcc_ca_minus / ntcc_ca_minus / ntcc_ca_minus / ntcc_ca_minus | 9.9 | 9.7 |
| sub-045 | no_dysfunction / no_dysfunction / no_dysfunction / no_dysfunction | 10.6 | 10.0 |
| sub-046 | no_dysfunction / no_dysfunction / no_dysfunction / no_dysfunction | 8.6 | 8.7 |

- Times are wall-clock on this machine with the API server in the same process (threads).
- Agentic cost = recommendation + report time; the model part = validation, preprocessing, features, classification.
- Accuracy against the generator's label is shown only to confirm the wiring; synthetic labels are not clinical ground truth.
