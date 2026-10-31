# SYNTHETIC - Automated pipeline benchmark

Bundle `bundle-synthetic_protocol32-20261031-051151-c74d0a` · profile `synthetic_protocol32` · montage `std32_1010` · 2026-10-31T05:34:51Z
Machine: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD · Windows-11-10.0.26300-SP0 · Python 3.13.3

| measure | value |
|---|---|
| recordings (held-out subjects) | 12 |
| end-to-end time per recording, median (min-max) | 9.4 s (7.5-14.1 s) |
| of which model part (validate, preprocess, features, classify), median | 8.9 s |
| of which agentic part: recommendation / report, median | 5 ms / 440 ms |
| repeat consistency (same input twice): identical class | 100 % (largest probability difference 0) |
| library vs API vs watch-folder: identical class | 100 % |
| watch-folder chain per recording, median | 9.7 s |

## Median time per stage (library call)

| stage | median s |
|---|---|
| features | 0.38 |
| load_checkpoint | 0.01 |
| model | 0.02 |
| preprocess | 9.03 |
| total | 9.50 |

## Per recording

| subject | class (library / API / repeat / watch) | API total s | watch s |
|---|---|---|---|
| sub-001 | dc_sc_ac_plus / dc_sc_ac_plus / dc_sc_ac_plus / dc_sc_ac_plus | 7.5 | 8.0 |
| sub-007 | dc_sc_ac_plus / dc_sc_ac_plus / dc_sc_ac_plus / dc_sc_ac_plus | 14.1 | 13.6 |
| sub-012 | ac_minus / ac_minus / ac_minus / ac_minus | 7.7 | 7.8 |
| sub-016 | ac_minus / ac_minus / ac_minus / ac_minus | 8.9 | 8.8 |
| sub-017 | nsa_pa_plus / nsa_pa_plus / nsa_pa_plus / nsa_pa_plus | 11.7 | 11.9 |
| sub-022 | nsa_pa_plus / nsa_pa_plus / nsa_pa_plus / nsa_pa_plus | 10.6 | 10.8 |
| sub-025 | ca_plus / ca_plus / ca_plus / ca_plus | 8.4 | 8.6 |
| sub-029 | ca_plus / ca_plus / ca_plus / ca_plus | 11.6 | 11.3 |
| sub-038 | ntcc_ca_minus / ntcc_ca_minus / ntcc_ca_minus / ntcc_ca_minus | 8.4 | 8.7 |
| sub-039 | ntcc_ca_minus / ntcc_ca_minus / ntcc_ca_minus / ntcc_ca_minus | 9.8 | 10.2 |
| sub-045 | no_dysfunction / no_dysfunction / no_dysfunction / no_dysfunction | 10.2 | 10.3 |
| sub-046 | no_dysfunction / no_dysfunction / no_dysfunction / no_dysfunction | 8.9 | 9.2 |

- Times are wall-clock on this machine with the API server in the same process (threads).
- Agentic cost = recommendation + report time; the model part = validation, preprocessing, features, classification.
- Accuracy against the generator's label is shown only to confirm the wiring; synthetic labels are not clinical ground truth.
