# Sample-size study (simulation)

Protocol 1.0.0 (hash `04e5457a27475ae9`), 100 simulated cohorts per cell. Mean over cohorts, with the 2.5 to 97.5 percentile range in brackets. Read `docs/biotype_replication/WORK_LOG.md` for what this does and does not show.


## TDBRAIN-like (resting only)

426 patients, 47 controls; circuits measured: D,S,A.

| metric | effect 0.5 SD | effect 0.8 SD | effect 1.2 SD |
| --- | --- | --- | --- |
| sens_dc_sc_ac_plus | 0.26 (0.15-0.39) | 0.45 (0.28-0.64) | 0.71 (0.56-0.86) |
| prec_dc_sc_ac_plus | 0.51 (0.35-0.64) | 0.65 (0.51-0.77) | 0.76 (0.63-0.86) |
| sens_ac_minus | 0.09 (0.02-0.21) | 0.15 (0.05-0.29) | 0.25 (0.12-0.43) |
| prec_ac_minus | 0.41 (0.15-0.65) | 0.55 (0.33-0.75) | 0.69 (0.53-0.84) |
| sens_nsa_pa_plus | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) |
| prec_nsa_pa_plus | n/a | n/a | n/a |
| sens_ca_plus | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) |
| prec_ca_plus | n/a | n/a | n/a |
| sens_ntcc_ca_minus | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) |
| prec_ntcc_ca_minus | n/a | n/a | n/a |
| control_fp | 0.09 (0.03-0.15) | 0.09 (0.03-0.15) | 0.09 (0.03-0.15) |
| unresolved | 0.86 (0.78-0.91) | 0.81 (0.72-0.87) | 0.74 (0.65-0.80) |
| assigned_among_identifiable_truth | 0.20 (0.12-0.29) | 0.31 (0.22-0.43) | 0.49 (0.38-0.60) |

## ICMR-like (resting only, no controls)

157 patients, 0 controls; circuits measured: D,S,A.

| metric | effect 0.5 SD | effect 0.8 SD | effect 1.2 SD |
| --- | --- | --- | --- |
| sens_dc_sc_ac_plus | 0.20 (0.08-0.35) | 0.32 (0.19-0.47) | 0.50 (0.35-0.65) |
| prec_dc_sc_ac_plus | 0.58 (0.26-0.87) | 0.76 (0.50-0.93) | 0.90 (0.74-1.00) |
| sens_ac_minus | 0.07 (0.00-0.15) | 0.10 (0.00-0.18) | 0.13 (0.03-0.24) |
| prec_ac_minus | 0.45 (0.00-1.00) | 0.61 (0.00-1.00) | 0.81 (0.29-1.00) |
| sens_nsa_pa_plus | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) |
| prec_nsa_pa_plus | n/a | n/a | n/a |
| sens_ca_plus | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) |
| prec_ca_plus | n/a | n/a | n/a |
| sens_ntcc_ca_minus | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) |
| prec_ntcc_ca_minus | n/a | n/a | n/a |
| control_fp | n/a | n/a | n/a |
| unresolved | 0.90 (0.85-0.93) | 0.88 (0.85-0.92) | 0.85 (0.82-0.89) |
| assigned_among_identifiable_truth | 0.15 (0.08-0.23) | 0.21 (0.13-0.28) | 0.32 (0.24-0.40) |

## MODMA-like (resting + 3 emotion blocks)

24 patients, 29 controls; circuits measured: D,S,A,NS,NT,P.

| metric | effect 0.5 SD | effect 0.8 SD | effect 1.2 SD |
| --- | --- | --- | --- |
| sens_dc_sc_ac_plus | 0.22 (0.00-0.63) | 0.43 (0.00-0.94) | 0.70 (0.22-1.00) |
| prec_dc_sc_ac_plus | 0.25 (0.00-1.00) | 0.39 (0.00-1.00) | 0.51 (0.15-1.00) |
| sens_ac_minus | 0.10 (0.00-0.50) | 0.16 (0.00-0.60) | 0.25 (0.00-0.74) |
| prec_ac_minus | 0.17 (0.00-0.91) | 0.27 (0.00-0.96) | 0.39 (0.00-1.00) |
| sens_nsa_pa_plus | 0.18 (0.00-0.50) | 0.29 (0.00-0.78) | 0.48 (0.00-1.00) |
| prec_nsa_pa_plus | 0.33 (0.00-1.00) | 0.44 (0.00-1.00) | 0.58 (0.00-1.00) |
| sens_ca_plus | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) |
| prec_ca_plus | n/a | n/a | n/a |
| sens_ntcc_ca_minus | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) |
| prec_ntcc_ca_minus | n/a | n/a | n/a |
| control_fp | 0.15 (0.03-0.28) | 0.15 (0.03-0.28) | 0.15 (0.03-0.28) |
| unresolved | 0.79 (0.56-0.94) | 0.72 (0.52-0.90) | 0.63 (0.44-0.83) |
| assigned_among_identifiable_truth | 0.25 (0.00-0.54) | 0.36 (0.09-0.67) | 0.52 (0.24-0.82) |
