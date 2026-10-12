# SYNTHETIC – PLUMBING AND TIMING ONLY – benchmark on synthetic_std19

5 subjects × 3 repeats, single process, CPU, checkpoint `cnn+gcn+transformer_final_best.pt` from `experiments-synthetic_std19-20261012-085054-f532b4`.
These timings are for synthetic 60 s recordings and say nothing about clinical value.

## Automated pipeline time per recording (median over runs)

| stage | median (min, max) |
|---|---|
| load checkpoint | 0.01 s (min 0.01, max 0.03) |
| preprocess (filter, bad channels, ICA, epochs) | 3.02 s (min 2.70, max 4.35) |
| features | 0.31 s (min 0.30, max 7.17) |
| model inference | 0.01 s (min 0.01, max 0.02) |
| recommendation agent (offline template) | 0.00 s (min 0.00, max 0.01) |
| report rendering | 0.40 s (min 0.39, max 0.48) |
| **end to end** | **3.76 s (min 3.43, max 12.03)** |

## Manual workflow time (RQ4) — PLACEHOLDER, to be measured by the owner

| step | manual time | measured by | date |
|---|---|---|---|
| visual EEG review + artifact rejection | [NOT MEASURED] | | |
| qEEG feature computation in existing software | [NOT MEASURED] | | |
| subtype assignment | [NOT MEASURED] | | |
| report writing | [NOT MEASURED] | | |
| **total** | **[NOT MEASURED]** | | |

No manual time is invented here. RQ4 can only be answered once the owner records these with a clinician.

## Repeat-run consistency

- Same prediction on every repeat: **True**; same model confidence on every repeat: **True**.
- Agent (offline_template): 10 runs per subject → distinct outputs per subject: [1, 1, 1, 1, 1] (1 = fully consistent).

## Report completeness (fixed checklist over all reports)

| check | passed |
|---|---|
| subject id present | 15/15 |
| predicted subtype present | 15/15 |
| model confidence shown | 15/15 |
| confidence != certainty sentence | 15/15 |
| findings table | 15/15 |
| charts embedded | 15/15 |
| recommendation block | 15/15 |
| rationale present | 15/15 |
| references with status | 15/15 |
| QC summary | 15/15 |
| disclaimer | 15/15 |
| watermark when placeholder/synthetic | 15/15 |
| low-confidence banner matches flag | 15/15 |
| all required sections | 15/15 |

Model confidence is a property of the model, never clinical certainty.
