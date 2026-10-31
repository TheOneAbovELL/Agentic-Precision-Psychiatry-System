# Protocol alignment

How this build maps to the two sources it follows: the AIIMS Patna EEG protocol (`normal protocol.pdf`, kept
outside the repository) and Tozzi et al., *Nat Med* 2024;30:2076–2087 (doi:10.1038/s41591-024-03057-9). Every
row says whether the build **matches**, **deviates** (with the reason and the decision record), or **does not
cover** the item. The real-data profile is [`configs/profiles/protocol_32ch.yaml`](../configs/profiles/protocol_32ch.yaml);
the synthetic stand-in is [`configs/profiles/synthetic_protocol32.yaml`](../configs/profiles/synthetic_protocol32.yaml).

## Acquisition

| Protocol item | This build | Status |
|---|---|---|
| 32-channel cap, 10–20 placement | `std32_1010` montage, 32 channels; channel count comes only from the montage YAML (D-016). The exact AIIMS cap layout is not known yet, so the montage stays `ASSUMED` | matches in count; layout to confirm |
| Sampling rate 512 Hz (protocol) / 1000 Hz (problem statement) | read from every file, never assumed; resampled to 250 Hz. Benchmarked at both rates: 10-minute recordings take 54.3 s (512 Hz) and 77.5 s (1000 Hz) end to end ([benchmark](../reports/benchmark/SYNTHETIC_long_recording.md)) | matches |
| Recording band 0.1–100 Hz, 50 Hz notch | recording settings are the hospital's; the pipeline applies its own processing filter and a 50 Hz notch with harmonics | matches |
| Eyes-closed resting state, about 10 minutes | any duration ≥ 90 s is accepted (≥ 40 clean 2 s epochs need ≥ 80 s of usable signal); condition labels are carried if present | matches |
| Anonymised export | uploads are stored under random names with a checksum; pseudonymous subject ids (D-028); an anonymised-format fixture is tested ([REAL_DATA_READINESS.md](REAL_DATA_READINESS.md)) | matches |

## Processing

| Protocol item | This build | Status |
|---|---|---|
| Band-pass 1–40 Hz (Butterworth) | 0.5–45 Hz zero-phase FIR (D-017): keeps slow delta and the full gamma band the features use; 45 Hz keeps the edge off the 50 Hz notch. Switching to 1–40 Hz is a one-line profile change | deviates (D-017) |
| ICA artefact removal | Picard ICA fitted on a 1 Hz high-passed copy; components rejected by frontal EOG-proxy correlation and ICLabel classes; at most 4 removed; every decision logged | matches |
| Average reference after ICA | average reference applied **before** ICA (D-010); removing ICA components keeps average-referenced data average-referenced, so the result equals re-referencing afterwards | equivalent, different order (D-010) |
| 2 s epochs | yes (no overlap) | matches |
| Reject epochs beyond ±100 µV | peak-to-peak 200 µV | matches |
| Exclude recordings with < 40 clean epochs | `min_clean_epochs_per_subject: 40`; the QC record states the reason | matches |
| FFT resolution 0.5 Hz | Welch PSD with 2 s windows (0.5 Hz resolution) | matches |
| Bad-channel handling | robust statistics (flat, noisy, high-frequency noise, low neighbour correlation), spherical-spline interpolation, at most 4 channels | added (protocol silent) |

## Features and analysis

| Protocol item | This build | Status |
|---|---|---|
| Absolute / relative band power, ratios, asymmetry | spectral family (delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz) | matches |
| Connectivity | wPLI by default (robust to volume conduction); coherence and PLV compared in the ablation (D-023) | matches |
| sLORETA source localisation | **not covered**. Region nodes (D-022) are a scalp-level proxy for cortical nodes, not source estimates | not covered |
| ERN (error-related negativity) | **not covered**: needs a task recording; this build is resting-state only | not covered |
| Biotyping by hierarchical clustering (1 − r distance, Ward) with elbow / silhouette, MVN null and split-half validation | implemented as a label provider (`HierarchicalClusterLabels`, `evaluate_solutions`); used for real data once `train.label_provenance` is set (D-001); not used for the synthetic run, whose labels come from the generator | implemented, not yet applied |

## Biotypes (Tozzi 2024)

| Source item | This build | Status |
|---|---|---|
| Six biotypes: DC+SC+AC+ (n = 169), AC− (161), NSA+PA+ (154), CA+ (258), NTCC−CA− (15), DXSXAXNXPXCX (44) | the registry [`knowledge_base/biotypes.yaml`](../knowledge_base/biotypes.yaml) is the only list of class ids (D-018) | matches |
| Defined from fMRI circuit scores, task-free (D, S, A) and task-evoked (N, P, C) | each biotype records its circuits and a resting-EEG recoverability: plausible, partial, or task-dependent; the report flags task-dependent predictions | adapted, unvalidated |
| Task-free scores alone did not separate the biotypes better than a null model (p. 2082) | stated in the About screen, the report limitations and [LIMITATIONS_AND_FUTURE_WORK.md](LIMITATIONS_AND_FUTURE_WORK.md) | stated |
| Treatment findings: I-CARE better for DC+SC+AC+ (P = 0.037), worse for AC− (P = 0.002); venlafaxine better for CA+ (P = 0.034); no TMS data | the DRAFT knowledge base contains only these statements with page numbers; everything else is `[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]` (D-019) | matches, DRAFT |
| Comparison against healthy controls | z-scores against a named reference group of training subjects (D-020); a normative database is still needed | deviates (D-020) |

## What changes when the real data arrive

Only configuration: confirm the cap layout in the montage YAML, set `train.label_provenance` and the label
source, fit reference statistics on normative controls, and have a clinician review the knowledge base. The
steps are in [REAL_DATA_READINESS.md](REAL_DATA_READINESS.md).
