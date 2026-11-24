# ICMR data set - integration results and honest limitations

All numbers below come from the run recorded in `experiments/bundle-ds_icmr-20261124-183206-e55523/`
(`RESULTS.md`, `bundle.json`) and from `data/processed/ds_icmr/subtypes/discovery.md`. Nothing here is estimated.

## 1. What was done to the data

| Step | Result |
|---|---|
| Source folder `ICMR/` | 297 EEG files (+ files in `task/`, excluded). Never modified, renamed, moved or deleted. |
| De-duplication (SHA-256) | 168 unique recordings. |
| Ownership rule (D-039) | Top-level file number is authoritative. Recordings filed under several ICMR numbers (e.g. ICMR28 / ICMR29) are **excluded**, not guessed. 163 participants kept. |
| Recording parameters | 31 channels, 1000 Hz, about 12 min, one channel layout. No diagnosis, subtype or HAM-A / MADRS labels exist. |
| Amplitude check (D-040) | Judged after a 0.5 Hz high-pass (files carry mV-level DC offsets). 160 valid, 3 rejected. |
| Preprocessing | 157 usable. 3 more rejected for too few clean epochs (ICMR147: 0, ICMR69: 0, ICMR167: 28; minimum 40). |
| Consistency | All 157: same montage, same channel hash, 1000 Hz in / 250 Hz out, average reference, one preprocessing configuration hash. No NaN or inf in any feature array. |
| Clean epochs | 147 of 157 reached the 150-epoch cap (D-038); lowest 56. |
| ICA | Cap raised to 8 components (D-041). 8 of 157 recordings (5 %) still hit the cap (86 % hit the old cap of 4). Eye artefacts use a frontal-channel proxy for every recording (no EOG recorded). |
| Features | 68 cortical regions: 1565 features per subject (spectral, wPLI connectivity, nonlinear). |

## 2. Subtype discovery (exploratory, D-039)

The data set has no labels, so six-class labels were **not** invented. Subtypes were found by clustering the EEG features
of 118 development subjects (39 held out first).

| k | silhouette | null mean | p vs null | split-half r |
|---|---|---|---|---|
| 2 | 0.195 | 0.190 | 0.414 | 0.70 |
| 3 | 0.151 | 0.141 | 0.284 | 0.56 |
| 4 | 0.124 | 0.121 | 0.420 | 0.49 |
| 5 | 0.128 | 0.111 | 0.149 | 0.47 |
| 6 | 0.139 | 0.105 | 0.024 | 0.47 |

(Reproducible method: exact seeded null draws, split-half averaged over 50 splits.)

**No k passed the validity rule (p <= 0.05 and split-half r >= 0.5). The cluster structure is NOT validated.** k = 6 is
better than the null (p = 0.024) but its groups are not reproducible across random halves (r = 0.47); k = 2 is reproducible (r = 0.70) but not better than chance (p = 0.41).
k = 2 (72 / 85 subjects) was used only so the pipeline can run end to end; every subtype is labelled unconfirmed in
the UI, the report and the knowledge base. The groups differ mainly in Higuchi fractal dimension across regions; that
feature is also sensitive to noise level, so it should not be read as a physiological subtype.

## 3. Model evaluation (subject-level splits, 3-fold CV on 118 development subjects, 39 held-out test subjects)

| Model | CV macro-F1 | Held-out test macro-F1 |
|---|---|---|
| logistic regression | 0.940 | 0.923 |
| random forest | 0.947 | 0.872 |
| gradient boosting | 0.885 | 0.846 |
| CNN branch | 0.778 | - |
| GCN branch | 0.817 | - |
| Transformer branch | 0.752 | - |
| **CNN + GCN + Transformer (fusion)** | 0.770 | **0.654 [0.48, 0.81]** |

* Shuffled-label controls sit at chance (logistic regression 0.494 over 10 seeds; fusion 0.463 over 3 seeds): no leakage detected.
* The deep fusion model does **not** beat the simple baselines here, and the paired test against random forest on the
  held-out set favours the baseline (delta macro-F1 -0.22, bootstrap p = 0.02).
* **Circularity (D-001):** the labels are functions of the same features the models see. A high score therefore
  measures how well a model re-learns the clustering. It is not evidence that the subtypes are clinically real.

## 4. Independent behavioural check (exploratory, uncorrected)

Stroop measures were linked for 101 of the 157 modelled participants. Kruskal-Wallis across the two data-derived groups:

| Measure | p |
|---|---|
| accuracy | 0.097 |
| congruent reaction time | 0.0002 |
| incongruent reaction time | 0.0011 |
| interference | 0.41 |

The two groups differ in overall reaction time but not in interference. The E-Prime logs are **not time-locked** to the
EEG, so this is a descriptive observation (for example, overall slowness or arousal could drive both), not validation.

## 5. Differences from the collaborator's `qeeg_all.py`

| Aspect | `qeeg_all.py` | This project |
|---|---|---|
| Low-pass | 35 Hz | band-pass 0.5-50 Hz + 50 Hz notch (corrected problem statement) |
| Analysis window | first 2 min + last 1 min | first 150 clean 2 s epochs (5 min) |
| ICA | infomax | Picard + ICLabel, per-class thresholds |
| Spatial units | 9 ROI leads | 68 cortical regions (template eLORETA) |
| Pairing | EEG<n>.edf / Task<n>.txt | content-hash de-duplication and a conservative ownership rule |

## 6. Limitations to state in any presentation

1. No clinical labels: subtypes are data-derived and unvalidated; not diagnoses.
2. Reference electrode Cz is absent: average reference over 31 channels.
3. Cortical regions come from a template head, not individual MRI.
4. Eye artefacts rely on a frontal proxy; ICA capped at 8 components.
5. Stroop logs are not time-locked; the check is exploratory.
6. The knowledge base is DRAFT: there is no treatment evidence for data-derived subtypes, all treatment fields are
   `[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]`, and every output is watermarked.
7. Statements such as "4 of 4 expectations hold" in a recommendation are true by construction here (the expectations
   come from the same clusters); they are not independent confirmation.
8. Everything was run on a laptop CPU (6 cores, 16 GB): about 65 minutes for the full model comparison, about 1 minute
   per recording at inference.

**Implemented and tested:** pipeline, onboarding, discovery, training, serving, UI, report.
**Scientifically validated:** nothing clinical. Software correctness is tested; subtype validity is not established.
