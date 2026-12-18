# EEG replication of the six fMRI biotypes: locked plan

Status (2026-12-18, later the same day): the pre-data work of this plan is built and tested; see `docs/biotype_replication/WORK_LOG.md`.
The binding rules are in `configs/biotype_protocol.yaml` (readable copy: `docs/biotype_replication/BIOTYPE_PROTOCOL.md`; decision D-046).
Where this older plan and the protocol differ, the protocol wins. Changes since the first draft:

- **Biotype 5 (NTCC-CA-)** is defined by reduced *conscious* threat connectivity plus reduced cognitive-control activation. The draft said it needed
  a non-conscious threat task; that was wrong. MODMA's fear block approximates the first part; the Go/NoGo part is still unmeasurable.
- **TDBRAIN's public release has no task EEG** (only behaviour of two tasks). MODMA's dot-probe has fear, sad and happy blocks.
- **Assignment** is probabilistic with an "unresolved" outcome, not a forced nearest-biotype rule (a forced rule labelled 94% of simulated controls).
- **Gate G2** is descriptive, not a pass/fail gate (biotypes are selected on the same scores).
- **ICMR** is never used to choose a method or threshold, only for the final single run.

## 1. Goal and the claim we can make

**Goal.** Reproduce the approach of Tozzi et al. (Nature Medicine 2024) with qEEG: measure brain-circuit scores, compare them with
healthy controls, and assign each person to one of the six biotypes. Train on MODMA and TDBRAIN; apply once, unchanged, to ICMR.

**Safe claim.** "An EEG adaptation of a published, fMRI-validated biotyping framework, with each biotype's evidence level reported."

**Claims we must not make.** "Clinically validated EEG biotypes." The fMRI validation does not transfer to a different measurement.
High accuracy on labels produced by our own rules is not validation either.

## 2. What the data can and cannot support (verified 2026-12-16)

| Dataset | Resting EEG | Task EEG | Clinical information | Access |
| --- | --- | --- | --- | --- |
| MODMA (Lanzhou) | 128 channels, 5 min eyes closed, 24 MDD + 29 controls | Dot-probe task with emotional faces | PHQ-9, GAD-7, BDI-II | Signed agreement, institutional email, approval takes days |
| TDBRAIN | 26 channels, 2 min eyes open + 2 min eyes closed; about 426 MDD sessions, 47 healthy | **None in the public data.** Only behaviour (reaction times, errors) of an oddball and a 1-back task | BDI, rTMS outcome, no anxiety scale | ORCID login + data use agreement; 30% of outcome labels withheld by the owners |
| ICMR | 31 channels, about 12 min, 157 usable | None (Stroop log is behaviour only, recorded on another day) | None | Already available |

## 3. Which biotypes can be measured

| Biotype | Defining circuit | EEG measure | Data | Evidence level we can reach |
| --- | --- | --- | --- | --- |
| 1 DC+SC+AC+ | High resting connectivity: default mode, salience, attention | Source-space connectivity of the three networks | All | Strong |
| 2 AC- | Low resting attention connectivity | Same | All | Strong |
| 3 NSA+PA+ | Strong response to sad and happy faces | Emotional-face ERP / time-frequency | MODMA | Moderate (24 patients) |
| 4 CA+ | High cognitive-control activation | Proxy: frontal midline theta at rest + TDBRAIN task behaviour | TDBRAIN | Weak (proxy) |
| 5 NTCC-CA- | Low threat connectivity and low control | Proxy only | MODMA + TDBRAIN | Weak (proxy) |
| 6 Intact | No circuit deviates | Follows from 1 to 5 | All | Partial |

Every report will print the evidence level next to the biotype. If Go/NoGo EEG from patients is found, biotypes 4 and 5 move up.

## 4. Phases, in order

### Phase 0. Lock the rules (before any result is seen)
- Write the EEG definition of every circuit score and every biotype rule.
- Write the pass/fail gates in section 5.
- Freeze this file. Later changes are logged with a reason; nothing is tuned on ICMR.

### Phase 1. Data and paper
- Request MODMA and TDBRAIN access (owner).
- Extract the exact list of measures and the biotype definitions from the paper's methods and supplement.
- Audit each dataset: file format, channel names, sampling rate, event markers, subject tables. Add one montage file per layout
  (the code is configuration-driven, so no code change for channel counts).
- Large downloads (TDBRAIN is about 15 GB) need the owner's permission at that moment.

### Phase 2. One processing recipe for all datasets
- Same cleaning steps as today (0.5-50 Hz, notch, bad channels, average reference, ICA, 2-second epochs).
- Harmonisation, because the three datasets use different caps and amplifiers: a common 68-region cortical space, relative power
  instead of absolute power, per-dataset standardisation, and a site-effect check.
- ICMR has no healthy controls. Its scores are standardised within ICMR and compared with the other datasets only as profiles.
  This limitation is stated wherever ICMR results appear.

### Phase 3. Circuit scores
- Network node sets from the Desikan-Killiany atlas for default mode, salience and attention.
- Two connectivity methods are computed (wPLI and orthogonalised amplitude correlation). The one used is chosen by the reliability gate,
  not by which gives a nicer result.
- MODMA task features from the emotional-face trials, relative to neutral.
- Each score is converted to a z-score against that dataset's healthy controls.

### Phase 4. Biotype assignment
- Primary method: rule-based assignment from the score profile, as the paper defines the biotypes. **No new clustering.**
- Secondary: the three-branch network is trained to reproduce the rule-based label from the signal and is compared with simple models.
  The earlier result (simple models won on real data) is expected to repeat; it will be reported either way.
- Circularity is disclosed: a model that learns our rules measures agreement with the rules, not clinical truth.

### Phase 5. Validation (all pre-specified)
Gates are in section 5. Results per biotype are labelled Supported, Partly supported or Framework only.

### Phase 6. Freeze and test on ICMR once
- Freeze the recipe, thresholds and model. Run ICMR a single time.
- Report the biotype distribution, profiles and resting-based consistency. No accuracy claim, because ICMR has no labels.

### Phase 7. Product and writing
- Application: six-biotype output with evidence badges, new profile, tests, graph update.
- Then, once the numbers are final: thesis chapters, presentation, one-page summary. Not before.

## 5. Gates (written before looking at results)

| Gate | Test | Pass |
| --- | --- | --- |
| G1 Reliability | Eyes-open vs eyes-closed and split-half agreement of each circuit score (TDBRAIN) | Intraclass correlation of 0.5 or more |
| G2 Direction | Patients vs controls differ in the direction the paper implies | Effect in the expected direction with its confidence interval reported |
| G3 Stability | Biotype assignment repeats under bootstrap resampling | Stated stability threshold met for that biotype |
| G4 Cross-dataset | Rules fitted on one dataset applied to the other (resting biotypes) | Profile pattern reproduced |
| G5 Clinical link | Biotype vs BDI, PHQ-9, GAD-7; exploratory rTMS response in TDBRAIN | Reported with correction for multiple tests |
| G6 ICMR | Single run after freeze | Reported as is |

A biotype that fails a gate is reported as failing. It does not trigger a rewrite of the rules.

## 6. Risks

| Risk | Effect | Response |
| --- | --- | --- |
| Access takes longer than expected | Delays Phases 2 to 6 | Phases 0 and part of 2 and 3 use ICMR meanwhile |
| MODMA is small (53 people) | Wide intervals for biotype 3 | State it; do not over-read |
| 128-channel net vs 26 and 31 channels | Site effects | Common cortical space and the site-effect check |
| No healthy controls in ICMR | No clean norm | Within-site standardisation, stated limitation |
| No anxiety scale in TDBRAIN | Anxiety link only in MODMA | State it |
| Real data do not support a biotype | Fewer than six supported | Report honestly; framework still delivered |
| Runtime and disk | TDBRAIN is large | Disk guard exists; recordings are short (2 min) |

## 7. What the owner provides
1. Access to MODMA and TDBRAIN, and permission for the large download.
2. The deadline.
3. Answer from the guide on Go/NoGo or Stroop EEG from patients.
4. Approval of this plan (scope: all six biotypes, each with its evidence level).
