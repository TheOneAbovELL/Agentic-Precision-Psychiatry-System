# Biotype protocol (human-readable copy of `configs/biotype_protocol.yaml`)

Protocol version **1.0.0**, content hash `04e5457a27475ae9`, frozen 2026-12-18. The YAML file is the source of truth; this page
explains it. If the two ever disagree, the YAML wins, and `tests/test_circuits.py` checks the YAML against the paper's structure.

## 1. What is being replicated

Tozzi et al. (Nature Medicine 2024, doi 10.1038/s41591-024-03057-9) measured **41 brain-circuit features** (from 29 regions in 6 circuits)
in 801 patients with depression or anxiety, z-scored each against 137 healthy controls, clustered patients by profile correlation
(average linkage, 1 minus Pearson r) into **six biotypes**, and related the biotypes to symptoms, task performance and treatment
response. A biotype's name lists its circuits whose cluster mean differed from the healthy norm by at least 0.5 sd.

We replicate the **approach** with EEG. We do not re-derive the biotypes (no new clustering): their definitions are taken from the paper.

**What cannot be claimed.** The fMRI validation (symptom, behaviour and treatment-response differences) does not transfer to a
different measurement. Our result is an EEG adaptation with the evidence levels below, not validated EEG biotypes.

## 2. The 41 fMRI measures and what EEG can do with them

Measure names are those in the authors' public analysis script (read for structure only; the repository has no licence, so no code
was copied). The full per-measure table of regions is in the paper's Supplementary Table 18, which was not accessed.

| Circuit | Meaning | fMRI measures | n | fMRI regions | In this project |
| --- | --- | --- | --- | --- | --- |
| D | default_mode | D2D1, D1D3, D1D4, D2D4, D3D4 | 5 | angular gyrus L/R, posterior cingulate, anterior medial prefrontal | EEG analogue (resting) |
| S | salience | S1S3, S2S4, S1S2 | 3 | anterior insula L/R, amygdala L/R | EEG analogue (resting) |
| A | attention | A2A1, A3A1, A4A2, A5A3, A4A6, A5A7 | 6 | lateral prefrontal L/R, medial superior prefrontal, anterior inferior parietal L/R, precuneus L/R | EEG analogue (resting) |
| NS | negative_affect_sad | NS1, NS2, NS3, NS4, NS5, NS2NS1, NS3NS1, NS4NS1, NS5NS1 | 9 | amygdala L/R, anterior insula L/R, perigenual anterior cingulate | EEG proxy (MODMA task) |
| NT | negative_affect_threat_conscious | NT1, NT2, NT3, NT2NT1, NT3NT1 | 5 | dorsal anterior cingulate, amygdala L/R | EEG proxy (MODMA task) |
| NTN | negative_affect_threat_nonconscious | NTN1, NTN2, NTN3, NTN2NTN1, NTN3NTN1 | 5 | subgenual anterior cingulate, amygdala L/R | not measurable |
| P | positive_affect | P1, P2, P3 | 3 | ventral medial prefrontal, ventral striatum L/R | EEG proxy (MODMA task) |
| C | cognitive_control | C1, C2, C3, C1C2, C3C2 | 5 | dorsolateral prefrontal L/R, dorsal anterior cingulate | not measurable |

Why some circuits are not measurable:

- **NTN** (negative_affect_threat_nonconscious): needs a backward-masked (non-conscious) face task and subcortical / subgenual sources; no available dataset has it
- **C** (cognitive_control): defined by Go/NoGo (NoGo vs Go) activation; no available dataset has Go/NoGo EEG. TDBRAIN has only behaviour of an oddball and a 1-back task.

## 3. Deliberate deviations (stated, not hidden)

- **D** (default_mode): angular gyrus is mapped to inferiorparietal and amPFC to superiorfrontal (atlas granularity); the paper uses 5 of the 6 pairs, which one is left out is not stated, so all 6 are used
- **S** (salience): the amygdala is subcortical and is not in a cortical surface atlas; dorsal anterior cingulate, the standard salience-network hub, replaces it. Only the insula-insula pair has a direct fMRI counterpart.
- **A** (attention): anterior inferior parietal lobule is mapped to supramarginal; lateral prefrontal to rostral + caudal middle frontal
- **NS** (negative_affect_sad): the MODMA dot-probe cue shows an emotional and a neutral face together for 500 ms, an attention-bias design, not passive viewing; amygdala not measurable
- **NT** (negative_affect_threat_conscious): amygdala not measurable; insula-dACC connectivity is used instead of amygdala-dACC; fear faces stand for threat
- **P** (positive_affect): ventral striatum is subcortical and not measurable; only the vmPFC part remains

Cortical regions come from the project's eLORETA operator on the fsaverage template (68 Desikan-Killiany regions). It is an estimate:
a template head, 26 to 128 electrodes, neighbouring regions share signal, subcortical structures are absent.

## 4. The six biotypes and what each needs

| Biotype | n in paper | Defining circuits (+ higher, - lower than controls) | Evidence level in EEG |
| --- | --- | --- | --- |
| DC+SC+AC+ | 169 | D+, S+, A+ | analogue |
| AC- | 161 | A- | analogue |
| NSA+PA+ | 154 | NS+, P+ | proxy |
| CA+ | 258 | C+ | unmeasurable |
| NTCC-CA- | 15 | NT-, C- | unmeasurable |
| DXSXAXNXPXCX | 44 | none (all circuits normal) | unmeasurable |

Evidence levels: **analogue** = same construct, different modality; **proxy** = different task design or fewer regions; **exploratory** =
an unvalidated assumption of this project; **unmeasurable** = needs data no available dataset has. A biotype's level is the weakest among its
defining circuits.

What each dataset can identify, from the dataset papers (verified again at intake):

| Dataset | Circuits it can supply | Biotypes fully identifiable |
| --- | --- | --- |
| MODMA | D, S, A, NS, NT, P | DC+SC+AC+, AC-, NSA+PA+ |
| TDBRAIN | D, S, A | DC+SC+AC+, AC- |
| ICMR | D, S, A | DC+SC+AC+, AC- |

## 5. Circuit scores

- **Resting circuits (D, S, A):** connectivity between the circuit's nodes in the theta, alpha and beta bands, from cortical region time
  courses, pooled over all clean epochs of the recording. Primary condition: eyes closed. Measure: weighted phase-lag index (wPLI) or
  orthogonalised amplitude-envelope correlation; the choice follows a pre-specified reliability rule (gate G1), default wPLI.
- **Task circuits (NS, NT, P), MODMA only:** cue-locked responses in the sad, fear and happy blocks of the dot-probe, each block minus the
  mean of the other two. NS and P are cue-locked source power changes (300-700 ms versus baseline); NT is cue-locked theta wPLI between
  dorsal anterior cingulate and insula. The dot-probe cue shows an emotional and a neutral face together (an attention-bias design), unlike
  the fMRI passive-viewing task, so these are proxies.
- **Standardisation:** each score is z-scored against the healthy controls of its own site (at least 20); a site without
  enough controls (ICMR has none) is standardised on all its participants and flagged, so those z-scores are positions among that site's
  people, not distances from a healthy norm. Between-site differences are reduced with ComBat (empirical Bayes), as in the paper.
- **Circuit score:** the mean over the circuit's pairs and the primary bands of the z-scored values.

## 6. Assignment

For each person: a probability for every biotype from a Gaussian class model over the **measured** circuits (a defining deviation of
0.75 sd, unit noise, the paper's proportions as prior; unmeasured circuits are left out). A hard label is given only when the
top biotype has probability of at least 0.5 **and** all its defining circuits were measured. Otherwise the person is
reported as *unresolved* with the biotypes still plausible. The no-dysfunction biotype is assessed over all circuits except NTN.

Why not simply assign everyone to the nearest biotype, as the paper does? In simulation that forced rule labelled **94%** of healthy
controls as having a biotype, because with a 0.5 sd cutoff most people have at least one score beyond it by chance (see `WORK_LOG.md`).

Modes: **primary** uses only analogue and proxy circuits. **proxy_extended** adds an exploratory frontal-midline-theta score for cognitive
control; its results are always labelled exploratory.

## 7. Gates (fixed before results)

| Gate | Test | Pass |
| --- | --- | --- |
| G0 software | planted effects recovered, assignment logic, harmonisation (simulated data) | all tests pass |
| G1 reliability | ICC(2,1) of each circuit score, eyes open vs eyes closed and split-half (TDBRAIN) | 0.5 or more |
| G2 descriptive | patient vs control effect sizes with bootstrap intervals | reported, not a gate (biotypes are selected on these scores) |
| G3 stability | adjusted Rand index of assignments under resampling of the control reference | 0.6 or more |
| G4 cross-dataset | rules applied unchanged to a second dataset; same sign of members' mean circuit z | at least 2/3 of defining circuits |
| G5 clinical | biotype vs symptom scores, Mann-Whitney r, Benjamini-Hochberg FDR | q below 0.05 (exploratory) |
| G6 ICMR | one run after the freeze; distribution and profiles; no accuracy claim (no labels) | reported |

A biotype's result is labelled **Supported**, **Partly supported**, **Framework only** or **Failed**. A failed gate is reported; it does not
trigger a change of rules.

## 8. Dataset-specific choices made before seeing data

- TDBRAIN: eyes-closed recordings (about 2 min), minimum clean epochs lowered from 40 to 30 (a 2-minute recording has 60 epochs), at most
  3 interpolated channels (11.5% of 26, matching the protocol's 12.5%), eye channels derived as bipolar pairs.
- MODMA: 128 channels, at most 16 interpolated channels (12.5%), ICA on the 40 leading components (rank-127 ICA on 5 minutes is unstable),
  positions from MNE's GSN-HydroCel-129 template, recorded against Cz.
- ICMR: the existing profile; used only for code checks until the final single run (G6).
