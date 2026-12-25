# Plan: all six biotypes on real data

Written 2026-12-25. Scope decided by the project owner: the goal is all six biotypes. A three-biotype result is a step on
the way, not the finished project.

The locked protocol (1.0.0, `configs/biotype_protocol.yaml`) stays in force. Every change named here needs a dated amendment,
written **before** any score from the new data is looked at.

## 1. What each biotype needs

| Biotype | Defining circuits | Recording needed | Real data today |
| --- | --- | --- | --- |
| DC+SC+AC+ | D+, S+, A+ | Resting EEG | TDBRAIN, Cavanagh |
| AC- | A- | Resting EEG | TDBRAIN, Cavanagh |
| NSA+PA+ | NS+, P+ | Conscious emotional faces | None (MODMA requested or to be requested; approximation only) |
| CA+ | C+ | Go/NoGo | None |
| NTCC-CA- | NT-, C- | Threat faces and Go/NoGo | None |
| DXSXAXNXPXCX | all normal | All of the above | None |

Masked (non-conscious) faces are not needed: that circuit defines none of the six biotypes.

So a complete record for one person is **resting EEG + emotional-face viewing (sad, happy, fear) + Go/NoGo + diagnosis and
symptom scales**, with healthy controls recorded the same way (the protocol needs at least 20 per site).

The assignment rules already cover all six biotypes. What is missing is the data and the code that measures the task circuits.

## 2. Getting the data (everything else waits on this)

Run both routes; use whichever arrives.

### Route A: iSPOT-D

The protocol paper ([doi 10.1186/1745-6215-12-4](https://doi.org/10.1186/1745-6215-12-4)) records, at 26 scalp sites, resting EEG,
Go/NoGo, conscious and masked emotional faces and other tasks, and planned 2016 depression patients and 672 healthy controls.

- No public download was found. The sponsor is Brain Resource. Brainclinics (provider of TDBRAIN) was one of the sites.
- Unknown: whether it will be shared, on what terms, at what cost, how long it takes, and how many recordings are usable.
- Action (owner): send the request in the appendix.

### Route B: record our own

Needs a supervisor, a hospital or clinical partner, ethics approval, consenting patients and healthy controls.

| Block | Design | About |
| --- | --- | --- |
| Rest | eyes closed (primary) and eyes open (for reliability) | 4 min |
| Emotional faces | 288 faces (fear, anger, disgust, sad, happy, neutral), 500 ms each, 767 ms between, viewing only | 6 min |
| Go/NoGo | 168 stimuli, 200 ms each, 2 s between; press for Go, hold back for NoGo | 6 min |

The two task designs are those listed in the iSPOT-D protocol (its Table 7). The recording must carry an event marker for every
stimulus and response. Collect diagnosis, age, sex, and HAM-A / MADRS as in the study protocol.

**How many people** (from `six_biotype_study.md`, simulation, rule 1.2.0, effect 1.2 SD): plan for about **400 patients and
100 healthy controls**. That usually gives 10 or more correctly assigned people for DC+SC+AC+, AC-, NSA+PA+ and CA+. With
200 + 60, only DC+SC+AC+ is dependable (98% of simulated studies), NSA+PA+ and CA+ are likely (83% and 71%) and AC- is not
(41%). With a weaker effect (0.8 SD) even 400 + 100 is short for AC-. NTCC-CA- and "no dysfunction" stay untestable. A
minor-project recording is unlikely to reach this, so route A matters more.

## 3. What continues now

These are the resting half of the six-biotype plan, not a replacement for it.

1. TDBRAIN scoring and gate G1: done on 2026-12-25. Attention passes both reliability checks; default mode and salience each
   miss one narrowly. Groups need the participants file.
2. Cavanagh download and run (running).
3. TDBRAIN participants file from the [Brainclinics page](https://brainclinics.com/resources/tdbrain-dataset/introduction) (owner).
4. MODMA access request (owner).

## 4. Software to build before task data arrives

None of this needs patient data.

| Item | State on 2026-12-25 |
| --- | --- |
| Amendments 1.1 and 1.2 (`AMENDMENT_tasks.md`, `configs/biotype_protocol_1.2.yaml`) | done |
| Event markers and Go/NoGo and face scores (`circuits/task_circuits.py`) | done, tested on synthetic recordings |
| All six circuits on simulated data | done; the problem it found is fixed by the 1.2.0 rule, see below |
| Sample-size study (`scripts/biotype_six_study.py`, `six_biotype_study.md`) | done |
| A one-command run from task recordings to assignments | not built; needs the real file layout |
| Task-presentation program with event markers (route B) | not built |
| Application: six-biotype results | not built |

### Decided on 2026-12-25: the assignment rule

The 1.0.0 rule gave a biotype to about 36% of healthy people and could never assign "no dysfunction". Protocol 1.2.0 replaces
it, before any task data: a biotype needs its defining circuits beyond the healthy 98th percentile; otherwise, with every
circuit measured, the result is "no dysfunction detected". Four rules were compared
([rule_choice.md](rule_choice.md)). Effect 1.2 SD, uncorrelated circuits:

| | 1.0.0 rule | 1.2.0 rule |
| --- | --- | --- |
| healthy people given a biotype | 36% | 10% |
| "no dysfunction" | never | reported, but not evidence of the sixth biotype |
| patients found, DC+SC+AC+ | 72% | 52% |
| patients found, NTCC-CA- | almost none | about 33%, label right about 1 in 4 |

The price is sensitivity: fewer patients of the common biotypes are found, and if circuits are correlated DC+SC+AC+ drops
to about a third. The guide can still ask for another rule while no task data has been seen.

## 5. Proper validation

The gates fixed on 2026-12-18 apply to all six: G1 reliability (split-half for task circuits), G2 patients against controls,
G3 stability, G4 second dataset, G5 link with symptoms, G6 one final ICMR run.

- G4 needs **two** datasets with the same circuits. For biotypes 3 to 6 that means both routes (or one route plus MODMA for
  biotype 3). With only one, those biotypes can be reported as partly supported at most.
- ICMR has resting EEG only, so G6 covers biotypes 1 and 2 unless task recordings are added there.
- Even with all tasks, amygdala and striatum are out of reach of scalp EEG. The result is an EEG adaptation of the fMRI study, not
  the same measurement.
- A stand-in (for example resting frontal theta for cognitive control) is never reported as a biotype 4 or 5 result, and
  synthetic results are never reported as patient results.

## 6. Order

| Order | Owner does | Project work |
| --- | --- | --- |
| Now | participants file, MODMA request, iSPOT-D request, ask the guide about route B | finish TDBRAIN and Cavanagh |
| Next | ethics application and clinical partner (route B) | task-presentation program, one-command task run |
| When task data arrives | sign data terms | intake check, cleaning, scoring, gates G1 to G5 |
| Last | review | freeze, ICMR once, application, thesis, slides |

## Appendix: access request (draft, not sent)

> Subject: Access request for iSPOT-D EEG recordings for an academic study
>
> Dear Brainclinics team,
>
> I am [name], a student at [college], supervised by [guide]. My project is an EEG adaptation of the six depression and anxiety
> brain-circuit biotypes of Tozzi et al. (Nature Medicine, 2024). I am already working with TDBRAIN for the resting-state part.
>
> Three of the biotypes depend on task recordings. I understand from the iSPOT-D protocol (Trials, 2011) that resting EEG,
> Go/NoGo and emotional-face recordings were collected from patients and healthy controls, and that Brainclinics was a study
> site.
>
> Could you tell me whether de-identified recordings, with diagnosis and symptom scores, can be shared for academic research,
> on what terms and at what cost, or whom I should contact?
>
> Thank you,
> [name, college email]
