# Panel demo script

A 12-minute walk-through for the project panel, followed by likely questions with short, honest answers. Every
number mentioned comes from [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md), which names the run it came from.

## Architecture

```mermaid
flowchart LR
  subgraph In[Entry points]
    U[Web UI upload] & S[File on the server] & W[Watch folder] & N[n8n webhook*]
  end
  In --> API[FastAPI run API<br/>async runs, stages, cancel,<br/>audit trail, privacy]
  API --> V[Validate<br/>montage YAML = channel count]
  V --> P[Preprocess<br/>0.5-45 Hz, notch, bad channels,<br/>average ref, ICA, 2 s epochs]
  P --> F[Features<br/>spectral, wPLI connectivity,<br/>nonlinear, graph]
  F --> M[Multi-branch model<br/>1D-CNN + GCN + Transformer<br/>-> fusion -> subject probabilities]
  M --> A[Recommendation step<br/>copy record, biomarker z-scores,<br/>validated rationale]
  KB[(Knowledge base<br/>DRAFT, Tozzi 2024)] -. record copied before any LLM .-> A
  A --> R[Clinician report A4<br/>banners, findings, sources,<br/>QC, limitations, disclaimer]
  R --> UI[UI screens + audit]
  B[(Results bundle)] --> UI
```

\* The n8n workflow is generated and validated but has not run in n8n on the development machine (D-025); the
watch-folder runner performs the same chain.

Rendered: ![architecture](figures/architecture.png) (`python scripts/make_architecture_figure.py`).

## Before the panel (10 minutes, once)

```bash
python start.py --check                 # shows the run, checkpoint, profile and URL it will use
python start.py --watch                 # starts the API, the UI and the watch folder (data/watched)
```

Keep `data/raw/synthetic_protocol32/` available (regenerate with
`python scripts/build_cohort.py --profile synthetic_protocol32 --cohort synthetic_protocol32`).

## The walk-through

| Minute | Screen / action | What to say |
|---|---|---|
| 0-1 | **About** | The question is feasibility: can the whole chain be built, evaluated and operated? It is decision support for clinician review, never a diagnosis. Everything shown today uses synthetic recordings. |
| 1-2 | Architecture figure | Evidence (knowledge base) is kept apart from prediction (model) and from wording (agent). The treatment text is copied from the record before any language model runs; a model may only write the rationale, and a rationale naming a drug or therapy is rejected. |
| 2-3 | **Pipeline** | These are the parameters the server is running with, read from the configuration: the AIIMS protocol's 2 s epochs, ±100 µV rejection, ≥ 40 clean epochs, average reference, ICA; 0.5-45 Hz instead of 1-40 Hz is decision D-017 ([PROTOCOL_ALIGNMENT.md](PROTOCOL_ALIGNMENT.md)). |
| 3-5 | **Run** → server file `data/raw/synthetic_protocol32/sub-025.edf`, operator `panel-demo` | Watch the stages advance: load model, preprocess, features, classify, recommendation, report. About 10 seconds per 100 s recording on this laptop; a 10-minute 1000 Hz recording takes about 78 s. |
| 5-7 | **Result** | The loud banners come from the server: SYNTHETIC DATA and DRAFT KNOWLEDGE BASE. Model confidence is the classifier's probability, not clinical certainty. The findings table compares the subject with a named reference group; rows marked "assumption" are hypotheses of this project. The record's fields are copied, with their source statement and page. |
| 7-8 | Report → open in a new tab → print preview | A4 layout, run id and version on every page, limitations and disclaimer in the document itself. |
| 8-9 | Drop `sub-012.edf` and a corrupt file into `data/watched` | The automation path: one summary and one report for the good file, an error record with the reason for the corrupt one; nothing is retried that cannot succeed. |
| 9-11 | **Experiments** | The pre-registered held-out test (fusion and three baselines only), CIs, shuffled-label controls at chance (no leakage sign), paired tests that say "not shown" rather than "equal", ablations. Then say plainly: a perfect score on 12 synthetic subjects reflects how separable the generator made the classes; the interval's lower bound is the informative number. |
| 11-12 | **Benchmark**, **Audit**, **About → Future plans** | Automated timing and repeat consistency are measured; the manual side ran only with simulated raters, and the screen says so. The audit trail records who ran what with which model and knowledge base. Future plans: a kappa study with AIIMS Patna psychiatrists, explanation agent, RAG, feedback agent — not built here. |

## Questions the panel may ask

**Do the results mean the system works?**
They mean the software and the evaluation work. The data are generated from this project's assumptions, so
high scores are expected and say nothing about patients. The shuffled-label controls and the pre-registered
test policy are the parts that would carry over to real data.

**Why should EEG recover fMRI-defined biotypes at all?**
It may not. Three of the six biotypes are defined by task-evoked circuits that resting EEG does not measure, and
the source itself found task-free scores alone did not beat a null model. The system flags task-dependent
predictions; testing the EEG adaptation is the purpose of the real-data study.

**Where do the treatment suggestions come from?**
Only from the knowledge-base record of the predicted biotype, which contains the source's reported findings with
page numbers (I-CARE P = 0.037 and P = 0.002, venlafaxine P = 0.034) and otherwise
`[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]`. The model never chooses a treatment; the record is copied before
any language model is called, and the status is DRAFT until a psychiatrist signs it off.

**What stops the language model from recommending a drug?**
The rationale is checked against a list of treatment words (drug names, classes, therapies, neuromodulation);
a rationale that names one is discarded and the deterministic template is used. By default no language model is
used at all (offline template).

**How do you prevent data leakage with so few subjects?**
Subject-level splits only, scalers fitted on training subjects only, a held-out test evaluated once for
pre-registered models, and label-shuffle controls on 10 seeds (logistic regression) and 3 seeds (fusion) that
stay at chance.

**Why is calibration worse after temperature scaling?**
With 12 test subjects the calibration error is itself very noisy. The temperature is fitted on pooled
out-of-fold predictions; the bundle reports raw and calibrated values side by side instead of choosing.

**Did n8n run?**
Not on this machine: n8n 2.42.7 requires Node.js 24 and the machine has Node 22. The workflow is generated from
code, validated, and its expressions are tested in Node; the watch-folder runner performs the same chain and is
tested against a live server. Installing Node 24 would let the workflow run unchanged.

**What happens to patient data?**
Uploads get random names and a checksum; the original name is never stored; subject ids are pseudonymous;
uploads and working files are deleted after the run; the audit trail keeps checksums and hashes, not data.
Accounts, encryption at rest and a retention period are still needed before real patient data.

**What would you do next?**
Real AIIMS recordings with ethics approval; labels by the protocol's clustering or clinician consensus;
normative controls; a psychiatrist-reviewed knowledge base; and the agreement study with Cohen's kappa
([LIMITATIONS_AND_FUTURE_WORK.md](LIMITATIONS_AND_FUTURE_WORK.md)).
