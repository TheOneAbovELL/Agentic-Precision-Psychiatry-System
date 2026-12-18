# Decision log (append-only)

Each entry: date, decision, options considered, reason, who decided, status.
Statuses: **OPEN** (needs owner), **ASSUMED** (engineering default by the agent, reversible), **DECIDED**.
Never edit a closed entry; add a new entry that supersedes it.

---

## D-001 — Where the six subtype labels come from — **OPEN** (owner + guide)
*2026-10-12, raised by agent*

**Why it matters.** This is the single biggest scientific risk in the project. No public EEG
dataset we found ships six-subtype labels (see D-002), so labels must be *produced* somehow, and
the choice decides what RQ1 actually measures.

| Option | What it means | Main risk |
|---|---|---|
| A. Clinician-assigned | A clinician labels each subject with a subtype | Not available for any public dataset; would need the guide's clinical partners. Most valid, least feasible. |
| B. Rule-based | Apply the authoritative source's qEEG thresholds to each subject | **Circularity:** labels are a deterministic function of qEEG features, and the model is trained on the same features. High accuracy then shows "the network can learn the rule", not that subtypes exist. Also needs explicit numeric thresholds and a normative reference (z-scores vs. what?). |
| C. Clustering | Cluster training subjects into k=6, then map clusters to profiles | Data may not support 6 clusters; mapping clusters to named profiles is subjective; cluster model must be fitted on training subjects only. |

**Recommendation: B as the primary label, with C as a validity check, and the circularity stated
openly in the write-up.** Concretely: thresholds are fixed constants from the source (no learned
parameters, so no fold leakage); RQ1 is phrased as "can the hybrid model recover rule-defined
qEEG subtypes from (partly) raw signal better than baselines"; and a clustering analysis on
training subjects reports whether the data naturally separates into anything like six groups.
If the source gives only qualitative descriptions (e.g. "elevated frontal theta") without
thresholds, B is not possible and we must discuss A or C with the guide.

**Needed from owner:** choice of A/B/C; if B, the numeric thresholds and the reference they are
measured against.

---

## D-002 — Which dataset — **OPEN** (owner)
*2026-10-12, raised by agent. Facts below verified from primary sources by web research on
2026-10-12; no data downloaded yet. Every fact will be re-checked against the actual files in Phase 1.*

| | Mumtaz (figshare) | TDBRAIN | MODMA | Cavanagh ds003478 | LEMON |
|---|---|---|---|---|---|
| Channels | **19**, 10-20, linked-ear ref | 26 (10-10) + EOG/ECG/EMG; all 19 10-20 sites present | 128 HydroCel (E-numbered) / 3-ch | 64 (10-10), has 19 10-20 sites | 61 (10-10) |
| Sampling rate | 256 Hz | 500 Hz | 250 Hz | 500 Hz | 2500 Hz raw |
| Subjects | 34 MDD / 30 HC | 1,274 people, 1,346 sessions: MDD 426, ADHD 271, SMC 119, OCD 75, HC 47, UNKNOWN 255 | 24 MDD / 29 HC (128-ch) | 122 students (46 BDI≥13, 74 BDI<7) | ~203–217 healthy |
| Resting conditions | EC 5 min, EO 5 min (+P300) | EO 2 min, EC 2 min (+tasks) | EC 5 min | alternating 1-min EO/EC, 2×~8 min | 8×1 min EC, 8×1 min EO |
| Format | EDF | BIDS BrainVision + CSV | .mff/.mat/EDF | BIDS EEGLAB .set | BrainVision / EEGLAB |
| Access | CC BY 4.0, open | ORCID login + Data Use Agreement | Signed EULA | CC0, open | Data-use terms |
| Clinical info | none released | diagnosis/indication, BDI pre/post | MINI diagnosis, PHQ-9 | BDI, STAI, partial SCID/HAM-D | SCID, HAM-D, STAI |

Sources: Mumtaz et al. 2017 PLoS ONE doi:10.1371/journal.pone.0171409, data doi:10.6084/m9.figshare.4244171;
van Dijk et al. 2022 Sci Data doi:10.1038/s41597-022-01409-z;
Cai et al. 2022 Sci Data doi:10.1038/s41597-022-01211-x;
OpenNeuro doi:10.18112/openneuro.ds003478.v1.1.0, Cavanagh et al. 2019 doi:10.1162/cpsy_a_00024;
Babayan et al. 2019 Sci Data doi:10.1038/sdata.2018.308.

Known data hazards (relevant to leakage rules):
- **Mumtaz:** HC and MDD both use IDs S1–S30 → key subjects on group+ID; `H S15 EO.edf` appears
  twice, byte-identical; some filenames have double spaces; some files noticeably shorter;
  12 files lack an MD5 on figshare.
- **TDBRAIN:** ~30% of MDD/ADHD/OCD labels withheld (`sub-19…`, "REPLICATION"); 69 people have
  2–3 sessions → split by participant, not session; multiple indications per person; "UNKNOWN" ≠ healthy;
  anxiety only as small samples.
- **Cavanagh:** EOG channels possibly mislabeled; some channels pre-interpolated; one invalid participant.

**Sample-size reality check.** Six classes need enough subjects *per class* for subject-level
CV. Mumtaz's 34 MDD subjects would give ~6 per subtype, which supports no meaningful
classification claim. TDBRAIN's ~300 labelled MDD participants is the only option here at a
usable scale. No dataset covers anxiety well.

**Recommendation:**
1. **Primary: TDBRAIN**, resting-state EC (and EO), restricted to the 19 10-20 channels, MDD +
   healthy (+ possibly other indications as a later extension). The owner must register (ORCID)
   and accept the DUA personally; the agent cannot create accounts or accept agreements.
2. **Development set: Mumtaz** (open, true 19-ch EDF) so Phases 1–3 can be built and tested
   immediately while TDBRAIN access is pending. Not used for headline results.
3. State in the write-up that the project is depression-focused; anxiety subtypes are out of scope
   unless a suitable dataset is supplied.

---

## D-003 — Authoritative six-subtype source — **OPEN** (owner)
*2026-10-12, raised by agent*

Nothing about the subtypes will be invented. `recommendation/subtype_profiles.json` is an
explicit placeholder. To proceed with Phases 4 (labels) and 8 (knowledge base) the agent needs the
diagram or paper itself (PDF/image into `docs/sources/`), and from it, for **each** of the six subtypes:

1. Name and short description.
2. qEEG biomarkers: which feature, which channels/region, which band, which direction, and the
   **numeric threshold** if any (e.g. "frontal theta z > 1.5").
3. What the threshold is measured against (normative database z-score? healthy controls in the
   same dataset? absolute µV²?) and in which condition (EC/EO).
4. Pharmacotherapy class, TMS target/modality, psychotherapy type.
5. The references supporting each mapping (to be verified by a human before entry).
6. How to resolve subjects matching zero or several subtypes.

---

## D-004 — Deadline, deliverables and hardware — **OPEN** (deadline) / facts recorded
*2026-10-12*

- **Hardware (measured):** AMD Ryzen 5 7530U, 6 cores / 12 threads; 15.3 GB RAM; AMD Radeon
  integrated graphics (no CUDA GPU); ~30 GB free on C:.
- **Implication:** CPU-only PyTorch. Small models (tens to hundreds of thousands of parameters),
  2–4 s epochs, modest batch sizes. Feasible for ~300 subjects × a few hundred epochs. ICA on
  ~1,000 recordings will take hours on CPU, so preprocessing outputs will be cached. Fallback for
  hyperparameter sweeps: a free hosted GPU (e.g. Google Colab), only if needed and stated.
- **Deadline:** plan assumes ~14 weeks from 2026-10-12 (≈ 2027-01-18). **Unconfirmed.** Need: the
  actual submission date, mid-term review dates, and the required deliverables (report format,
  presentation, demo, viva).

---

## D-005 — Python version and venv location — **ASSUMED** (agent, reversible)
*2026-10-12*

- **Python 3.13.3 instead of the spec's 3.11.** Only 3.13 is installed; the full stack
  (MNE, PyTorch 2.x CPU, PyG, numba/antropy) installs on it. Installing 3.11 would mean a
  system-wide install, which the agent did not do without asking. *Conflicts with the master
  prompt's stack table — flagged to owner.* To change: install 3.11, recreate the venv, reinstall from `requirements.txt`.
- **venv at `%USERPROFILE%\.venvs\eeg-minor`, not inside the repo**, because the repo sits in
  OneDrive and syncing a ~1.5 GB venv is slow and error-prone (see I-001).
- **PyTorch CPU wheel** (`--index-url https://download.pytorch.org/whl/cpu`) because there is no CUDA GPU.
- **PyG without optional compiled extensions** (`torch-scatter`, `torch-sparse`): pure-Python
  `torch_geometric` covers GCNConv; add extensions only if profiling shows a need.

## D-006 — Repo root and layout — **ASSUMED** (agent)
*2026-10-12*

The `Minor Project` folder is the repo root (the spec's `project/`). Layout follows master prompt
section 5. Added `docs/phases/` for per-phase notes and `docs/improvements.md` for proposals.
`pytest.ini` sets `tests/` as the test root.

## D-007 — `src/` package layout and sprint restructure — **ASSUMED** (agent)
*2026-10-12*

The sprint prompt (WU-01) requires `pip install -e .`. Flat top-level packages named
`models`, `features`, `api` etc. collide with common names and cannot be installed cleanly, so
all code moved to `src/qeeg_pipeline/<subpackage>/`. Repo-level folders `configs/`, `data/`,
`experiments/`, `reports/`, `models/checkpoints/`, `knowledge_base/`, `orchestration/`, `docs/`,
`tests/`, `scripts/` stay at the root. Progress tracking moved to `docs/progress/` per the sprint
prompt; `docs/decisions.md` remains the append-only decision log.

## D-008 — Sprint runs on synthetic data only — **DECIDED** (owner, via sprint prompt)
*2026-10-12*

No real or sample dataset is downloaded in this session. Six placeholder archetypes
(`archetype_0..5`) with artificial spectral/connectivity differences test the plumbing; nothing
measured on them is a research result. The real dataset, montage, labels and subtype source
remain open (D-001..D-004).

## D-009 — Synthetic background gets a common spatial component — **ASSUMED** (agent)
*2026-10-12, during WU-08*

Calibrating the bad-channel detector showed clean synthetic channels correlated only r≈0.13 with
their neighbours, far below real EEG (0.5–0.9), because the 1/f background was independent per
channel. `common_fraction` (now 0.3) applies to the background as well as the bands, giving
neighbour correlations in a realistic range so the `uncorrelated` detector has a margin. The three
cohorts were regenerated (new synthetic config hash); nothing downstream had used them yet.
Also added `noisy_min_ratio`/`hf_min_ratio` guards to the noisy detector (see docs/preprocessing.md).

## D-010 — Order of preprocessing steps: reference before ICA — **ASSUMED** (agent)
*2026-10-12, WU-09/10*

Order: validate → filter/notch/resample → bad channels + interpolation → **average reference → ICA**
→ epoch → reject. The sprint groups "re-reference" with epoching (WU-10) but the pitfall table requires
the ICA component count to respect the rank drop caused by interpolation and average referencing, and
ICLabel expects average-referenced data. Fitting ICA after the reference makes both exact:
`n_components = rank = n_channels − n_interpolated − 1`. Changing the order means editing
`preprocess_recording` in `preprocessing/pipeline.py` and re-running everything (new config hash).

## D-011 — Bad-channel statistics are windowed medians — **ASSUMED** (agent)
*2026-10-12, Gate C dry run*

The first cohort run rejected sub-008 and sub-009 (no injected bad channel) because all four temporal
channels tripped the high-frequency detector: the generator's muscle bursts (a few seconds per minute
on T* channels) raised the whole-recording HF share ≥ 2× the median. Transient contamination belongs
to epoch rejection/ICA, not channel interpolation, so per-channel std and HF share are now medians over
2 s windows (`bad_channels.metric_window_s`). Thresholds were not loosened. A persistently bad electrode
is bad in most windows and is still caught (tests unchanged and passing).

## D-012 — Connectivity backend: vectorised FFT estimator for development; mne as reference — **ASSUMED** (agent)
*2026-10-12, WU-15*

`mne_connectivity.spectral_connectivity_time` (multitaper, 45 frequencies) costs 780 ms per 19-channel
epoch (23 s per subject, ~25 min per 60-subject cohort, 220 s for the assembly tests alone). A
vectorised Welch-segment estimator (`connectivity.backend: fft`) computes the same wPLI / coherence / PLV
definitions from Hann-windowed 1 s segments in 0.4–1.6 ms per epoch. It is kept **beside** the mne
backend behind a config switch; the dev profile uses `fft`, the base config keeps `mne`.

Evidence (coupled synthetic data, 2 s epochs, 19 ch): coherence subject-mean matrices agree between
backends with r = 0.81–0.90 (alpha–gamma); wPLI only r ≈ 0.45–0.70, because **per-epoch wPLI on 2 s
epochs is dominated by estimator noise under either backend** (independent pairs sit at ≈ 0.5 for both).
On structured coupling (four pairs with graded strengths) both backends rank the pairs identically
(r > 0.9). Consequence for the science, logged as I-008: per-epoch wPLI adjacency is noisy; for real data
consider subject-level connectivity across epochs (`spectral_connectivity_epochs`) or longer epochs.
The GCN's per-epoch adjacency on synthetic data is a plumbing check only.

## D-013 — GCN implementation: dense pure-PyTorch by default, PyG as an optional parity variant — **ASSUMED** (agent)
*2026-10-12, WU-19*

Graphs here have 8–64 nodes and batch cleanly as (batch, N, N) tensors; a dense Kipf-normalised layer
needs no compiled extensions and is identical in output to `torch_geometric.nn.GCNConv` with
`add_self_loops=True, normalize=True` (parity test, max |Δ| < 1e-5 after copying weights). PyG stays in
`requirements-optional.txt` and behind `model.branches.gcn.implementation: pyg` for future sparse/large
graphs. Change by setting that key; the parity test guards equivalence.

## D-014 — Web UI and run API (Block G): server-decided safety flags, bounded run records, no HTML injection — **ASSUMED** (agent)
*2026-10-12, Block G*

The clinician-facing page (`src/qeeg_pipeline/api/static/`, vanilla JS, `textContent`/`createElement` only —
no `innerHTML`) talks to a small run API in `api/ui.py` registered by `create_app`. Decisions: (1) the
watermark, the synthetic flag and the low-confidence flag are copied from the server's recommendation
into the result card *before* any treatment text; a client flag can only add `synthetic`, never remove it;
(2) every run — including failures — is one JSON record under `<api.work_dir>/runs/`, pruned to
`api.max_runs` (default 500, new config option) so the folder cannot grow without bound; (3) report files
are named `<subject>_<run_id>_report.html` so two runs of the same subject never overwrite each other;
(4) `/api/runs/{id}/report` serves only files inside `api.reports_dir` with `Content-Security-Policy:
sandbox`, and the page shows the report in a sandboxed `<iframe>` when the browser blocks the pop-up;
(5) with `QEEG_API_KEY` set the key box is shown even though `/api/config` itself is protected (the draft
hid it, which made a keyed server unusable from the page); (6) model confidence is always labelled
"model confidence ≠ clinical certainty" (`/api/config.confidence_note`). Change any of these in `ui.py`
/ `app.js`; the integration tests in `tests/test_ui_integration.py` pin (1)–(4).

## D-015 — Frontend verified with the desktop app's built-in browser, not Playwright — **ASSUMED** (agent)
*2026-10-12, Block G*

Playwright (Python) is not installed and Docker is absent; the sprint forbids large downloads. The UI was
driven in a built-in Chromium browser pane: the EDF was built in the page (JavaScript
`File` → `<input type=file>` → the real form submit → `POST /api/analyze`), so the exercised path is the
real upload path. Limits of that pane: `window.open` is blocked (hence the inline-report fallback, which
is what the screenshots show) and screenshots are JPEG captures saved to `docs/progress/ui/`. Re-run in
a normal browser with the steps in README "Run the UI"; nothing in the code depends on the pane.

## D-021 — Preprocessing and feature hashes follow the montage content actually used — **ASSUMED** (agent)
*2026-10-31, v1 Stage 0*

`ProjectConfig.preprocess_hash` used to hash `data.montage` (a name) plus the preprocess section. Two
problems: editing a montage YAML without renaming it left every cached artifact and checkpoint looking
valid, and a script that passed a different montage than `data.montage` (`preprocess_cohort.py --montage
std32_1010` with the 19-channel default config) stamped 32-channel data with the 19-channel hash.
Now `preprocess_hash_for(montage)` hashes the montage that was actually used: its name plus
`Montage.signal_hash` (ordered channels, alias table, position names and position template, i.e. everything
that shapes the processed signal). `features_hash_for(montage)` replaces `section_hash("features")` and adds
`Montage.layout_hash` (regions and homologous pairs, which shape regional and asymmetry features).
**Cache invalidation**: every processed file, feature artifact and checkpoint written before this change
carries an old-style hash and is refused by `check_compatible` / `load_checkpoint` / `predict_subject`; they
are regenerated in Stage 2 (the cohorts are regenerated anyway for the biotype classes). Regression tests:
`tests/test_hash_provenance.py`.

## D-029 — One generated n8n workflow; the hand-written stage-wise workflow is retired — **ASSUMED** (agent)
*2026-10-31, v1 Stage 0*

Two workflows existed: the WU-31 stage-wise JSON (validate → preprocess → features → predict → recommend →
report, one HTTP call per stage) and the Block G automation workflow generated by
`scripts/build_n8n_workflow.py` (one `/api/analyze_path` call, three triggers, failure branch, notification).
The docs named both inconsistently and I-016 had already noted that the stage-wise chain repeats the
preprocessing and feature work. The generated workflow is now the only one; `scripts/gen_docs.py --check`
keeps the committed export equal to the generator. The audit fix M5 that lived in the old workflow (error
file names built from a sanitised id) was found **missing** from the generated one — a webhook caller could
choose the subject id that becomes a file name. The generator now reduces every id to the API's safe-name
rule before it reaches a file name; `tests/test_n8n_workflow.py` evaluates the expression in Node with
hostile ids (`../../etc/passwd`, `..\..\win`, 200 characters, ...).

## D-030 — Development tooling: ruff + mypy + local pre-commit hooks + a Python task runner — **ASSUMED** (agent)
*2026-10-31, v1 Stage 0*

Lint with ruff (pyflakes, pycodestyle, import order, bugbear, pyupgrade and a few simplify rules; line length
140, the codebase's existing style), type-check `src/qeeg_pipeline` with mypy (`check_untyped_defs`, pydantic
plugin; zero errors), property tests with hypothesis, all pinned in `requirements-dev.txt`. `ruff format` was
**not** applied wholesale: it would rewrite most lines of a codebase whose compact style is consistent, with
no behavioural gain and a large review cost. Pre-commit uses local hooks only (the project's own venv; no
network): ruff, mypy, generated-document freshness, the no-HTML-strings UI guard and the channel-count scan.
`scripts/tasks.py` is the task runner (Windows has no `make`); a thin `Makefile` forwards to it.
`python scripts/tasks.py check` is the gate every stage must pass.

## D-016 — Primary montage is 32-channel (`std32_1010`); 19 and 8 channels stay supported — **ASSUMED** (agent)
*2026-10-31, v1 Stage 1*

The corrected problem statement and the AIIMS Patna protocol both describe a 32-channel cap (the PDF says
"32-channel cap, 10-20 International System"). `configs/profiles/protocol_32ch.yaml` makes `std32_1010` the
montage of the protocol profile; the synthetic demonstration profile inherits it. The 19-channel montage
remains the fast development profile (`synthetic_dev`) and the robustness check; `test8` remains the test
montage. Nothing in code changes: the channel count still comes only from the montage file (D-007). The
`std32_1010` channel list is one common 10-10 layout and stays **ASSUMED** until the EEG department confirms the
real cap (A-005, Q-01); replacing the list is a YAML edit plus re-running the pipeline (D-021 makes the caches
notice).

## D-017 — Band-pass 0.5–45 Hz with a 50 Hz notch (protocol profile) — **ASSUMED** (agent)
*2026-10-31, v1 Stage 1*

**Superseded in v2 by D-032** (the corrected problem statement fixes 0.5–50 Hz; the reasoning below is kept as the record of the earlier choice).

The problem statement asks for a 0.5–50 Hz band-pass **and** a 50 Hz notch. A 50 Hz upper edge places the
low-pass transition band on top of the notch, so the two settings contradict each other and the result
near 50 Hz depends on filter details. The protocol profile uses 0.5–45 Hz: 45 Hz is the upper edge of the
gamma band the feature set already uses (30–45 Hz), it keeps the low-pass transition clear of mains, and the
50 Hz notch (with harmonics up to Nyquist of the input rate) remains as a guard before resampling.
Alternatives: 0.5–50 Hz (contradictory, rejected); the AIIMS PDF's 1–40 Hz 4th-order Butterworth (drops the
40–45 Hz part of the gamma band and uses an IIR filter where the pipeline's zero-phase FIR is already logged
and tested — recorded here as the documented alternative; switching is `preprocess.bandpass_hz: [1.0, 40.0]`).
ICA is still fitted on a 1 Hz high-passed copy and applied to the 0.5–45 Hz data (`ica.fit_highpass_hz`,
docs/preprocessing.md), because sub-1 Hz drifts degrade ICA. Other protocol values: 250 Hz target rate,
average reference, 2 s epochs, peak-to-peak rejection 200 µV (the PDF's ±100 µV), at least 40 clean epochs
(the PDF's exclusion rule), Welch window 2 s (the PDF's 0.5 Hz resolution). The input rate is read from each
file: 1000 Hz (problem statement) and 512 Hz (AIIMS PDF) are both benchmarked (`scripts/benchmark_long_recording.py`).

## D-022 — Graph nodes: electrodes by default, montage regions as an option — **ASSUMED** (agent)
*2026-10-31, v1 Stage 1*

**Default superseded in v2 by D-033** (cortical nodes by source estimation); `electrode` and `region` remain available and are what the text below describes.

The problem statement says graph nodes are "cortical nodes" with subcortical structures excluded.
`features.node_definition: electrode | region`. In `region` mode the GCN's graph has one node per montage
region (frontal, central, temporal, parietal, occipital; frontocentral and centroparietal on the 32-channel
montage): node features are the mean of the region's electrode features and the edge between two regions is
the mean connectivity between their electrodes. Only the graph changes; the flat feature table (baselines,
agent biomarkers) and the raw epochs (CNN, Transformer) stay at electrode level. This is a **sensor-level
proxy** for cortical networks: no source localisation is performed or claimed, and subcortical structures
(amygdala, striatum, thalamus) cannot be resolved by scalp EEG at all. A source-localisation step (sLORETA
in the AIIMS PDF) was rejected for this project: it needs individual or template anatomy decisions and real
data to validate, and on synthetic data it would only add the appearance of anatomy.

## D-018 — One biotype registry is the only list of class ids — **ASSUMED** (agent)
*2026-10-31, v1 Stage 2*

`knowledge_base/biotypes.yaml` defines the six classes of Tozzi et al., Nat Med 2024 (DC+SC+AC+, AC−,
NSA+PA+, CA+, NTCC−CA−, DXSXAXNXPXCX) with stable ids, the source's own description of each (page cited), the
circuits, whether the source definition is task-free or task-evoked, the source cluster size (169, 161, 154,
258, 15, 44 — note NTCC−CA− is the 15 and DXSXAXNXPXCX the 44), and `eeg_recoverability`
(`resting_plausible` for the two task-free connectivity biotypes, `task_dependent` for the three task-evoked
ones, `partially_plausible` for "no dysfunction"). The recoverability judgement is this project's assumption
and is printed next to every prediction. Config (`model.class_names: null` → registry), the generator, the
label providers, the knowledge base (`load_knowledge_base(..., registry=)`), the report and `/api/config`
read it; `tests/test_biotype_registry.py` fails on any disagreement. Rejected: class names in `model.yaml`
(a second list that drifts).

## D-019 — Knowledge base v1 is DRAFT and contains only Tozzi 2024 statements — **ASSUMED** (agent)
*2026-10-31, v1 Stage 2*

`knowledge_base/subtype_profiles.json` (schema 1.1) replaces the placeholder. Treatment fields contain only the
three treatment-response findings in the main text of the source: DC+SC+AC+ responded better to I-CARE
(behavioural problem-solving therapy with behavioural activation) than the other biotypes (P = 0.037, p. 2081);
AC− responded comparatively worse to I-CARE (P = 0.002, p. 2081, stored as a caution, not a recommendation);
CA+ responded better to venlafaxine (P = 0.034, p. 2082). All are exploratory, relative comparisons and are
worded as such. The source has no TMS data, so every TMS field — and every other unsourced field — is the
literal `[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]`. Each qEEG expectation carries `basis` and `source_note`;
all are `assumption` today (the project protocol's literature summary gives directions such as "frontal
midline theta" without primary citations, and no citation was written from memory). The schema makes
`basis: literature` require a reference. Root and profile status are DRAFT, `verified_by`/`verified_on` empty;
`clinical_review` refuses the file (29 unverified items), and the UNVERIFIED marker alone is enough for
refusal even if every status said VERIFIED. DRAFT has its own server-side watermark text, "DRAFT KNOWLEDGE BASE
- NOT CLINICALLY VERIFIED". **Two safety findings fixed while doing this**: (1) the rationale validator's
treatment vocabulary knew no actual drug names (written for the placeholder era), so an LLM could have added
"escitalopram" to any rationale unnoticed — the vocabulary now covers the source's drugs and therapy, the common
antidepressants and their mechanism words, and a test checks both directions; (2) reference statistics counted a
subject twice when two profiles share an expectation (frontal theta), doubling n and biasing the sd — fixed and
regression-tested.

## D-020 — Biomarker z-scores are against a named reference group — **ASSUMED** (agent)
*2026-10-31, v1 Stage 2*

The protocol computes z-scores against an age- and sex-matched healthy-control norm (AIIMS protocol section 8);
Tozzi 2024 references a healthy sample too. No such norm exists yet. `agent.reference_group` names the
training subjects that form the reference: `no_dysfunction` in the synthetic profiles (the generator's reference
profile — a stand-in, not a healthy cohort) and `null` (all training subjects) in the real-data protocol profile
until the normative controls exist. `ReferenceStats` records the group and n; the report says "z-scores are
relative to training subjects of class 'no_dysfunction' (n = …)". Only development-split subjects are used.

## D-024 — Classes that are too small: refuse, drop or merge, always reported — **ASSUMED** (agent)
*2026-10-31, v1 Stage 2*

The source's class sizes are very uneven (NTCC−CA− 15 of 801). `train.split.small_class_policy`: `refuse`
(default — the old behaviour), `drop` (the class and its subjects leave the run) or `merge:<class id>` (its
subjects are relabelled). `apply_small_class_policy` returns every action; the experiment bundle and the report
state it. Class weights are computed from subject counts (unchanged). Rejected: silently falling back to plain
K-fold (kept only for stratification, and logged).

## D-031 — Disk budget raised to warn 300 MB / fail 400 MB; tool caches excluded — **ASSUMED** (agent)
*2026-10-31, v1 Stage 2*

The sprint's 150/200 MB limits were sized for a 19-channel development cohort in a OneDrive-synced folder. The
v1 protocol cohort (32 channels, 100 s, 48 subjects; D-016) needs about 190 MB of git-ignored, deterministic,
regenerable data (raw 74 MB, processed epochs and features 117 MB), plus the 19-channel robustness cohort (35 MB).
The guard now warns at 300 MB and fails at 400 MB, excludes local tool caches that are not project data
(local tool folders, `graphify-out/`, `graphify-code/`, lint/type caches), the experiment runner deletes the temporary
connectivity-ablation feature sets after use, and the raw protocol cohort is pruned to one recording per class
once the benchmark has used it (`scripts/build_cohort.py --prune-raw` regenerates it byte for byte). I-001 (move
the repository out of OneDrive) remains recommended.

## D-023 — One results bundle per run; paired tests on shared subjects; pooled temperature; log-loss monitor — **ASSUMED** (agent)
*2026-10-31, v1 Stage 3*

`scripts/run_experiments.py` writes one folder `experiments/bundle-<profile>-<mode>-<time>-<id>/` with every
number the documents quote: `bundle.json` (machine-readable), `RESULTS.md` (captioned SYNTHETIC when the labels
are synthetic), `comparison.csv`, figures, and `manifest.json` (SHA-256 of every file, git commit and a dirty
flag). Policy:
- **Held-out test is pre-registered.** Only the fusion model and the three classical baselines are scored on the
  test subjects; branches, pairs and ablations are cross-validation only. Evaluating every variant on 12 test
  subjects and reporting the best would be selection on the test set.
- **Paired comparisons use the same subjects for both models**: fusion vs the best single branch on the
  out-of-fold development predictions; fusion vs the best baseline on the test set. Exact McNemar on the
  discordant pairs and a paired bootstrap of the macro-F1 difference (95 % CI). With n = 12–36 a
  non-significant result is reported as "not shown", never as "equal".
- **Uncertainty**: subject-level bootstrap 95 % CIs on test macro-F1; CV mean ± sd across folds.
- **Controls**: label shuffle with 10 seeds (logistic regression) and 3 seeds (fusion); a mean above chance
  flags suspected leakage (I-013).
- **Calibration (I-014)**: the temperature is fitted on the pooled out-of-fold validation logits of all folds
  (`train.temperature_rule: pooled`); the per-fold median is still recorded. Raw and calibrated test ECE are
  both reported.
- **Early stopping (I-015)**: the real-data profile `protocol_32ch` monitors subject-level validation log-loss
  (continuous); macro-F1 stays the reported metric. The synthetic profiles keep macro-F1 so earlier gates stay
  comparable.
- **Ablations**: feature families (spectral → +connectivity → +nonlinear) and connectivity measure
  (wPLI / coherence / PLV) for logistic regression and the GCN; temporary ablation feature sets are deleted
  after use (D-031).
- **Feasibility endpoints** come from the pipeline's own QC and timing files (`evaluation/feasibility.py`).
Rejected: a notebook per experiment (not reproducible from one command), scoring all variants on the test set.

## D-026 — The UI stays vanilla JavaScript (ES modules, no build step) — **ASSUMED** (agent)
*2026-10-31, v1 Stage 6*

The brief allowed TypeScript "only if clearly better". Eight screens of server-rendered data do not need a
framework, and a build step would add Node to the runtime requirements of a product that must run offline from
`python start.py`. The UI is four ES modules served by the API (`dom.js` builds every node with createElement /
textContent, `fmt.js` holds the pure formatting and banner rules, `charts.js` draws SVG node by node,
`app.js` routes the screens). `fmt.js` is unit-tested with `node --test` (tests/js/) when Node is present; the
Python tests cover the API. `scripts/tasks.py ui-guard` fails on innerHTML / outerHTML / insertAdjacentHTML /
document.write / eval / new Function. The CSP stays `script-src 'self'` without `unsafe-inline`; the report is
shown in an `<iframe sandbox="">` with no scripts and no same-origin access. Rejected: React/Vite (build step,
dependency surface), server-side templating of every screen (the run API is the contract for n8n and scripts too).

## D-027 — Asynchronous runs: bounded worker pool, stage progress, cooperative cancellation — **ASSUMED** (agent)
*2026-10-31, v1 Stage 6*

`POST /api/analyze` (form field `mode=async`) and `POST /api/analyze_path?wait=false` return 202 with the run
id; the run executes in a `ThreadPoolExecutor` of `api.max_concurrent_runs` workers (default 1: the pipeline is
CPU-bound and ICA would compete for cores). The run record lists the stages load_model, preprocess, features,
model, recommendation, report with status and seconds; the inference code calls a progress callback at each
stage boundary. `POST /api/runs/{id}/cancel` cancels a queued run at once and a running one at its next stage
boundary (a stage in progress, e.g. ICA, is not interrupted); the record says `cancelled` (HTTP 499 for the
synchronous caller). Polls for an active run are answered from memory; records are written atomically with a
per-write temp file and a short retry, because Windows refuses to replace a file another thread is reading (found
by the new tests: a run could stay "running" forever). The synchronous form stays for n8n, the watch-folder
runner and scripts. Rejected: a task queue (Celery/RQ) — needs a broker, not justified for one workstation.

## D-028 — Privacy: random upload names, checksums, pseudonyms, deletion after the run — **ASSUMED** (agent)
*2026-10-31, v1 Stage 6*

An upload is written as `<uuid4>.<suffix>`; the original file name is never stored or logged (it often contains
a patient name). The record keeps the SHA-256, size and suffix; the subject id is the one supplied or
`subj-<first 10 hex of the SHA-256>`; operators are pseudonyms (form field or `X-Operator`) reduced to the
safe-name alphabet. The upload and the run's working directory are deleted when the run ends (also on failure or
cancellation) unless `api.keep_uploads` is true; server-side files used through `analyze_path` are never
deleted. `/api/audit` lists run id, time, operator, source, subject, input checksum, result, status, checkpoint
SHA-256, config hash and knowledge-base status and hash; run records are bounded by `api.max_runs`.
`/api/experiments` returns file names only (no server paths) and omits per-subject probabilities. Not done here:
encryption at rest, user accounts, and a retention period for run records — required before real patient data
(docs/REAL_DATA_READINESS.md).

## D-025 — Orchestration: the n8n workflow is generated and validated; the watch-folder runner is the tested path — **ASSUMED** (agent)
*2026-10-31, v1 Stage 5*

**Updated in v2 by D-037**: n8n 2.42.7 now runs on a portable Node.js 24 and has executed the workflow; the watch-folder runner stays as the second, tested path.

The brief's order was Docker, then npm/npx with build tools, then n8n Desktop, else a tested watch-folder
script. Docker is not installed (no administrator rights); `npm install n8n` failed on native builds; with
`--ignore-scripts` and a separate `npm rebuild sqlite3` n8n 2.42.7 installed, but it refuses to run on Node
22.19 (requires >= 24). The workflow therefore stays generated (`scripts/build_n8n_workflow.py`), structurally
validated and expression-tested in Node, and **is not claimed to have run in n8n**. `scripts/watch_folder.py`
implements the same chain and failure semantics and is tested against a live server (success, rejected
recording, API down, no model, new-file detection, sanitisation parity); `start.py --watch` is the one-command
demo. One deliberate difference: the runner does not retry a 4xx answer. To finish the n8n route: Node 24
(portable, no admin) or n8n 1.x, then import and run the three triggers and the failure cases.

## D-032 — Band-pass 0.5–50 Hz as the corrected problem statement specifies — **DECIDED** (owner)
*2026-10-31, v2 Stage 1*

The owner chose the statement's 0.5–50 Hz over the earlier 0.5–45 Hz (D-017). The 50 Hz notch (with harmonics
below Nyquist of the input rate) stays and removes mains before resampling to 250 Hz; the FIR low-pass transition
(12.5 Hz wide at 50 Hz, MNE's rule) lies above 50 Hz, so the pass band is flat to 50 Hz. Features still stop at
45 Hz (gamma 30–45 Hz), so no feature reads the notch region. ICA is fitted on a 1 Hz high-passed copy and applied
to the 0.5–50 Hz data. The QC spectra now run to 50 Hz.

## D-033 — Cortical nodes: template eLORETA onto the Desikan-Killiany atlas, one fixed operator per montage — **DECIDED** (owner)
*2026-10-31, v2 Stage 2*

The corrected statement maps "sensor-level signals to a cortical parcellation" with "only cortical nodes
retained"; the owner approved the one-time download of MNE's fsaverage template for it. Method: three-layer BEM
forward model of the montage's electrodes on fsaverage (`colin27_1005` positions, which MNE aligns to that head:
median electrode-scalp distance 2.4 mm on `std32_1010`), fixed-orientation sources (ico-5, 20 484), ad hoc diagonal
noise covariance, eLORETA with SNR 3 (λ² = 1/9), and the 68 cortical labels of `aparc` with sign-flipped label
means. Surface atlases contain no subcortical structures; the medial-wall pseudo-labels (`unknown`,
`corpuscallosum`) are excluded. Because every step is linear and data-independent, the whole chain is one
68 × channels matrix (average reference folded in, rank channels − 1), stored in `configs/cortical/` with its
provenance and checked against the montage's channels, aliases and positions on every load; run time needs no
anatomy. `scripts/build_cortical_operator.py` rebuilds it bit-for-bit (slow test). A new cap gets its operator built
automatically when the template is present (`python start.py --setup-anatomy`).
Every feature family (band power and ratios, asymmetry between left/right homologues of the same region, lobe
means, wPLI connectivity, Hjorth / entropy / fractal measures) and the GCN graph use the 68 regions; the CNN and
the Transformer keep the sensor epochs (the statement assigns cortical nodes to the graph branch and the
connectivity features). The operator hash is stored in checkpoints and inference refuses a different one.
Knowledge-base biomarker targets name the cortical region first and the electrode equivalent after `|` (DLPFC
`rostralmiddlefrontal` for F3/F4, `caudalanteriorcingulate` for Fz) - anatomical correspondences assumed by the
project. Limits stated in the report and the About screen: a template head, coarse resolution with a few dozen
electrodes, source leakage between neighbours (wPLI is insensitive to its zero-lag part). Alternatives: electrode
nodes (the v1 default), montage regions (D-022), individual MRIs (not available).

## D-034 — The Appendix-1 participant sheet is a validated table; HAM-A and MADRS are analysed, not modelled — **ASSUMED** (agent)
*2026-10-31, v2 Stage 3*

`participants.csv` carries every Appendix-1 field (sections A-F) with coded answers and ranges
(`data/participants.py`, data dictionary generated). Participant ID only: a sheet with name, contact or
identity-number columns is refused. Rows without consent or excluded by the clinician are rejected. HAM-A (0-56)
and MADRS (0-60) relate model output to clinical presentation as the statement asks: every results bundle reports,
on out-of-sample predictions only (out-of-fold for development subjects, the final model for test subjects), the
scores by predicted subtype and by reference label (Kruskal-Wallis with ε²) and Spearman correlations with each
class probability, labelled exploratory and uncorrected. The scales are not model inputs and no severity band is
assigned anywhere. Synthetic cohorts get random scales drawn independently of the class (so no association exists
and none may be reported). Scales entered on the Run screen appear in that run's report as entered.

## D-035 — Real-data scale: seeded per-subject training-epoch cap, band-combined adjacency — **ASSUMED** (agent)
*2026-10-31, v2 Stage 4*

A 10-minute recording yields about 300 clean 2 s epochs; with 68 cortical nodes the all-band adjacency of 100
subjects would need several GB of memory. Training subjects therefore use a seeded random subset of
`train.max_epochs_per_subject` epochs (protocol: 60; evaluation subjects always use every epoch; the synthetic
cohort's 50 epochs are unaffected), the per-band adjacency is pre-combined exactly as the GCN combines it (mean;
identical output, tested), and feature files store the upper triangle of the symmetric connectivity.

## D-036 — Drop-in data onboarding with generated, inspectable configuration — **ASSUMED** (agent)
*2026-10-31, v2 Stage 4*

The owner's requirement: future data must need no code change. A data set is a folder (`data/datasets/<name>/`)
with recordings, `participants.csv` and an optional `dataset.yaml` of dataset facts. `onboarding.check` reads the
headers, uses an existing montage that matches exactly or generates one from the channel names (template positions,
10-20 pair rule, regions by prefix; status ASSUMED until a person confirms it), ensures the cortical operator,
validates the sheet and writes a readiness report with a verdict and a fix list, and writes
`configs/profiles/ds_<name>.yaml` (inherits the protocol; only montage, mains, EOG / ignored channels, file filter,
label provenance, reference group, small-class policy `drop`). `train` runs the existing scripts on it (core
scope by default) and records the bundle in `experiments/ACTIVE`, which `start.py` serves; the UI's Datasets and
Models screens run the same CLI as background jobs and restart the supervised server on another model. Patient
data and everything naming participants are git-ignored.

## D-037 — n8n runs on a portable Node.js 24 — **DECIDED** (owner)
*2026-10-31, v2 Stage 6*

The owner approved a portable Node.js 24 LTS (`%USERPROFILE%\.node24`, checksum-verified zip, PATH untouched).
n8n 2.42.7 (installed in v1, `npm rebuild sqlite3` for the new ABI) imports the generated workflow (it now has a
fixed id, which n8n 2.x requires) into its own user folder (`%USERPROFILE%\.n8n-qeeg`). The run evidence is in
`docs/orchestration_evidence/`. `scripts/n8n_local.ps1` starts it with the workflow's environment variables.

## D-038 — Epoch cap for long recordings — **ASSUMED** (agent)
*2026-11-24, ICMR integration*

ICMR recordings last about 12 minutes. `epochs.max_kept: 150` keeps at most the first 150 clean 2 s epochs (5 min),
so every participant contributes a comparable amount of data and cohort processing stays feasible on a laptop CPU.
Recordings with fewer than 40 clean epochs are still rejected. Epoch details record `n_clean`, `n_kept`, `n_dropped`
and `n_not_used_cap`; epochs left unused because of the cap are not counted as artefact drops.

## D-039 — Data-derived exploratory subtypes when a data set has no labels — **ASSUMED** (agent)
*2026-11-24, ICMR integration*

The ICMR data set has no diagnosis, subtype or HAM-A/MADRS labels, so no six-class labels are invented. With
`labels: cluster` the test subjects are drawn first (seeded), then hierarchical clustering (1 - r distance, Ward) is
run on development subjects only and k is chosen from `cluster_k`. A structure counts as validated only when the
permutation null gives p <= 0.05 and the split-half correlation is >= 0.5; otherwise the best-silhouette k is used and
`structure_validated: false` is recorded. The generated registry and knowledge base are DRAFT, treatment fields are
`[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]`, recoverability level is `data_derived`. Ownership of recordings filed
under several ICMR numbers (e.g. ICMR28/29) cannot be established, so those recordings are excluded and listed in the
audit. Because the labels come from the same features, a high classifier score re-learns the clustering and says
nothing about clinical validity (circularity, see D-001).

## D-040 — Amplitude plausibility after a 0.5 Hz high-pass — **ASSUMED** (agent)
*2026-11-24, ICMR integration*

The ICMR files carry +/-10-40 mV DC offsets and drift, which made a raw-amplitude check reject every recording.
Amplitude is therefore judged on the 99.9th percentile after the pipeline's own 0.5 Hz high-pass (median removed,
zero-phase, 2 s edges trimmed); the rejection reason states the percentile and filter. The threshold was not loosened.

## D-041 — Per-class ICLabel thresholds and a larger ICA removal cap — **ASSUMED** (agent)
*2026-11-24, ICMR integration*

With a cap of 4 removed components, the cap was binding in 86 % of pilot recordings. For ICMR the cap is 8 and muscle
calls need a probability of at least 0.99 (other classes keep the protocol threshold). After this, 8 of 157 recordings
(5 %) still reach the cap. Eye artefacts use the frontal-channel proxy for every recording because no EOG channel was
recorded.

## D-038 — At most the first 150 clean epochs per recording (`epoch.max_kept`) — **ASSUMED** (agent)
*2026-11-24, ICMR integration*

ICMR recordings are 5–18 minutes (median 12) at 1000 Hz, giving 130–540 two-second epochs. Features, storage and the
training time grow with the epoch count while the subject-level information saturates, so the protocol profile keeps the
first 150 clean epochs (5 minutes of clean signal). The cap is applied after artefact rejection, so it never keeps an
artefact epoch, and the QC record states how many clean epochs were not used (`n_not_used_cap`). The collaborators'
script `qeeg_all.py` instead analyses the first 2 and the last 1 minute of each recording; both are windows of the
same resting recording, and the difference is recorded here, not hidden.

## D-039 — Data sets without diagnostic labels: exploratory subtype discovery, not supervised six-class classification — **DECIDED** (data)
*2026-11-24, ICMR integration*

The ICMR recordings carry no diagnosis, group or rating-scale information (headers are anonymised, the participant
fields empty, no annotations; the only independent measure is a Stroop task recorded on other days). Six validated
labels do not exist and are not invented. The data set therefore uses the AIIMS protocol's own biotyping method
(`training/clustering.py`): hierarchical clustering on 1 − r with Ward linkage over z-scored cortical features, k chosen
by the protocol's three checks (silhouette against a multivariate-normal null, split-half reliability, elbow data). The
held-out test subjects are drawn BEFORE clustering and assigned to development centroids; a k is "validated" only if it
passes both checks, and when none does the artefacts say so. The fusion model then learns to recover these data-derived
subtypes (circular by construction, D-001); the independent Stroop measures are the only external check and are
reported as exploratory. The registry and knowledge base generated for them contain no treatment statements, because no
evidence exists for data-derived groups.

## D-040 — Recording plausibility is judged after the pipeline's own 0.5 Hz high-pass — **ASSUMED** (agent)
*2026-11-24, ICMR integration*

All ICMR recordings carry DC offsets and drift of ±10–40 mV (probably the unfiltered EDF export), so the v1 rule
"max |x| < 5000 µV" rejected every file. Removing only the median still rejected 52 %, because slow drift of several mV
remains. The check now measures the 99.9th percentile of |x| after the median is removed and a 0.5 Hz zero-phase
high-pass (`data.validation.amplitude_highpass_hz`, `amplitude_percentile`; defaults unchanged for other data). 160 of
163 recordings pass; the 3 that do not (99.9th percentile 5 018–19 614 µV) are listed with the reason. Noisy recordings
that pass are still removed later by the epoch rule (< 40 clean epochs).

## D-041 — ICMR preprocessing: ICLabel "muscle" at p ≥ 0.99 and up to 8 removed components — **ASSUMED** (agent)
*2026-11-24, ICMR integration*

First ICMR pass with the protocol defaults (all classes at p ≥ 0.8, at most 4 removed): the cap was reached in 144 of
154 recordings, 133 recordings had more than 4 flagged components (median 7, max 17) and a median of 3 flagged
artefact components stayed in the data. Most flags were "muscle" calls, ICLabel's least reliable class. A dataset-level
override (not the shared protocol profile, so the synthetic bundle is unaffected) requires p ≥ 0.99 for muscle (as the
collaborators' `qeeg_all.py` does) and allows 8 removals. Re-run: the cap binds in 4 of 157 recordings, a median of 0
flagged components remains, 157 recordings pass QC. Blink / heart / line / channel-noise stay at p ≥ 0.8. Cz was the
recording reference and is not in the files (31 channels); the average reference over 31 channels is a minor deviation
from a full-cap average.

## D-042 — The subtype validity checks must be reproducible; the ICMR verdict is unchanged but now stable — **DECIDED** (data)
*2026-11-25, ICMR integration*

The protocol's null test drew from a 1565-dimensional, rank-deficient covariance through an SVD whose result varied from
run to run: identical input gave p = 0.059 and p = 0.030 for k = 6, which flips the 0.05 threshold. The split-half
reliability used one random split, so it moved by up to 0.13 between runs. Both are fixed: null draws are built exactly
from the data rows (same distribution, no SVD, deterministic under the seed; 1000 draws take about a minute) and the
split-half r is the mean of 50 seeded splits; the cache key carries a method version. Stable ICMR result (118
development subjects): k = 2 silhouette 0.195 (p = 0.41, split-half 0.70); k = 6 silhouette 0.139 (p = 0.024, split-half
0.47). No k passes both checks, so the structure remains NOT validated; k = 6 has a significant silhouette but an
unreliable split-half and is the only borderline case. k = 2 is used so the pipeline can run, as in the trained bundle.

## D-043 — The UI is a research application with five screens and no treatment text — **DECIDED** (product)
*2026-11-25, final redesign*

The ten-screen UI mixed the user's workflow with engineering views and showed the knowledge-base treatment fields (all
UNVERIFIED). It is now organised around the workflow: Overview, New Analysis, Recordings (with a signal viewer), Results and
Reports, with everything technical under one Advanced link (subtype discovery, model evaluation, feature explorer, workflow,
system). Treatment fields are no longer shown in the UI or the report and the template rationale no longer restates them: the
interpretation layer explains EEG features and does not prescribe (the fields remain in the API payload and the rationale
validator still rejects treatment wording). The "scientific status" list on the Overview is computed from the bundle (it
changes if a validated structure or a model that beats the baselines ever appears). Recordings are addressed by pseudonymous id
only and the file path is resolved on the server. Capability map: `docs/UI_CAPABILITY_MAP.md`.

## D-044 - Results are explained by evidence against the study's own participants; three statuses are never merged — **DECIDED** (science, product)
*2026-11-25, final redesign*

A bare cluster label is not useful and invites over-reading. Each result now states what was measured, where it sits among the
**development participants of the same study** (the recording itself left out; at least 20 are needed, else nothing is called
high or low), which lobes and features support it, how reliable the study is, and what a reviewer should check. Rules: this
comparison group is never called healthy or normative; no difference is called abnormal; a percentile on a very narrow
distribution is flagged as a small absolute difference; absolute source-space power and Hjorth activity are not ranked (their
size follows amplitude and head model); the count of large z-scores is shown with the number expected by chance and labelled
"not a test". Review considerations are fixed texts triggered by facts (rejected epochs, ICA limit reached, interpolated
channels, no recorded EOG, high fast-frequency measures, low classifier probability) plus stated limits. They are never
diagnoses or treatment suggestions. "Processing pipeline works", "a model can produce an output" and "the research established
something" are three separate statuses; the third is "not established" and nothing in this project can set it otherwise.
An unvalidated group is worded "exploratory cluster" on screen and in the report (the knowledge-base record is unchanged).

The report frame is served by the report endpoint with its own policy (`sandbox; default-src 'none'; style-src
'unsafe-inline'; img-src data:; frame-ancestors 'self'`) and `X-Frame-Options: SAMEORIGIN`; the frame has
`allow-same-origin` without `allow-scripts` (a fully sandboxed frame stayed unpainted). Scripts cannot run in it. With an API
key set, the preview falls back to an unstyled inline copy; the downloads are complete.

## D-045 - The landing page analyses your own recording; a short signal excerpt is kept with each run — **DECIDED** (product, privacy)
*2026-11-25*

Analysing the user's own recording is the main task, so it is the first screen, uploads are checked automatically and the limit
is 500 MB (the old 50 MB was below many real recordings). An uploaded file is still deleted after the run. Without something
kept, nobody could look at the signal behind their own result, so the first 60 s (raw and preprocessed, montage channel names,
no header or file name) are stored with the run under the git-ignored work folder and removed with the run record.
`api.signal_excerpt_s: 0` turns this off. Processing stages shown to the user are callbacks from the backend steps themselves;
no percentage is estimated.

## D-046 - The six fMRI biotypes are replicated in EEG under a locked protocol; assignment is probabilistic and identifiability-aware — **DECIDED** (science)
*2026-12-18, branch `biotype-replication`, before any MODMA / TDBRAIN data were seen*

The project moves from discovering exploratory clusters in ICMR to **replicating the six biotypes of Tozzi et al. (Nat Med 2024)** with
qEEG: circuit scores from resting and task EEG, z-scored against healthy controls, assigned to a biotype. Training data are MODMA and
TDBRAIN; ICMR is the final, once-only test set and is **never used to choose a method or a threshold**.

What is decided, and why (details: `configs/biotype_protocol.yaml`, `docs/biotype_replication/BIOTYPE_PROTOCOL.md`):

- **Claim.** An EEG adaptation of a published fMRI framework with an evidence level per biotype. The fMRI clinical validation does not
  transfer to another modality, and agreement with our own rules is not validation.
- **No new clustering.** The biotype definitions come from the paper. The paper's 41 measures (29 regions, 6 circuits) were mapped
  to EEG circuit scores; each deviation (no amygdala or striatum in a cortical atlas, a different task design) is written in the protocol.
- **What EEG can reach.** Resting connectivity circuits (default mode, salience, attention) are analogues; sad, fear and happy responses
  from the MODMA dot-probe are proxies; cognitive control (Go/NoGo) and non-conscious threat are unmeasurable with the available data.
  TDBRAIN's public release has no task EEG. (A statement in the earlier plan that biotype 5 needs a non-conscious threat task was wrong:
  its defining threat circuit is the CONSCIOUS one, which the MODMA fear block can approximate. Corrected.)
- **Assignment is probabilistic.** A first version assigned every person to the nearest biotype; in simulation it labelled 94% of healthy
  controls. It was replaced, before real data, by posterior probabilities over the measured circuits with the paper's proportions as the
  prior. A hard label needs probability >= 0.5 and all defining circuits measured; otherwise "unresolved" with the plausible biotypes listed.
- **Gates are fixed in advance** (G0-G6) and a failed gate is reported, never repaired by changing rules. G2 (patient vs control effect) is
  descriptive only because biotypes are selected on the same scores.
- **Harmonisation.** ComBat (empirical Bayes) across sites, as in the paper; controls of the same site as the norm, or all participants of the
  site (flagged) when it has fewer than 20 controls (ICMR has none).

Consequences: individual hard labels are weak in simulation (a minority of true members of biotypes 1 and 2 are confidently labelled);
group-level statements are the dependable output. The application exposes the protocol read-only at `/api/biotype_protocol` (43 API paths;
the thesis and mid/final slides, written earlier, state 42).
