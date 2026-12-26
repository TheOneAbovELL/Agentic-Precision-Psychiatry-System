# Engineering plan — minor-project v1.0 completion

Owner: lead engineer. Started 2026-10-31 on branch `block-g-frontend`
(main @ `cdb11c2`, tags `gate-a`..`gate-f`). This file is the working plan and is updated as stages
close. Section 9 is the running log.

---

## 1. What was read and run before any change (Phase A)

**Read in full**: every module under `src/qeeg_pipeline/` that the stages below touch (config schema,
montage, synthetic generator, loader, preprocessing pipeline/filtering/ICA entry points, feature
spectral/connectivity/nonlinear/assembly/registry, models, labels, splits, trainer, metrics,
baselines, inference, recommendation agent/biomarkers/knowledge base/report and its template, API app,
UI layer and static files), `scripts/run_experiments.py`, `scripts/status.py`, the progress test, all
configs, the knowledge-base schema and placeholder file, `docs/decisions.md` (D-001..D-015),
`docs/progress/*` (PROGRESS, IMPROVEMENTS I-001..I-018, ASSUMPTIONS, OPEN_QUESTIONS, FINAL_REPORT, gates).

**Read outside the repo (the owner's project sources)**, in `Desktop/EEG project/`:
* `s41591-024-03057-9.pdf` = Tozzi L, Zhang X, Pines A, et al. *Personalized brain circuit scores identify
  clinically distinct biotypes in depression and anxiety.* Nat Med 2024;30:2076–2087,
  doi:10.1038/s41591-024-03057-9 (the duplicate `personalize brain score ... .pdf` is the same paper).
* `normal protocol.pdf` = the AIIMS Patna protocol "Quantitative EEG and Error-Related Negativity based
  transdiagnostic biotyping of depression, anxiety and OCD" (16 pages).
* `my notes/psychiatry mindmap.png`, `my notes/blog 1.pdf` (owner's notes; no extra clinical content).
* `qEEG_Project_Audit/qEEG_Audit_Evidence_and_Open_Items.md` (the 13 Oct read-only audit this prompt was
  written from).

**Run**: full suite `pytest -m "slow or not slow" --cov=qeeg_pipeline` (baseline below), tool inventory.

### Baseline (before any change)

| Item | Value |
|---|---|
| Full suite (incl. slow) | **317 tests: 315 passed, 2 failed** (`test_progress_system.py::test_status_json_has_33_units_and_6_gates`, `::test_every_unit_has_valid_status`), 6 min 46 s |
| Coverage | 89 % (branch coverage on; 4 281 statements) |
| Lint / type check | none installed (no ruff, mypy, pre-commit, hypothesis); no task runner, no `make` on this machine |
| Container / toolchain | Docker absent; Node 22.19 + npm 10.9 present; no C++ build tools |

## 2. Prompt statements checked against the code and the sources

The prompt was written without access to the repository; each statement was treated as a hypothesis.

| Prompt statement | Finding | Consequence |
|---|---|---|
| "~358 tests" | 317 in the full suite, 2 failing | Baseline recorded as measured |
| progress tests fail because `in_progress` is not in `VALID_STATUSES` | `in_progress` **is** valid. They fail because WU-34..36 carry block `G` (the test pins blocks to `ABCDEF`) and the test pins exactly 33 units / 6 gates | Fix the invariant, not the status set (Stage 0) |
| feature dictionary missing `conn_strength_*`, `conn_global_*`, fft backend | The registry already defines them; only the generated doc is stale | Regenerate; add a freshness check |
| OpenAPI misses the run API | True | Regenerate; freshness check |
| `preprocess_hash` hashes the montage name only | True. Also: the features hash ignores montage regions/pairs, which shape regional and asymmetry features | Hash montage content in both (Stage 0) |
| GCN `implementation: pyg` unwired | True | Wire with fallback (Stage 0) |
| `data_uv()` annotation wrong | True | Fix |
| `docs/n8n_setup.md` filename inconsistency | Both files exist: the hand-written stage-wise `qeeg_pipeline_workflow.json` (WU-31) and the generated `qeeg_pipeline_automation.json` (Block G) | Keep one generated workflow; retire the stage-wise one (D-029) |
| ICA fitted on a 1 Hz high-passed copy | True (`ica.py` L112) | Document only |
| Biotype class sizes "(169, 161, 154, 258, 44, 15)" in the listed class order | The paper gives **NTCC−CA− n = 15** and **DXSXAXNXPXCX n = 44** (Tozzi 2024 p. 2078, Fig. 3 legend) | Registry uses the paper's numbers |
| Three classes are task-evoked | True: NSA+PA+ (emotional faces), CA+ (Go–NoGo), NTCC−CA− (threat faces + Go–NoGo). D, S, A circuits are task-free | Registry `eeg_recoverability` |
| Tozzi reports biotype differences for escitalopram, sertraline, venlafaxine-XR and problem-solving therapy | Main text reports exactly three: DC+SC+AC+ better with I-CARE (P = 0.037), AC− worse with I-CARE (P = 0.002), CA+ better with venlafaxine (P = 0.034). No TMS data at all. Supplementary tables 8–10 are not in the owner's files | Only these three statements enter the knowledge base, as DRAFT; everything else is the literal UNVERIFIED string |
| Input 32 ch at 1000 Hz, ~10 min; band-pass 0.5–50 Hz + 50 Hz notch | The AIIMS protocol says 32-ch cap (10-20 system), **512 Hz**, recorded 0.1–100 Hz with 50 Hz notch, processed **1–40 Hz** Butterworth, **8 min** (4 EC + 4 EO), ±100 µV, ≥40 clean 2 s epochs, sLORETA ROIs, ERN | The prompt's Section 1 is the declared source of truth; the code reads rate and duration from the file, so both 512 and 1000 Hz are tested. Conflicts are logged as decisions, not silently resolved |
| The protocol biotypes are "Stanford-referenced classes" from a classifier | The AIIMS protocol derives biotypes by **unsupervised** hierarchical clustering (1 − Pearson r, Ward, 2–10 clusters) of z-scores against healthy controls | Add that clustering as a label provider and say plainly that a supervised classifier needs labels that do not exist yet (D-001 stays open) |
| Tozzi: task-free features alone | Tozzi 2024 p. 2082: task-free circuit scores **alone did not beat the no-cluster null** | This is the most important limitation of a resting-EEG adaptation; it goes into the docs, report and UI |

## 3. As-is assessment

**Solid** (keep, protect with tests): montage-as-single-source-of-truth and the literal-count scan;
strict, hashed configuration with profiles; deterministic synthetic generator with injected-artifact
records; loader/validator with precise rejection reasons; preprocessing with logged ICA decisions and a
complete QC record; vectorised connectivity backend; three-branch fusion with ablation support;
subject-level splits with leakage checks and a pre-registered test policy; checkpoint metadata that
refuses a wrong montage/feature set; the agent's retrieve → template/LLM → validate design with
treatment text copied before any LLM call; `clinical_review` refusal enforced by a model validator;
server-side watermark decisions; strict CSP and no `innerHTML` in the UI.

**Weak** (this plan's targets):
1. The six classes are `archetype_0..5` and the knowledge base is a PLACEHOLDER: the product does not yet
   speak the project's language (the six Tozzi biotypes) anywhere.
2. Evaluation is one comparison table: no per-class AUC, no paired tests, single-draw shuffle control
   (I-013), saturated synthetic results (I-012), per-fold temperature (I-014), noisy early stopping (I-015),
   no feasibility endpoints, no connectivity-measure ablation.
3. The UI is one screen with a fake progress bar, no pipeline/experiments/benchmark/audit views, and a
   report that is not print-ready.
4. Orchestration has never run inside n8n; there is no watch-folder runner.
5. Engineering hygiene: no linter/type checker/pre-commit/task runner, stale generated docs, unwired
   config flag, two failing tests, untracked Block G files, a stray parallel-draft folder.
6. Privacy: uploads are never deleted; run records keep full paths; no artefact checksums.

## 4. Gap list against the corrected protocol (Section 1 of the prompt)

| Protocol element | Status before | Plan |
|---|---|---|
| 32-ch primary, 19/8 still working | 19-ch default | `protocol_32ch` profile + synthetic overlay (Stage 1) |
| 0.5–50 Hz band-pass + 50 Hz notch | 1–45 Hz in base | 0.5–45 Hz + 50 Hz notch, decision logged (Stage 1) |
| 1000 Hz, 10 min input | untested | 10-min 32-ch 1000 Hz (and 512 Hz) benchmark; vectorise hotspots (Stage 1) |
| ICA + ICLabel on a 1 Hz copy | done | document |
| Cortical nodes, subcortical excluded | electrodes only | `node_definition: electrode | region`, sensor-level proxy stated (Stage 1) |
| Six Tozzi classes everywhere | stand-ins | registry + generator + labels + KB + report + UI (Stage 2) |
| Recommendation by controlled KB lookup | placeholder KB | DRAFT KB sourced from Tozzi 2024 only (Stage 2) |
| Metrics, calibration, CIs, ablations, baselines | partial | results bundle (Stage 3) |
| Automated vs manual benchmark | absent | measured + rater harness with simulated demo mode (Stage 4) |
| n8n file-drop → report | structural only | attempt n8n; tested watch-folder fallback (Stage 5) |
| Feasibility framing, confidence ≠ certainty | present in agent/report | carried into every new screen and doc |

## 5. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Fabricating clinical content while filling the KB | medium | Only sentences traceable to a page of Tozzi 2024; every biomarker expectation marked `basis: assumption`; literal UNVERIFIED string otherwise; a test asserts the treatment-field vocabulary |
| Breaking a safety property during refactors | medium | Existing regression tests stay; new tests for DRAFT watermark, UNVERIFIED refusal, task-dependence note |
| n8n cannot run here (no Docker, no C++ toolchain, no admin) | high | One time-boxed attempt without system changes, then a tested fallback runner; never claim n8n ran |
| Type-checker noise consumes the schedule | medium | Pragmatic mypy config (strict where cheap), fix real errors, record the level reached |
| CPU time of full experiment runs (30–60 min each) | high | Run in the background while UI work proceeds; keep a `--quick` path for tests |
| Disk budget (~200 MB local) with a 32-ch primary cohort | medium | Retire superseded archetype cohorts (regenerable, git-ignored); size cohorts deliberately |
| Synthetic results read as findings | medium | Every artefact, caption and screen carries SYNTHETIC; RESULTS_SUMMARY lists run ids |

## 6. Design decisions (full text goes to `docs/decisions.md` as each lands)

| ID | Decision | Rejected alternatives and why |
|---|---|---|
| D-016 | Primary montage `std32_1010` via `configs/profiles/protocol_32ch.yaml`; `std19_1020`/`test8` remain tested | Replacing 19-ch everywhere: breaks the robustness check and the existing montage tests for no gain |
| D-017 | Band-pass 0.5–45 Hz, 50 Hz notch with harmonics. A 50 Hz upper edge sits on the notch; 45 Hz matches the gamma band edge and stays below the notch transition | 0.5–50 Hz (contradictory); AIIMS 1–40 Hz (drops 40–45 Hz gamma the feature set uses; recorded as the alternative) |
| D-018 | One biotype registry (`knowledge_base/biotypes.yaml`) is the only list of class ids; config, labels, generator, KB, report and UI read it and tests enforce agreement | Class names in `model.yaml` (duplicated list, drift) |
| D-019 | Knowledge base v1 status DRAFT, sourced only from Tozzi 2024; unsourced fields = `[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]`; biomarker expectations carry `basis` (`literature` needs a reference; all current ones are `assumption`); DRAFT is its own watermark text | Writing EEG correlates from memory with citations (fabrication risk); keeping PLACEHOLDER (product never speaks the biotypes) |
| D-020 | Biomarker z-scores are computed against a named reference group: by default the training subjects of class `no_dysfunction` (synthetic stand-in for the protocol's healthy-control norm), configurable to the whole training cohort; the group and n are printed in the report | Whole training cohort only (z-scores then mix every biotype and say little) |
| D-021 | `preprocess_hash` includes montage content (channels, aliases, position names, template); the features hash includes regions and homologous pairs | Name-only hashing (silent stale caches) |
| D-022 | `features.node_definition: electrode | region` — region mode averages node features and inter-region connectivity over the montage regions. Documented as a sensor-level proxy; no source localisation, no subcortical claims | sLORETA-style source step (not honest without individual anatomy and real data) |
| D-023 | Results bundle per run; paired comparisons on out-of-fold predictions (fusion vs best single branch) and on the test set only for pre-registered models (fusion vs best baseline); pooled out-of-fold temperature (I-014); log-loss early-stopping monitor in the protocol profile (I-015); multi-seed shuffle controls (I-013) | Evaluating every branch on the test set (breaks the pre-registered policy) |
| D-024 | `train.small_class_policy: refuse | drop | merge:<into>`; class weights from subject counts; every drop/merge is written to the bundle and the report | Silent stratification fallback only |
| D-025 | Orchestration: one attempt to run n8n without system changes; a tested `scripts/watch_folder.py` with the same stage sequence and error semantics; the n8n JSON stays importable and validated | Claiming n8n works from structure alone |
| D-026 | Keep the vanilla-JS UI (ES modules, JSDoc `// @ts-check`, Node's built-in test runner for pure helpers — no npm install), no build step, assets served by FastAPI | Vite + TypeScript: adds a toolchain, lockfile and build artefacts; npm proved unreliable on this machine; the security properties are easier to audit in plain modules |
| D-027 | Runs become asynchronous with real stage progress (`queued → validate → preprocess → features → model → recommendation → report`) and cancellation between stages; the synchronous endpoints stay for n8n and scripts | WebSockets (extra moving part for no benefit at this scale) |
| D-028 | Privacy hygiene: pseudonymous subject ids only (no file names in logs/records beyond a hash), uploads deleted after the run (`api.keep_uploads`), SHA-256 of every input and checkpoint in the run record and bundle manifest | — |
| D-029 | Retire the hand-written stage-wise n8n workflow; the generated automation workflow is the single orchestration artefact (I-016 already noted the stage-wise one doubled the work) | Keeping two workflows (drift, the inconsistency the audit found) |

## 7. Work plan (stages, adjusted from the prompt)

Each stage ends with: tests, new scripts run, a commit, a PROGRESS entry, a gate summary.

* **Stage 0 — baseline and hygiene.** Progress invariant; generated docs; montage-content hashes; GCN
  `pyg` switch; small fixes; retire the parallel-draft folder and the stage-wise workflow; dev tooling
  (`requirements-dev.txt`: ruff, mypy, hypothesis, pre-commit, all pinned), `scripts/tasks.py` task runner
  (`check`, `test`, `lint`, `typecheck`, `docs`, `demo`) plus a thin `Makefile`, local pre-commit hooks;
  `tasks.py check` is the prompt's `make check`. Gate: green suite, `tasks.py check` passes.
* **Stage 1 — protocol alignment.** Profiles, filter decision, 1000 Hz/512 Hz 10-min benchmark with
  hotspot optimisation, `node_definition`, docs. Gate: a 32-ch end-to-end run on synthetic data.
* **Stage 2 — biotypes.** Registry, generator, label providers (incl. the protocol's hierarchical
  clustering), DRAFT knowledge base, agent evidence with the reference group, report notes, regenerated
  cohorts and models. Gate: registry/labels/KB/report/UI consistent, safety tests green.
* **Stage 3 — evaluation bundle.** Gate: one reproducible results folder with every required artefact.
* **Stage 4 — benchmark.** Gate: benchmark script + table; simulated raters watermarked.
* **Stage 5 — orchestration.** Gate: a recorded successful run (n8n or the fallback, labelled as such).
* **Stage 6 — front end.** Gate: every screen driven in a real browser, screenshots, UI tests.
* **Stage 7 — documentation and panel package; Phase D verification from a clean checkout; tag
  `minor-project-v1.0`.**

Out of scope (major project; stub only): Explanation Agent, RAG, Feedback/Outcome Agent, kappa validation
with psychiatrists.

## 8. Definition of done

As in the prompt's Section 10, with the n8n item satisfied by "via the n8n workflow (or the documented
fallback)", labelled as whichever actually ran.

## 9. Running log

* 2026-10-31 — Phase A complete; baseline recorded; plan written.
* 2026-10-31 — Stage 0 (gate H) committed 6ddaecd: tooling, progress invariant, D-021 hashes, n8n sanitisation fix.
* 2026-10-31 — Stages 1-2 (gates I, J) committed c62dfbe: protocol profile, 3x faster long recordings, six-biotype
  registry, DRAFT knowledge base, two safety/correctness fixes (drug names in rationales, double-counted biomarkers).
* 2026-10-31 — Stages 3, 4, 6 (gates K, L, N) committed cecd004: results bundle, automated benchmark and simulated
  raters, eight-screen UI with async runs, privacy and audit trail; seven UI/run-layer defects fixed.
* 2026-10-31 — Stage 5 (gate M) committed 85eca4d: n8n installs but needs Node 24 (not run); tested watch-folder
  fallback and `start.py --watch` demo with live evidence.
* 2026-10-31 — Provenance fix de5110b (`dirty` = tracked changes only); clean rerun of the results bundle for the
  final numbers; Stage 7 documents, version 1.0.0.
