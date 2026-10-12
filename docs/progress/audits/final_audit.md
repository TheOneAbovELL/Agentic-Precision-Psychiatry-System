# Final audit and safety review — 2026-10-12

An independent reviewer agent (read-only; repo + the §3 contract + the safety checklist) reviewed every
block built after the mid-session audit. Every finding and what was done:

## High — all fixed (regression tests in `tests/test_audit_fixes.py`)

| # | Finding | Fix | Test |
|---|---|---|---|
| H1 | `/report` trusted client-posted `mode`, `knowledge_base_status`, `synthetic` and treatment text: a forged body could obtain an unwatermarked report with invented treatment text under the real disclaimer | `/report` now verifies the posted recommendation against the **server's** knowledge base (hash, status, mode, the record's four clinical fields, the disclaimer) → 409 on any difference; the watermark decision is made from the server's own KB state (`render_report(kb_verified=...)`), and the data counts as synthetic if either the prediction or the recommendation says so | `test_report_rejects_forged_provenance_or_treatment_text` |
| H2 | Path traversal through `subject_id` (processed/QC/log file names) and `output_name` (report path) | `utils/names.py::safe_name` (`[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`, no `..`) applied in `preprocess_recording`, the agent log, the API models (422) and the report path | `test_unsafe_names_rejected`, `test_preprocess_refuses_traversal_subject_id`, `test_api_rejects_traversal_in_names` |
| H3 | Rationale validator skipped the diagnosis/certainty checks whenever the mandated phrase "not a clinical certainty" appeared; treatment vocabulary missed antidepressant / medication / TMS / theta burst / DLPFC / stimulation / neurofeedback; allowed-term check was a substring test (`ect` ⊂ `selective`) | Diagnosis/definitely/certainly checked unconditionally; the allowed phrase is stripped before the "certain" check; vocabulary extended; allowed terms matched as whole words/phrases; stimulation parameters (Hz, mA, pulses) rejected like doses. The template was reworded so it passes its own validator | `test_validator_catches_diagnosis_next_to_the_allowed_phrase` |

## Medium — all fixed

| # | Finding | Fix |
|---|---|---|
| M1 | `synthetic` never read from the file header, so an n8n run (which sends no flag) would produce an unmarked report | `preprocess_recording` reads the generator's `subject_info.his_id == "SYNTHETIC"` mark; test `test_synthetic_flag_comes_from_the_file_header`, `test_predict_marks_generator_files_synthetic_without_a_flag` |
| M2 | Reference statistics from another montage or knowledge base gave silent wrong z-scores | `RecommendationAgent` refuses stats whose `montage` / `kb_hash` differ; test `test_reference_stats_from_another_montage_or_kb_are_refused` |
| M3 | The held-out test set was evaluated 14 times (every branch subset, every ablation) while the note said "one evaluation" | `run_experiments.py` evaluates the test set only for the three baselines, the pre-registered full fusion model and the robustness run; branches/pairs/ablations are CV-only and the note says so. Experiments re-run. |
| M4 | Early stopping maximised any monitor, so `monitor: log_loss` would pick the worst epoch | Minimised monitors handled by sign, allowed set validated; test `test_minimised_monitor_selects_the_lowest_loss_epoch` |
| M5 | n8n error file name used the raw node name (`Valid?` is illegal on Windows) | Sanitised in the Code node; test `test_n8n_error_filename_is_sanitised` |
| M6 | `agent.disclaimer` was an arbitrary string | Config validator requires the canonical sentence; test `test_disclaimer_cannot_be_changed_...` |

## Low — fixed

`model.class_names: null` now really reads the class order from the knowledge base (`run_baselines.py`,
`run_experiments.py`); `KnowledgeBase` enforces the mode rule in its own validator (no bypass by direct
construction / `create_app(kb=)`), `source_document.verified_on` required; feature dictionary gained
`conn_strength_*` / `conn_global_*` and the backend note; bare `ValueError`s are no longer mapped to 400
(they surface as 500 with the request id); `/health.checkpoint_loaded` now means the checkpoint was
loaded and verified at start-up; PDF toolchain failures (e.g. missing GTK) are caught and logged;
`labels.py` raises `LabelError` on conflicting duplicate labels and missing feature rows; bootstrap
macro-F1 passes `labels=`; `inference.py` no longer leaks `mkdtemp` folders (work dir under `api.work_dir`);
unused `term_in_text` removed; README no longer claims "no magic numbers".

## Low — logged, not changed

| Finding | Why |
|---|---|
| n8n runs `/preprocess` + `/features` and then `/predict` redoes both | Kept: the per-stage calls exist so a failing stage is named in the error branch; `/predict` is self-contained by design. Cost is seconds. (I-016) |
| n8n and the API must share a filesystem (`html_path`) | Documented in `docs/n8n_setup.md`; a remote deployment would return the HTML body instead. (I-016) |
| `LlmConfig.temperature` unused for current models | Documented in the config comment; kept for other providers. |
| Shuffle-control tolerance in the unit test (`< 0.15`) | The unit test checks the mechanism on 90 blob subjects; the cohort-level control is reported with its sd (I-013 proposes multi-seed). |
| Baselines call `FeatureScaler.fit(x, f.train, train_subjects=f.train)` (tautological guard at that call site) | The guard exists for callers that could pass the wrong rows; the instrumented spy test proves what the baselines actually fit on. |
| `fusion.py` branch-dropout index on a CUDA tensor | CPU-only project; noted for a GPU port. |

## Safety review verdicts (with evidence)

| Check | Verdict | Evidence |
|---|---|---|
| (a) The LLM can never select a treatment | **PASS** | Treatment fields copied verbatim from the record before any LLM call (`agent.py`, `Recommendation` built from `profile.*`); free text validated for foreign treatment terms, doses and stimulation parameters, with template fallback; `/report` refuses posted text that differs from the server's record (H1) |
| (b) No clinical text outside the placeholder profile | **PASS** | Reviewer grep: only dataset descriptions in `docs/decisions.md`, adversarial test fixtures, and the validator's blocklist |
| (c) Every output carries the disclaimer | **PASS** | `Recommendation.safety_disclaimer` from a config value that must contain the sentence (M6); `check_report` fails without it; `/report` refuses a different one |
| (d) Model confidence never presented as certainty | **PASS** | `model_confidence_note`, template sentence, `check_report` requires "not clinical certainty"; the validator rejects certainty claims |
| (e) Placeholder and synthetic outputs always watermarked | **PASS** (after H1/M1) | `kb.watermark` unless VERIFIED in clinical_review; generator files carry a header mark the pipeline reads; the API decides from its own KB state |
| (f) No citation invented | **PASS** | KB references are `[REFERENCE PENDING]`; method citations in the registry are classic papers; dataset DOIs were web-verified and are marked as such |
| (g) clinical_review cannot be entered with unverified content, no override | **PASS** | Enforced in the loader **and** in the model's own validator (no direct-construction bypass); tests |

Suite after fixes: 289 passed (default), coverage reported at Gate F.
