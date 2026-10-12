# What to do when the real data arrives

A checklist for the owner. Each step names the file or command; nothing here needs model code changes
if the channel-agnostic contract held (see `docs/montage_upgrade.md`).

1. **Confirm the montage with the guide.** Read the channel names from one real file:
   `python -c "from qeeg_pipeline.data.loader import load_recording; print(load_recording('path/to/file.edf')[1].ch_names)"`.
2. **Add a montage YAML** in `configs/montages/` if the real layout differs from `std19_1020` /
   `std32_1010` (order, names, aliases, pairs, regions); set `status: CONFIRMED` once the guide agrees;
   add its name to `MONTAGES` in `tests/test_montage.py`; run `pytest tests/test_montage.py`.
3. **Point the loader at the data.** `configs/data.yaml`: `montage`, `sampling_rate_hz` (if the dataset
   fixes one), `min_duration_s`, `validation.*`; put a `metadata.csv` with `subject_id` (and `session`
   if several files per person) next to the recordings. Then
   `python scripts/build_subjects_table.py --raw-dir data/raw/<dataset> --montage <name> --profile <profile>`
   and read `rejected.csv` before anything else.
4. **Decide the real preprocessing values** (Master Prompt Phase 2) in a new profile
   `configs/profiles/<dataset>.yaml`: mains frequency, band-pass, bad-channel thresholds, ICA rule,
   epoch length, rejection, minimum clean epochs. Every choice goes in `docs/decisions.md`.
   `python scripts/preprocess_cohort.py --cohort <dataset> --profile <profile>` and review the QC
   plots and `qc_summary.json` with the guide. Regenerate `docs/preprocessing.md` numbers.
5. **Check the label source (D-001)** and the **subtype source (D-003)** are settled. Fill
   `knowledge_base/subtype_profiles.json` per `docs/knowledge_base_howto.md`; set
   `model.class_names` to its ids (order = class order); have the guide review; keep `agent.mode:
   development` until it is fully VERIFIED.
6. **Features:** `python scripts/extract_features.py --cohort <dataset> --profile <profile>`; confirm the
   band edges against the subtype source; decide connectivity backend/epoch length for real data
   (see D-012 and I-008).
7. **Labels and splits:** set `train.label_source` (`file` with the label column, or `rule` with
   `train.label_rules_path`, or `cluster`); run `python scripts/run_baselines.py --cohort <dataset>`;
   check the class distribution and the **shuffled-label control** before trusting anything.
8. **Retrain and re-run ablations:** `python scripts/run_experiments.py --cohort <dataset> --profile <profile>`
   (several seeds for the final comparison; report mean ± sd); then
   `python scripts/fit_reference_stats.py --run experiments/<run> --cohort <dataset>`.
9. **Replace placeholder profiles** and switch `agent.mode: clinical_review` only when
   `load_knowledge_base(..., "clinical_review")` passes; the report watermark disappears only then
   *and* only for real (non-synthetic) data.
10. **Serve:** set `api.checkpoint_path` and `api.reference_stats_path` to the new run; start uvicorn;
    `python scripts/run_pipeline.py --file <real recording>`; then the n8n workflow (`docs/n8n_setup.md`).
11. **Benchmark:** `python scripts/benchmark.py --cohort <dataset> --run experiments/<run>` and fill in the
    manual-workflow times measured with a clinician (RQ4).
12. **Write-up:** answer RQ1–RQ5 from the real-data tables only; keep every SYNTHETIC result labelled
    as a plumbing check; state the circularity of rule-based labels if option B was chosen.
