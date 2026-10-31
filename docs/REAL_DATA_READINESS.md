# Real-data readiness

What happens when the AIIMS Patna recordings arrive, what has been tested in advance, and what must be supplied
by people rather than by code. Nothing below requires a change to model or pipeline code if the
channel-agnostic contract holds ([montage_upgrade.md](montage_upgrade.md)).

## Tested in advance

`tests/test_real_data_readiness.py` (slow test) builds a recording in the shape a clinical export is expected
to have and runs it through the **real-data profile** `protocol_32ch`:

| Property of the fixture (assumed, not specified by AIIMS) | What the test checks |
|---|---|
| EDF+, 512 Hz, 100 s | the sampling rate is read from the file (512 Hz) and resampled to 250 Hz |
| vendor labels `EEG T7-REF`, modern 10-10 names (T7/T8/P7/P8), not in montage order | all 32 channels map onto `std32_1010` through aliases and affix stripping |
| extra non-EEG channels (ECG, A1, A2) | dropped and logged, not counted as EEG |
| anonymised patient field (`X`), file name containing a person's name | the run is not marked synthetic; the subject id is the supplied pseudonym; the name appears only in the QC record's source-path field |
| | preprocessing passes QC with ≥ 40 clean epochs; features have one node per montage channel |

Through the web UI an upload never exposes its name at all (random storage name, checksum only, D-028). A file
analysed by **server path** keeps that path in its QC record, so a shared folder of real recordings should use
pseudonymous file names.

Also verified on synthetic data: 10-minute 32-channel recordings at 512 Hz and 1000 Hz
([benchmark](../reports/benchmark/SYNTHETIC_long_recording.md)); the protocol's exclusion rule
(< 40 clean epochs) rejects with a stated reason; checkpoints refuse a recording on a different montage.

## Steps when the data arrive

1. **Confirm the cap.** Read the channel names from one file:
   `python -c "from qeeg_pipeline.data.loader import load_recording; print(load_recording('file.edf')[1].ch_names)"`.
   If the layout differs from `configs/montages/std32_1010.yaml`, edit the channel list, aliases, homologous
   pairs and regions there, set `status: CONFIRMED`, and run `pytest tests/test_montage.py`.
2. **Build the cohort tables.** Put a `metadata.csv` (pseudonymous `subject_id`, optional `group`) next to the
   recordings, then
   `python scripts/build_subjects_table.py --raw-dir data/raw/<dataset> --montage std32_1010 --profile protocol_32ch`
   and read `rejected.csv` first.
3. **Preprocess and review QC with the clinical team.**
   `python scripts/preprocess_cohort.py --cohort <dataset> --profile protocol_32ch`; review
   `qc_summary.json`, the ICA decisions and the interpolated channels. Any change to filters, thresholds or ICA
   rules goes into the profile and `docs/decisions.md`.
4. **Decide the labels (D-001).** Set `train.label_provenance` (training refuses without it): `consensus`
   (clinician-assigned), `circuit_score` (from task/fMRI circuit scores if available) or `cluster_derived`
   (the protocol's hierarchical clustering, `training/clustering.py`, with its elbow, silhouette, MVN-null and
   split-half checks reported before use).
5. **Features:** `python scripts/extract_features.py --cohort <dataset> --profile protocol_32ch`.
6. **Train and evaluate:**
   `python scripts/run_experiments.py --profile protocol_32ch --cohort <dataset>` writes the full results bundle
   (D-023). Check the class counts and the small-class policy (D-024), the shuffled-label controls, and the CI
   of the primary endpoint before reading anything else.
7. **Normative reference.** Fit reference statistics on healthy controls when they exist
   (`scripts/fit_reference_stats.py --run experiments/<bundle> --cohort <dataset> --profile protocol_32ch --reference-group <group>`); until then the report names the stand-in group.
8. **Knowledge base.** A clinician reviews `knowledge_base/subtype_profiles.json`
   ([knowledge_base_howto.md](knowledge_base_howto.md)); `agent.mode: clinical_review` loads only a fully
   VERIFIED file; the watermark disappears only then, and only for non-synthetic data.
9. **Serve and benchmark.** `python start.py --run experiments/<bundle>`; then
   `python scripts/benchmark_automated.py --bundle experiments/<bundle>` and a real rating round with
   `scripts/manual_rating_template.py export` / `ingest`.
10. **Write-up.** Quote only real-data bundles; keep every synthetic number labelled as a software check.

## Must be supplied by people

| Item | Who |
|---|---|
| Recordings exported in an anonymised format, and the cap layout | AIIMS Patna EEG laboratory |
| Ethics approval and consent covering software analysis | institution |
| Labels or the decision to derive them by clustering (D-001) | supervising clinicians |
| Normative healthy-control recordings | AIIMS Patna |
| Review and sign-off of every knowledge-base field | psychiatrist |
| Rating sheets for the agreement study (Cohen's kappa) | psychiatrists / EEG technicians |
| Security measures for patient data (accounts, encryption, retention) | institution IT |
