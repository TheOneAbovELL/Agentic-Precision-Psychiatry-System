# Real-data readiness

What happens when real recordings arrive (the EEG department's protocol recordings, ICMR or another hospital's
data, a public set such as TDBRAIN), what has been tested in advance, and what must be supplied by people rather
than by code. The procedure itself - folder, participant sheet, check, train - is in
[DATA_INTEGRATION_GUIDE.md](DATA_INTEGRATION_GUIDE.md); none of it changes code.

## Tested in advance

| Situation (fixture; the signal is synthetic, the file layout imitates real exports) | Test |
|---|---|
| EDF+ at 512 Hz, vendor labels `EEG T7-REF`, modern 10-10 names, non-montage order, extra ECG / A1 / A2, anonymised patient field, a person's name in the file name | `tests/test_real_data_readiness.py` (slow): mapped onto `std32_1010`, aux channels dropped and logged, not marked synthetic, the name appears only in the QC record's source path, ≥ 40 clean epochs |
| BrainVision (`.vhdr/.vmrk/.eeg`) with a BIDS `channels.tsv` typing ECG and EOG channels | `tests/test_eog_formats.py`: read, typed, EOG kept for ICA |
| TDBRAIN-style eye channels VPVA / VNVB / HPHL / HNHR and further non-EEG channels (Erbs, OrbOcc, Mass) | rejected with the exact `dataset.yaml` fix; with `eog_bipolar` + `ignore_channels` accepted and ICA uses the bipolar VEOG / HEOG |
| Recorded VEOG / HEOG channels in a FIF file | preprocessing records `ica_eog_source: recorded` |
| A drop-in data set folder with an Appendix-1 participant sheet, a stray file, a corrupt file, a row without consent | `tests/test_onboarding.py`, `tests/test_participants.py`: READY TO TRAIN, the stray / corrupt / unconsented files listed with reasons; identifying columns and mixed label sources BLOCK |
| A cap no montage file knows (TDBRAIN-like 26 channels) | onboarding generates the montage and builds its cortical operator (slow test) |
| One-command training of a drop-in data set to a served model, with the HAM-A / MADRS analysis | `tests/test_onboarding.py` (slow) |
| 10-minute recordings at 512 Hz and 1000 Hz | [benchmark](../reports/benchmark/SYNTHETIC_long_recording.md) |
| A checkpoint refuses another montage, another preprocessing, another feature config or another cortical operator | regression tests |

Through the web UI an upload never exposes its name (random storage name, checksum only, D-028). A file analysed by
**server path** keeps that path in its QC record, so a shared folder of real recordings should use pseudonymous
file names.

## Steps when the data arrive

1. Create the data set, copy the recordings, fill `participants.csv` (IDs only) - guide sections 2-4.
2. `check` and fix what the report lists until READY TO TRAIN (guide section 6). If the cap is new, confirm the
   generated montage file's pairs and regions with the EEG department and set its `status: CONFIRMED`.
3. Review QC with the clinical team: `data/processed/ds_<name>/qc_summary.json`, the ICA decisions and the
   interpolated channels. A change to filters, thresholds or ICA rules is a protocol decision: it goes into
   `configs/profiles/protocol_32ch.yaml` **and** `docs/decisions.md`, never silently.
4. Labels (D-001): clinician-assigned (`label_source: clinical_consensus`), circuit scores, or the protocol's
   hierarchical clustering (`training/clustering.py`) whose clusters clinicians then map to biotypes
   (`cluster_derived`).
5. `train` (guide section 7). Read `RESULTS.md` first: class counts and the small-class policy (D-024), the
   shuffled-label controls, the confidence interval of the primary endpoint, the HAM-A / MADRS section.
6. Normative reference: once healthy controls are a class in the data set, set `reference_group` in
   `dataset.yaml` and train again; until then the report names the stand-in group.
7. Knowledge base: a clinician reviews `knowledge_base/subtype_profiles.json`
   ([knowledge_base_howto.md](knowledge_base_howto.md)); `agent.mode: clinical_review` loads only a fully VERIFIED
   file; the watermark disappears only then, and only for non-synthetic data.
8. Serve and benchmark: `python start.py`; `python scripts/benchmark_automated.py --bundle experiments/<bundle>`;
   a real rating round with `scripts/manual_rating_template.py export` / `ingest`.
9. Write-up: quote only real-data bundles; keep every synthetic number labelled as a software check.

## Must be supplied by people

| Item | Who |
|---|---|
| Recordings exported in an anonymised format, and the cap layout | EEG department |
| Ethics approval and consent covering software analysis | institution |
| The filled participant sheet (Appendix-1), HAM-A and MADRS ratings | treating clinicians / research assistants |
| Labels or the decision to derive them by clustering (D-001) | supervising clinicians |
| Normative healthy-control recordings | EEG department |
| Review and sign-off of every knowledge-base field | psychiatrist |
| Rating sheets for the agreement study (Cohen's kappa) | psychiatrists / EEG technicians |
| Security measures for patient data (accounts, encryption, retention) | institution IT |
