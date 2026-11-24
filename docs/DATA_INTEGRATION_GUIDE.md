# Data integration guide - new EEG data without code changes

This is the only document needed to bring a new data set (hospital recordings, ICMR, a public set such as
TDBRAIN) into the pipeline, train the models on it and serve the result. **No Python, YAML outside the data set
folder, or knowledge-base file has to be edited.** Everything below is either a file you put into one folder or
a button / one command.

> For an assistant (GitHub Copilot or similar) asked to "integrate the new data": follow the steps below and the
> rules in [What must not be changed](#what-must-not-be-changed). The pipeline validates every input and says
> exactly what to fix; fix the DATA (files, participant sheet, `dataset.yaml`), never the code.

## 1. What you need

| Item | Notes |
|---|---|
| Recordings | resting state, eyes closed (the protocol: 10 min, 32 channels, ~1000 Hz). Any sampling rate, length and cap are read from the files; formats `.edf .bdf .gdf .vhdr` (BrainVision) `.set` (EEGLAB) `.fif`, or `.csv` + `.json` sidecar. Any folder layout; BIDS works. |
| Participant sheet | `participants.csv` - the Appendix-1 Sociodemographic and Clinical Profile Sheet as a table, one row per recording. **Participant ID only**: a sheet with name, phone, address, e-mail, Aadhaar, UHID/MRN or date-of-birth columns is refused. |
| Ethics / consent | your responsibility; rows with `consent_obtained = no` or `inclusion_confirmed = no` are excluded automatically. |

## 2. Create the data set

Either the web UI (`python start.py`, then *Advanced -> System Information -> Data sets*), or

```bash
python scripts/onboard_dataset.py new aiims_patna_2027
```

This creates `data/datasets/aiims_patna_2027/` with `recordings/`, an empty `participants.csv` (every Appendix-1
column), a commented `dataset.yaml` and a README. The folder is git-ignored: patient data are never committed.

## 3. Put the recordings in

Copy the files into `recordings/` (sub-folders are fine). One file per recording session. If several runs per
participant exist (eyes open and eyes closed, several sessions), either list each in the sheet with a `session`
value, or keep only the eyes-closed runs with `file_glob` in `dataset.yaml` (example below). BrainVision needs its
three files (`.vhdr`, `.vmrk`, `.eeg`) side by side; only the `.vhdr` is listed.

## 4. Fill the participant sheet

Column reference: [participants_data_dictionary.md](participants_data_dictionary.md) (generated from the code).
The columns that matter for the pipeline:

| Column | Meaning |
|---|---|
| `participant_id` | pseudonymous id (letters, digits, `.`, `_`, `-`); required |
| `recording_file` | path of the recording relative to the data set folder, e.g. `recordings/P001.edf`. May be left empty for BIDS files named `sub-<participant_id>_...` |
| `session` | only when one participant has several recordings |
| `biotype_label` | reference biotype: a registry id (`dc_sc_ac_plus`, `ac_minus`, `nsa_pa_plus`, `ca_plus`, `ntcc_ca_minus`, `no_dysfunction`) or its label (`DC+SC+AC+`, `AC-`, `NSA+PA+`, `CA+`, `NTCC-CA-`, `DXSXAXNXPXCX`); empty = not assigned |
| `label_source` | `clinical_consensus`, `circuit_score` or `cluster_derived` - one value for all labelled rows; it is printed on every report |
| `ham_a_total`, `madrs_total` | HAM-A (0-56) and MADRS (0-60) totals; whole numbers |
| `consent_obtained`, `inclusion_confirmed` | `yes` / `no`; `no` excludes the row |

All other Appendix-1 columns (demographics, clinical history, medication, recording conditions) are optional, are
validated (coded answers such as `male`, `drug_naive`, `alert`) and are kept in the pseudonymous `clinical.csv`.
`NA`, `Not known` or an empty cell mean "not recorded". A bad value is reported with its row number and blanked,
never guessed.

## 5. Adjust `dataset.yaml` only if needed

| Key | Default | Change it when |
|---|---|---|
| `montage` | `auto` | normally never: an existing montage that matches the channel names exactly is used, else a new one is generated from the names (`configs/montages/ds_<name>_<n>ch.yaml`, status ASSUMED - check its pairs and regions once) |
| `mains_hz` | `50` | recordings from a 60 Hz country |
| `file_glob` | none | keep only some files, e.g. `"*task-restEC*"` |
| `eog_channels` | auto | EOG channels with unusual names (auto finds names/types EOG, VEOG, HEOG, LOC, ROC) |
| `eog_bipolar` | none | eye channels recorded as pairs, e.g. TDBRAIN-style `{VEOG: [VPVA, VNVB], HEOG: [HPHL, HNHR]}` |
| `ignore_channels` | none | other non-EEG channels the check reports as "extra EEG channels" (e.g. `[Erbs, OrbOcc, Mass]`) |
| `labels` | `from_sheet` | `none` to use the data only for analysis |
| `reference_group` | none | a class id of healthy controls, once they are in the data (biomarker z-scores then use them) |
| `min_duration_s` | protocol (90 s) | shorter recordings that are still usable (>= 40 clean 2 s epochs are always required) |
| `experiment_scope` | `core` | `full` adds branch pairs and the connectivity ablation (much longer on CPU) |

Example for a TDBRAIN-style export (check the channel names against your files - the report lists them):

```yaml
name: tdbrain
file_glob: "*task-restEC*"
eog_bipolar: {VEOG: [VPVA, VNVB], HEOG: [HPHL, HNHR]}
ignore_channels: [Erbs, OrbOcc, Mass]
labels: none
```

## 6. Check

*Datasets -> (your data set) -> Check data set*, or

```bash
python scripts/onboard_dataset.py check aiims_patna_2027
```

The readiness report (`_onboarding/readiness.md` in the data set folder, and on screen) ends in one verdict:

| Verdict | Meaning |
|---|---|
| READY TO TRAIN | labels with one provenance and at least two classes with >= 3 subjects each |
| READY FOR INFERENCE ONLY | recordings are usable but there are no usable labels - analyse them on the New Analysis screen or the watch folder |
| BLOCKED | the "Must be fixed" list says what to change |

Typical fixes:

| Report says | Fix |
|---|---|
| `N extra EEG channel(s) [...] not in montage` | list the non-EEG ones in `ignore_channels` / `eog_bipolar`; if they ARE EEG, the files have mixed caps - keep one cap per data set |
| `channels [...] have no standard 10-05 position` | the same: these are not EEG electrodes, list them in `ignore_channels` |
| `no row for this recording in participants.csv` | add the row (`recording_file`), or remove the file |
| `participants sheet ... has identifying columns` | delete name / contact / ID-number columns from the sheet |
| `every labelled row needs the same label_source` | use one label source for the whole data set |
| `cortical nodes: ... build_cortical_operator.py` | a NEW cap needs the anatomy template once: `python start.py --setup-anatomy` (one-time ~430 MB download), then check again |
| `duration ... shorter than minimum` / `too few clean epochs` | the recording is too short or too noisy; it is excluded, nothing to fix in the code |

## 7. Train

*Datasets -> Train models* (live log, Cancel button), or

```bash
python scripts/onboard_dataset.py train aiims_patna_2027
```

or, to train and then start the application on the new model in one go:

```bash
python start.py --train aiims_patna_2027
```

Training runs check -> preprocessing (filters, bad channels, ICA with ICLabel and the recorded EOG, 2 s epochs) ->
cortical features -> baselines, each branch, the fusion model, shuffled-label controls, calibration and the
HAM-A / MADRS association analysis, on subject-level splits. It writes one results bundle,
`experiments/bundle-ds_<name>-<date>-<id>/`, with `RESULTS.md`, figures and a manifest, and marks it as the served
model (`experiments/ACTIVE`). Expect minutes per recording for preprocessing and, for a few dozen subjects, about
an hour or more of CPU training; `--quick` is a 3-epoch smoke run to see that everything works first.

## 8. Use the trained model

`python start.py` serves the ACTIVE model. *Advanced -> System Information -> Models* lists every bundle and switches the served model
(the server restarts itself). New recordings: the **New Analysis** screen (upload, HAM-A / MADRS optional), the watch folder
(`python start.py --watch`), or the n8n workflow ([n8n_setup.md](n8n_setup.md)). Every report keeps the watermark
until a clinician has verified the knowledge base ([knowledge_base_howto.md](knowledge_base_howto.md)) and the data
are not synthetic.

## What must not be changed

These are deliberate and are enforced by tests; changing them to "make the data fit" invalidates the study:

* source code (`src/`, `scripts/`, `start.py`) and the protocol profile (`configs/profiles/protocol_32ch.yaml`) -
  a protocol change is a documented decision (`docs/decisions.md`), not a data-integration step;
* the knowledge base (`knowledge_base/`) - only a clinician signs it off; never set a status to VERIFIED for them;
* labels: never invent `biotype_label` values or a `label_source`; leave them empty when they are not known;
* the participant sheet must not contain names or contact details, and patient data must not be committed (the
  data set folder, `data/metadata/ds_*` and generated `configs/profiles/ds_*.yaml` are git-ignored).

## Checklist

1. `new` (or the UI) -> recordings into `recordings/` -> `participants.csv` filled (IDs only).
2. `check` -> fix until READY TO TRAIN (or READY FOR INFERENCE ONLY when there are no labels).
3. `train` -> read `RESULTS.md` (shuffle controls near chance, confidence intervals) before anything else.
4. `python start.py` -> Models screen shows the new bundle as served.
