# What to do the day MODMA and TDBRAIN arrive

Everything below is prepared. Nothing needs to be written; things need to be run, in this order, and each step has a stop rule.
Do not look at any biotype result before step 4 is finished and committed.

## 0. Put the files in place (you)

- Download to a drive with free space (TDBRAIN is about 15 GB, MODMA several GB). Do not put the files inside a git-tracked folder.
- Suggested layout: `D:/qeeg_data/tdbrain/` (BIDS folders + `participants.tsv`) and `D:/qeeg_data/modma/` (the resting `.mat`, the dot-probe
  `.raw` and the clinical spreadsheets).
- Record the access terms you accepted (MODMA EULA, TDBRAIN data use agreement) in `docs/biotype_replication/WORK_LOG.md`.

## 1. Intake check (read-only, a minute or two)

```powershell
python scripts/biotype_intake_check.py --dataset tdbrain --path D:/qeeg_data/tdbrain
python scripts/biotype_intake_check.py --dataset modma   --path D:/qeeg_data/modma
```

Each writes `docs/biotype_replication/intake_<dataset>.md` and `.json`. It compares the real files with what the protocol assumes:
TDBRAIN: 26 channels, 500 Hz, eyes-open/closed files, no task EEG, columns of `participants.tsv`. MODMA: file counts by name prefix
(0201 patients, 0203 controls), readable resting `.mat` (channel count, rate, amplitude scale), dot-probe marks per block.

**Stop rule.** A `fail` item means an assumption in `configs/biotype_protocol.yaml` is wrong for that dataset. Fix the protocol (add an
entry under `amendments` with the reason and bump `protocol_version`) or drop the dataset. A `warn` item is read and written down.

## 2. Things the paper could not tell us, to confirm from the files

| Item | Where it shows | If different |
| --- | --- | --- |
| MODMA `.mat` variable names and the number scale (uV assumed) | intake: "resting file readable" | adjust `read_modma_resting_mat(scale_to_volts=...)` |
| MODMA channel names inside the files (E1..E128 assumed) | intake / first read | add a channel mapping in the montage file |
| MODMA dot-probe cue marks (`fcue`, `scue`, `hcue` assumed) | intake: "dot-probe cue marks" | edit `CUE_MARKS` and note it in the work log |
| TDBRAIN eye-channel names (paper: VPVA, VNVB, HOHL, HNHR) | intake: "non-EEG channels" | edit `eog_bipolar` in `dataset.yaml` |
| TDBRAIN `participants.tsv` column names (not listed in the paper) | intake: "participants.tsv" | add the real name to `_TDB_COLUMNS` in `circuits/readers.py` |
| Clinical scales in MODMA (PHQ-9 / GAD-7 / BDI-II expected) | the clinical spreadsheets | write the column names down |

## 3. Bring the recordings into the pipeline

TDBRAIN goes through the project's normal onboarding (no code change):

```powershell
python scripts/onboard_dataset.py new tdbrain
copy docs\biotype_replication\templates\tdbrain.dataset.yaml data\datasets\tdbrain\dataset.yaml
# copy or link the eyes-closed .vhdr/.vmrk/.eeg triplets into data\datasets\tdbrain\recordings\
python scripts/onboard_dataset.py check tdbrain
```

MODMA resting `.mat` files are read by `qeeg_pipeline.circuits.readers.read_modma_resting_mat` (MODMA is not a format the onboarding scans);
the dot-probe `.raw` files by `read_modma_dotprobe_raw` + `task_pipeline.block_trials`. The profiles `biotype_tdbrain` and `biotype_modma`
hold the cleaning settings; the cortical operators for both caps are already built (`configs/cortical/`).

## 4. Before any biotype result

0. One command runs a whole dataset from a CSV manifest (`subject, file, site, is_control`), resumable and writing a report:
   `python scripts/biotype_run_cohort.py --manifest <manifest.csv> --profile biotype_tdbrain --out data/interim/biotype/tdbrain`
1. Run the cleaning and circuit scoring on every recording; list rejected recordings and the reason (never silently skip).
2. Check gate G1 (reliability) on TDBRAIN eyes open vs eyes closed and apply the measure-selection rule in the protocol.
3. Compute the site-effect fraction before and after ComBat (`circuits.harmonize.site_variance_fraction`).
4. Commit the protocol with any amendments. From here the rules are frozen.

## 5. Then

G2 to G5 on MODMA and TDBRAIN, then **one** ICMR run (G6), then the application, thesis, presentation and one-page summary.

## What this will and will not give you

- Individual hard labels are weak: in the simulation study (`power_analysis.md`) a person is confidently labelled for a minority of the true
  members of biotype 1 and 2, and for few of biotype 3. Expect most people to be "unresolved" with the plausible biotypes listed.
- Group-level statements (profiles of groups, differences between groups, how datasets compare) are the safer way to present results.
- Biotypes 4 and 5 stay unmeasurable without Go/NoGo EEG. If your guide finds such data, the protocol gets an amendment; until then
  they are reported as framework only.
