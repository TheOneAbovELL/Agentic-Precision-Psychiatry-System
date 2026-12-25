# Intake check: tdbrain

Overall: BLOCKING PROBLEM, see the failed items

| check | status | detail |
| --- | --- | --- |
| recordings | pass | 2778 resting recordings; eyes closed 1391, eyes open 1387, unlabelled 0 |
| sampling rate | pass | rates found: {500.0: 40} (paper: 500 Hz) |
| 26 EEG channels | pass | all checked headers contain the 26 channels |
| non-EEG channels | pass | to be listed in dataset.yaml (eog_bipolar / ignore_channels): ['Erbs', 'HNHR', 'HPHL', 'Mass', 'Status', 'VNVB', 'VPVA'] |
| participants.tsv | fail | not found |
| task EEG | warn | task files present, the protocol assumed none: ['sub-XXXXXXXX_ses-1_task-oddball_channels.tsv', 'sub-XXXXXXXX_ses-1_task-oddball_eeg.bdf', 'sub-XXXXXXXX_ses-1_task-oddball_eeg.json'] |
