# Assumptions

Every assumption the agent made without owner confirmation. `ASSUMED` until the owner confirms,
then `CONFIRMED` (or superseded, with a pointer to the decision).

| ID | Assumption | Why | How to change it | Status |
|---|---|---|---|---|
| A-001 | Python 3.13.3 is used instead of the requested 3.11 | Only 3.13 is installed; MNE 1.13, PyTorch 2.14 CPU, PyG 2.8 and antropy all install and import on it | Install 3.11, recreate the venv at `%USERPROFILE%\.venvs\eeg-minor`, `pip install -r requirements.txt -r requirements-optional.txt -e .` | ASSUMED (Q-06) |
| A-002 | Code lives in `src/qeeg_pipeline/` rather than flat top-level packages | Required for a clean editable install and to stop tests importing uninstalled local folders by accident | Not recommended; would need a path change in every import | ASSUMED |
| A-003 | Virtual environment lives outside the repo (`%USERPROFILE%\.venvs\eeg-minor`) | Repo is inside OneDrive; syncing ~1.5 GB of site-packages is slow and conflict-prone | Create `.venv` in the repo (already git-ignored) | ASSUMED |
| A-004 | Mains frequency 50 Hz by default | Project is in India | `preprocess.notch_hz` in config | ASSUMED (Q-09) |
| A-005 | Both shipped montages (`std19_1020`, `std32_1010`) are marked `status: ASSUMED` | The clinical montage is not confirmed (Q-01); the 32-channel list is one common layout, real caps differ | Edit the YAML `status` to `confirmed` once the guide confirms, or add a new montage file | ASSUMED |
| A-006 | Default synthetic sampling rate 250 Hz, target_fs 250 Hz, 2 s epochs | Sprint prompt defaults; sampling rate is never assumed for real files (read from headers) | `configs/synthetic.yaml`, `configs/preprocess.yaml` | ASSUMED |
| A-007 | Repo root is the `Minor Project` folder (the Master Prompt's `project/`) | Folder already existed | Move the folder (Q-10) | ASSUMED |
| A-008 | Electrode 3-D positions come from MNE's bundled `colin27_1005` template | `standard_1005` is deprecated in MNE 1.13 and removed in 1.14; positions are needed only for bad-channel interpolation and plots, never for features | `position_template` in each montage YAML | ASSUMED |
| A-009 | Block G frontend checks were made in the desktop app's built-in Chromium pane (D-015), not Playwright/Chrome | Playwright not installed, Docker absent, no large downloads allowed | Repeat the README "Run the UI" steps in any browser; `docs/progress/ui/` shows what was seen | ASSUMED |
| A-010 | `api.max_runs = 500` run records are kept per server (new option) | The draft kept every record forever; 500 is enough for a demo and keeps `/api/runs` listings fast | `api.max_runs` in `configs/api.yaml` / overrides | ASSUMED |
| A-011 | The synthetic classes encode this project's sensor-level proxies for each biotype (configs/synthetic.yaml), and the knowledge base's qEEG expectations were written from the same assumptions | No real biotype-labelled EEG exists; the six-class pipeline still has to run end to end | Replace with real labelled data (docs/REAL_DATA_READINESS.md); on synthetic data an expectation "match" is true by construction | ASSUMED |
| A-012 | Synthetic z-scores use the training subjects of class `no_dysfunction` as the reference group (D-020) | The protocol's healthy-control norm does not exist yet | `agent.reference_group`; real data: all training subjects until the normative cohort exists | ASSUMED |
| A-013 | Protocol profile values where the problem statement and the AIIMS PDF differ: 0.5-45 Hz (not 1-40 Hz), 250 Hz, >= 40 clean 2 s epochs, +-100 uV, Welch 2 s windows (D-016, D-017) | The problem statement is the declared source of truth; the PDF's values are logged as alternatives | `configs/profiles/protocol_32ch.yaml` | ASSUMED |
| A-014 | ICA is fitted on at most 40 000 samples (`ica.max_fit_samples`) for long recordings | ~20-30 x components^2 samples is the common EEGLAB rule of thumb; the fit time stops growing with recording length | `preprocess.ica.max_fit_samples` (null = no cap) | ASSUMED |
