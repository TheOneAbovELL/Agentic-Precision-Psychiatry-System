# Improvement proposals

Format per entry: problem, proposed change, expected benefit, cost/risk, how it will be measured,
class (safe-local / changes-results / changes-scope), status.

## I-001 Keep the venv and data out of OneDrive sync
- **Problem:** the project folder is inside OneDrive. Syncing a PyTorch venv (~1.5 GB, tens of
  thousands of files) and raw EEG data is slow, can lock files mid-write, and puts health-related
  data in a cloud folder.
- **Change:** venv at `%USERPROFILE%\.venvs\eeg-minor` (done). Recommend moving the whole repo to a
  non-synced path (e.g. `C:\dev\minor-project`) and using git + a remote for backup instead.
- **Benefit:** faster installs/IO, no sync conflicts, clearer data governance.
- **Cost/risk:** owner must move the folder once. **Class:** safe-local (repo move needs owner OK).
- **Status:** venv done; repo move proposed.
