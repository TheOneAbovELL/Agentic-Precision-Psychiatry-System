# Mid-session audit (after Block C) — 2026-10-12

An independent reviewer agent was given only the repository and the section-3 contract and asked to
find channel-count assumptions, leakage risks, correctness bugs, untested paths and wrong docs. It
read code, not docstrings, and verified against MNE 1.13.2. Every finding is listed with what was done.

## High — both fixed

| # | Finding | Fix | Test |
|---|---|---|---|
| 1 | Subject identity guessed from file names; two files of one person become two "subjects" (leaks a GroupKFold); two accepted files with one `subject_id` overwrite each other's `npz`/QC silently | `build_subjects_table`: NaN-safe `subject_id`, loud warning when IDs are inferred, **second file for a subject is rejected** with a reason unless a `session` column disambiguates; `preprocess_cohort` refuses a `subjects.csv` with repeated subject(/session) ids; outputs are named `<subject>_<session>` when a session exists | `test_second_file_for_one_subject_is_refused_unless_session_given`, `test_blank_subject_id_falls_back_to_filename_not_nan`, `test_duplicate_subject_ids_refused_and_limit_is_round_robin` |
| 2 | One odd recording aborts the whole cohort: `ValueError`/MNE `RuntimeError` escaped `preprocess_recording` | Nyquist and too-short checks now raise `PreprocessingError`; a final `except Exception` logs the traceback and records `status: rejected, stage: preprocess` | `test_unexpected_exception_becomes_a_rejection`, `test_too_short_recording_is_a_clear_error`, `test_bandpass_above_nyquist_is_rejected` |

## Medium — all fixed

| # | Finding | Fix |
|---|---|---|
| 3 | No `Fp` channel → ICA substituted an arbitrary electrode as EOG proxy and still removed components | EOG rule is **disabled** (loud warning) when no proxy exists; `eog_proxy_channels` re-enables it; a warning also fires when ICA has no active criterion at all |
| 4 | pandas NaN truthy → blank ids merge into subject `"nan"` | `pd.isna` check (see #1) |
| 5 | SYNTHETIC label stopped at `metadata.csv`; processed files and headers carried no marker | `to_raw` sets `subject_info.his_id = "SYNTHETIC"` (into EDF/FIF headers); `synthetic` column propagates to `subjects.csv`, `QCRecord`, `npz` and `qc_summary.json` |
| 6 | Epoch-stage rejection lost its evidence (`epochs_total` None) | `make_epochs` attaches its `StepLog` to the exception; the QC record keeps counts and drop reasons |
| 7 | D-011 windowed medians untested; a no-mutation assertion was a tautology | `test_transient_burst_does_not_flag_a_channel` (bursts pass, persistent noise still caught); real snapshot comparison; false-positive tolerance tightened to 2 % |
| 8 | Docs claimed r > 0.5 repair and loader use of `reduce_montage`; checkpoint checks described as built | `docs/preprocessing.md`, `docs/montage_upgrade.md` corrected |

## Low — fixed now

- `n_classes` no longer has a code default (YAML must set it); `data.montage` already had none.
- `config_hash` scope: processed artifacts also carry `preprocess_config_hash` = hash of `data`+`preprocess`
  sections only, so an API port change does not invalidate them (test asserts both properties).
- `synthetic.py` EDF fallback only on `ImportError`; `synthetic_config.json` records `file_formats_written`.
- `ica.py` no longer swallows the explained-variance exception silently.
- `montage/core.py`: missing `name`/`channels` → `MontageError`; unused variable removed. `epoching.py` unused helper removed.
- `preprocess_cohort(limit=N)` is round-robin across groups (a small dev run contains every class).
- `filtering.py` checks the band-pass edge against the *target* Nyquist too; docstring on 60 Hz regions corrected.
- Loader note no longer promises interpolation when `bad_channels.interpolate` is false; `npz` stores remaining `bads`.
- Scanner now tokenizer-based (numbers in code only), covers `19` and `32`, scans `tests/` too, has an
  explicit `# not-a-channel-count` opt-out (used twice: `2**32`, a `torch.arange(32)` fixture), and is itself tested.
- `tests/test_environment.py` GCN check takes its node count from a montage.
- README status lines updated; `docs/configuration.md` no longer claims "no magic numbers".

## Low — logged, not changed (with reason)

| Finding | Why left | Where tracked |
|---|---|---|
| Flat threshold appears in `data.validation` and `bad_channels` | Intentional: validation rejects a file that is mostly flat; the detector repairs a few flat channels in an accepted file. Documented in `docs/preprocessing.md`. | — |
| Engineering defaults for band-pass / epoch length / `hf_cut_hz` in Pydantic models | Base YAML files set all of them explicitly; a deleted key falling back is acceptable for a dev tool, and `docs/configuration.md` now says so. | — |
| Synthetic artifact targets by channel-name prefix (`FP`, `F`, `T`) rather than montage regions | Generator-only code; regions would be cleaner. | IMPROVEMENTS I-005 |
| ICLabel designed for 1–100 Hz, data is 1–45 Hz | Second opinion only; revisit for real data (fit ICA on a 1–100 Hz copy). | IMPROVEMENTS I-006 |
| `PSD_FMAX_HZ = 45`, `nperseg = 2·fs` literals in plotting/QC code | Plot limits, not channel/rate assumptions. | — |
| Channels lacking template positions get `neigh_corr = 1.0` | Cannot occur: `dig_montage` raises for a channel without a position. | — |
| File-declared `bads` kept only when channels are missing | Real-data loader behaviour to decide in Phase 1 with the actual files. | OPEN_QUESTIONS Q-08 |

## Verified OK by the reviewer

No cross-subject fitting anywhere yet; RNGs seeded; file discovery sorted; steps copy inputs; MNE's
average reference excludes `bads`, so zero-filled missing channels do not poison the reference; EDF
byte-identity and metadata columns tested.

**After fixes:** 176 tests pass, coverage 94 %.
