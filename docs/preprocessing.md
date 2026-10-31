# Preprocessing

Every step is a small function `step(raw, cfg, ...) -> (new_raw, StepLog)` in
`src/qeeg_pipeline/preprocessing/`. Steps never mutate their input, take every parameter from
`configs/preprocess.yaml` (plus a profile), and return a log record that ends up in the per-subject
QC JSON. Values below are the **synthetic_dev** profile (the fast 19-channel development profile). The
**protocol profile** (`configs/profiles/protocol_32ch.yaml`, used for real data and inherited by
`synthetic_protocol32`) differs where the problem statement says so (D-016, D-032, D-033):

| Setting | synthetic_dev | protocol_32ch | Note |
|---|---|---|---|
| montage | `std19_1020` | `std32_1010` | 32-channel layout ASSUMED until the cap is confirmed |
| band-pass | 1–45 Hz | **0.5–50 Hz** | as the corrected problem statement specifies (D-032; v1 used 0.5–45 Hz, D-017) |
| EOG reference for ICA | Fp proxy | recorded EOG when present (`eog_source: auto`), else Fp proxy | VEOG/HEOG channels or bipolar pairs from `data.eog_channels` / `data.eog_bipolar` |
| feature nodes | electrodes | 68 cortical regions (template eLORETA, D-033) | the projection runs after epoching, in feature extraction |
| training epochs per subject | all | seeded 60 (`train.max_epochs_per_subject`, D-035) | evaluation always uses every epoch |
| notch | 50 Hz + harmonics | 50 Hz + harmonics | harmonics up to the input Nyquist (450 Hz at 1000 Hz input) |
| epoch rejection | 250 µV peak-to-peak | 200 µV (±100 µV, AIIMS protocol) | |
| minimum clean epochs | 10 | 40 (AIIMS protocol exclusion rule) | |
| ICA fit samples | every 2nd sample | every 2nd sample, at most 40 000 (`max_fit_samples`) | long recordings: fit time no longer grows with length |
| Welch window | 1 s (1 Hz resolution) | 2 s (0.5 Hz, AIIMS protocol) | |

The sampling rate is always read from the file: 1000 Hz (problem statement) and 512 Hz (AIIMS PDF) are both
benchmarked on 10-minute 32-channel recordings (`reports/benchmark/SYNTHETIC_long_recording.md`).

## 1. Filtering and resampling (`filtering.py`, WU-07)

Order: notch → band-pass → resample, on the continuous recording (filtering before epoching keeps
filter edge effects at the recording ends rather than inside every epoch).

| Parameter | synthetic_dev | Why |
|---|---|---|
| `notch_hz` + harmonics | 50 Hz (+100 Hz when below Nyquist) | Mains in India is 50 Hz (ASSUMED, A-004). Harmonics inside the band are notched too. |
| `bandpass_hz` | 1–45 Hz, FIR `firwin`, zero-phase | Master Prompt default. Removes slow drift (< 1 Hz, sweat/electrode) and high-frequency noise. |
| transition bands | MNE "auto": `l_trans = min(max(0.25·l, 2), l)`, `h_trans = min(max(0.25·h, 2), fs/2 − h)` → 1 Hz / 11.25 Hz at 250 Hz | Reproduced in code so the design is logged explicitly (FIR length is logged in samples and seconds). |
| `target_fs` | 250 Hz | All recordings are resampled to one rate; epoch lengths are in seconds and converted at run time. MNE low-passes before decimating (no aliasing). |

**Plain language.** A band-pass filter keeps the frequencies we study and throws away the rest. A
notch filter removes one narrow line — the electrical mains — and its multiples. Zero-phase means the
filter does not shift the signal in time, which matters for connectivity measures later.

Tests: a 50 Hz tone is reduced by > 98 % in power; 8–12 Hz alpha power changes by < 15 %; output
rate equals `target_fs` for 250→200, 500→250 and 250→250; input array is untouched.

## 2. Bad channels (`bad_channels.py`, WU-08)

Three detectors on band-passed data in µV, thresholds all in `preprocess.bad_channels`. Channel
statistics (std, high-frequency share) are **medians over `metric_window_s` = 2 s windows**, so a few
seconds of muscle or movement cannot make a healthy electrode look persistently noisy (D-011):

| Detector | Rule | synthetic_dev |
|---|---|---|
| flat | channel std < `flat_std_uv` | 0.1 µV |
| noisy | robust z of log(std) > `noisy_z` **and** std ≥ `noisy_min_ratio` × median std; or robust z of the high-frequency share (std of > `hf_cut_hz` / total std) > `hf_noise_z` **and** share ≥ `hf_min_ratio` × median | z 5 / ratio 3; z 5 / ratio 2, cut 25 Hz |
| uncorrelated | median |corr| with the `neighbour_k` nearest electrodes (3-D montage distance) < `min_neighbour_corr` | k = 4, r < 0.1 |

Robust z = (x − median) / (1.4826·MAD), so one extreme channel cannot hide itself by inflating the
mean. The ratio guard exists because on very homogeneous data the MAD is tiny and a channel only 30 %
louder (e.g. occipital alpha) would reach z > 5 — a genuinely noisy electrode is several times louder.
Flat channels are excluded as neighbours when computing neighbour correlations. Channels already marked bad on load (allowed-missing channels added as zeros) are always
included. Bad channels are interpolated with spherical splines from the montage positions, up to
`max_interpolate` (3); above that the recording is rejected with the list of channels and reasons.

**Plain language.** Neighbouring electrodes always agree quite well because the skull smears the
signal, so an electrode that disagrees with all its neighbours, is silent, or is far louder than the
rest is broken rather than interesting. Interpolation replaces it by a smooth estimate from its
neighbours — fine for a few channels, misleading for many, hence the cap.

Tests: an injected flat, a ×10-noisy and an unrelated-noise channel are each found with the right
reason and, after interpolation, correlate with the true clean signal at least 0.6× as well as their
neighbours do (on synthetic data that is r ≈ 0.2–0.3, because only ~30 % of each channel is shared;
on a smooth spatial field the same code recovers a channel with r > 0.95); on five clean
synthetic subjects at most 5 % of channels are flagged; four flat channels trigger rejection.

## 3. Reference (`epoching.py`, WU-10) — applied **before** ICA (D-010)

`average` (synthetic_dev) subtracts the instantaneous mean of all channels; `none` keeps the recorded
reference; a channel name re-references to that electrode. The applied reference is written into every
processed file and QC record. **Plain language:** EEG is a voltage difference, so "where is zero" is a
choice; the average reference is the common default for full-head montages, but it costs one dimension
of rank (the channels now sum to zero), which is why ICA below fits one component fewer.

## 4. ICA (`ica.py`, WU-09)

| Parameter | synthetic_dev | Why |
|---|---|---|
| `method` | picard (`extended=True, ortho=False`) | Fast, robust; this setting reproduces an extended-infomax decomposition, which is what ICLabel was trained on. Needs `python-picard`. |
| `fit_highpass_hz` | 1 Hz | ICA is fitted on a 1 Hz high-passed copy (slow drifts break the independence assumption) and **applied** to the kept band-passed data. |
| `n_components` | `null` → rank = channels − interpolated − 1 | Interpolated channels are linear combinations; the average reference removes one more dimension. Fitting more components than the rank produces garbage components. |
| `decim` | 2 | Fit on every second sample for speed (the solution is applied to all samples). |
| `max_fit_samples` | `null` (protocol: 40 000) | Raises `decim` so the fit uses at most this many samples: ICA needs roughly 20–30 × components² samples (a common EEGLAB rule of thumb). On a 10-minute 32-channel recording this cut the ICA step from 205 s to 64 s with the same component removed. The effective decimation and the fit sample count are logged. |
| `eog_corr_threshold` | 0.5 | |r| between a component's time course and the EOG reference at or above this → **eye**. The reference is the recorded EOG (largest |r| over the EOG channels and bipolar derivations, filtered exactly like the EEG) when the file has it, else the frontal proxy (mean of `Fp*`); `eog_source: recorded` / `proxy` forces one, and the QC record says which was used (`ica_eog_source`). |
| `icalabel_reject_labels` / `min_probability` | eye blink, muscle artifact, heart beat, channel noise, line noise / 0.8 | ICLabel second opinion (optional dependency; if missing, logged loudly and the rule falls back to the correlation criterion). |
| `max_components_removed` | 3 | Cap. Flagged components beyond the cap are kept and logged as such. |

**The rule, in one sentence:** remove a component if it correlates ≥ 0.5 with the EOG reference *or*
ICLabel calls it an artifact class with ≥ 0.8 probability, strongest evidence first, at most three.
Every component gets a log line: index, |r|, ICLabel label and probability, explained variance,
removed or kept, and the reason. Known limitation: ICLabel was designed for 1–100 Hz data and the ICA copy is
fitted on 1–50 Hz (protocol) data; it warns and still runs, which is acceptable for a second opinion but should be revisited for
real data (see IMPROVEMENTS).

**Plain language:** ICA splits the recording into statistically independent sources. Blinks make a
very recognisable source (big, frontal, slow) so that source is subtracted. Nothing is deleted without
a reason you can read in the QC file, and the cap stops a runaway rule from deleting brain signal.

## 5. Epoching and rejection (`epoching.py`, WU-10)

Fixed 2 s windows, no overlap (synthetic_dev). Count = ⌊(T − L)/(L − O)⌋ + 1 in samples. An epoch is
dropped if any channel's peak-to-peak exceeds `reject_peak_to_peak_uv` (250 µV) or is flat below
`flat_uv` (0.1 µV); drop reasons (channel names) are kept per epoch. A subject with fewer than
`min_clean_epochs_per_subject` (10) clean epochs is **excluded and listed** in the QC summary.

## 6. Orchestrator and QC (`pipeline.py`, WU-11)

`preprocess_recording(path, cfg, montage, out_dir)` runs: load → validate → align → filter → bad
channels → reference → ICA → epochs, and writes `data/processed/<cohort>/<subject>.npz` (int16 with a
per-file scale, EDF-grade precision, half the size of float32) plus `<subject>_qc.json` containing the
per-step logs, ICA decisions, interpolated channels, epoch drop reasons, timings, and a mean PSD before
(after filtering) and after (after ICA) for the gate plots. `preprocess_cohort` loops `subjects.csv`,
writes `qc_summary.csv`/`.json`, and never hides a failure: a rejected recording has `status: rejected`,
the failing stage and the reason.
