# Preprocessing

Every step is a small function `step(raw, cfg, ...) -> (new_raw, StepLog)` in
`src/qeeg_pipeline/preprocessing/`. Steps never mutate their input, take every parameter from
`configs/preprocess.yaml` (plus a profile), and return a log record that ends up in the per-subject
QC JSON. Values below are the **synthetic_dev** profile; real-data values are decided in Phase 2 of
the Master Prompt and logged in `docs/decisions.md`.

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

Three detectors on band-passed data in µV, thresholds all in `preprocess.bad_channels`:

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
reason and, after interpolation, correlate r > 0.5 with the true clean signal; on five clean
synthetic subjects at most 5 % of channels are flagged; four flat channels trigger rejection.

## 3. ICA (WU-09) — see below once built
## 4. Re-reference, epoching, rejection (WU-10) — see below once built
## 5. Orchestrator and QC (WU-11) — see below once built
