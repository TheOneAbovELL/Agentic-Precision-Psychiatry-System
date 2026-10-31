# Feature dictionary

Generated from `src/qeeg_pipeline/features/registry.py` (feature set version **0.1.0**). Do not edit by hand; run `python scripts/gen_docs.py`.

Units: the pipeline works in microvolts (MNE's volts x 1e6). Absolute power depends on amplifier gain, reference and montage, so cross-dataset comparisons should prefer relative power and ratios. Band edges and all parameters come from `configs/features.yaml`. Nothing here is a clinical statement.

| Name | Family | Unit | Shape per epoch | Definition | Reference / note | Version |
|---|---|---|---|---|---|---|
| `abs_<band>` | spectral | µV² | `(channels,)` | Absolute band power: trapezoidal integral of the Welch PSD (Hann, config window/overlap) over the band edges. | Welch 1967; depends on amplifier gain and reference - prefer relative power across datasets. | 0.1.0 |
| `rel_<band>` | spectral | ratio (0-1) | `(channels,)` | Band power divided by the summed power of all configured bands (sums to 1 across bands). | Standard qEEG normalisation. | 0.1.0 |
| `peak_freq_<name>` | spectral | Hz | `(channels,)` | Frequency of the PSD maximum inside peak_frequency_range_hz (e.g. 7-13 Hz for the alpha peak). | Individual alpha frequency; resolution = 1/window_s. | 0.1.0 |
| `ratio_<bandA>_<bandB>` | spectral | ratio | `(channels,)` | Absolute power of bandA divided by absolute power of bandB (e.g. theta/beta). | Commonly reported ratio; interpretation is left to the clinician. | 0.1.0 |
| `asym_<band>_<left>_<right>` | spectral | log ratio | `(pairs,)` | log(abs power right) - log(abs power left) for a homologous pair from the montage; positive = more right power. | Pairs come from configs/montages/<name>.yaml; skipped with a warning if absent. | 0.1.0 |
| `region_<region>_abs_<band>` | spectral | µV² | `(regions,)` | Mean absolute band power over the montage region's channels. | Regions come from the montage file. | 0.1.0 |
| `conn_<measure>_<band>` | connectivity | 0-1 | `(channels, channels)` | Pairwise connectivity per band, symmetric, diagonal set to config value (0). wpli = weighted phase-lag index |E[Im S_xy]| / E[|Im S_xy|]; coh = magnitude-squared coherence; plv = phase-locking value. | Vinck et al. 2011 (wPLI); per epoch via the 'mne' backend (multitaper, spectral_connectivity_time) or the 'fft' backend (Welch segments, dev default; D-012). | 0.1.0 |
| `conn_strength_<measure>_<band>` | connectivity | 0-1 | `(channels,)` | Per-channel mean connectivity to all other channels in the band (row mean excluding the diagonal); joins the GCN node features when node_connectivity_strength is true. | Derived from conn_<measure>_<band>. | 0.1.0 |
| `conn_global_<measure>_<band>` | connectivity | 0-1 | `(1,)` | Mean of the off-diagonal connectivity matrix in the band (one number per epoch). | Derived from conn_<measure>_<band>; used in the flat table and as a global biomarker. | 0.1.0 |
| `hjorth_activity` | nonlinear | µV² | `(channels,)` | Variance of the signal. | Hjorth 1970. | 0.1.0 |
| `hjorth_mobility` | nonlinear | dimensionless (rad/sample) | `(channels,)` | sqrt(var(dx/dt) / var(x)); 0 for a constant signal. | Hjorth 1970. | 0.1.0 |
| `hjorth_complexity` | nonlinear | dimensionless | `(channels,)` | mobility(dx/dt) / mobility(x); ~1 for a pure sine, larger for broadband noise; 0 for a constant signal. | Hjorth 1970. | 0.1.0 |
| `sample_entropy` | nonlinear | nats | `(channels,)` | Sample entropy, order m (config), tolerance r = 0.2 * std; non-finite values (constant signal) are set to 0 and counted. | Richman & Moorman 2000; antropy implementation. | 0.1.0 |
| `higuchi_fd` | nonlinear | dimensionless (1-2) | `(channels,)` | Higuchi fractal dimension with kmax from config; 1 for a constant/straight signal. | Higuchi 1988; antropy implementation. | 0.1.0 |
