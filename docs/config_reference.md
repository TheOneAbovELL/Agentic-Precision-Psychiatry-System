# Configuration reference

Generated from `src/qeeg_pipeline/config/schema.py` by `scripts/gen_docs.py`. Base values live in
`configs/*.yaml`; profiles in `configs/profiles/` override them. See `docs/configuration.md`.

| key | type | code default | note |
|---|---|---|---|
| `data.dataset_name` | str, null | `None` |  |
| `data.raw_dir` | str | `'data/raw'` |  |
| `data.interim_dir` | str | `'data/interim'` |  |
| `data.processed_dir` | str | `'data/processed'` |  |
| `data.metadata_dir` | str | `'data/metadata'` |  |
| `data.subjects_table` | str | `'data/metadata/subjects.csv'` |  |
| `data.rejected_table` | str | `'data/metadata/rejected_files.csv'` |  |
| `data.file_format` | str, null | `None` |  |
| `data.montage` | str | **required** | name of configs/montages/<name>.yaml; no default in code |
| `data.expected_channels` | list[str], null | `None` |  |
| `data.sampling_rate_hz` | float, null | `None` | expected rate, if the dataset fixes one |
| `data.min_duration_s` | float, null | `None` |  |
| `data.conditions` | list[str], null | `None` |  |
| `data.file_glob` | str, null | `None` | keep only recordings whose relative path matches (e.g. *task-restEC*) |
| `data.eog_channels` | list[str], null | `None` | recorded EOG channels by file name; null -> detected by name/type |
| `data.eog_bipolar` | dict[str, list[str]] | `{}` | derived EOG = first - second, e.g. {VEOG: [VPVA, VNVB]} (TDBRAIN) |
| `data.ignore_channels` | list[str] | `[]` | further non-EEG channels to drop by exact file name (logged) |
| `data.validation.max_missing_channels` | int | `0` |  |
| `data.validation.allow_channel_reduction` | bool | `False` | allow e.g. 32 -> 19 by name |
| `data.validation.sampling_rate_tolerance_hz` | float | `0.5` |  |
| `data.validation.max_flat_channel_fraction` | float | `0.2` |  |
| `data.validation.flat_std_uv` | float | `0.1` |  |
| `data.validation.max_abs_amplitude_uv` | float | `5000.0` |  |
| `data.validation.min_median_std_uv` | float | `0.5` |  |
| `data.validation.reject_duplicate_content` | bool | `True` |  |
| `data.validation.amplitude_highpass_hz` | float, null | `None` | judge amplitude after this high-pass (recordings with mV DC offsets / drift) |
| `data.validation.amplitude_percentile` | float, null | `None` | check this percentile of |x| instead of the maximum |
| `preprocess.target_fs` | float, null | `None` | every recording is resampled to this rate |
| `preprocess.bandpass_hz` | list[float] | `[1.0, 45.0]` |  |
| `preprocess.notch_hz` | float, null | `None` | mains frequency (50 or 60), once known |
| `preprocess.notch_harmonics` | bool | `True` |  |
| `preprocess.filter_design` | str | `'firwin'` |  |
| `preprocess.bad_channels.method` | str, null | `None` | robust_stats (the only implemented method) |
| `preprocess.bad_channels.interpolate` | bool | `True` |  |
| `preprocess.bad_channels.max_interpolate` | int, null | `None` | reject the recording above this many |
| `preprocess.bad_channels.flat_std_uv` | float, null | `None` | std below this (µV) -> flat |
| `preprocess.bad_channels.noisy_z` | float, null | `None` | robust z of log(std) above this -> noisy ... |
| `preprocess.bad_channels.noisy_min_ratio` | float | `3.0` | ... AND std at least this multiple of the median std |
| `preprocess.bad_channels.hf_noise_z` | float, null | `None` | robust z of high-frequency share above this -> noisy ... |
| `preprocess.bad_channels.hf_min_ratio` | float | `2.0` | ... AND share at least this multiple of the median share |
| `preprocess.bad_channels.hf_cut_hz` | float | `25.0` | "high frequency" starts here |
| `preprocess.bad_channels.metric_window_s` | float | `2.0` | channel stats are medians over windows of this length |
| `preprocess.bad_channels.min_neighbour_corr` | float, null | `None` | median corr with nearest neighbours below this -> uncorrelated |
| `preprocess.bad_channels.neighbour_k` | int | `4` |  |
| `preprocess.ica.enabled` | bool | `True` |  |
| `preprocess.ica.method` | str | `'picard'` | picard | fastica | infomax |
| `preprocess.ica.n_components` | int, float, null | `None` | None -> data rank minus 1 (average reference) |
| `preprocess.ica.fit_highpass_hz` | float | `1.0` | ICA is fitted on a high-passed copy |
| `preprocess.ica.decim` | int, null | `None` | fit on every k-th sample for speed |
| `preprocess.ica.max_fit_samples` | int, null | `None` | raise decim so ICA fits on at most this many samples (long recordings) |
| `preprocess.ica.max_iter` | int | `500` |  |
| `preprocess.ica.max_components_removed` | int, null | `None` |  |
| `preprocess.ica.eog_corr_threshold` | float, null | `None` | |corr| with recorded EOG or the frontal proxy |
| `preprocess.ica.eog_source` | str | `'auto'` | auto (recorded EOG if the file has it, else proxy) | recorded | proxy |
| `preprocess.ica.eog_proxy_channels` | list[str], null | `None` | default: channels whose name starts with Fp |
| `preprocess.ica.icalabel_reject_labels` | list[str], null | `None` |  |
| `preprocess.ica.icalabel_min_probability` | float, null | `None` |  |
| `preprocess.ica.icalabel_class_min_probability` | dict[str, float] | `{}` | per-class override of the threshold (D-041), e.g. muscle: 0.99 |
| `preprocess.reference` | str | `'average'` |  |
| `preprocess.epoch.length_s` | float | `2.0` |  |
| `preprocess.epoch.overlap_s` | float | `0.0` |  |
| `preprocess.epoch.reject_peak_to_peak_uv` | float, null | `None` |  |
| `preprocess.epoch.flat_uv` | float, null | `None` |  |
| `preprocess.epoch.max_kept` | int, null | `None` | keep at most the first N clean epochs (D-038); null = all |
| `preprocess.min_clean_epochs_per_subject` | int, null | `None` |  |
| `preprocess.random_seed` | int | `42` |  |
| `features.bands_hz` | dict[str, list[float]] | **required** |  |
| `features.psd.method` | str | `'welch'` |  |
| `features.psd.window_s` | float, null | `None` |  |
| `features.psd.overlap` | float | `0.5` |  |
| `features.spectral.absolute_power` | bool | `True` |  |
| `features.spectral.relative_power` | bool | `True` |  |
| `features.spectral.peak_frequency_range_hz` | list[float], null | `None` | e.g. [7, 13] for the alpha peak; null disables |
| `features.spectral.peak_frequency_name` | str | `'alpha'` |  |
| `features.spectral.ratios` | list[str] | `[]` | "<band>_<band>", e.g. theta_beta |
| `features.spectral.asymmetry_bands` | list[str] | `['alpha']` | log(right) - log(left) power per homologous pair |
| `features.spectral.asymmetry_pairs` | list[list[str]], null | `None` | null -> every homologous pair the montage defines |
| `features.spectral.regional` | bool | `True` | mean band power per montage region |
| `features.connectivity.measure` | str, null | `None` | wpli | coh | plv (None -> family disabled) |
| `features.connectivity.backend` | str | `'mne'` | mne (spectral_connectivity_time, reference) | fft (vectorised Welch segments) |
| `features.connectivity.mode` | str | `'multitaper'` | mne backend: multitaper | cwt_morlet |
| `features.connectivity.freq_step_hz` | float | `1.0` | mne backend: frequency grid inside each band |
| `features.connectivity.n_cycles_factor` | float | `0.5` | mne backend: n_cycles = freq * factor (0.5 -> 0.5 s windows) |
| `features.connectivity.segment_s` | float | `1.0` | fft backend: Welch segment length (resolution = 1/segment_s) |
| `features.connectivity.segment_overlap` | float | `0.5` | fft backend: segment overlap fraction |
| `features.connectivity.diagonal` | float | `0.0` | value on the diagonal (self-connection excluded) |
| `features.nonlinear.hjorth` | bool | `True` |  |
| `features.nonlinear.sample_entropy` | bool | `True` |  |
| `features.nonlinear.sample_entropy_order` | int | `2` |  |
| `features.nonlinear.fractal_dimension` | str, null | `'higuchi'` |  |
| `features.nonlinear.higuchi_kmax` | int | `10` |  |
| `features.graph.sparsify` | str | `'none'` | none | threshold | topk |
| `features.graph.threshold` | float | `0.0` | keep edges >= threshold (sparsify=threshold) |
| `features.graph.top_k` | int | `5` | keep the k strongest edges per node (sparsify=topk) |
| `features.graph.self_loops` | bool | `False` | add identity (the GCN layer adds its own by default) |
| `features.node_connectivity_strength` | bool | `True` | add per-node mean connectivity per band to node features |
| `features.node_definition` | str | `'electrode'` | electrode | region (montage regions, D-022) | cortical (D-033) |
| `features.cortical.atlas` | str | `'aparc'` | FreeSurfer annotation on fsaverage: aparc = Desikan-Killiany (68) |
| `features.cortical.method` | str | `'eLORETA'` | eLORETA | sLORETA | dSPM | MNE (fixed-orientation, linear) |
| `features.cortical.snr` | float | `3.0` | lambda2 = 1 / snr^2 (MNE's default for averaged data is 3) |
| `features.cortical.exclude_labels` | list[str] | `['unknown', 'corpuscallosum']` | medial-wall pseudo-labels, not cortex |
| `features.cortical.position_template` | str | `'colin27_1005'` | electrode positions MNE aligns to the fsaverage head (was standard_1005) |
| `features.cortical.operator_dir` | str | `'configs/cortical'` |  |
| `features.cortical.auto_build` | bool | `True` | build a missing operator if the fsaverage template is present |
| `features.families_enabled` | list[str] | `['spectral', 'connectivity', 'nonlinear']` |  |
| `model.n_classes` | int | **required** | from configs/model.yaml; no default in code |
| `model.class_names` | list[str], null | `None` | ordered class ids (a subset for a restricted run); null -> the biotype registry |
| `model.class_registry` | str | `'knowledge_base/biotypes.yaml'` | the only list of class ids (D-018) |
| `model.branches` | dict[str, BranchConfig] | **required** |  |
| `model.fusion.rule` | str | `'concat_mlp'` |  |
| `model.fusion.hidden` | int | `64` |  |
| `model.fusion.dropout` | float | `0.3` |  |
| `model.fusion.branch_dropout` | float, null | `None` |  |
| `model.subject_aggregation` | str | `'mean_probability'` | mean_probability | majority_vote |
| `train.random_seed` | int | `42` |  |
| `train.split.test_fraction` | float, null | `None` |  |
| `train.split.n_cv_folds` | int, null | `None` |  |
| `train.split.group_key` | str | `'subject_id'` |  |
| `train.split.min_subjects_per_class` | int | `2` | below this a class cannot be stratified (rule in splits.py) |
| `train.split.small_class_policy` | str | `'refuse'` | refuse | drop | merge:<class id> (D-024); every action is logged |
| `train.split.shuffle_control_seed` | int | `1234` | seed for the label-shuffle leakage control |
| `train.label_source` | str, null | `None` | file | rule | cluster (docs/decisions.md D-001) |
| `train.label_provenance` | str, null | `None` | who made the labels (LABEL_PROVENANCE); printed in every report |
| `train.label_column` | str | `'group'` | column of subjects.csv / metadata used by FileLabels |
| `train.label_rules_path` | str, null | `None` | RuleLabels: JSON/YAML with the authoritative thresholds |
| `train.cluster_k` | int, null | `None` | ClusterLabels: number of clusters (fitted on training subjects only) |
| `train.class_imbalance` | str, null | `None` |  |
| `train.optimizer.name` | str | `'adamw'` |  |
| `train.optimizer.lr` | float, null | `None` |  |
| `train.optimizer.weight_decay` | float, null | `None` |  |
| `train.scheduler` | str | `'cosine'` | cosine | none |
| `train.batch_size` | int, null | `None` |  |
| `train.max_epochs_per_subject` | int, null | `None` | training subjects only: a seeded random subset (D-035) |
| `train.max_epochs` | int, null | `None` |  |
| `train.early_stopping_patience` | int, null | `None` |  |
| `train.monitor` | str | `'macro_f1'` | subject-level validation metric for early stopping / best checkpoint |
| `train.grad_clip` | float, null | `1.0` |  |
| `train.num_workers` | int | `0` |  |
| `train.test_epochs` | str | `'median_best'` | epochs for the final dev->test fit: median_best | max_epochs |
| `train.temperature_rule` | str | `'pooled'` | pooled out-of-fold validation logits (I-014) | median_fold |
| `train.device` | str | `'cpu'` |  |
| `train.experiments_dir` | str | `'experiments'` |  |
| `agent.knowledge_base_path` | str | **required** |  |
| `agent.knowledge_base_schema` | str, null | `None` |  |
| `agent.mode` | str | `'development'` | development | clinical_review (docs/knowledge_base_howto.md) |
| `agent.llm.provider` | str | `'offline'` | offline (template, no network) | anthropic (needs ANTHROPIC_API_KEY) |
| `agent.llm.model` | str, null | `None` | anthropic: the model id (required) |
| `agent.llm.temperature` | float | `0.0` | sent only to providers that accept it (current models reject it) |
| `agent.llm.effort` | str | `'low'` | anthropic: output_config.effort (keeps answers tight) |
| `agent.llm.max_tokens` | int | `2000` |  |
| `agent.llm.timeout_s` | float | `60.0` |  |
| `agent.low_confidence_threshold` | float, null | `None` |  |
| `agent.disclaimer` | str | **required** |  |
| `agent.low_confidence_text` | str | `'low confidence - clinician review required'` |  |
| `agent.log_dir` | str | `'reports/agent_logs'` |  |
| `agent.reference_stats_path` | str, null | `None` | ReferenceStats JSON written at training time |
| `agent.reference_group` | str, null | `None` | z-scores against this class's TRAINING subjects (D-020); null = all |
| `api.host` | str | `'127.0.0.1'` |  |
| `api.port` | int | `8000` |  |
| `api.watched_folder` | str, null | `None` | n8n file trigger folder (WU-31) |
| `api.reports_dir` | str | `'reports'` |  |
| `api.checkpoint_path` | str, null | `None` | trained fusion checkpoint used by /predict and /run_all |
| `api.reference_stats_path` | str, null | `None` | ReferenceStats JSON for the agent's biomarker z-scores |
| `api.work_dir` | str | `'data/interim/api'` | uploads and per-request processed files |
| `api.max_upload_mb` | float | `50.0` |  |
| `api.signal_excerpt_s` | float | `60.0` | seconds of signal kept with a UI run for the viewer; 0 keeps none |
| `api.max_runs` | int | `500` | UI run records kept under <work_dir>/runs (oldest pruned) |
| `api.allowed_input_roots` | list[str] | `['data']` | server-side paths accepted by the JSON endpoints (repo-relative) |
| `api.max_concurrent_runs` | int | `1` | analysis runs at a time (CPU-bound); others wait in a queue |
| `api.keep_uploads` | bool | `False` | privacy (D-028): uploaded files are deleted after their run |
| `api.results_dir` | str, null | `None` | experiment bundle shown in the UI; null = the served checkpoint's run |
| `synthetic.seed` | int | `7` |  |
| `synthetic.fs_hz` | float | `250.0` |  |
| `synthetic.duration_s` | float | `60.0` |  |
| `synthetic.subjects_per_archetype` | int | `10` |  |
| `synthetic.file_format` | str | `'edf'` | edf | fif (falls back to fif if the EDF writer is missing) |
| `synthetic.meas_date` | str | `'2000-01-01T00:00:00'` | fixed so output files are byte-identical for a seed |
| `synthetic.background_exponent` | float | `1.0` | 1/f^exponent power spectrum |
| `synthetic.background_amp_uv` | float | `6.0` | RMS of the background per channel |
| `synthetic.band_centers_hz` | dict[str, float] | **required** |  |
| `synthetic.band_width_hz` | dict[str, float] | **required** |  |
| `synthetic.band_amp_uv` | dict[str, float] | **required** | RMS of each band's oscillation before multipliers |
| `synthetic.region_profile` | dict[str, dict[str, float]] | `{}` | band -> region -> default multiplier |
| `synthetic.common_fraction` | float | `0.3` | share of background and band power common to all channels |
| `synthetic.subject_variability` | float | `0.15` | sd of log-normal per-subject gain |
| `synthetic.effect_jitter` | float | `0.0` | sd of a per-subject multiplier on the archetype's effects (class overlap) |
| `synthetic.baseline_coupling` | list[CouplingConfig] | `[]` | couplings present in every class unless an archetype overrides them |
| `synthetic.subjects_per_class` | dict[str, int] | `{}` | per-archetype subject counts (imbalanced cohorts); default subjects_per_archetype |
| `synthetic.artifacts.blink_rate_per_min` | float | `0.0` | 0 disables blinks |
| `synthetic.artifacts.muscle_rate_per_min` | float | `0.0` | 0 disables muscle bursts |
| `synthetic.artifacts.bad_channel_prob` | float | `0.0` | probability that a subject has one bad channel |
| `synthetic.artifacts.line_noise_uv` | float | `0.0` | 0 disables mains noise |
| `synthetic.artifacts.blink_amp_uv` | float | `120.0` |  |
| `synthetic.artifacts.blink_duration_s` | float | `0.3` |  |
| `synthetic.artifacts.muscle_amp_uv` | float | `25.0` |  |
| `synthetic.artifacts.muscle_band_hz` | list[float] | `[20.0, 45.0]` |  |
| `synthetic.artifacts.mains_hz` | float | `50.0` |  |
| `synthetic.archetypes` | list[ArchetypeConfig] | **required** |  |
