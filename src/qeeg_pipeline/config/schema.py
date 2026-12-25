"""Typed, validated configuration loaded from YAML (one file per stage).

* Strict: unknown keys are rejected, so a typo never silently falls back to a default.
* Values that are deliberately undecided stay ``null`` in the base files (see docs/decisions.md).
  Concrete development values live in an overlay *profile* (``configs/profiles/<name>.yaml``).
* ``config_hash`` is stable: identical effective configs give identical hashes.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from qeeg_pipeline.paths import CONFIG_DIR, REPO_ROOT  # noqa: E402

STAGES = ("data", "preprocess", "features", "model", "train", "agent", "api", "synthetic")
OPTIONAL_STAGES = {"synthetic"}


class ConfigError(ValueError):
    """Raised when configuration is missing, malformed or invalid."""


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- data ----------------------------------------------------------------------------------------
class ValidationConfig(_Base):
    """Recording validation rules (dataio.loader). Conservative defaults, all overridable."""
    max_missing_channels: int = Field(0, ge=0)
    allow_channel_reduction: bool = False          # allow e.g. 32 -> 19 by name
    sampling_rate_tolerance_hz: float = Field(0.5, ge=0)
    max_flat_channel_fraction: float = Field(0.2, ge=0, le=1)
    flat_std_uv: float = Field(0.1, gt=0)
    max_abs_amplitude_uv: float = Field(5000.0, gt=0)
    min_median_std_uv: float = Field(0.5, ge=0)
    reject_duplicate_content: bool = True
    amplitude_highpass_hz: float | None = Field(None, gt=0)   # judge amplitude after this high-pass (recordings with mV DC offsets / drift)
    amplitude_percentile: float | None = Field(None, gt=50, le=100)   # check this percentile of |x| instead of the maximum


class DataConfig(_Base):
    dataset_name: str | None = None
    raw_dir: str = "data/raw"
    interim_dir: str = "data/interim"
    processed_dir: str = "data/processed"
    metadata_dir: str = "data/metadata"
    subjects_table: str = "data/metadata/subjects.csv"
    rejected_table: str = "data/metadata/rejected_files.csv"
    file_format: str | None = None
    montage: str                                   # name of configs/montages/<name>.yaml; no default in code
    expected_channels: list[str] | None = None
    sampling_rate_hz: float | None = None          # expected rate, if the dataset fixes one
    min_duration_s: float | None = None
    conditions: list[str] | None = None
    file_glob: str | None = None                   # keep only recordings whose relative path matches (e.g. *task-restEC*)
    eog_channels: list[str] | None = None         # recorded EOG channels by file name; null -> detected by name/type
    eog_bipolar: dict[str, list[str]] = {}         # derived EOG = first - second, e.g. {VEOG: [VPVA, VNVB]} (TDBRAIN)
    ignore_channels: list[str] = []                # further non-EEG channels to drop by exact file name (logged)
    validation: ValidationConfig = ValidationConfig()

    @field_validator("eog_bipolar")
    @classmethod
    def _eog_bipolar(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        for name, pair in v.items():
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError(f"data.eog_bipolar.{name} must be [positive, negative] with two different channels")
        return v


# ---- preprocess ----------------------------------------------------------------------------------
class BadChannelsConfig(_Base):
    method: str | None = None                           # robust_stats (the only implemented method)
    interpolate: bool = True
    max_interpolate: int | None = Field(None, ge=0)     # reject the recording above this many
    flat_std_uv: float | None = Field(None, gt=0)       # std below this (µV) -> flat
    noisy_z: float | None = Field(None, gt=0)           # robust z of log(std) above this -> noisy ...
    noisy_min_ratio: float = Field(3.0, ge=1)           # ... AND std at least this multiple of the median std
    hf_noise_z: float | None = Field(None, gt=0)        # robust z of high-frequency share above this -> noisy ...
    hf_min_ratio: float = Field(2.0, ge=1)              # ... AND share at least this multiple of the median share
    hf_cut_hz: float = Field(25.0, gt=0)                # "high frequency" starts here
    metric_window_s: float = Field(2.0, gt=0)           # channel stats are medians over windows of this length
    min_neighbour_corr: float | None = Field(None, ge=0, le=1)  # median corr with nearest neighbours below this -> uncorrelated
    neighbour_k: int = Field(4, ge=1)


class IcaConfig(_Base):
    enabled: bool = True
    method: str = "picard"                              # picard | fastica | infomax
    n_components: int | float | None = None             # None -> data rank minus 1 (average reference)
    fit_highpass_hz: float = Field(1.0, ge=0)           # ICA is fitted on a high-passed copy
    decim: int | None = Field(None, ge=1)               # fit on every k-th sample for speed
    max_fit_samples: int | None = Field(None, ge=1000)  # raise decim so ICA fits on at most this many samples (long recordings)
    max_iter: int = Field(500, ge=1)
    max_components_removed: int | None = Field(None, ge=0)
    eog_corr_threshold: float | None = Field(None, gt=0, le=1)   # |corr| with recorded EOG or the frontal proxy
    eog_source: str = "auto"                            # auto (recorded EOG if the file has it, else proxy) | recorded | proxy
    eog_proxy_channels: list[str] | None = None         # default: channels whose name starts with Fp
    icalabel_reject_labels: list[str] | None = None
    icalabel_min_probability: float | None = Field(None, ge=0, le=1)
    icalabel_class_min_probability: dict[str, float] = {}   # per-class override of the threshold (D-041), e.g. muscle: 0.99

    @field_validator("eog_source")
    @classmethod
    def _eog_source(cls, v: str) -> str:
        if v not in ("auto", "recorded", "proxy"):
            raise ValueError("preprocess.ica.eog_source must be auto, recorded or proxy")
        return v


class EpochConfig(_Base):
    length_s: float = Field(2.0, gt=0)
    overlap_s: float = Field(0.0, ge=0)
    reject_peak_to_peak_uv: float | None = Field(None, gt=0)
    flat_uv: float | None = Field(None, ge=0)
    max_kept: int | None = Field(None, ge=1)            # keep at most the first N clean epochs (D-038); null = all

    @model_validator(mode="after")
    def _overlap_lt_length(self) -> EpochConfig:
        if self.overlap_s >= self.length_s:
            raise ValueError("epoch.overlap_s must be smaller than epoch.length_s")
        return self


class PreprocessConfig(_Base):
    target_fs: float | None = Field(None, gt=0)         # every recording is resampled to this rate
    bandpass_hz: list[float] = [1.0, 45.0]
    notch_hz: float | None = Field(None, gt=0)          # mains frequency (50 or 60), once known
    notch_harmonics: bool = True
    filter_design: str = "firwin"
    bad_channels: BadChannelsConfig = BadChannelsConfig()
    ica: IcaConfig = IcaConfig()
    reference: str = "average"
    epoch: EpochConfig = EpochConfig()
    min_clean_epochs_per_subject: int | None = Field(None, ge=1)
    random_seed: int = 42

    @field_validator("bandpass_hz")
    @classmethod
    def _bandpass(cls, v: list[float]) -> list[float]:
        if len(v) != 2 or not (0 <= v[0] < v[1]):
            raise ValueError("bandpass_hz must be [low, high] with 0 <= low < high")
        return v


# ---- features ------------------------------------------------------------------------------------
class PsdConfig(_Base):
    method: str = "welch"
    window_s: float | None = Field(None, gt=0)
    overlap: float = Field(0.5, ge=0, lt=1)


class SpectralConfig(_Base):
    absolute_power: bool = True
    relative_power: bool = True
    peak_frequency_range_hz: list[float] | None = None  # e.g. [7, 13] for the alpha peak; null disables
    peak_frequency_name: str = "alpha"
    ratios: list[str] = []                              # "<band>_<band>", e.g. theta_beta
    asymmetry_bands: list[str] = ["alpha"]              # log(right) - log(left) power per homologous pair
    asymmetry_pairs: list[list[str]] | None = None      # null -> every homologous pair the montage defines
    regional: bool = True                               # mean band power per montage region


class ConnectivityConfig(_Base):
    measure: str | None = None                          # wpli | coh | plv (None -> family disabled)
    backend: str = "mne"                                # mne (spectral_connectivity_time, reference) | fft (vectorised Welch segments)
    mode: str = "multitaper"                            # mne backend: multitaper | cwt_morlet
    freq_step_hz: float = Field(1.0, gt=0)              # mne backend: frequency grid inside each band
    n_cycles_factor: float = Field(0.5, gt=0)           # mne backend: n_cycles = freq * factor (0.5 -> 0.5 s windows)
    segment_s: float = Field(1.0, gt=0)                 # fft backend: Welch segment length (resolution = 1/segment_s)
    segment_overlap: float = Field(0.5, ge=0, lt=1)     # fft backend: segment overlap fraction
    diagonal: float = 0.0                               # value on the diagonal (self-connection excluded)


class NonlinearConfig(_Base):
    hjorth: bool = True
    sample_entropy: bool = True
    sample_entropy_order: int = Field(2, ge=1)
    fractal_dimension: str | None = "higuchi"
    higuchi_kmax: int = Field(10, ge=2)


class GraphConfig(_Base):
    """How connectivity matrices become GCN adjacency (reported with every artifact)."""
    sparsify: str = "none"                              # none | threshold | topk
    threshold: float = Field(0.0, ge=0, le=1)           # keep edges >= threshold (sparsify=threshold)
    top_k: int = Field(5, ge=1)                         # keep the k strongest edges per node (sparsify=topk)
    self_loops: bool = False                            # add identity (the GCN layer adds its own by default)


class CorticalConfig(_Base):
    """Cortical nodes (D-033): sensor EEG -> cortical regions of a surface atlas with a template inverse operator.

    The operator is a fixed linear map (regions x channels) per montage, built once from MNE's fsaverage template
    (``scripts/build_cortical_operator.py``) and stored under ``operator_dir``; at run time no anatomy is needed."""
    atlas: str = "aparc"                                # FreeSurfer annotation on fsaverage: aparc = Desikan-Killiany (68)
    method: str = "eLORETA"                             # eLORETA | sLORETA | dSPM | MNE (fixed-orientation, linear)
    snr: float = Field(3.0, gt=0)                       # lambda2 = 1 / snr^2 (MNE's default for averaged data is 3)
    exclude_labels: list[str] = ["unknown", "corpuscallosum"]   # medial-wall pseudo-labels, not cortex
    position_template: str = "colin27_1005"             # electrode positions MNE aligns to the fsaverage head (was standard_1005)
    operator_dir: str = "configs/cortical"
    auto_build: bool = True                             # build a missing operator if the fsaverage template is present

    @field_validator("method")
    @classmethod
    def _method(cls, v: str) -> str:
        if v not in ("eLORETA", "sLORETA", "dSPM", "MNE"):
            raise ValueError("features.cortical.method must be eLORETA, sLORETA, dSPM or MNE")
        return v


class FeaturesConfig(_Base):
    bands_hz: dict[str, list[float]]
    psd: PsdConfig = PsdConfig()
    spectral: SpectralConfig = SpectralConfig()
    connectivity: ConnectivityConfig = ConnectivityConfig()
    nonlinear: NonlinearConfig = NonlinearConfig()
    graph: GraphConfig = GraphConfig()
    node_connectivity_strength: bool = True             # add per-node mean connectivity per band to node features
    node_definition: str = "electrode"                  # electrode | region (montage regions, D-022) | cortical (D-033)
    cortical: CorticalConfig = CorticalConfig()
    families_enabled: list[str] = ["spectral", "connectivity", "nonlinear"]

    @field_validator("node_definition")
    @classmethod
    def _node_definition(cls, v: str) -> str:
        if v not in ("electrode", "region", "cortical"):
            raise ValueError("features.node_definition must be electrode, region or cortical")
        return v

    @field_validator("families_enabled")
    @classmethod
    def _families(cls, v: list[str]) -> list[str]:
        unknown = set(v) - {"spectral", "connectivity", "nonlinear"}
        if unknown:
            raise ValueError(f"unknown feature families {sorted(unknown)}")
        return v

    @field_validator("bands_hz")
    @classmethod
    def _bands(cls, v: dict[str, list[float]]) -> dict[str, list[float]]:
        for name, edges in v.items():
            if len(edges) != 2 or not (0 <= edges[0] < edges[1]):
                raise ValueError(f"band '{name}' must be [low, high] with 0 <= low < high")
        return v


# ---- model / train / agent / api -------------------------------------------------------------
class BranchConfig(_Base):
    """One branch. Sizes are small by default and set by experiment; nothing here is a channel count."""
    enabled: bool = True
    embedding_dim: int | None = Field(None, ge=1)
    dropout: float = Field(0.25, ge=0, lt=1)
    # cnn
    n_blocks: int = Field(3, ge=1)
    base_filters: int = Field(16, ge=1)
    kernel_size: int = Field(7, ge=1)
    pool: int = Field(2, ge=1)
    channel_mix: bool = True
    # gcn
    edge_sparsification: str | None = None              # informational; adjacency is built by features.graph
    hidden: int = Field(32, ge=1)  # not-a-channel-count (layer width)
    n_layers: int = Field(2, ge=1)
    pooling: str = "attention"                           # mean | attention (attention exposes node importance)
    band_mode: str = "mean"                              # mean | first : how the per-band adjacencies are combined
    implementation: str = "dense"                        # dense (pure PyTorch) | pyg (optional parity variant)
    # transformer
    token_type: str | None = None                        # patch | channel
    depth: int | None = Field(None, ge=1)
    heads: int | None = Field(None, ge=1)
    d_model: int = Field(32, ge=1)  # not-a-channel-count (layer width)
    patch_len: int = Field(25, ge=1)                     # samples per time patch (token_type=patch)
    positional: str = "sinusoidal"                       # sinusoidal | learned


class FusionConfig(_Base):
    rule: str = "concat_mlp"
    hidden: int = Field(64, ge=1)
    dropout: float = Field(0.3, ge=0, lt=1)
    branch_dropout: float | None = Field(None, ge=0, lt=1)


class ModelConfig(_Base):
    n_classes: int = Field(ge=2)                        # from configs/model.yaml; no default in code
    class_names: list[str] | None = None                # ordered class ids (a subset for a restricted run); null -> the biotype registry
    class_registry: str = "knowledge_base/biotypes.yaml"  # the only list of class ids (D-018)
    branches: dict[str, BranchConfig]
    fusion: FusionConfig = FusionConfig()
    subject_aggregation: str = "mean_probability"       # mean_probability | majority_vote

    @model_validator(mode="after")
    def _names_match(self) -> ModelConfig:
        if self.class_names is not None and len(self.class_names) != self.n_classes:
            raise ValueError(f"class_names has {len(self.class_names)} entries but n_classes={self.n_classes}")
        return self


class SplitConfig(_Base):
    test_fraction: float | None = Field(None, gt=0, lt=1)
    n_cv_folds: int | None = Field(None, ge=2)
    group_key: str = "subject_id"
    min_subjects_per_class: int = Field(2, ge=1)        # below this a class cannot be stratified (rule in splits.py)
    small_class_policy: str = "refuse"                  # refuse | drop | merge:<class id> (D-024); every action is logged
    shuffle_control_seed: int = 1234                    # seed for the label-shuffle leakage control

    @field_validator("small_class_policy")
    @classmethod
    def _small_class_policy(cls, v: str) -> str:
        if v not in ("refuse", "drop") and not (v.startswith("merge:") and len(v) > len("merge:")):
            raise ValueError("train.split.small_class_policy must be refuse, drop or merge:<class id>")
        return v


class OptimizerConfig(_Base):
    name: str = "adamw"
    lr: float | None = Field(None, gt=0)
    weight_decay: float | None = Field(None, ge=0)


LABEL_PROVENANCE = ("consensus", "circuit_score", "cluster_derived", "synthetic_generator")


class TrainConfig(_Base):
    random_seed: int = 42
    split: SplitConfig = SplitConfig()
    label_source: str | None = None                     # file | rule | cluster (docs/decisions.md D-001)
    label_provenance: str | None = None                 # who made the labels (LABEL_PROVENANCE); printed in every report
    label_column: str = "group"                         # column of subjects.csv / metadata used by FileLabels
    label_rules_path: str | None = None                 # RuleLabels: JSON/YAML with the authoritative thresholds
    cluster_k: int | None = Field(None, ge=2)           # ClusterLabels: number of clusters (fitted on training subjects only)
    class_imbalance: str | None = None
    optimizer: OptimizerConfig = OptimizerConfig()
    scheduler: str = "cosine"                           # cosine | none
    batch_size: int | None = Field(None, ge=1)
    max_epochs_per_subject: int | None = Field(None, ge=1)   # training subjects only: a seeded random subset (D-035)
    max_epochs: int | None = Field(None, ge=1)
    early_stopping_patience: int | None = Field(None, ge=1)
    monitor: str = "macro_f1"                           # subject-level validation metric for early stopping / best checkpoint
    grad_clip: float | None = Field(1.0, gt=0)
    num_workers: int = Field(0, ge=0)
    test_epochs: str = "median_best"                    # epochs for the final dev->test fit: median_best | max_epochs
    temperature_rule: str = "pooled"                    # pooled out-of-fold validation logits (I-014) | median_fold
    device: str = "cpu"
    experiments_dir: str = "experiments"

    @model_validator(mode="after")
    def _label_provenance(self) -> TrainConfig:
        if self.label_provenance is not None and self.label_provenance not in LABEL_PROVENANCE:
            raise ValueError(f"train.label_provenance must be one of {LABEL_PROVENANCE}")
        return self

    def require_label_provenance(self) -> str:
        """Training entry points call this: a model may not be trained without saying who made its labels
        (the answer is printed in every report). Kept out of config validation so a profile whose label source
        is still undecided (D-001) can be loaded for preprocessing and feature extraction."""
        if self.label_provenance is None:
            raise ValueError("train.label_provenance is not set: say who made the labels "
                             f"({' | '.join(LABEL_PROVENANCE)}) before training (docs/decisions.md D-001)")
        return self.label_provenance


class LlmConfig(_Base):
    provider: str = "offline"                           # offline (template, no network) | anthropic (needs ANTHROPIC_API_KEY)
    model: str | None = None                            # anthropic: the model id (required)
    temperature: float = Field(0.0, ge=0)               # sent only to providers that accept it (current models reject it)
    effort: str = "low"                                 # anthropic: output_config.effort (keeps answers tight)
    max_tokens: int = Field(2000, ge=1)
    timeout_s: float = Field(60.0, gt=0)


class AgentConfig(_Base):
    knowledge_base_path: str
    knowledge_base_schema: str | None = None
    mode: str = "development"                           # development | clinical_review (docs/knowledge_base_howto.md)
    llm: LlmConfig = LlmConfig()
    low_confidence_threshold: float | None = Field(None, ge=0, le=1)
    disclaimer: str
    low_confidence_text: str = "low confidence - clinician review required"
    log_dir: str = "reports/agent_logs"
    reference_stats_path: str | None = None            # ReferenceStats JSON written at training time
    reference_group: str | None = None                 # z-scores against this class's TRAINING subjects (D-020); null = all

    @property
    def mode_literal(self) -> Literal["development", "clinical_review"]:
        """``mode`` narrowed to the two values the validator allows (for typed callers)."""
        return "clinical_review" if self.mode == "clinical_review" else "development"

    @field_validator("mode")
    @classmethod
    def _mode(cls, v: str) -> str:
        if v not in ("development", "clinical_review"):
            raise ValueError("agent.mode must be development or clinical_review")
        return v

    @field_validator("disclaimer")
    @classmethod
    def _disclaimer(cls, v: str) -> str:
        required = "AI-generated clinical decision support for qualified clinician review"
        if required not in v:
            raise ValueError(f"agent.disclaimer must contain the sentence '{required}.'")
        return v


class ApiConfig(_Base):
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    watched_folder: str | None = None                   # n8n file trigger folder (WU-31)
    reports_dir: str = "reports"
    checkpoint_path: str | None = None                  # trained fusion checkpoint used by /predict and /run_all
    reference_stats_path: str | None = None             # ReferenceStats JSON for the agent's biomarker z-scores
    work_dir: str = "data/interim/api"                  # uploads and per-request processed files
    max_upload_mb: float = Field(50.0, gt=0)
    signal_excerpt_s: float = Field(60.0, ge=0, le=600)  # seconds of signal kept with a UI run for the viewer; 0 keeps none
    max_runs: int = Field(500, ge=1)                    # UI run records kept under <work_dir>/runs (oldest pruned)
    allowed_input_roots: list[str] = ["data"]           # server-side paths accepted by the JSON endpoints (repo-relative)
    max_concurrent_runs: int = Field(1, ge=1)           # analysis runs at a time (CPU-bound); others wait in a queue
    keep_uploads: bool = False                          # privacy (D-028): uploaded files are deleted after their run
    results_dir: str | None = None                      # experiment bundle shown in the UI; null = the served checkpoint's run


# ---- synthetic cohort (development data only) -----------------------------------------------------
class CouplingConfig(_Base):
    """A shared band-limited oscillation injected into two region groups with a lag (gives connectivity)."""
    regions: list[str] = Field(min_length=2, max_length=2)
    band: str
    strength: float = Field(1.0, ge=0)                  # amplitude as a multiple of the band's base amplitude
    lag_ms: float = Field(0.0, ge=0)                    # lag of the second region relative to the first


class ArchetypeConfig(_Base):
    """One synthetic class, named after a registry biotype (D-018). Its construction encodes this project's
    ASSUMED sensor-level proxies for the biotype's circuits; it is not biotype data."""
    name: str
    band_gain: dict[str, float] = {}                    # global multiplier per band
    region_band_gain: dict[str, dict[str, float]] = {}  # region -> band -> multiplier
    channel_band_gain: dict[str, dict[str, float]] = {}  # channel -> band -> multiplier (ignored if absent)
    lateralisation: dict[str, float] = {}               # band -> log(right/left) amplitude ratio
    coupling: list[CouplingConfig] = []                 # shared oscillation between regions (replaces a baseline entry
                                                        # with the same regions and band)


class ArtifactConfig(_Base):
    blink_rate_per_min: float = Field(0.0, ge=0)        # 0 disables blinks
    muscle_rate_per_min: float = Field(0.0, ge=0)       # 0 disables muscle bursts
    bad_channel_prob: float = Field(0.0, ge=0, le=1)    # probability that a subject has one bad channel
    line_noise_uv: float = Field(0.0, ge=0)             # 0 disables mains noise
    blink_amp_uv: float = Field(120.0, gt=0)
    blink_duration_s: float = Field(0.3, gt=0)
    muscle_amp_uv: float = Field(25.0, gt=0)
    muscle_band_hz: list[float] = [20.0, 45.0]
    mains_hz: float = Field(50.0, gt=0)


class SyntheticConfig(_Base):
    """Synthetic cohort generator. Everything here is artificial and exists only to test the plumbing."""
    seed: int = 7
    fs_hz: float = Field(250.0, gt=0)
    duration_s: float = Field(60.0, gt=0)
    subjects_per_archetype: int = Field(10, ge=1)
    file_format: str = "edf"                            # edf | fif (falls back to fif if the EDF writer is missing)
    meas_date: str = "2000-01-01T00:00:00"              # fixed so output files are byte-identical for a seed
    background_exponent: float = Field(1.0, ge=0)       # 1/f^exponent power spectrum
    background_amp_uv: float = Field(6.0, gt=0)         # RMS of the background per channel
    band_centers_hz: dict[str, float]
    band_width_hz: dict[str, float]
    band_amp_uv: dict[str, float]                       # RMS of each band's oscillation before multipliers
    region_profile: dict[str, dict[str, float]] = {}    # band -> region -> default multiplier
    common_fraction: float = Field(0.3, ge=0, le=1)     # share of background and band power common to all channels
    subject_variability: float = Field(0.15, ge=0)      # sd of log-normal per-subject gain
    effect_jitter: float = Field(0.0, ge=0)             # sd of a per-subject multiplier on the archetype's effects (class overlap)
    baseline_coupling: list[CouplingConfig] = []        # couplings present in every class unless an archetype overrides them
    subjects_per_class: dict[str, int] = {}             # per-archetype subject counts (imbalanced cohorts); default subjects_per_archetype
    artifacts: ArtifactConfig = ArtifactConfig()
    archetypes: list[ArchetypeConfig]

    @model_validator(mode="after")
    def _bands_consistent(self) -> SyntheticConfig:
        bands = set(self.band_centers_hz)
        if set(self.band_width_hz) != bands or set(self.band_amp_uv) != bands:
            raise ValueError("band_centers_hz, band_width_hz and band_amp_uv must define the same bands")
        names = [a.name for a in self.archetypes]
        if len(set(names)) != len(names):
            raise ValueError("archetype names must be unique")
        for a in self.archetypes:
            used = list(a.band_gain) + list(a.lateralisation) + [c.band for c in a.coupling]
            used += [b for g in a.region_band_gain.values() for b in g] + [b for g in a.channel_band_gain.values() for b in g]
            for b in used:
                if b not in bands:
                    raise ValueError(f"archetype '{a.name}' refers to unknown band '{b}'")
        for c in self.baseline_coupling:
            if c.band not in bands:
                raise ValueError(f"baseline coupling refers to unknown band '{c.band}'")
        unknown = set(self.subjects_per_class) - set(names)
        if unknown:
            raise ValueError(f"subjects_per_class names unknown archetypes {sorted(unknown)}")
        return self


# ---- project -----------------------------------------------------------------------------------
class ProjectConfig(_Base):
    data: DataConfig
    preprocess: PreprocessConfig
    features: FeaturesConfig
    model: ModelConfig
    train: TrainConfig
    agent: AgentConfig
    api: ApiConfig
    synthetic: SyntheticConfig | None = None
    profile: str | None = None

    @property
    def hash(self) -> str:
        return config_hash(self)

    def preprocess_hash_for(self, montage: Any) -> str:
        """Hash of everything that shapes the processed signal for ``montage`` (the montage actually used,
        which a script may pass instead of ``data.montage``): the montage's name and signal content
        (channels, aliases, positions - D-021), the preprocess section and the recorded-EOG settings the ICA
        rule uses. Validation policy (data.validation) and paths are deliberately excluded."""
        return config_hash({"montage": montage.name, "montage_signal": montage.signal_hash,
                            "preprocess": self.preprocess.model_dump(mode="json"),
                            "eog": {"channels": self.data.eog_channels, "bipolar": self.data.eog_bipolar}})

    @property
    def preprocess_hash(self) -> str:
        """``preprocess_hash_for`` the configured montage (``data.montage``)."""
        from qeeg_pipeline.montage.core import load_montage
        return self.preprocess_hash_for(load_montage(self.data.montage))

    def features_hash_for(self, montage: Any) -> str:
        """Hash of the features section plus the montage regions and homologous pairs, which shape the
        regional and asymmetry features (D-021). Stored in every feature artifact and checkpoint. With cortical
        nodes (D-033) the electrode positions shape the inverse operator, so the montage's signal hash joins."""
        parts: dict[str, Any] = {"features": self.features.model_dump(mode="json"), "montage_layout": montage.layout_hash}
        if self.features.node_definition == "cortical":
            parts["montage_signal"] = montage.signal_hash
        return config_hash(parts)

    def section_hash(self, *sections: str) -> str:
        """Hash of selected stages only (e.g. data+preprocess), so an API port change does not
        invalidate processed data."""
        return config_hash({s: getattr(self, s).model_dump(mode="json")
                            for s in sections if getattr(self, s) is not None})

    def resolve(self, relative: str | Path) -> Path:
        """Absolute path of a repo-relative config path."""
        p = Path(relative)
        return p if p.is_absolute() else REPO_ROOT / p


def config_hash(obj: BaseModel | Mapping[str, Any]) -> str:
    """Stable 12-char hash of the effective configuration."""
    data = obj.model_dump(mode="json") if isinstance(obj, BaseModel) else dict(obj)
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


# ---- loading -------------------------------------------------------------------------------------
def _read_yaml(path: Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Read YAML, resolving an optional top-level ``_base: <relative path>`` inheritance."""
    path = path.resolve()
    if path in _seen:
        raise ConfigError(f"circular _base inheritance at {path}")
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: top level must be a mapping")
    base = raw.pop("_base", None)
    if base:
        return deep_merge(_read_yaml(path.parent / base, _seen + (path,)), raw)
    return raw


def deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """Recursive merge; values in ``over`` win. Lists and scalars are replaced, not merged."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _set_dotted(tree: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = tree
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise ConfigError(f"override '{dotted}': '{k}' is not a mapping")
    node[keys[-1]] = value


def apply_overrides(raw: dict[str, Any], overrides: Mapping[str, Any] | Sequence[str] | None) -> dict[str, Any]:
    """Apply ``{"preprocess.epoch.length_s": 4.0}`` or ``["preprocess.epoch.length_s=4.0"]``."""
    if not overrides:
        return raw
    items = overrides.items() if isinstance(overrides, Mapping) else (s.split("=", 1) for s in overrides)
    for dotted, value in items:
        if isinstance(value, str) and not isinstance(overrides, Mapping):
            value = yaml.safe_load(value)
        _set_dotted(raw, dotted, value)
    return raw


def _format_errors(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        lines.append(f"  - {loc}: {err['msg']} (got {err.get('input')!r})")
    return "invalid configuration:\n" + "\n".join(lines)


def load_config(config_dir: str | Path | None = None, profile: str | None = None,
                overrides: Mapping[str, Any] | Sequence[str] | None = None) -> ProjectConfig:
    """Load every stage file, apply an optional profile overlay, then overrides, then validate."""
    cdir = Path(config_dir) if config_dir else CONFIG_DIR
    raw: dict[str, Any] = {}
    for stage in STAGES:
        path = cdir / f"{stage}.yaml"
        if not path.exists() and stage in OPTIONAL_STAGES:
            continue
        raw[stage] = _read_yaml(path)
    if profile:
        raw = deep_merge(raw, _read_yaml(cdir / "profiles" / f"{profile}.yaml"))
        raw["profile"] = profile
    raw = apply_overrides(raw, overrides)
    try:
        return ProjectConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format_errors(exc)) from exc
