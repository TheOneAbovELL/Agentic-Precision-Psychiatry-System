"""Feature registry: every feature the pipeline can produce has a definition here.

``docs/feature_dictionary.md`` is generated from this file (``scripts/make_feature_dictionary.py``), so
the dictionary can never drift from the code. Bump ``FEATURE_SET_VERSION`` when a definition changes;
the version is stored with every feature artifact and checked before training or inference.
"""
from __future__ import annotations

from dataclasses import dataclass

FEATURE_SET_VERSION = "0.1.0"


@dataclass(frozen=True)
class FeatureDef:
    name: str            # pattern; <band> / <pair> / <region> are filled at run time
    family: str          # spectral | connectivity | nonlinear
    unit: str
    shape: str           # per epoch
    definition: str
    reference_note: str  # method reference (no clinical claims)
    version: str = FEATURE_SET_VERSION


REGISTRY: dict[str, FeatureDef] = {}


def register(fd: FeatureDef) -> FeatureDef:
    REGISTRY[fd.name] = fd
    return fd


# ---- spectral -----------------------------------------------------------------------------------------
register(FeatureDef("abs_<band>", "spectral", "µV²", "(channels,)",
                    "Absolute band power: trapezoidal integral of the Welch PSD (Hann, config window/overlap) over the band edges.",
                    "Welch 1967; depends on amplifier gain and reference - prefer relative power across datasets."))
register(FeatureDef("rel_<band>", "spectral", "ratio (0-1)", "(channels,)",
                    "Band power divided by the summed power of all configured bands (sums to 1 across bands).",
                    "Standard qEEG normalisation."))
register(FeatureDef("peak_freq_<name>", "spectral", "Hz", "(channels,)",
                    "Frequency of the PSD maximum inside peak_frequency_range_hz (e.g. 7-13 Hz for the alpha peak).",
                    "Individual alpha frequency; resolution = 1/window_s."))
register(FeatureDef("ratio_<bandA>_<bandB>", "spectral", "ratio", "(channels,)",
                    "Absolute power of bandA divided by absolute power of bandB (e.g. theta/beta).",
                    "Commonly reported ratio; interpretation is left to the clinician."))
register(FeatureDef("asym_<band>_<left>_<right>", "spectral", "log ratio", "(pairs,)",
                    "log(abs power right) - log(abs power left) for a homologous pair from the montage; positive = more right power.",
                    "Pairs come from configs/montages/<name>.yaml; skipped with a warning if absent."))
register(FeatureDef("region_<region>_abs_<band>", "spectral", "µV²", "(regions,)",
                    "Mean absolute band power over the montage region's channels.",
                    "Regions come from the montage file."))
# ---- connectivity -------------------------------------------------------------------------------------
register(FeatureDef("conn_<measure>_<band>", "connectivity", "0-1", "(channels, channels)",
                    "Pairwise connectivity per band, symmetric, diagonal set to config value (0). "
                    "wpli = weighted phase-lag index |E[Im S_xy]| / E[|Im S_xy|]; coh = magnitude-squared coherence; "
                    "plv = phase-locking value.",
                    "Vinck et al. 2011 (wPLI); per epoch via the 'mne' backend (multitaper, spectral_connectivity_time) "
                    "or the 'fft' backend (Welch segments, dev default; D-012)."))
register(FeatureDef("conn_strength_<measure>_<band>", "connectivity", "0-1", "(channels,)",
                    "Per-channel mean connectivity to all other channels in the band (row mean excluding the diagonal); "
                    "joins the GCN node features when node_connectivity_strength is true.",
                    "Derived from conn_<measure>_<band>."))
register(FeatureDef("conn_global_<measure>_<band>", "connectivity", "0-1", "(1,)",
                    "Mean of the off-diagonal connectivity matrix in the band (one number per epoch).",
                    "Derived from conn_<measure>_<band>; used in the flat table and as a global biomarker."))
# ---- nonlinear ----------------------------------------------------------------------------------------
register(FeatureDef("hjorth_activity", "nonlinear", "µV²", "(channels,)", "Variance of the signal.", "Hjorth 1970."))
register(FeatureDef("hjorth_mobility", "nonlinear", "dimensionless (rad/sample)", "(channels,)",
                    "sqrt(var(dx/dt) / var(x)); 0 for a constant signal.", "Hjorth 1970."))
register(FeatureDef("hjorth_complexity", "nonlinear", "dimensionless", "(channels,)",
                    "mobility(dx/dt) / mobility(x); ~1 for a pure sine, larger for broadband noise; 0 for a constant signal.",
                    "Hjorth 1970."))
register(FeatureDef("sample_entropy", "nonlinear", "nats", "(channels,)",
                    "Sample entropy, order m (config), tolerance r = 0.2 * std; non-finite values (constant signal) are set to 0 and counted.",
                    "Richman & Moorman 2000; antropy implementation."))
register(FeatureDef("higuchi_fd", "nonlinear", "dimensionless (1-2)", "(channels,)",
                    "Higuchi fractal dimension with kmax from config; 1 for a constant/straight signal.",
                    "Higuchi 1988; antropy implementation."))


def feature_dictionary_markdown() -> str:
    lines = [
        "# Feature dictionary",
        "",
        f"Generated from `src/qeeg_pipeline/features/registry.py` (feature set version **{FEATURE_SET_VERSION}**). "
        "Do not edit by hand; run `python scripts/make_feature_dictionary.py`.",
        "",
        "Units: the pipeline works in microvolts (MNE's volts x 1e6). Absolute power depends on amplifier gain, "
        "reference and montage, so cross-dataset comparisons should prefer relative power and ratios. Band edges "
        "and all parameters come from `configs/features.yaml`. Nothing here is a clinical statement.",
        "",
        "| Name | Family | Unit | Shape per epoch | Definition | Reference / note | Version |",
        "|---|---|---|---|---|---|---|",
    ]
    for fd in REGISTRY.values():
        lines.append(f"| `{fd.name}` | {fd.family} | {fd.unit} | `{fd.shape}` | {fd.definition} | {fd.reference_note} | {fd.version} |")
    return "\n".join(lines) + "\n"
