"""Evidence layer: what was observed in one recording, compared with what, and how reliable the study is (D-044).

Everything is computed from numbers the pipeline produced: the run's subject-mean features, its QC record, the feature
files of the development participants of the served data set and the results bundle. The comparison group is the
study's own development participants - NOT healthy controls and NOT a normative database - and the recording itself is
always left out of it. No clinical meaning is attached to a difference: the text describes, it never diagnoses and never
suggests a treatment. A value that cannot be computed is reported as unavailable, never filled in.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from qeeg_pipeline.cortical import DK_LOBES, base_name

logger = logging.getLogger(__name__)

MIN_REFERENCE = 20                     # fewer comparison participants than this: no percentiles are reported
NOTABLE_LOW, NOTABLE_HIGH = 10.0, 90.0
Z_COUNT_LIMIT = 2.0
TOP_DEVIATIONS = 8
LOW_PROBABILITY = 0.70
NARROW_SPREAD = 0.05                    # middle half narrower than 5 % of the median: percentiles overstate differences

REGION_NAMES = {
    "bankssts": "banks of the superior temporal sulcus", "caudalanteriorcingulate": "caudal anterior cingulate",
    "caudalmiddlefrontal": "caudal middle frontal", "cuneus": "cuneus", "entorhinal": "entorhinal", "fusiform": "fusiform",
    "inferiorparietal": "inferior parietal", "inferiortemporal": "inferior temporal", "isthmuscingulate": "isthmus cingulate",
    "lateraloccipital": "lateral occipital", "lateralorbitofrontal": "lateral orbitofrontal", "lingual": "lingual",
    "medialorbitofrontal": "medial orbitofrontal", "middletemporal": "middle temporal", "parahippocampal": "parahippocampal",
    "paracentral": "paracentral", "parsopercularis": "pars opercularis", "parsorbitalis": "pars orbitalis",
    "parstriangularis": "pars triangularis", "pericalcarine": "pericalcarine", "postcentral": "postcentral",
    "posteriorcingulate": "posterior cingulate", "precentral": "precentral", "precuneus": "precuneus",
    "rostralanteriorcingulate": "rostral anterior cingulate", "rostralmiddlefrontal": "rostral middle frontal",
    "superiorfrontal": "superior frontal", "superiorparietal": "superior parietal", "superiortemporal": "superior temporal",
    "supramarginal": "supramarginal", "frontalpole": "frontal pole", "temporalpole": "temporal pole",
    "transversetemporal": "transverse temporal", "insula": "insula",
}

FEATURE_NAMES = {
    "peak_freq_alpha": "alpha peak frequency", "ratio_theta_beta": "theta/beta power ratio", "hjorth_activity": "Hjorth activity",
    "hjorth_mobility": "Hjorth mobility", "hjorth_complexity": "Hjorth complexity", "sample_entropy": "sample entropy",
    "higuchi_fd": "Higuchi fractal dimension",
}

# Plain-language definitions shown next to the numbers (what a measure is, never what it means clinically).
EXPLANATIONS = {
    "rel_power": "Relative band power is the share of the signal power between 1 and 45 Hz that falls in one frequency band. "
                 "It says how the power is distributed, not how large the signal is. It changes with eyes open or closed, "
                 "drowsiness, age, medication and muscle activity.",
    "peak_freq_alpha": "The alpha peak frequency is the frequency between 7 and 13 Hz with the most power. It is not defined "
                       "clearly when a recording has no distinct alpha rhythm.",
    "connectivity": "The weighted phase-lag index (wPLI, 0 to 1) measures how consistently two estimated sources lead or lag "
                    "each other. Higher means a more consistent phase relation. It is not proof of a direct anatomical link, "
                    "and sources estimated from 31 scalp electrodes share signal with their neighbours.",
    "higuchi_fd": "The Higuchi fractal dimension (1 to 2) describes how irregular the waveform is. It rises with high-frequency "
                  "content, including muscle noise.",
    "sample_entropy": "Sample entropy describes how unpredictable the signal is from its recent past. It is sensitive to noise.",
    "z": "A z-score here is the distance from the mean of this study's development participants in standard deviations. "
         "It is not a distance from a healthy norm, and a large value is not by itself an abnormality.",
}


# Why a measure is part of the analysis (a methodological reason, never a clinical one) and what limits reading it.
FAMILIES = {
    "rel_": ("It is one of the spectral features the model reads, and the standard description of how a resting EEG's "
             "power is spread over frequencies.",
             "Eyes open or closed, drowsiness, age, medication, eye movements (slow bands) and muscle tension (fast bands) "
             "all change it. The recording conditions are not known to this analysis."),
    "peak_freq_alpha": ("The frequency of the alpha rhythm is a basic property of a resting EEG and one of the features the "
                        "model reads.",
                        "It is poorly defined without a clear alpha peak and depends on eye state, age and vigilance."),
    "conn_strength": ("Connectivity strength is the graph information the model reads about how regions relate in phase.",
                      "Source estimates from 31 electrodes on a template head leak into each other; the index is not an "
                      "anatomical connection and not evidence of cause and effect."),
    "higuchi_fd": ("It is one of the nonlinear features the model reads, describing waveform irregularity.",
                   "It rises with high-frequency noise, including muscle activity; in this study the exploratory clusters "
                   "also partly follow recording quality."),
    "sample_entropy": ("It is one of the nonlinear features the model reads, describing predictability of the signal.",
                       "It depends on noise, filtering and segment length."),
}


def family_of(measure_id: str) -> tuple[str, str]:
    return next((v for k, v in FAMILIES.items() if measure_id.startswith(k)), ("It is one of the extracted features.", ""))


def where_text(measure: dict[str, Any]) -> str:
    """Which lobes sit furthest from the middle of the comparison participants for this measure."""
    ranked = sorted((x for x in measure.get("lobes") or [] if x.get("percentile") is not None),
                    key=lambda x: -abs(x["percentile"] - 50))
    if not ranked:
        return "Averaged over all cortical regions; no regional comparison is available."
    parts = [f"{x['lobe']} (percentile {x['percentile']:.0f}, {x['n_regions']} regions)" for x in ranked[:3]]
    return "Furthest from the middle of the comparison group in: " + ", ".join(parts) + "."


def region_title(node: str) -> str:
    base, _, hemi = node.rpartition("-")
    if hemi not in ("lh", "rh"):
        return node
    return f"{'left' if hemi == 'lh' else 'right'} {REGION_NAMES.get(base, base)}"


def feature_title(name: str) -> str:
    if name.startswith("rel_"):
        return f"relative {name[4:]} power"
    if name.startswith("abs_"):
        return f"absolute {name[4:]} power"
    if name.startswith("conn_strength_"):
        _, _, measure, band = name.split("_", 3)
        return f"mean {measure.replace('wpli', 'wPLI')} connectivity strength, {band}"
    return FEATURE_NAMES.get(name, name.replace("_", " "))


def lobe_of(node: str) -> str | None:
    base = base_name(node)
    return next((lobe for lobe, names in DK_LOBES.items() if base in names), None)


@dataclass(frozen=True)
class Reference:
    """Subject-mean features of the development participants: ``matrix[i]`` belongs to ``subjects[i]``."""
    subjects: tuple[str, ...]
    names: tuple[str, ...]
    matrix: np.ndarray
    features_config_hash: str


@lru_cache(maxsize=4)
def load_reference(features_dir: str, splits_file: str) -> Reference | None:
    from qeeg_pipeline.training.splits import load_splits
    folder = Path(features_dir)
    if not Path(splits_file).is_file() or not folder.is_dir():
        return None
    subjects, rows, names, cfg_hash = [], [], (), ""
    for sid in sorted(map(str, load_splits(splits_file).dev)):
        f = folder / f"{sid}_features.npz"
        if not f.is_file():
            continue
        with np.load(f, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
            row = z["flat"].astype(np.float64).mean(axis=0)
        these = tuple(header["flat_names"])
        if names and (these != names or header.get("features_config_hash") != cfg_hash):
            logger.warning("evidence: %s has other features than the rest of the reference; skipped", sid)
            continue
        names, cfg_hash = these, str(header.get("features_config_hash", ""))
        subjects.append(sid)
        rows.append(row)
    if len(rows) < MIN_REFERENCE:
        return None
    return Reference(tuple(subjects), names, np.vstack(rows), cfg_hash)


def _distribution(ref: np.ndarray, value: float, bins: int = 14) -> dict[str, Any]:
    lo, hi = float(min(ref.min(), value)), float(max(ref.max(), value))
    if hi <= lo:
        hi = lo + 1e-9
    counts, edges = np.histogram(ref, bins=bins, range=(lo, hi))
    q10, q25, q50, q75, q90 = np.percentile(ref, [10, 25, 50, 75, 90])
    return {"n": int(len(ref)), "p10": float(q10), "p25": float(q25), "median": float(q50), "p75": float(q75),
            "p90": float(q90), "percentile": round(float((ref < value).mean() * 100.0), 1),
            "histogram": {"edges": [round(float(e), 6) for e in edges], "counts": [int(c) for c in counts]}}


def position_text(percentile: float) -> str:
    if percentile >= 100:
        return "higher than every one of the comparison participants"
    if percentile <= 0:
        return "lower than every one of the comparison participants"
    if percentile >= NOTABLE_HIGH:
        return f"higher than {percentile:.0f} % of the comparison participants"
    if percentile <= NOTABLE_LOW:
        return f"lower than {100 - percentile:.0f} % of the comparison participants"
    if percentile > 75:
        return "above the middle half of the comparison participants, within the 10th to 90th percentile"
    if percentile < 25:
        return "below the middle half of the comparison participants, within the 10th to 90th percentile"
    return "within the middle half of the comparison participants"


class _Columns:
    """Mean over the cortical nodes of one per-node feature, for the recording and for every reference participant."""

    def __init__(self, values: dict[str, float], ref: Reference | None) -> None:
        self.values, self.ref = values, ref
        self.index = {n: i for i, n in enumerate(ref.names)} if ref else {}
        self.nodes = sorted({n.split("__", 1)[0] for n in values if "__rel_" in n})

    def mean(self, feature: str, nodes: list[str] | None = None) -> tuple[float | None, np.ndarray | None]:
        cols = [f"{n}__{feature}" for n in (nodes if nodes is not None else self.nodes)]
        cols = [c for c in cols if c in self.values and np.isfinite(self.values[c])]
        if not cols:
            return None, None
        value = float(np.mean([self.values[c] for c in cols]))
        if self.ref is None or any(c not in self.index for c in cols):
            return value, None
        return value, self.ref.matrix[:, [self.index[c] for c in cols]].mean(axis=1)


def _measure(cols: _Columns, feature: str, title: str, unit: str, explain: str, band_hz: list[float] | None = None) -> dict | None:
    value, ref = cols.mean(feature)
    if value is None:
        return None
    out = {"id": feature, "title": title, "unit": unit, "value": value, "explanation": explain, "band_hz": band_hz,
           "reference": None if ref is None else _distribution(ref, value)}
    lobes = []
    for lobe in DK_LOBES:
        members = [n for n in cols.nodes if lobe_of(n) == lobe]
        v, r = cols.mean(feature, members) if members else (None, None)
        if v is not None:
            lobes.append({"lobe": lobe, "n_regions": len(members), "value": v,
                          "percentile": None if r is None else round(float((r < v).mean() * 100), 1),
                          "median": None if r is None else float(np.median(r))})
    out["lobes"] = lobes
    return out


def _fmt(v: float, unit: str) -> str:
    if unit == "share":
        return f"{100 * v:.1f} %"
    if unit == "Hz":
        return f"{v:.2f} Hz"
    return f"{v:.3f}"


def _finding(m: dict[str, Any]) -> dict[str, Any]:
    r = m["reference"]
    statement = f"{m['title']} averaged over the cortical regions was {_fmt(m['value'], m['unit'])}"
    if r:
        statement += (f", {position_text(r['percentile'])} (their median {_fmt(r['median'], m['unit'])}, middle half "
                      f"{_fmt(r['p25'], m['unit'])} to {_fmt(r['p75'], m['unit'])}).")
        spread = r["p75"] - r["p25"]
        if r["median"] and abs(spread / r["median"]) < NARROW_SPREAD:
            statement += " The comparison values lie very close together, so the absolute difference is small."
    else:
        statement += ". No comparison group is available."
    why, limits = family_of(m["id"])
    return {"id": m["id"], "title": m["title"], "statement": statement, "where": where_text(m), "why": why,
            "limitations": limits,
            "notable": bool(r) and not NOTABLE_LOW < r["percentile"] < NOTABLE_HIGH,
            "percentile": r["percentile"] if r else None}


def _amplitude_bound(feature: str) -> bool:
    """Absolute source-space power and activity are in model units that follow amplitude and head model: not compared."""
    return feature.startswith("abs_") or feature == "hjorth_activity"


def _deviations(values: dict[str, float], ref: Reference) -> dict[str, Any]:
    names = [n for n in ref.names if n in values and "__" in n and not _amplitude_bound(n.split("__", 1)[1])]
    idx = [ref.names.index(n) for n in names] if len(names) != len(ref.names) else list(range(len(ref.names)))
    sub = ref.matrix[:, idx]
    x = np.array([values[n] for n in names])
    mean, sd = sub.mean(axis=0), sub.std(axis=0, ddof=1)
    ok = (sd > 1e-12) & np.isfinite(x)
    z = np.where(ok, (x - mean) / np.where(ok, sd, 1.0), 0.0)
    order = np.argsort(-np.abs(z))
    top = []
    for i in order[:TOP_DEVIATIONS]:
        if not ok[i]:
            continue
        node, feat = names[i].split("__", 1)
        top.append({"node": node, "region": region_title(node), "lobe": lobe_of(node), "feature": feat,
                    "title": feature_title(feat), "value": float(x[i]), "reference_mean": float(mean[i]),
                    "reference_sd": float(sd[i]), "z": round(float(z[i]), 2),
                    "percentile": round(float((sub[:, i] < x[i]).mean() * 100), 1)})
    n_eval, n_far = int(ok.sum()), int((np.abs(z[ok]) >= Z_COUNT_LIMIT).sum())
    return {"n_evaluated": n_eval, "n_beyond": n_far, "threshold": Z_COUNT_LIMIT, "top": top,
            "note": (f"{n_far} of {n_eval} node features lie {Z_COUNT_LIMIT:g} or more standard deviations from the comparison "
                     f"mean. With this many measures some are expected by chance (about {round(0.046 * n_eval)} if they were "
                     "independent and normally distributed; they are neither), so this list is for inspection, not a test. "
                     "Absolute power and Hjorth activity are left out because their size follows the amplitude and head model.")}


def considerations(pred: dict[str, Any], measures: list[dict[str, Any]], *, ica_cap: int | None,
                   has_reference: bool) -> list[dict[str, str]]:
    """Questions for a qualified reviewer. Each is triggered by a fact of this run or is a stated limit of the method.
    They are never diagnoses, never treatment suggestions."""
    qc, out = pred.get("qc") or {}, []

    def add(topic: str, text: str, trigger: str) -> None:
        out.append({"topic": topic, "text": text, "trigger": trigger})

    total, dropped = qc.get("epochs_total"), qc.get("epochs_dropped")
    if total and dropped is not None and dropped / total >= 0.20:
        add("Signal quality", "A large part of the recording was rejected as artefact. Check the raw trace and consider "
            "whether a repeat recording is needed before relying on any value.", f"{dropped} of {total} epochs rejected")
    removed = len(qc.get("ica_removed") or [])
    if ica_cap and removed >= ica_cap:
        add("Signal quality", "The limit on removed artefact components was reached, so artefact may remain in the signal. "
            "Inspect the cleaned traces.", f"{removed} ICA components removed (limit {ica_cap})")
    interp = list(qc.get("channels_interpolated") or [])
    if interp:
        add("Signal quality", "Some channels were reconstructed from their neighbours and add no independent information. "
            "Check whether they matter for the regions you are reading.", "interpolated: " + ", ".join(interp))
    if qc.get("ica_eog_source") == "proxy":
        add("Signal quality", "Eye movements were identified with frontal scalp channels because no eye channel was recorded. "
            "Read frontal slow-wave values with caution.", "no recorded EOG")
    fast = [m for m in measures if m["id"] in ("rel_gamma", "rel_beta", "higuchi_fd") and m["reference"]
            and m["reference"]["percentile"] >= NOTABLE_HIGH]
    if fast:
        add("Possible artefact", "High values of fast-frequency or irregularity measures can come from muscle tension. Look "
            "at the raw and cleaned traces before treating them as brain activity.",
            ", ".join(f"{m['title']} at percentile {m['reference']['percentile']:.0f}" for m in fast))
    p = pred.get("model_confidence")
    if p is not None and p < LOW_PROBABILITY:
        add("Model output", "The classifier did not clearly favour one cluster. Do not rely on the assignment.",
            f"classifier probability {p:.2f}")
    add("Recording conditions", "Eyes open or closed, vigilance or sleepiness, time since sleep, caffeine, nicotine, "
        "medication, age and neurological history are not part of this analysis. Each can change these EEG measures; confirm "
        "them from the clinical record before interpreting a difference.", "not recorded with this analysis")
    add("Comparison group", "Differences are relative to other participants of this study, not to healthy people or a "
        "normative database. They do not show that anything is abnormal." if has_reference else
        "No comparison group is available, so no value can be read as high or low.", "study-internal reference")
    add("Clinical assessment", "Diagnosis and treatment decisions rest with the qualified clinician: history, examination "
        "and validated rating instruments. This output contains no diagnostic information and supports no treatment choice.",
        "applies to every report")
    return out


def build_observations(pred: dict[str, Any], reference: Reference | None, *, bands_hz: dict[str, list[float]],
                       ica_cap: int | None = None) -> dict[str, Any]:
    values = pred.get("subject_features") or {}
    note = None
    hash_now = (pred.get("checkpoint_meta") or {}).get("features_config_hash")
    if reference is not None and hash_now and reference.features_config_hash != hash_now:
        reference, note = None, "the stored comparison features were computed with another feature configuration"
    ref_info: dict[str, Any] | None = None
    if reference is not None:
        n_before = len(reference.subjects)
        keep = [i for i, s in enumerate(reference.subjects) if s != str(pred.get("subject_id"))]
        reference = Reference(tuple(reference.subjects[i] for i in keep), reference.names, reference.matrix[keep],
                              reference.features_config_hash)
        own = " (this recording excluded)" if len(keep) < n_before else ""
        ref_info = {"n": len(keep), "description": f"{len(keep)} development participants of this data set{own}. They are "
                    "study participants without clinical labels, not healthy controls."}
    cols = _Columns(values, reference)
    measures = []
    for band, hz in bands_hz.items():
        m = _measure(cols, f"rel_{band}", f"Relative {band} power", "share", EXPLANATIONS["rel_power"], [float(v) for v in hz])
        if m:
            measures.append(m)
    for feature, title, unit, explain in (
            ("peak_freq_alpha", "Alpha peak frequency", "Hz", EXPLANATIONS["peak_freq_alpha"]),
            ("conn_strength_wpli_theta", "Theta connectivity (wPLI)", "index", EXPLANATIONS["connectivity"]),
            ("conn_strength_wpli_alpha", "Alpha connectivity (wPLI)", "index", EXPLANATIONS["connectivity"]),
            ("conn_strength_wpli_beta", "Beta connectivity (wPLI)", "index", EXPLANATIONS["connectivity"]),
            ("higuchi_fd", "Higuchi fractal dimension", "index", EXPLANATIONS["higuchi_fd"]),
            ("sample_entropy", "Sample entropy", "index", EXPLANATIONS["sample_entropy"])):
        m = _measure(cols, feature, title, unit, explain)
        if m:
            measures.append(m)
    findings = [_finding(m) for m in measures]
    ranked = sorted((f for f in findings if f["notable"]), key=lambda f: -abs(f["percentile"] - 50))
    if reference is None:
        headline = "The recording was measured, but no comparison group is available, so no value is called high or low."
    elif ranked:
        headline = (f"{len(ranked)} of {len(findings)} summary measures lie outside the 10th to 90th percentile of the "
                    "comparison participants.")
    else:
        headline = (f"All {len(findings)} summary measures lie between the 10th and 90th percentile of the comparison "
                    "participants.")
    return {"reference": ref_info, "reference_note": note, "headline": headline, "measures": measures, "findings": findings,
            "key_findings": [f["id"] for f in ranked[:4]],
            "deviations": None if reference is None else _deviations(values, reference),
            "n_features": sum(1 for n in values if "__" in n), "n_regions": len(cols.nodes),
            "connectivity": _lobe_connectivity(pred),
            "considerations": considerations(pred, measures, ica_cap=ica_cap, has_reference=reference is not None),
            "z_explanation": EXPLANATIONS["z"]}


def _lobe_connectivity(pred: dict[str, Any]) -> dict[str, Any] | None:
    """Lobe x hemisphere summary of the connectivity matrix (readable, unlike 68 x 68)."""
    from qeeg_pipeline.recommendation.report import lobe_matrix
    matrix, nodes = pred.get("connectivity_mean"), pred.get("connectivity_nodes") or []
    if not matrix or not nodes:
        return None
    lobes = {n: lobe_of(n) for n in nodes}
    if not any(lobes.values()):
        return None
    out, names = lobe_matrix(np.asarray(matrix, float), list(nodes), lobes)
    titles = [("L " if g.endswith("-lh") else "R ") + g.rsplit("-", 1)[0] for g in names]
    return {"label": pred.get("connectivity_label", "connectivity"), "groups": titles,
            "matrix": [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in out]}


def rule_text(criteria: str | None) -> str:
    """The stored validity rule in words a reader can follow."""
    return str(criteria or "").replace("p_null <= 0.05", "p against the null ≤ 0.05").replace("split_half_r >= 0.5", "split-half r ≥ 0.5")


def validation_summary(bundle_dir: Path | None, processed_dir: Path | None) -> dict[str, Any]:
    """What the study has and has not established, read from the results bundle and the discovery file."""
    def read(p: Path | None) -> Any:
        try:
            return None if p is None else json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    b = read(None if bundle_dir is None else bundle_dir / "bundle.json")
    if not b:
        return {"available": False, "established": False, "summary": "No results bundle is available, so nothing about "
                "the model's performance or the cluster structure can be stated."}
    disc = read(None if processed_dir is None else processed_dir / "subtypes" / "discovery.json")
    pe = b.get("primary_endpoint") or {}
    test = ((b.get("models") or {}).get(pe.get("model")) or {}).get("test") or {}
    rows = []
    for c in b.get("comparison") or []:
        t = ((b.get("models") or {}).get(c.get("model")) or {}).get("test") or {}
        rows.append({"model": c.get("model"), "kind": c.get("kind"), "cv_macro_f1": c.get("cv_macro_f1"),
                     "cv_macro_f1_sd": c.get("cv_macro_f1_sd"), "test_macro_f1": t.get("macro_f1"),
                     "test_ci": [t.get("ci_low"), t.get("ci_high")] if t else None})
    baselines = [r for r in rows if r["kind"] == "baseline" and r["test_macro_f1"] is not None]
    best = max(baselines, key=lambda r: r["test_macro_f1"]) if baselines else None
    fusion_f1 = pe.get("macro_f1")
    beats = None if best is None or fusion_f1 is None else bool(fusion_f1 > best["test_macro_f1"])
    structure = None if not disc else bool(disc.get("structure_validated"))
    cluster_labels = b.get("label_provenance") == "cluster_derived"
    statements = []
    if structure is False:
        statements.append(f"No number of clusters passed the validity checks ({rule_text(disc.get('criteria'))}). The clusters are "
                          "exploratory and unconfirmed.")
    elif structure:
        statements.append(f"The cluster structure passed this project's validity checks (k = {disc.get('chosen_k')}). It "
                          "has no clinical validation.")
    elif cluster_labels:
        statements.append("The cluster validation results are not available.")
    if best is not None and beats is False:
        statements.append(f"The deep model did not beat the simple baselines on the {pe.get('n')} held-out participants "
                          f"(macro-F1 {fusion_f1:.2f} against {best['test_macro_f1']:.2f}).")
    elif best is not None and beats:
        statements.append(f"On {pe.get('n')} held-out participants the deep model scored {fusion_f1:.2f} against "
                          f"{best['test_macro_f1']:.2f} for the best baseline; this is not external validation.")
    if cluster_labels:
        statements.append("The labels were made by clustering the same EEG features, so model agreement with them is not "
                          "biological validity.")
    if b.get("synthetic"):
        statements.append("The model was developed on synthetic recordings; it says nothing about people.")
    statements.append("No external data set, no clinical labels checked by clinicians and no outcome measure have been used.")
    return {"available": True, "established": False,        # nothing in this project establishes clinical validity
            "summary": "Not established: no reliable subtype structure and no generalisable prediction performance have "
                       "been shown.",
            "statements": statements, "label_provenance": b.get("label_provenance"), "synthetic": bool(b.get("synthetic")),
            "cohort": b.get("cohort"), "run_id": b.get("run_id"), "seed": b.get("seed"), "n_subjects": b.get("n_subjects"),
            "n_test": b.get("n_test"), "n_folds": b.get("n_folds"), "test_policy": b.get("test_policy"),
            "structure_validated": structure,
            "clusters": None if not disc else {**{k: disc.get(k) for k in (
                "chosen_k", "cluster_sizes", "solutions", "associations", "n_development", "n_test", "caveat")},
                "criteria": rule_text(disc.get("criteria"))},
            "primary": pe or None, "chance": (b.get("chance") or {}).get("macro_f1_guessing"), "models": rows,
            "beats_baselines": beats,
            "calibration": None if not test else {"ece_raw": test.get("ece"), "brier_raw": test.get("brier"),
                                                  "ece_calibrated": (test.get("calibrated") or {}).get("ece"),
                                                  "brier_calibrated": (test.get("calibrated") or {}).get("brier"),
                                                  "n": test.get("n"), "reliability": test.get("reliability"),
                                                  "reliability_calibrated": (test.get("calibrated") or {}).get("reliability")},
            "shuffle_controls": b.get("shuffle_controls") or None}
