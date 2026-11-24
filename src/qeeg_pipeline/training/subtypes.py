"""Exploratory subtype discovery for a data set WITHOUT diagnostic labels (D-039).

The AIIMS protocol's own method (training/clustering.py): z-score each subject's features against the development
subjects, hierarchical clustering on 1 - Pearson r with Ward linkage, and the three validity checks (elbow,
silhouette vs a multivariate-normal null, split-half reliability).

Order matters for honesty, and is enforced here:

1. a test set of subjects is drawn FIRST (seeded, never used to fit anything);
2. the number of subtypes k and the cluster centroids are chosen on the development subjects only;
3. test subjects are assigned to the nearest development centroid (the same rule the served model's labels follow);
4. a k is called "validated" only if its silhouette beats the null (p <= 0.05) AND split-half r >= 0.5; if none is,
   the best-silhouette k is still used so the pipeline runs, but every artefact says ``structure_validated: false``.

Circularity (D-001): the labels are functions of the same EEG features the classifier sees, so a high score measures
how well the network re-learns the clustering, not clinical truth. Associations of the subtypes with an independent
measure (the Stroop task here) are the only external evidence, and are reported as exploratory.

Output: a registry and a knowledge base for the discovered subtypes (schema-valid, DRAFT, no treatment statements - none
exists for data-derived groups), a profile ``<cohort>_subtypes`` that points at them, ``discovery.json/md`` and the
fixed test list. Everything lives under git-ignored paths.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from qeeg_pipeline.config import load_config
from qeeg_pipeline.paths import CONFIG_DIR, REPO_ROOT
from qeeg_pipeline.training.clustering import HierarchicalClusterLabels, evaluate_solutions, zscores

logger = logging.getLogger(__name__)
META_COLUMNS = ("subject_id", "group", "n_epochs", "synthetic")
UNVERIFIED = "[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]"
MIN_SPLIT_HALF_R, MAX_P_NULL = 0.5, 0.05
METHOD_VERSION = "exact-null+50-split-half"        # part of the cache key: change it whenever evaluate_solutions changes
CAVEAT = ("Data-derived subtypes: groups found by clustering this data set's resting EEG features. They are research "
          "groupings without a clinical label, have not been related to any clinical outcome, and no evidence base exists for them.")


@dataclass
class Discovery:
    profile: str
    test_file: Path
    k: int
    validated: bool
    report: dict[str, Any]


def choose_k(solutions: list[dict[str, Any]]) -> tuple[int, bool]:
    """The best-silhouette k among those that pass both validity checks; if none passes, the best silhouette overall."""
    ok = [s for s in solutions if s["p_null"] is not None and s["p_null"] <= MAX_P_NULL
          and s["split_half_r"] is not None and s["split_half_r"] >= MIN_SPLIT_HALF_R]
    pool, validated = (ok, True) if ok else (solutions, False)
    return int(max(pool, key=lambda s: s["silhouette"])["k"]), validated


def split_test(ids: list[str], fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """(dev, test): a seeded random hold-out drawn before any fitting."""
    rng = np.random.default_rng(seed)
    n_test = max(1, int(round(fraction * len(ids))))
    test = sorted(rng.choice(sorted(ids), size=n_test, replace=False).tolist())
    return sorted(set(ids) - set(test)), test


def describe_clusters(table: pd.DataFrame, labels: pd.Series, cols: list[str], dev: list[str], top: int = 4,
                      ) -> dict[str, list[dict[str, Any]]]:
    """Per cluster: the per-node features that deviate most from the development mean (z of the cluster mean)."""
    x = table.set_index("subject_id")[cols]
    mu, sd = x.loc[dev].mean(), x.loc[dev].std(ddof=1).replace(0, np.nan)
    out: dict[str, list[dict[str, Any]]] = {}
    for c in sorted(set(labels)):
        members = [s for s in labels.index if labels[s] == c and s in set(dev)]
        if not members:
            out[c] = []
            continue
        z = ((x.loc[members].mean() - mu) / sd).dropna()
        z = z[[col for col in z.index if "__" in col]]            # per-node features resolve against any node set
        best = z.reindex(z.abs().sort_values(ascending=False).index)[:top]
        out[c] = [{"column": col, "z": float(v)} for col, v in best.items()]
    return out


def registry_and_kb(cohort: str, class_ids: list[str], sizes: dict[str, int], features: dict[str, list[dict[str, Any]]],
                    k: int, validated: bool, bands: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    note = CAVEAT + ("" if validated else " The cluster structure did NOT pass the validity checks (silhouette vs null, "
                                          "split-half reliability): treat every subtype as unconfirmed.")
    registry = {
        "schema_version": "1.0",
        "source": {"citation": f"Data-derived subtypes of data set '{cohort}' (hierarchical clustering, 1 - r, Ward; D-039)",
                   "doi": "n/a", "modality": "resting-state qEEG, cortical-region features", "local_copy": "n/a",
                   "key_limitation": note},
        "eeg_adaptation": {"nodes": "cortical regions of a template-head eLORETA source estimate (D-033)",
                           "subcortical": "excluded"},
        "recoverability_levels": {"data_derived": "defined by clustering this data set's resting EEG features: recoverable "
                                                  "from resting EEG by construction, clinical meaning unknown"},
        "biotypes": [{"id": cid, "label": cid.replace("cluster_", "Subtype "), "display_name":
                      f"Data-derived subtype {int(cid.split('_')[1]) + 1} of {k} (n = {sizes.get(cid, 0)})",
                      "description": note, "circuits": [], "defining_measure": "qEEG feature profile",
                      "definition_condition": "task_free", "eeg_recoverability": "data_derived", "n_in_source": 0,
                      "source_ref": "this data set (discovery.md)"} for cid in class_ids]}
    profiles = []
    for cid in class_ids:
        bms = []
        for f in features.get(cid, []):
            node, feat = f["column"].split("__", 1)
            band = next((b for b in bands if feat.endswith(f"_{b}")), None)
            bms.append({"feature": feat, "direction": "increased" if f["z"] > 0 else "decreased", "region_or_pair": node,
                        "band": band, "threshold_z": 0.5, "basis": "assumption",
                        "source_note": f"Cluster mean vs the development mean in this data set: z = {f['z']:+.2f}. A property "
                                       "of this data set's cluster, not a literature finding.",
                        "note": "data-derived"})
        if not bms:     # the schema needs one; a global connectivity summary is always evaluable
            bms = [{"feature": "conn_global_wpli_alpha", "direction": "within_norm", "region_or_pair": "global", "band": "alpha",
                    "threshold_z": 1.0, "basis": "assumption", "source_note": "placeholder expectation: no distinguishing feature found",
                    "note": "data-derived"}]
        profiles.append({
            "id": cid, "name": cid.replace("cluster_", "Subtype ") + " (data-derived)", "status": "DRAFT",
            "characteristic_biomarkers": bms,
            "interpretation": note + " Its characteristic features listed here are the cortical-region features that "
                                     "deviate most from the development mean in this subtype.",
            "pharmacotherapy_class": UNVERIFIED, "tms_target_modality": UNVERIFIED, "psychotherapy_type": UNVERIFIED,
            "references": [{"citation": f"Discovery report of data set '{cohort}' (internal, unreviewed)", "verified": False,
                            "verified_by": None, "verified_on": None}],
            "notes": "No evidence links a data-derived subtype to any treatment; treatment fields stay unverified."})
    kb = {"schema_version": "1.1", "status": "DRAFT",
          "content_rules": "Data-derived subtypes (D-039): descriptions and expectations come only from this data set's "
                           "clustering; every treatment field is the unverified literal because no source exists.",
          "source_document": {"title": f"Data-derived subtypes, data set {cohort}", "reference": "docs/DATA_INTEGRATION_GUIDE.md",
                              "verified_by": None, "verified_on": None},
          "profiles": profiles}
    return registry, kb


def association_tests(labels: pd.Series, clinical: pd.DataFrame, measures: list[str], min_group: int = 3) -> list[dict[str, Any]]:
    """Kruskal-Wallis of each independent measure across the subtypes (exploratory, uncorrected)."""
    out = []
    clin = clinical.drop_duplicates("subject_id").set_index("subject_id")
    for m in measures:
        if m not in clin:
            continue
        v = pd.to_numeric(clin[m], errors="coerce").reindex(labels.index)
        groups = {c: v[labels == c].dropna().to_numpy(float) for c in sorted(set(labels))}
        usable = {c: g for c, g in groups.items() if len(g) >= min_group}
        row: dict[str, Any] = {"measure": m, "n": int(v.notna().sum()),
                               "by_subtype": {c: {"n": len(g), "median": float(np.median(g))} for c, g in groups.items() if len(g)}}
        if len(usable) >= 2 and len({float(x) for g in usable.values() for x in g}) > 1:
            h, p = stats.kruskal(*usable.values())
            n_tot, k = sum(len(g) for g in usable.values()), len(usable)
            row.update(H=float(h), p_value=float(p), epsilon_squared=float(max(h - k + 1, 0.0) / (n_tot - k)) if n_tot > k else None)
        out.append(row)
    return out


def _cached_solutions(out_dir: Path, z: np.ndarray, dev: list[str], cols: list[str], ks: list[int], seed: int, n_null: int,
                      ) -> list[dict[str, Any]]:
    """``evaluate_solutions`` (the null test takes ~40 min on 1565 features), reused when the inputs are identical."""
    import hashlib
    key = hashlib.sha256(np.ascontiguousarray(z, np.float64).tobytes() + "|".join(dev + cols).encode()
                         + f"{ks}{seed}{n_null}|{METHOD_VERSION}".encode()).hexdigest()[:16]
    cache = out_dir / "solutions_cache.json"
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("key") == key:
            logger.info("subtype discovery: reusing the cached cluster-validity results")
            return saved["solutions"]
    sols = evaluate_solutions(z, ks, n_null=n_null, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"key": key, "solutions": sols}, default=float), encoding="utf-8")
    return sols


def quality_confounds(labels: pd.Series, qc_csv: Path) -> list[dict[str, Any]]:
    """Do the subtypes differ in recording quality? (rejected-epoch share, ICA components removed, interpolated channels,
    duration) A subtype that tracks signal quality is an artefact grouping, not a neurophysiological one."""
    if not qc_csv.exists():
        return []
    q = pd.read_csv(qc_csv).drop(columns=["group"], errors="ignore")
    q = q[q["status"] == "ok"].assign(rejected_epoch_share=lambda d: d["epochs_dropped"] / d["epochs_total"])
    q["label"] = q["subject_id"].astype(str).map(labels.to_dict())
    q = q.dropna(subset=["label"])
    out = []
    for m in ("rejected_epoch_share", "ica_n_removed", "n_interpolated", "duration_s"):
        groups = {c: q.loc[q["label"] == c, m].to_numpy(float) for c in sorted(set(q["label"]))}
        usable = [g for g in groups.values() if len(g) >= 3]
        row: dict[str, Any] = {"measure": m, "medians": {c: float(np.median(g)) for c, g in groups.items() if len(g)}}
        if len(usable) >= 2 and len({float(v) for g in usable for v in g}) > 1:
            row["p_value"] = float(stats.kruskal(*usable).pvalue)
        out.append(row)
    return out


def discover_for_dataset(root: Path, spec: Any, rd: Any) -> Discovery:
    """Run discovery on the extracted features of ``spec``'s data set and write everything training needs."""
    cfg = load_config(profile=rd.profile)
    proc = cfg.resolve(cfg.data.processed_dir) / spec.cohort
    feat_dir = proc / "features"
    table = pd.read_csv(feat_dir / "subject_table.csv")
    cols = [c for c in table.columns if c not in META_COLUMNS and pd.api.types.is_numeric_dtype(table[c])]
    x = table[cols].replace([np.inf, -np.inf], np.nan)
    keep = [c for c in cols if x[c].notna().all() and x[c].std() > 1e-12]
    table = table.assign(**{c: x[c] for c in keep})[["subject_id", *[c for c in table.columns if c in META_COLUMNS[1:]], *keep]]
    ids = table["subject_id"].astype(str).tolist()
    seed = cfg.train.random_seed
    dev, test = split_test(ids, cfg.train.split.test_fraction or 0.25, seed)
    z_dev, _, _ = zscores(table.set_index("subject_id").loc[dev, keep].to_numpy(np.float64),
                          table.set_index("subject_id").loc[dev, keep].to_numpy(np.float64))
    ks = [k for k in spec.cluster_k if 2 <= k <= len(dev) // (2 * cfg.train.split.min_subjects_per_class)]
    if not ks:
        raise ValueError(f"{len(dev)} development subjects are too few to compare k = {spec.cluster_k}")
    solutions = _cached_solutions(proc / "subtypes", z_dev, dev, keep, ks, seed, n_null=1000)
    k, validated = choose_k(solutions)
    prov = HierarchicalClusterLabels(k=k).fit(table, dev, feature_columns=keep)
    labels = prov.labels(ids, table)
    class_ids = prov.class_names
    sizes = labels.value_counts().to_dict()
    if len(sizes) < k:
        raise ValueError(f"subtype discovery produced {len(sizes)} group(s) for k = {k} ({sizes}); refusing to train on it")
    features = describe_clusters(table, labels, keep, dev)
    bands = list(cfg.features.bands_hz)
    registry, kb = registry_and_kb(spec.cohort, class_ids, sizes, features, k, validated, bands)

    sub_dir = CONFIG_DIR / "subtypes"
    sub_dir.mkdir(exist_ok=True)
    reg_path, kb_path = sub_dir / f"{spec.cohort}_registry.yaml", sub_dir / f"{spec.cohort}_kb.json"
    reg_path.write_text(yaml.safe_dump(registry, sort_keys=False, allow_unicode=True), encoding="utf-8")
    kb_path.write_text(json.dumps(kb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rel = lambda p: p.relative_to(REPO_ROOT).as_posix()  # noqa: E731
    profile = f"{spec.cohort}_subtypes"
    prof = {"_base": f"{spec.cohort}.yaml",
            "model": {"n_classes": k, "class_names": class_ids, "class_registry": rel(reg_path)},
            "agent": {"knowledge_base_path": rel(kb_path), "reference_group": None},
            "train": {"label_provenance": "cluster_derived", "split": {"small_class_policy": "drop"}}}
    (CONFIG_DIR / "profiles" / f"{profile}.yaml").write_text(
        f"# GENERATED by training/subtypes.py (D-039) for data set '{spec.name}'.\n" + yaml.safe_dump(prof, sort_keys=False),
        encoding="utf-8")

    table_out = pd.read_csv(feat_dir / "subject_table.csv")
    table_out["group"] = table_out["subject_id"].astype(str).map(labels.to_dict())
    table_out.to_csv(feat_dir / "subject_table.csv", index=False)
    meta = cfg.resolve(cfg.data.metadata_dir) / spec.cohort
    subj = pd.read_csv(meta / "subjects.csv", keep_default_na=False)
    subj["group"] = subj["subject_id"].astype(str).map(labels.to_dict()).fillna("")
    subj.to_csv(meta / "subjects.csv", index=False)

    out_dir = proc / "subtypes"
    out_dir.mkdir(exist_ok=True)
    test_file = out_dir / "test_subjects.json"
    test_file.write_text(json.dumps(test), encoding="utf-8")
    clin_path = meta / "clinical.csv"
    assoc = association_tests(labels, pd.read_csv(clin_path), list(spec.association_measures)) if clin_path.exists() else []
    confounds = quality_confounds(labels, proc / "qc_summary.csv")
    report = {"dataset": spec.name, "quality_confounds": confounds, "n_subjects": len(ids), "n_development": len(dev),
              "n_test": len(test), "n_features": len(keep),
              "candidate_k": ks, "solutions": solutions, "chosen_k": k, "structure_validated": validated,
              "criteria": f"p_null <= {MAX_P_NULL} and split_half_r >= {MIN_SPLIT_HALF_R}", "cluster_sizes": sizes,
              "cluster_features": features, "associations": assoc, "profile": profile, "caveat": CAVEAT, "seed": seed}
    (out_dir / "discovery.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (out_dir / "discovery.md").write_text(discovery_markdown(report), encoding="utf-8")
    logger.info("subtype discovery: k = %d (%s), sizes %s", k, "validated" if validated else "NOT validated", sizes)
    return Discovery(profile, test_file, k, validated, report)


def discovery_markdown(r: dict[str, Any]) -> str:
    f = lambda v, d=3: "–" if v is None else f"{v:.{d}f}"  # noqa: E731
    lines = [f"# Subtype discovery - `{r['dataset']}`", "", r["caveat"], "",
             f"{r['n_subjects']} subjects: {r['n_development']} development (clustering fitted here only), {r['n_test']} held out "
             f"(assigned to the nearest development centroid) · {r['n_features']} features · seed {r['seed']}", "",
             "## Choosing the number of subtypes", "",
             "| k | silhouette | null mean | p (vs null) | split-half r | sizes |", "|---|---|---|---|---|---|"]
    lines += [f"| {s['k']} | {f(s['silhouette'])} | {f(s['silhouette_null_mean'])} | {f(s['p_null'])} | "
              f"{f(s['split_half_r'], 2)} | {s['cluster_sizes']} |" for s in r["solutions"]]
    lines += ["", f"Rule: {r['criteria']}. Chosen k = **{r['chosen_k']}** - structure "
              + ("**validated**." if r["structure_validated"] else "**NOT validated**: no k passed both checks; the best silhouette "
                 "was used so the pipeline can run, and the subtypes must be read as unconfirmed."), "",
              "## What distinguishes each subtype (z of the cluster mean vs the development mean)", ""]
    for c, fs in r["cluster_features"].items():
        lines.append(f"- **{c}** (n = {r['cluster_sizes'].get(c, 0)}): " + (", ".join(f"{x['column']} ({x['z']:+.2f})" for x in fs) or "-"))
    lines += ["", "## Do the subtypes track recording quality? (a confound check)", ""]
    for c in r.get("quality_confounds", []):
        lines.append(f"- {c['measure']}: medians {', '.join(f'{k} {v:.3g}' for k, v in c['medians'].items())}"
                     + (f"; Kruskal-Wallis p = {c['p_value']:.4f}" if "p_value" in c else ""))
    lines += ["", "A small p here means the subtypes partly separate noisier from cleaner recordings; read them with that in mind.",
              "", "## Independent measures (exploratory, uncorrected)", ""]
    if not r["associations"]:
        lines.append("None available.")
    for a in r["associations"]:
        med = ", ".join(f"{c}: {v['median']:.1f} (n={v['n']})" for c, v in a["by_subtype"].items())
        test = (f"Kruskal-Wallis H = {a['H']:.2f}, p = {a['p_value']:.4f}, epsilon² = {f(a.get('epsilon_squared'))}"
                if "H" in a else "not testable")
        lines.append(f"- {a['measure']} (n = {a['n']}): medians {med}; {test}")
    return "\n".join(lines) + "\n"
