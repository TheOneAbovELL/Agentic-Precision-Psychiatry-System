"""WU-48/49: one command produces one reproducible results bundle in experiments/<run-id>/.

    python scripts/run_experiments.py --profile synthetic_protocol32 --cohort synthetic_protocol32
    python scripts/run_experiments.py --profile synthetic_protocol32 --cohort synthetic_protocol32 --quick   # smoke run

The bundle (``bundle.json`` + human-readable ``RESULTS.md`` + figures + ``manifest.json`` with SHA-256 of every
file) contains, on the SAME subject-level folds:

* classical baselines (logistic regression, random forest, gradient boosting) - CV and the held-out test;
* every single branch and every pair (CV only) and the full CNN+GCN+Transformer fusion (CV + held-out test);
* label-shuffle controls over several seeds for logistic regression and the fusion model, with a leakage check
  (mean - 2 sd above chance), and the chance level (1 / number of classes, and the expected macro-F1 of guessing);
* a feature-family ablation and a connectivity-measure ablation (wPLI vs coherence vs PLV; logistic regression
  and the GCN branch, CV only);
* calibration: ECE, Brier, log loss, reliability curves, temperature fitted on pooled out-of-fold logits (I-014);
* paired comparisons: fusion vs the best single branch on out-of-fold predictions (development subjects), fusion vs
  the best baseline on the held-out test set (exact McNemar + paired bootstrap of the macro-F1 difference);
* the class policy actions (D-024), the feasibility endpoints, the biomarker reference statistics.

Pre-registered test policy: the held-out subjects are evaluated exactly once, only for the three baselines and the
full fusion model. Everything else is compared on cross-validation, so the test set never informs a choice.
Every artefact and figure caption carries SYNTHETIC when the cohort is synthetic; nothing here is a clinical result.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qeeg_pipeline.biotypes import class_names as registry_class_names  # noqa: E402
from qeeg_pipeline.biotypes import load_registry  # noqa: E402
from qeeg_pipeline.config import load_config  # noqa: E402
from qeeg_pipeline.cortical import node_space  # noqa: E402
from qeeg_pipeline.evaluation.clinical import associations_markdown, scale_associations  # noqa: E402
from qeeg_pipeline.evaluation.compare import compare_pair, per_class_auc, shuffle_summary  # noqa: E402
from qeeg_pipeline.evaluation.feasibility import feasibility_markdown, feasibility_summary  # noqa: E402
from qeeg_pipeline.evaluation.metrics import chance_macro_f1  # noqa: E402
from qeeg_pipeline.features.assembly import extract_cohort_features  # noqa: E402
from qeeg_pipeline.models.fusion import BRANCHES  # noqa: E402
from qeeg_pipeline.montage import load_montage  # noqa: E402
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats  # noqa: E402
from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base  # noqa: E402
from qeeg_pipeline.training.baselines import run_baselines  # noqa: E402
from qeeg_pipeline.training.labels import class_distribution, encode  # noqa: E402
from qeeg_pipeline.training.splits import (  # noqa: E402
    apply_small_class_policy,
    check_no_leakage,
    make_splits,
    save_splits,
    shuffle_labels,
)
from qeeg_pipeline.training.trainer import run_cross_validation  # noqa: E402
from qeeg_pipeline.utils.diskguard import check_disk_budget, dir_size_mb  # noqa: E402
from qeeg_pipeline.utils.logging_utils import close_log_files, setup_logging  # noqa: E402
from qeeg_pipeline.utils.seeding import set_seed  # noqa: E402
from qeeg_pipeline.utils.tracking import start_run  # noqa: E402

FAMILY_PREFIXES = {"spectral": ("abs_", "rel_", "peak_", "ratio_", "asym_", "region_"),
                   "connectivity": ("conn_",),
                   "nonlinear": ("hjorth_", "sample_entropy", "higuchi")}
META = ("subject_id", "group", "n_epochs", "synthetic")
MEASURES = ("wpli", "coh", "plv")
FUSION = "+".join(BRANCHES)
log = logging.getLogger("run_experiments")


def family_of(column: str) -> str | None:
    name = column.split("__", 1)[1] if "__" in column else column
    for fam, prefixes in FAMILY_PREFIXES.items():
        if name.startswith(prefixes):
            return fam
    return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cv_row(name: str, kind: str, cv: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"model": name, "kind": kind, "cv_macro_f1": cv["macro_f1"]["mean"], "cv_macro_f1_sd": cv["macro_f1"]["sd"],
            "cv_accuracy": cv["accuracy"]["mean"], "cv_ece": cv["ece"]["mean"], "cv_log_loss": cv["log_loss"]["mean"],
            "cv_brier": cv["brier"]["mean"], "cv_auc": cv["roc_auc_ovr_macro"]["mean"], **(extra or {})}


def test_block(test: dict[str, Any], ci: dict[str, Any], probs: np.ndarray, y: np.ndarray, class_names: list[str],
               calibrated: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"macro_f1": test["macro_f1"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "accuracy": test["accuracy"],
            "macro_precision": test["macro_precision"], "macro_recall": test["macro_recall"],
            "log_loss": test["log_loss"], "brier": test["brier"], "ece": test["ece"],
            "mean_model_confidence": test["mean_model_confidence"], "roc_auc_ovr_macro": test["roc_auc_ovr_macro"],
            "per_class": test["per_class"], "per_class_auc": per_class_auc(y, probs, class_names),
            "confusion": test["confusion"], "reliability": test["reliability"], "n": test["n"],
            "calibrated": None if calibrated is None else {k: calibrated[k] for k in ("ece", "brier", "log_loss", "reliability",
                                                                                       "mean_model_confidence")}}


def ensure_measure_features(cfg: Any, montage: Any, cohort: str, measure: str, groups: dict[str, str]) -> Path:
    """Features of the same processed epochs with another connectivity measure (cached by features hash)."""
    base = cfg.resolve(cfg.data.processed_dir) / cohort
    if measure == cfg.features.connectivity.measure:
        return base / "features"
    c = cfg.model_copy(update={"features": cfg.features.model_copy(update={
        "connectivity": cfg.features.connectivity.model_copy(update={"measure": measure})})})
    out = base / f"features_{measure}"
    summary = out / "features_summary.json"
    if summary.exists() and json.loads(summary.read_text(encoding="utf-8")).get("features_config_hash") == c.features_hash_for(montage):
        return out
    extract_cohort_features(base, c, montage, out, groups=groups)
    return out


def figures(bundle: dict[str, Any], out: Path, tag: str) -> list[str]:
    written = []
    rows = pd.DataFrame(bundle["comparison"])
    main = rows[rows["kind"].isin(["baseline", "branch", "pair", "fusion"])]
    fig, ax = plt.subplots(figsize=(max(6, 0.75 * len(main)), 4.2))
    colours = {"baseline": "#8a8f98", "branch": "#5b8db8", "pair": "#3f6f99", "fusion": "#1f4e79"}
    ax.bar(range(len(main)), main["cv_macro_f1"], yerr=main["cv_macro_f1_sd"], capsize=3, color=[colours[k] for k in main["kind"]])
    ax.axhline(bundle["chance"]["macro_f1_guessing"], color="#b03a2e", ls="--", lw=1, label="chance (guessing)")
    for name, s in bundle["shuffle_controls"].items():
        ax.axhline(s["mean"], color="#d68910", ls=":", lw=1, label=f"shuffled labels, {name} (mean of {s['n_seeds']})")
    ax.set_xticks(range(len(main)), main["model"], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("cross-validated macro-F1 (mean ± sd over folds)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"{tag} - model comparison, subject-level CV - not a clinical result", fontsize=9)
    fig.tight_layout()
    p = out / "fig_comparison.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    written.append(p.name)

    fusion_test = bundle["models"][FUSION].get("test")
    if fusion_test:
        cm = np.array(fusion_test["confusion"], dtype=float)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        names = bundle["class_labels"]
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=7)
        ax.set_yticks(range(len(names)), names, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("label")
        fig.colorbar(im, ax=ax, shrink=0.8, label="row share")
        ax.set_title(f"{tag} - fusion, held-out test (n = {fusion_test['n']})", fontsize=9)
        fig.tight_layout()
        p = out / "fig_confusion_fusion_test.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p.name)

        fig, ax = plt.subplots(figsize=(4.8, 4.6))
        for key, label in (("reliability", "raw"), ("calibrated", f"temperature {bundle['models'][FUSION]['temperature']['used']:.2f}")):
            rel = fusion_test["reliability"] if key == "reliability" else (fusion_test["calibrated"] or {}).get("reliability")
            ece = fusion_test["ece"] if key == "reliability" else (fusion_test["calibrated"] or {}).get("ece")
            if rel:
                ax.plot(rel["confidence"], rel["accuracy"], "o-", label=f"{label} (ECE {ece:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("model confidence (top-class probability)")
        ax.set_ylabel("observed accuracy")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_title(f"{tag} - fusion reliability, held-out test\nmodel confidence is not clinical certainty", fontsize=8)
        fig.tight_layout()
        p = out / "fig_reliability_fusion_test.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p.name)

    abl = pd.DataFrame(bundle["ablations"]["connectivity"])
    if len(abl):
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        width = 0.38
        for i, model in enumerate(sorted(abl["model"].unique())):
            sub = abl[abl["model"] == model]
            ax.bar(np.arange(len(sub)) + i * width, sub["cv_macro_f1"], width, yerr=sub["cv_macro_f1_sd"], capsize=3, label=model)
            ax.set_xticks(np.arange(len(sub)) + width / 2, sub["measure"])
        ax.set_ylabel("CV macro-F1")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        ax.set_title(f"{tag} - connectivity measure ablation (CV only)", fontsize=9)
        fig.tight_layout()
        p = out / "fig_connectivity_ablation.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p.name)
    return written


def results_markdown(b: dict[str, Any]) -> str:
    tag = "SYNTHETIC - " if b["synthetic"] else ""

    def f(v: Any, d: int = 3) -> str:
        return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    lines = [f"# {tag}Results bundle `{b['run_id']}`", "",
             "Synthetic classes were built from this project's assumptions; these numbers verify the pipeline and the "
             "evaluation design. They are not research findings about EEG, biotypes or treatment." if b["synthetic"] else "",
             "", f"Cohort `{b['cohort']}` · profile `{b['profile']}` · montage `{b['montage']}` ({b['n_channels']} channels) · "
             f"{b['n_subjects']} subjects, {len(b['class_names'])} classes · labels: `{b['label_provenance']}` · "
             f"test {b['n_test']} subjects · {b['n_folds']} folds · config `{b['config_hash']}` · git `{(b['git'] or {}).get('commit', '')[:10]}` · "
             f"{b['minutes']:.1f} min on CPU" + (" · **QUICK smoke run**" if b["quick"] else "")
             + f" · nodes: {b.get('node_definition', 'electrode')}", ""]
    if b["class_policy_actions"]:
        lines += ["**Class changes (D-024):** " + "; ".join(
            f"{a['class']} {a['action']}" + (f" into {a['into']}" if a.get("into") else "") + f" ({a['n_subjects']} subjects)"
            for a in b["class_policy_actions"]), ""]
    pe = b["primary_endpoint"]
    if pe:
        lines += ["## Primary endpoint", "", f"Fusion macro-F1 on the {pe['n']} held-out subjects: **{f(pe['macro_f1'])}** "
                  f"[95 % CI {f(pe['ci_low'], 2)}, {f(pe['ci_high'], 2)}]; chance (guessing) {f(pe['chance'])}, "
                  f"1 / classes {f(1 / len(b['class_names']))}.", ""]
    lines += ["## Model comparison", "", "| model | kind | CV macro-F1 ± sd | CV acc | CV AUC | CV ECE | test macro-F1 [95 % CI] | test acc | test ECE raw → calibrated |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in b["comparison"]:
        t = b["models"].get(r["model"], {}).get("test") if r["kind"] in ("baseline", "fusion") else None
        test = f"{f(t['macro_f1'])} [{f(t['ci_low'], 2)}, {f(t['ci_high'], 2)}]" if t else "(CV only)"
        cal = f"{f(t['ece'])} → {f(t['calibrated']['ece'])}" if t and t.get("calibrated") else (f(t["ece"]) if t else "")
        lines.append(f"| {r['model']} | {r['kind']} | {f(r['cv_macro_f1'])} ± {f(r['cv_macro_f1_sd'])} | {f(r['cv_accuracy'])} | "
                     f"{f(r['cv_auc'])} | {f(r['cv_ece'])} | {test} | {f(t['accuracy']) if t else ''} | {cal} |")
    lines += ["", "## Controls", "", "| control | seeds | mean macro-F1 ± sd | chance | leakage suspected |", "|---|---|---|---|---|"]
    for name, s in b["shuffle_controls"].items():
        lines.append(f"| shuffled labels, {name} | {s['n_seeds']} | {f(s['mean'])} ± {f(s['sd'])} | {f(s['chance'])} | "
                     f"{'**yes**' if s['leakage_suspected'] else 'no'} |")
    lines += ["", "## Paired comparisons", "", "| comparison | where | n | McNemar p (discordant) | Δ macro-F1 [95 % CI] | bootstrap p |",
              "|---|---|---|---|---|---|"]
    for p in b["paired"]:
        m, bs = p["mcnemar"], p["bootstrap"]
        lines.append(f"| {p['a']} vs {p['b']} | {p['where']} | {m['n']} | {f(m['p_value'], 4)} ({m['discordant']}) | "
                     f"{f(bs['diff_macro_f1'])} [{f(bs['ci_low'], 2)}, {f(bs['ci_high'], 2)}] | {f(bs['p_value'], 4)} |")
    lines += ["", "Small samples: a non-significant comparison means a difference was not shown, not that the models are equal.", "",
              "## Ablations (cross-validation only)", "", "| ablation | model | CV macro-F1 ± sd | features |", "|---|---|---|---|"]
    for r in b["ablations"]["families"]:
        lines.append(f"| families: {r['families']} | logreg | {f(r['cv_macro_f1'])} ± {f(r['cv_macro_f1_sd'])} | {r.get('n_features', '')} |")
    for r in b["ablations"]["connectivity"]:
        lines.append(f"| connectivity: {r['measure']} | {r['model']} | {f(r['cv_macro_f1'])} ± {f(r['cv_macro_f1_sd'])} | |")
    if b.get("robustness"):
        r = b["robustness"]
        lines += ["", f"Robustness: the fusion model on `{r['montage']}` ({r['n_subjects']} subjects): CV macro-F1 "
                  f"{f(r['cv_macro_f1'])} ± {f(r['cv_macro_f1_sd'])}" + (f", test {f(r['test_macro_f1'])}" if r.get("test_macro_f1") is not None else "")]
    if b.get("clinical_scales") is not None:
        lines += [""] + associations_markdown(b["clinical_scales"], dict(zip(b["class_names"], b["class_labels"])))
    lines += ["", f"Biomarker reference statistics: {b['reference_stats']['description']}.",
              "", "Figures: " + ", ".join(b["figures"]), "",
              "Model confidence is the classifier's probability for its predicted class. It is not clinical certainty."]
    return "\n".join(x for x in lines if x is not None) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="synthetic_protocol32")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--quick", action="store_true", help="3 epochs, 2 shuffle seeds, no connectivity ablation (smoke run)")
    ap.add_argument("--shuffle-seeds", type=int, default=10, help="label-shuffle seeds for logistic regression")
    ap.add_argument("--fusion-shuffle-seeds", type=int, default=3, help="label-shuffle seeds for the fusion model")
    ap.add_argument("--skip-connectivity-ablation", action="store_true")
    ap.add_argument("--scope", choices=("full", "core"), default="full",
                    help="core: baselines, each branch, fusion and the controls (no branch pairs, no connectivity ablation)")
    ap.add_argument("--keep-ablation-features", action="store_true",
                    help="keep data/processed/<cohort>/features_<measure>/ after the ablation (disk budget: deleted by default)")
    ap.add_argument("--robustness-cohort", default=None, help="a cohort on another montage for the robustness row")
    ap.add_argument("--robustness-profile", default=None)
    ap.add_argument("--fixed-test", default=None, help="JSON list of held-out subject ids (subtype discovery draws it first)")
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args(argv)

    setup_logging("INFO")
    overrides = list(args.override) + (["train.max_epochs=3", "train.early_stopping_patience=2"] if args.quick else [])
    cfg = load_config(profile=args.profile, overrides=overrides)
    provenance = cfg.train.require_label_provenance()
    set_seed(cfg.train.random_seed)
    montage = load_montage(cfg.data.montage)
    registry = load_registry(cfg.model.class_registry)
    feat_dir = cfg.resolve(cfg.data.processed_dir) / args.cohort / "features"
    table = pd.read_csv(feat_dir / "subject_table.csv")
    subjects = pd.read_csv(cfg.resolve(cfg.data.metadata_dir) / args.cohort / "subjects.csv")
    hashes = subjects.set_index("subject_id")["content_hash"] if "content_hash" in subjects else None
    class_names = registry_class_names(cfg)
    labels = table.set_index("subject_id")[cfg.train.label_column].astype(str)
    policy = apply_small_class_policy(labels, class_names, min_subjects=cfg.train.split.min_subjects_per_class,
                                      policy=cfg.train.split.small_class_policy)
    labels, class_names = policy.labels, policy.class_names
    table = table[table["subject_id"].isin(labels.index)].reset_index(drop=True)
    if len(class_names) != cfg.model.n_classes:
        cfg = cfg.model_copy(update={"model": cfg.model.model_copy(update={"n_classes": len(class_names), "class_names": class_names})})
    synthetic = bool(table["synthetic"].all()) if "synthetic" in table else False
    tag = "SYNTHETIC" if synthetic else "RESULTS"
    shuffle_n = 2 if args.quick else args.shuffle_seeds
    fusion_shuffle_n = 1 if args.quick else args.fusion_shuffle_seeds

    run = start_run(cfg, f"bundle-{args.cohort}" + ("-quick" if args.quick else ""), seed=cfg.train.random_seed,
                    extra={"cohort": args.cohort, "synthetic": synthetic, "quick": args.quick})
    t_all = time.perf_counter()
    spec = make_splits(labels, class_names, test_fraction=cfg.train.split.test_fraction, n_folds=cfg.train.split.n_cv_folds,
                       seed=cfg.train.random_seed, min_subjects_per_class=cfg.train.split.min_subjects_per_class,
                       fixed_test=[s for s in json.loads(Path(args.fixed_test).read_text(encoding="utf-8")) if s in set(labels.index)]
                       if args.fixed_test else None)
    check_no_leakage(spec, content_hashes=hashes)
    save_splits(spec, run.path("splits.json"))
    counts = class_distribution(labels, class_names)
    chance = {"macro_f1_guessing": chance_macro_f1(counts), "one_over_classes": 1.0 / len(class_names)}
    label_int = dict(zip(labels.index, encode(labels, class_names)))
    comparison: list[dict[str, Any]] = []
    models: dict[str, dict[str, Any]] = {}

    # 1) baselines (CV + the pre-registered test evaluation)
    base = run_baselines(table, labels, spec, class_names, seed=cfg.train.random_seed, out_dir=run.dir, tag="real")
    y_test = np.array([label_int[s] for s in spec.test])
    for name, e in base["models"].items():
        probs = np.array([e["test_probabilities"][s] for s in spec.test])
        models[f"baseline:{name}"] = {"kind": "baseline", "cv": e["cv"], "test_probabilities": e["test_probabilities"],
                                      "test": test_block(e["test"], e["test_macro_f1_ci"], probs, y_test, class_names)}
        comparison.append(cv_row(f"baseline:{name}", "baseline", e["cv"]))

    # 2) shuffle controls, logistic regression (several seeds, CV only)
    shuffle_vals = []
    for i in range(shuffle_n):
        sh = shuffle_labels(labels, cfg.train.split.shuffle_control_seed + i)
        r = run_baselines(table, sh, spec, class_names, seed=cfg.train.random_seed, models=("logreg",), evaluate_test=False,
                          tag=f"shuffled{i}")
        shuffle_vals.append(r["models"]["logreg"]["cv"]["macro_f1"]["mean"])
    shuffle_controls = {"logreg": shuffle_summary(shuffle_vals, chance["macro_f1_guessing"])}

    # 3) feature-family ablation (logistic regression, CV only)
    fam_cols = {fam: [c for c in table.columns if family_of(c) == fam] for fam in FAMILY_PREFIXES}
    families = []
    for fams in (["spectral"], ["spectral", "connectivity"], ["spectral", "connectivity", "nonlinear"]):
        cols = [c for c in META if c in table.columns] + [c for fam in fams for c in fam_cols[fam]]
        r = run_baselines(table[cols], labels, spec, class_names, seed=cfg.train.random_seed, models=("logreg",),
                          evaluate_test=False, tag="ablation_" + "+".join(fams))
        e = r["models"]["logreg"]
        families.append({"families": "+".join(fams), "n_features": r["n_features"], "cv_macro_f1": e["cv"]["macro_f1"]["mean"],
                         "cv_macro_f1_sd": e["cv"]["macro_f1"]["sd"]})

    # 4) deep: single branches, pairs (CV only), full fusion (CV + test)
    for k in ((1, 3) if args.scope == "core" else (1, 2, 3)):
        for subset in itertools.combinations(BRANCHES, k):
            name = "+".join(subset)
            res = run_cross_validation(cfg, montage, feat_dir, labels, spec, class_names, branches=list(subset),
                                       run_dir=run.dir, tag=name, evaluate_test=(name == FUSION))
            kind = "fusion" if name == FUSION else ("branch" if k == 1 else "pair")
            entry: dict[str, Any] = {"kind": kind, "cv": res["cv"], "oof_probabilities": res["oof_probabilities"],
                                     "temperature": res["temperature"], "n_parameters": res["n_parameters"]["total"],
                                     "seconds": sum(fr["seconds"] for fr in res["folds"])}
            if "test" in res:
                probs = np.array([res["test_probabilities"][s] for s in spec.test])
                entry["test"] = test_block(res["test"], res["test_macro_f1_ci"], probs, y_test, class_names, res["test_calibrated"])
                entry["test_probabilities"] = res["test_probabilities"]
                entry["final_checkpoint"] = res["final"]["checkpoint"]
            models[name] = entry
            comparison.append(cv_row(name, kind, res["cv"], {"n_parameters": entry["n_parameters"]}))

    # 5) fusion shuffle controls (CV only)
    fusion_vals = []
    for i in range(fusion_shuffle_n):
        sh = shuffle_labels(labels, cfg.train.split.shuffle_control_seed + 100 + i)
        r = run_cross_validation(cfg, montage, feat_dir, sh, spec, class_names, branches=list(BRANCHES), run_dir=run.dir,
                                 tag=f"fusion_shuffled{i}", evaluate_test=False)
        fusion_vals.append(r["cv"]["macro_f1"]["mean"])
    shuffle_controls["fusion"] = shuffle_summary(fusion_vals, chance["macro_f1_guessing"])

    # 6) connectivity-measure ablation (logistic regression + GCN branch, CV only)
    connectivity = []
    if not (args.quick or args.skip_connectivity_ablation or args.scope == "core"):
        groups = dict(zip(labels.index, labels))
        for measure in MEASURES:
            mdir = ensure_measure_features(cfg, montage, args.cohort, measure, groups)
            mcfg = cfg.model_copy(update={"features": cfg.features.model_copy(update={
                "connectivity": cfg.features.connectivity.model_copy(update={"measure": measure})})})
            mtable = pd.read_csv(mdir / "subject_table.csv")
            mtable = mtable[mtable["subject_id"].isin(labels.index)]
            r = run_baselines(mtable, labels, spec, class_names, seed=cfg.train.random_seed, models=("logreg",),
                              evaluate_test=False, tag=f"conn_{measure}")
            connectivity.append({"measure": measure, "model": "logreg", "cv_macro_f1": r["models"]["logreg"]["cv"]["macro_f1"]["mean"],
                                 "cv_macro_f1_sd": r["models"]["logreg"]["cv"]["macro_f1"]["sd"]})
            g = run_cross_validation(mcfg, montage, mdir, labels, spec, class_names, branches=["gcn"], run_dir=run.dir,
                                     tag=f"gcn_{measure}", evaluate_test=False)
            connectivity.append({"measure": measure, "model": "gcn", "cv_macro_f1": g["cv"]["macro_f1"]["mean"],
                                 "cv_macro_f1_sd": g["cv"]["macro_f1"]["sd"]})
            if measure != cfg.features.connectivity.measure and not args.keep_ablation_features:
                import shutil
                shutil.rmtree(mdir, ignore_errors=True)       # regenerable; ~40 MB per measure on the protocol cohort

    # 7) paired comparisons: OOF (dev) for fusion vs the best single branch; test for fusion vs the best baseline
    paired = []
    dev = sorted(models[FUSION]["oof_probabilities"])
    y_dev = np.array([label_int[s] for s in dev])
    singles = [m for m in BRANCHES if m in models]
    best_single = max(singles, key=lambda m: models[m]["cv"]["macro_f1"]["mean"])
    paired.append(compare_pair(FUSION, best_single, y_dev, np.array([models[FUSION]["oof_probabilities"][s] for s in dev]),
                               np.array([models[best_single]["oof_probabilities"][s] for s in dev]),
                               where="out-of-fold (development subjects)", seed=cfg.train.random_seed))
    baselines = [m for m in models if m.startswith("baseline:")]
    best_base = max(baselines, key=lambda m: models[m]["cv"]["macro_f1"]["mean"])
    paired.append(compare_pair(FUSION, best_base, y_test, np.array([models[FUSION]["test_probabilities"][s] for s in spec.test]),
                               np.array([models[best_base]["test_probabilities"][s] for s in spec.test]),
                               where="held-out test (pre-registered models only)", seed=cfg.train.random_seed))

    # 7b) clinical rating scales (HAM-A, MADRS) vs out-of-sample fusion predictions
    clin_path = cfg.resolve(cfg.data.metadata_dir) / args.cohort / "clinical.csv"
    clinical = pd.read_csv(clin_path) if clin_path.exists() else pd.DataFrame()
    oos = {**models[FUSION]["oof_probabilities"], **models[FUSION]["test_probabilities"]}
    clinical_res = scale_associations(oos, class_names, clinical, labels=labels.to_dict(), synthetic=synthetic)
    run.write_json("clinical_scales.json", clinical_res)

    # 8) robustness on another montage's cohort (optional)
    robustness = None
    if args.robustness_cohort:
        rcfg = load_config(profile=args.robustness_profile or args.profile, overrides=overrides)
        rm = load_montage(rcfg.data.montage)
        rdir = rcfg.resolve(rcfg.data.processed_dir) / args.robustness_cohort / "features"
        rtable = pd.read_csv(rdir / "subject_table.csv")
        rlabels = rtable.set_index("subject_id")[rcfg.train.label_column].astype(str)
        rnames = [c for c in class_names if c in set(rlabels)]
        rcfg = rcfg.model_copy(update={"model": rcfg.model.model_copy(update={"n_classes": len(rnames), "class_names": rnames})})
        rspec = make_splits(rlabels, rnames, test_fraction=rcfg.train.split.test_fraction, n_folds=2, seed=rcfg.train.random_seed,
                            min_subjects_per_class=2)
        save_splits(rspec, run.path("splits_robustness.json"))
        rres = run_cross_validation(rcfg, rm, rdir, rlabels, rspec, rnames, branches=list(BRANCHES), run_dir=run.dir,
                                    tag=f"fusion_{rm.name}", evaluate_test=True)
        robustness = {"montage": rm.name, "n_channels": rm.n_channels, "n_subjects": int(len(rlabels)),
                      "cv_macro_f1": rres["cv"]["macro_f1"]["mean"], "cv_macro_f1_sd": rres["cv"]["macro_f1"]["sd"],
                      "test_macro_f1": rres.get("test", {}).get("macro_f1")}

    # 9) biomarker reference statistics (development subjects only; named reference group, D-020)
    kb = load_knowledge_base(cfg.agent.knowledge_base_path, cfg.agent.knowledge_base_schema
                             or "knowledge_base/subtype_profiles.schema.json", cfg.agent.mode_literal, registry=registry)
    group = cfg.agent.reference_group if (cfg.agent.reference_group in class_names) else None
    stats = ReferenceStats().fit(table, spec.dev, kb, node_space(montage, cfg.features), labels=labels if group else None,
                                 group=group)
    stats.save(run.path("reference_stats.json"))

    # 10) feasibility endpoints
    fus = models[FUSION]["test"]
    primary = {"model": FUSION, "macro_f1": fus["macro_f1"], "ci_low": fus["ci_low"], "ci_high": fus["ci_high"],
               "chance": chance["macro_f1_guessing"], "n": fus["n"]}
    feas = feasibility_summary(cfg.resolve(cfg.data.metadata_dir) / args.cohort, cfg.resolve(cfg.data.processed_dir) / args.cohort,
                               synthetic=synthetic)
    run.write_json("feasibility_summary.json", {"primary_endpoint": primary, **feas})
    run.path("feasibility_summary.md").write_text(feasibility_markdown(feas, primary), encoding="utf-8")

    # 11) prune training-only checkpoints (keep every *_final_best.pt), write the bundle, figures, notes, manifest
    for p in list(run.dir.glob("*_last.pt")) + [p for p in run.dir.glob("*_fold*_best.pt")]:
        p.unlink()
    minutes = (time.perf_counter() - t_all) / 60
    bundle = {
        "bundle_version": 1, "run_id": run.run_id, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "synthetic": synthetic, "quick": args.quick, "scope": args.scope, "cohort": args.cohort, "profile": args.profile,
        "montage": montage.name, "n_channels": montage.n_channels, "config_hash": cfg.hash,
        "git": json.loads(run.path("git.json").read_text(encoding="utf-8")), "seed": cfg.train.random_seed,
        "label_source": cfg.train.label_source, "label_provenance": provenance,
        "class_names": class_names, "class_labels": [registry.get(c).label for c in class_names],
        "class_counts": counts, "class_policy_actions": policy.actions,
        "n_subjects": int(len(labels)), "n_test": len(spec.test), "n_folds": spec.n_folds, "chance": chance,
        "comparison": comparison, "models": models, "shuffle_controls": shuffle_controls,
        "ablations": {"families": families, "connectivity": connectivity}, "paired": paired, "robustness": robustness,
        "primary_endpoint": primary, "feasibility": feas, "clinical_scales": clinical_res,
        "node_definition": cfg.features.node_definition,
        "reference_stats": {"description": stats.description, "group": stats.reference_group,
                            "n": len(stats.fitted_on_subjects), "path": "reference_stats.json"},
        "final_checkpoint": Path(models[FUSION]["final_checkpoint"]).name, "minutes": round(minutes, 2),
        "test_policy": "held-out subjects evaluated once, for the three baselines and the full fusion model only",
    }
    bundle["figures"] = figures(bundle, run.dir, tag)
    run.write_json("bundle.json", bundle)
    pd.DataFrame(comparison).to_csv(run.path("comparison.csv"), index=False)
    run.path("RESULTS.md").write_text(results_markdown(bundle), encoding="utf-8")
    manifest = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(run.dir.iterdir())
                if p.is_file() and p.name != "manifest.json"}
    run.write_json("manifest.json", manifest)
    run.log_metrics({"primary_test_macro_f1": primary["macro_f1"], "minutes": round(minutes, 2)})
    print(run.path("RESULTS.md").read_text(encoding="utf-8"))
    print("bundle:", run.dir)
    # the disk budget (D-031) guards the regenerable SYNTHETIC development data; real cohorts are only reported
    log.info("repository data size now %.1f MB", check_disk_budget() if synthetic else dir_size_mb())
    close_log_files(run.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
