"""Make subject-level splits and run the classical baselines (+ label-shuffle control) on a cohort.

    python scripts/run_baselines.py --cohort synthetic_std19

Outputs: experiments/<run_id>/ (config, splits.json, baselines*.json/csv, metrics.json) and a short
note reports/models/SYNTHETIC_baselines_<cohort>.md headed "SYNTHETIC - PLUMBING CHECK ONLY".
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252

import pandas as pd

from qeeg_pipeline.config import load_config
from qeeg_pipeline.evaluation.metrics import chance_macro_f1
from qeeg_pipeline.training.baselines import run_baselines
from qeeg_pipeline.training.labels import FileLabels, class_distribution
from qeeg_pipeline.training.splits import check_no_leakage, make_splits, save_splits, shuffle_labels
from qeeg_pipeline.utils.logging_utils import setup_logging
from qeeg_pipeline.utils.seeding import set_seed
from qeeg_pipeline.utils.tracking import start_run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--profile", default="synthetic_dev")
    ap.add_argument("--label", default="SYNTHETIC")
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args(argv)

    setup_logging("INFO")
    cfg = load_config(profile=args.profile, overrides=args.override)
    set_seed(cfg.train.random_seed)
    feat_dir = cfg.resolve(cfg.data.processed_dir) / args.cohort / "features"
    table = pd.read_csv(feat_dir / "subject_table.csv")
    subjects = pd.read_csv(cfg.resolve(cfg.data.metadata_dir) / args.cohort / "subjects.csv")
    hashes = subjects.set_index("subject_id")["content_hash"] if "content_hash" in subjects else None
    class_names = cfg.model.class_names
    if class_names is None:   # read the class order from the subtype profile file
        from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base
        class_names = load_knowledge_base(cfg.agent.knowledge_base_path, cfg.agent.knowledge_base_schema or
                                          "knowledge_base/subtype_profiles.schema.json", cfg.agent.mode).class_names
    if cfg.train.label_source != "file":
        raise SystemExit(f"label_source={cfg.train.label_source}: only 'file' is wired in this sprint (D-001 open)")
    labels = FileLabels(table, class_names, column=cfg.train.label_column).labels(table["subject_id"].tolist())

    run = start_run(cfg, f"baselines-{args.cohort}", seed=cfg.train.random_seed, extra={"cohort": args.cohort, "synthetic": True})
    spec = make_splits(labels, class_names, test_fraction=cfg.train.split.test_fraction, n_folds=cfg.train.split.n_cv_folds,
                       seed=cfg.train.random_seed, min_subjects_per_class=cfg.train.split.min_subjects_per_class)
    check_no_leakage(spec, content_hashes=hashes)
    save_splits(spec, run.path("splits.json"))
    run.write_json("class_distribution.json", {"all": class_distribution(labels, class_names), "splits": spec.class_balance,
                                               "stratified": spec.stratified, "notes": spec.notes})

    real = run_baselines(table, labels, spec, class_names, seed=cfg.train.random_seed, out_dir=run.dir, tag="real")
    shuffled = shuffle_labels(labels, cfg.train.split.shuffle_control_seed)
    ctrl = run_baselines(table, shuffled, spec, class_names, seed=cfg.train.random_seed, out_dir=run.dir,
                         evaluate_test=False, tag="shuffled")
    chance = chance_macro_f1(class_distribution(labels, class_names))

    lines = [f"# {args.label} – classical baselines – {args.cohort} – PLUMBING CHECK ONLY", "",
             "These numbers come from synthetic archetypes that are separable by construction. They show that the",
             "split/scale/train/evaluate machinery works and leaks nothing; they are not research results.", "",
             f"Run: `{run.run_id}` · config hash `{cfg.hash}` · {len(labels)} subjects, {len(class_names)} classes, "
             f"test {len(spec.test)} subjects, {spec.n_folds} {'stratified' if spec.stratified else 'plain'} folds · "
             f"{real['n_features']} features", "",
             "| model | CV macro-F1 (mean ± sd) | CV accuracy | CV ECE | held-out test macro-F1 [95 % CI] | test accuracy | shuffled-label CV macro-F1 |",
             "|---|---|---|---|---|---|---|"]
    for name, e in real["models"].items():
        cv, te, ci = e["cv"], e["test"], e["test_macro_f1_ci"]
        sh = ctrl["models"][name]["cv"]["macro_f1"]
        lines.append(f"| {name} | {cv['macro_f1']['mean']:.3f} ± {cv['macro_f1']['sd']:.3f} | {cv['accuracy']['mean']:.3f} | "
                     f"{cv['ece']['mean']:.3f} | {te['macro_f1']:.3f} [{ci['ci_low']:.2f}, {ci['ci_high']:.2f}] | "
                     f"{te['accuracy']:.3f} | {sh['mean']:.3f} ± {sh['sd']:.3f} |")
    lines += ["", f"Chance macro-F1 for this class balance: {chance:.3f}. The shuffled-label control must sit near it; a",
              "shuffled score far above chance would mean leakage.", "",
              "Model confidence (mean top-class probability) is a property of the model, not clinical certainty."]
    note = cfg.resolve("reports/models") / f"{args.label}_baselines_{args.cohort}.md"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run.log_metrics({f"{n}_cv_macro_f1": e["cv"]["macro_f1"]["mean"] for n, e in real["models"].items()})
    run.log_metrics({f"{n}_test_macro_f1": e["test"]["macro_f1"] for n, e in real["models"].items()})
    run.log_metrics({f"{n}_shuffled_cv_macro_f1": e["cv"]["macro_f1"]["mean"] for n, e in ctrl["models"].items()})
    run.log_metrics({"chance_macro_f1": chance})
    print("\n".join(lines))
    print("run folder:", run.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
