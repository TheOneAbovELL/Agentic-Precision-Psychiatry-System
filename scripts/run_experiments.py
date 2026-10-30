"""WU-24: one command runs baselines, every single branch, every pair, the full fusion model, the
label-shuffle control, a feature-family ablation and a 19- vs 32-channel robustness check on the same
subject-level folds, then writes a comparison table, plots and a results note headed
"SYNTHETIC - PLUMBING CHECK ONLY".

    python scripts/run_experiments.py --cohort synthetic_std19
    python scripts/run_experiments.py --cohort synthetic_std19 --quick      # 3 epochs, smoke only
"""
from __future__ import annotations

import argparse
import itertools
import logging
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qeeg_pipeline.config import load_config  # noqa: E402
from qeeg_pipeline.evaluation.metrics import chance_macro_f1  # noqa: E402
from qeeg_pipeline.models.fusion import BRANCHES  # noqa: E402
from qeeg_pipeline.montage import load_montage  # noqa: E402
from qeeg_pipeline.training.baselines import run_baselines  # noqa: E402
from qeeg_pipeline.training.labels import FileLabels, class_distribution  # noqa: E402
from qeeg_pipeline.training.splits import check_no_leakage, make_splits, save_splits, shuffle_labels  # noqa: E402
from qeeg_pipeline.training.trainer import run_cross_validation  # noqa: E402
from qeeg_pipeline.utils.diskguard import check_disk_budget  # noqa: E402
from qeeg_pipeline.utils.logging_utils import setup_logging  # noqa: E402
from qeeg_pipeline.utils.seeding import set_seed  # noqa: E402
from qeeg_pipeline.utils.tracking import start_run  # noqa: E402

FAMILY_PREFIXES = {"spectral": ("abs_", "rel_", "peak_", "ratio_", "asym_", "region_"),
                   "connectivity": ("conn_",),
                   "nonlinear": ("hjorth_", "sample_entropy", "higuchi")}
META = ("subject_id", "group", "n_epochs", "synthetic")


def family_of(column: str) -> str | None:
    name = column.split("__", 1)[1] if "__" in column else column
    for fam, prefixes in FAMILY_PREFIXES.items():
        if name.startswith(prefixes):
            return fam
    return None


def cohort_inputs(cfg, cohort: str):
    feat_dir = cfg.resolve(cfg.data.processed_dir) / cohort / "features"
    table = pd.read_csv(feat_dir / "subject_table.csv")
    subjects = pd.read_csv(cfg.resolve(cfg.data.metadata_dir) / cohort / "subjects.csv")
    class_names = cfg.model.class_names
    if class_names is None:   # read the class order from the subtype profile file
        from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base
        kb = load_knowledge_base(cfg.agent.knowledge_base_path, cfg.agent.knowledge_base_schema or
                                 "knowledge_base/subtype_profiles.schema.json", cfg.agent.mode)
        class_names = kb.class_names
    labels = FileLabels(table, class_names, column=cfg.train.label_column).labels(table["subject_id"].tolist())
    hashes = subjects.set_index("subject_id")["content_hash"] if "content_hash" in subjects else None
    return feat_dir, table, labels, class_names, hashes


def row_from(tag: str, kind: str, cv: dict, test: dict | None, ci: dict | None, extra: dict | None = None) -> dict:
    r = {"model": tag, "kind": kind,
         "cv_macro_f1": cv["macro_f1"]["mean"], "cv_macro_f1_sd": cv["macro_f1"]["sd"], "cv_accuracy": cv["accuracy"]["mean"],
         "cv_ece": cv["ece"]["mean"], "cv_log_loss": cv["log_loss"]["mean"]}
    if test:
        r.update({"test_macro_f1": test["macro_f1"], "test_ci_low": ci["ci_low"] if ci else None,
                  "test_ci_high": ci["ci_high"] if ci else None, "test_accuracy": test["accuracy"], "test_ece": test["ece"],
                  "test_mean_model_confidence": test["mean_model_confidence"]})
    r.update(extra or {})
    return r


def plots(rows: list[dict], chance: float, fusion_res: dict | None, out_dir: Path, label: str, cohort: str) -> list[Path]:
    written = []
    df = pd.DataFrame(rows)
    main = df[df["kind"].isin(["baseline", "deep"])]
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(main)), 4))
    ax.bar(range(len(main)), main["cv_macro_f1"], yerr=main["cv_macro_f1_sd"], capsize=3,
           color=["tab:gray" if k == "baseline" else "tab:blue" for k in main["kind"]])
    ax.axhline(chance, color="red", ls="--", lw=1, label=f"chance ({chance:.2f})")
    sh = df[df["kind"] == "shuffled"]
    if len(sh):
        ax.axhline(sh["cv_macro_f1"].max(), color="orange", ls=":", lw=1, label="shuffled-label control (max)")
    ax.set_xticks(range(len(main))), ax.set_xticklabels(main["model"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("CV macro-F1 (mean ± sd over folds)"), ax.set_ylim(0, 1.05), ax.legend(fontsize=8), ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"{label} – {cohort} – subject-level CV – PLUMBING CHECK ONLY", fontsize=9)
    fig.tight_layout()
    p = out_dir / f"{label}_comparison_{cohort}.png"
    fig.savefig(p, dpi=110), plt.close(fig), written.append(p)
    if fusion_res and "test" in fusion_res:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        for key, name in (("test", "raw"), ("test_calibrated", f"temperature {fusion_res['final']['temperature']:.2f}")):
            rc = fusion_res[key]["reliability"]
            ax.plot(rc["confidence"], rc["accuracy"], "o-", label=f"{name} (ECE {fusion_res[key]['ece']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("model confidence (top-class probability)"), ax.set_ylabel("observed accuracy")
        ax.set_title(f"{label} – fusion reliability on the held-out test (n={fusion_res['test']['n']})\n"
                     "model confidence is NOT clinical certainty", fontsize=8)
        ax.legend(fontsize=8), ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out_dir / f"{label}_calibration_fusion_{cohort}.png"
        fig.savefig(p, dpi=110), plt.close(fig), written.append(p)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--profile", default="synthetic_dev")
    ap.add_argument("--montage", default=None)
    ap.add_argument("--robustness-cohort", default="synthetic_std32_small")
    ap.add_argument("--robustness-montage", default="std32_1010")
    ap.add_argument("--quick", action="store_true", help="3 epochs per fold (smoke test)")
    ap.add_argument("--skip-robustness", action="store_true")
    ap.add_argument("--label", default="SYNTHETIC")
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args(argv)

    setup_logging("INFO")
    overrides = list(args.override) + (["train.max_epochs=3", "train.early_stopping_patience=2"] if args.quick else [])
    cfg = load_config(profile=args.profile, overrides=overrides)
    set_seed(cfg.train.random_seed)
    montage = load_montage(args.montage or cfg.data.montage)
    feat_dir, table, labels, class_names, hashes = cohort_inputs(cfg, args.cohort)
    run = start_run(cfg, f"experiments-{args.cohort}" + ("-quick" if args.quick else ""), seed=cfg.train.random_seed,
                    extra={"cohort": args.cohort, "synthetic": True, "quick": args.quick})
    spec = make_splits(labels, class_names, test_fraction=cfg.train.split.test_fraction, n_folds=cfg.train.split.n_cv_folds,
                       seed=cfg.train.random_seed, min_subjects_per_class=cfg.train.split.min_subjects_per_class)
    check_no_leakage(spec, content_hashes=hashes)
    save_splits(spec, run.path("splits.json"))
    chance = chance_macro_f1(class_distribution(labels, class_names))
    rows: list[dict] = []
    t_all = time.perf_counter()

    # 1) baselines + shuffled control
    base = run_baselines(table, labels, spec, class_names, seed=cfg.train.random_seed, out_dir=run.dir, tag="real")
    for name, e in base["models"].items():
        rows.append(row_from(f"baseline:{name}", "baseline", e["cv"], e["test"], e["test_macro_f1_ci"]))
    shuffled = shuffle_labels(labels, cfg.train.split.shuffle_control_seed)
    base_sh = run_baselines(table, shuffled, spec, class_names, seed=cfg.train.random_seed, out_dir=run.dir,
                            evaluate_test=False, models=("logreg",), tag="shuffled")
    rows.append(row_from("baseline:logreg (shuffled labels)", "shuffled", base_sh["models"]["logreg"]["cv"], None, None))

    # 2) feature-family ablation (logistic regression; same folds)
    fam_cols = {f: [c for c in table.columns if family_of(c) == f] for f in FAMILY_PREFIXES}
    for tag, fams in (("spectral", ["spectral"]), ("spectral+connectivity", ["spectral", "connectivity"]),
                      ("spectral+connectivity+nonlinear", ["spectral", "connectivity", "nonlinear"])):
        cols = list(META[:2]) + [c for f in fams for c in fam_cols[f]]
        sub = table[[c for c in cols if c in table.columns]]
        res = run_baselines(sub, labels, spec, class_names, seed=cfg.train.random_seed, models=("logreg",),
                            evaluate_test=False, tag=f"ablation_{tag}")          # CV only: the test set is not for selection
        e = res["models"]["logreg"]
        rows.append(row_from(f"features:{tag} (logreg)", "ablation", e["cv"], None, None, {"n_features": res["n_features"]}))

    # 3) deep: single branches, pairs, full fusion; fusion shuffled control
    deep: dict[str, dict] = {}
    fusion_tag = "+".join(BRANCHES)
    for r in (1, 2, 3):
        for subset in itertools.combinations(BRANCHES, r):
            tag = "+".join(subset)
            final = tag == fusion_tag                 # pre-registered: only the full fusion model touches the test set
            res = run_cross_validation(cfg, montage, feat_dir, labels, spec, class_names, branches=list(subset),
                                       run_dir=run.dir, tag=tag, evaluate_test=final)
            deep[tag] = res
            rows.append(row_from(f"deep:{tag}", "deep", res["cv"], res.get("test"), res.get("test_macro_f1_ci"),
                                 {"n_parameters": res["n_parameters"]["total"],
                                  "test_ece_calibrated": res["test_calibrated"]["ece"] if final else None,
                                  "seconds": sum(f["seconds"] for f in res["folds"])}))
    sh_res = run_cross_validation(cfg, montage, feat_dir, shuffled, spec, class_names, branches=list(BRANCHES),
                                  run_dir=run.dir, tag="fusion_shuffled", evaluate_test=False)
    rows.append(row_from("deep:fusion (shuffled labels)", "shuffled", sh_res["cv"], None, None))

    # 4) robustness: the same fusion model on the other montage's cohort (its own splits)
    if not args.skip_robustness:
        try:
            m2 = load_montage(args.robustness_montage)
            feat2, table2, labels2, _, hashes2 = cohort_inputs(cfg, args.robustness_cohort)
            spec2 = make_splits(labels2, class_names, test_fraction=cfg.train.split.test_fraction,
                                n_folds=min(cfg.train.split.n_cv_folds, 2),
                                seed=cfg.train.random_seed, min_subjects_per_class=cfg.train.split.min_subjects_per_class)
            check_no_leakage(spec2, content_hashes=hashes2)
            save_splits(spec2, run.path("splits_robustness.json"))
            res2 = run_cross_validation(cfg, m2, feat2, labels2, spec2, class_names, branches=list(BRANCHES),
                                        run_dir=run.dir, tag=f"fusion_{m2.name}", evaluate_test=True)
            rows.append(row_from(f"deep:fusion on {m2.name} ({len(labels2)} subjects, {m2.n_channels} ch)", "robustness",
                                 res2["cv"], res2["test"], res2["test_macro_f1_ci"], {"n_parameters": res2["n_parameters"]["total"]}))
        except Exception as exc:  # noqa: BLE001 - robustness is reported, never hides the main run
            logging.exception("robustness run failed")
            rows.append({"model": f"deep:fusion on {args.robustness_montage}", "kind": "robustness", "error": str(exc)})

    # 5) outputs
    for p in run.dir.glob("*_last.pt"):   # resume-only checkpoints; prune after a successful run (disk policy)
        p.unlink()
    df = pd.DataFrame(rows)
    df.to_csv(run.path("comparison.csv"), index=False)
    report_dir = cfg.resolve("reports/models")
    report_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(report_dir / f"{args.label}_comparison_{args.cohort}.csv", index=False)
    written = plots(rows, chance, deep.get(fusion_tag), report_dir, args.label, args.cohort)
    total_s = time.perf_counter() - t_all

    def fmt(r: dict, k: str, d: int = 3) -> str:
        v = r.get(k)
        return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    lines = [f"# {args.label} – PLUMBING CHECK ONLY – model comparison on {args.cohort}", "",
             "Synthetic archetypes are separable by construction; these numbers verify the pipeline (same subject-level",
             "folds for every model, scaler/standardiser fitted on training subjects only, shuffled labels at chance).",
             "The held-out test set is evaluated ONLY for the three baselines and the pre-registered full fusion model",
             "(and the robustness run); single branches, pairs and feature ablations are compared on cross-validation",
             "alone so the test set never informs model selection. They are **not** research results.", "",
             f"Run `{run.run_id}` · config hash `{cfg.hash}` · {len(labels)} subjects / {len(class_names)} classes · "
             f"test {len(spec.test)} · {spec.n_folds} folds · chance macro-F1 {chance:.3f} · total {total_s / 60:.1f} min on CPU"
             + (" · **QUICK (3 epochs) smoke run**" if args.quick else ""), "",
             "| model | kind | CV macro-F1 ± sd | CV acc | CV ECE | test macro-F1 [95 % CI] | test acc | test ECE | params |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['model']} | {r['kind']} | failed: {r['error'][:80]} | | | | | | |")
            continue
        ci = f"[{fmt(r, 'test_ci_low', 2)}, {fmt(r, 'test_ci_high', 2)}]" if r.get("test_ci_low") is not None else "(CV only)"
        lines.append(f"| {r['model']} | {r['kind']} | {fmt(r, 'cv_macro_f1')} ± {fmt(r, 'cv_macro_f1_sd')} | {fmt(r, 'cv_accuracy')} | "
                     f"{fmt(r, 'cv_ece')} | {fmt(r, 'test_macro_f1')} {ci} | {fmt(r, 'test_accuracy')} | {fmt(r, 'test_ece')}"
                     f"{(' -> ' + fmt(r, 'test_ece_calibrated')) if r.get('test_ece_calibrated') is not None else ''} | "
                     f"{r.get('n_parameters', '')} |")
    lines += ["", "Reading guide: 'shuffled' rows must sit near chance (leakage check); 'ablation' rows answer RQ2's",
              "plumbing (does adding families change the table?); 'robustness' shows the same code on another montage.",
              "'test ECE a -> b' is before -> after temperature scaling fitted on validation folds. Model confidence is a",
              "property of the model, never clinical certainty.", "", "Plots: " + ", ".join(str(p.name) for p in written)]
    note = report_dir / f"{args.label}_results_{args.cohort}.md"
    note.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run.log_metrics({r["model"]: r.get("cv_macro_f1") for r in rows if "error" not in r})
    run.log_metrics({"total_minutes": round(total_s / 60, 2), "chance_macro_f1": chance})
    print("\n".join(lines))
    print("run folder:", run.dir)
    logging.info("repository data size now %.1f MB", check_disk_budget())
    return 0


if __name__ == "__main__":
    sys.exit(main())
