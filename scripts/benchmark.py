"""WU-32: benchmark harness - stage and end-to-end timings over repeated runs (median and spread),
agent output consistency (10 runs per subject), and report completeness against a fixed checklist.

    python scripts/benchmark.py --cohort synthetic_std19 --run experiments/<run> --n-subjects 5 --repeats 3

Writes reports/benchmark/SYNTHETIC_benchmark_<cohort>.{csv,md}. The manual-workflow time (RQ4) is a
clearly labelled placeholder the OWNER measures; it is never invented here.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from qeeg_pipeline.config import load_config  # noqa: E402
from qeeg_pipeline.inference import predict_subject  # noqa: E402
from qeeg_pipeline.montage import load_montage  # noqa: E402
from qeeg_pipeline.recommendation.agent import AgentInput, RecommendationAgent  # noqa: E402
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats  # noqa: E402
from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base  # noqa: E402
from qeeg_pipeline.recommendation.report import REQUIRED_SECTIONS, render_report  # noqa: E402
from qeeg_pipeline.utils.logging_utils import setup_logging  # noqa: E402

REPORT_CHECKLIST = {
    "subject id present": lambda h, r: r.subject_id in h,
    "predicted subtype present": lambda h, r: r.predicted_subtype in h,
    "model confidence shown": lambda h, r: f"{r.model_confidence:.2f}" in h,
    "confidence != certainty sentence": lambda h, r: "not clinical certainty" in h,
    "findings table": lambda h, r: 'id="sec-findings"' in h and "<table>" in h,
    "charts embedded": lambda h, r: h.count("data:image/png;base64,") >= 2,
    "recommendation block": lambda h, r: r.pharmacotherapy_class in h and r.tms_target_modality in h and r.psychotherapy_type in h,
    "rationale present": lambda h, r: len(r.rationale) > 40 and r.rationale[:30] in h,
    "references with status": lambda h, r: 'id="sec-references"' in h,
    "QC summary": lambda h, r: 'id="sec-quality"' in h,
    "disclaimer": lambda h, r: "AI-generated clinical decision support for qualified clinician review" in h,
    "watermark when placeholder/synthetic": lambda h, r: ('id="watermark"' in h) == bool(r.watermark),
    "low-confidence banner matches flag": lambda h, r: ('id="lowconf"' in h) == r.low_confidence_flag,
    "all required sections": lambda h, r: all(f'id="{s}"' in h for s in REQUIRED_SECTIONS),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--run", required=True, help="experiment run folder with the final checkpoint and reference_stats.json")
    ap.add_argument("--checkpoint", default="cnn+gcn+transformer_final_best.pt")
    ap.add_argument("--profile", default="synthetic_dev")
    ap.add_argument("--n-subjects", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--agent-runs", type=int, default=10)
    ap.add_argument("--label", default="SYNTHETIC")
    args = ap.parse_args(argv)

    setup_logging("WARNING")
    cfg = load_config(profile=args.profile)
    montage = load_montage(cfg.data.montage)
    run = Path(args.run)
    ckpt = run / args.checkpoint
    stats = ReferenceStats.load(run / "reference_stats.json")
    kb = load_knowledge_base(cfg.agent.knowledge_base_path, cfg.agent.knowledge_base_schema, cfg.agent.mode)
    agent = RecommendationAgent(cfg.agent, kb, montage, stats, log_dir=cfg.resolve("reports/benchmark/agent_logs"))
    raw_dir = cfg.resolve(cfg.data.raw_dir) / args.cohort
    meta = pd.read_csv(raw_dir / "metadata.csv")
    files = [raw_dir / p for p in meta["path"][: args.n_subjects]]
    work = cfg.resolve("data/interim/benchmark")

    rows = []
    agent_consistency = []
    checklist_hits = {k: 0 for k in REPORT_CHECKLIST}
    n_reports = 0
    for f in files:
        for rep in range(args.repeats):
            t0 = time.perf_counter()
            pred = predict_subject(f, cfg, montage, ckpt, work_dir=work / f"{f.stem}_{rep}", synthetic=True)
            t1 = time.perf_counter()
            inp = AgentInput(subject_id=pred.subject_id, predicted_subtype=pred.predicted_subtype,
                             model_confidence=pred.model_confidence, class_probabilities=pred.class_probabilities,
                             supporting_features=pred.subject_features, qc_summary=pred.qc, montage=montage.name, synthetic=True)
            rec = agent.recommend(inp)
            t2 = time.perf_counter()
            html = render_report(rec, qc=pred.qc, band_rel=pred.band_power_by_region, conn_matrix=np.array(pred.connectivity_mean),
                                 channels=pred.channels, conn_label=pred.connectivity_label, montage_name=montage.name)
            t3 = time.perf_counter()
            rows.append({"subject_id": pred.subject_id, "repeat": rep, "predicted": pred.predicted_subtype,
                         "model_confidence": round(pred.model_confidence, 4), **{f"t_{k}": v for k, v in pred.timing_s.items()},
                         "t_predict_total": round(t1 - t0, 3), "t_recommend": round(t2 - t1, 3), "t_report": round(t3 - t2, 3),
                         "t_end_to_end": round(t3 - t0, 3)})
            for k, check in REPORT_CHECKLIST.items():
                checklist_hits[k] += int(bool(check(html, rec)))
            n_reports += 1
        # agent consistency: same input N times
        outs = []
        for _ in range(args.agent_runs):
            r = agent.recommend(inp).model_dump()
            r.pop("generated_at"), r["validation"].pop("seconds")
            outs.append(json.dumps(r, sort_keys=True, default=str))
        agent_consistency.append({"subject_id": pred.subject_id, "runs": args.agent_runs, "distinct_outputs": len(set(outs))})

    df = pd.DataFrame(rows)
    out_dir = cfg.resolve("reports/benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{args.label}_benchmark_{args.cohort}.csv", index=False)

    def med_spread(col: str) -> str:
        v = df[col].to_numpy()
        return f"{statistics.median(v):.2f} s (min {v.min():.2f}, max {v.max():.2f})"
    same_pred = df.groupby("subject_id")["predicted"].nunique().eq(1).all()
    same_conf = df.groupby("subject_id")["model_confidence"].nunique().eq(1).all()
    lines = [f"# {args.label} – PLUMBING AND TIMING ONLY – benchmark on {args.cohort}", "",
             f"{len(files)} subjects × {args.repeats} repeats, single process, CPU, checkpoint `{ckpt.name}` from `{run.name}`.",
             "These timings are for synthetic 60 s recordings and say nothing about clinical value.", "",
             "## Automated pipeline time per recording (median over runs)", "",
             "| stage | median (min, max) |", "|---|---|",
             f"| load checkpoint | {med_spread('t_load_checkpoint')} |", f"| preprocess (filter, bad channels, ICA, epochs) | {med_spread('t_preprocess')} |",
             f"| features | {med_spread('t_features')} |", f"| model inference | {med_spread('t_model')} |",
             f"| recommendation agent (offline template) | {med_spread('t_recommend')} |", f"| report rendering | {med_spread('t_report')} |",
             f"| **end to end** | **{med_spread('t_end_to_end')}** |", "",
             "## Manual workflow time (RQ4) — PLACEHOLDER, to be measured by the owner", "",
             "| step | manual time | measured by | date |", "|---|---|---|---|",
             "| visual EEG review + artifact rejection | [NOT MEASURED] | | |", "| qEEG feature computation in existing software | [NOT MEASURED] | | |",
             "| subtype assignment | [NOT MEASURED] | | |", "| report writing | [NOT MEASURED] | | |", "| **total** | **[NOT MEASURED]** | | |", "",
             "No manual time is invented here. RQ4 can only be answered once the owner records these with a clinician.", "",
             "## Repeat-run consistency", "",
             f"- Same prediction on every repeat: **{same_pred}**; same model confidence on every repeat: **{same_conf}**.",
             f"- Agent ({agent.client.name}): {args.agent_runs} runs per subject → distinct outputs per subject: "
             f"{[c['distinct_outputs'] for c in agent_consistency]} (1 = fully consistent).", "",
             "## Report completeness (fixed checklist over all reports)", "",
             "| check | passed |", "|---|---|"]
    lines += [f"| {k} | {v}/{n_reports} |" for k, v in checklist_hits.items()]
    lines += ["", "Model confidence is a property of the model, never clinical certainty."]
    note = out_dir / f"{args.label}_benchmark_{args.cohort}.md"
    note.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
