"""WU-49: the protocol's feasibility endpoints, computed from what the pipeline already wrote.

Primary endpoint (with the experiment bundle): macro-F1 on the held-out subjects against chance. Feasibility
endpoints (this module): the share of recordings that complete the pipeline end to end, the QC exclusion rate
and where recordings were excluded, artifact handling (epochs rejected, ICA components removed, channels
interpolated), and the median time of every stage. Sources: ``data/metadata/<cohort>/{subjects,rejected}.csv``,
``data/processed/<cohort>/<subject>_qc.json`` and the feature artifacts' timing fields. Nothing is estimated
or assumed: a value that could not be measured is reported as missing.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _read_table(path: Path) -> pd.DataFrame:
    """A CSV that may be missing or empty (no rejected recordings writes a file without columns)."""
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def feasibility_summary(metadata_dir: str | Path, processed_dir: str | Path, *, synthetic: bool,
                        inference_timings: list[dict[str, float]] | None = None) -> dict[str, Any]:
    meta, proc = Path(metadata_dir), Path(processed_dir)
    subjects = _read_table(meta / "subjects.csv")
    rejected = _read_table(meta / "rejected.csv")
    qc_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(proc.glob("*_qc.json"))]
    feat_index = proc / "features" / "features_index.csv"
    feats = pd.read_csv(feat_index) if feat_index.exists() else pd.DataFrame(columns=["status"])

    n_total = int(len(subjects) + len(rejected))
    n_valid = int(len(subjects))
    n_pre_ok = sum(1 for q in qc_rows if q.get("status") == "ok")
    n_feat_ok = int((feats["status"] == "ok").sum()) if len(feats) else 0
    pre_rejects = [{"subject_id": q["subject_id"], "stage": q.get("reject_stage"), "reason": q.get("reject_reason")}
                   for q in qc_rows if q.get("status") != "ok"]
    ok = [q for q in qc_rows if q.get("status") == "ok"]
    epochs_total = sum(int(q.get("epochs_total") or 0) for q in ok)
    epochs_dropped = sum(int(q.get("epochs_dropped") or 0) for q in ok)

    stage_times: dict[str, list[float]] = {}
    for q in ok:
        for k, v in (q.get("timing_s") or {}).items():
            stage_times.setdefault(f"preprocess.{k}", []).append(float(v))
    if (proc / "features").exists():
        for p in sorted((proc / "features").glob("*_features.npz")):
            with np.load(p, allow_pickle=False) as z:
                header = json.loads(str(z["header"]))
            for k, v in (header.get("info", {}).get("timing_s") or {}).items():
                stage_times.setdefault(f"features.{k}", []).append(float(v))
    for t in inference_timings or []:
        for k, v in t.items():
            stage_times.setdefault(f"inference.{k}", []).append(float(v))

    return {
        "synthetic": synthetic,
        "recordings": {"total": n_total, "passed_validation": n_valid, "passed_preprocessing": n_pre_ok,
                       "features_extracted": n_feat_ok},
        "completion_rate": (n_feat_ok / n_total) if n_total else None,
        "qc_exclusion_rate": ((n_total - n_feat_ok) / n_total) if n_total else None,
        "excluded": {"at_validation": rejected[["path", "reason"]].to_dict("records") if len(rejected) else [],
                     "at_preprocessing": pre_rejects},
        "artifacts": {
            "epoch_rejection_rate": (epochs_dropped / epochs_total) if epochs_total else None,
            "epochs_total": epochs_total, "epochs_dropped": epochs_dropped,
            "ica_components_removed_mean": _median([]) if not ok else float(np.mean([len(q.get("ica_removed") or []) for q in ok])),
            "recordings_with_interpolation": sum(1 for q in ok if q.get("channels_interpolated")),
            "channels_interpolated_mean": float(np.mean([len(q.get("channels_interpolated") or {}) for q in ok])) if ok else None,
        },
        "median_stage_seconds": {k: _median(v) for k, v in sorted(stage_times.items())},
        "n_timed": {k: len(v) for k, v in sorted(stage_times.items())},
    }


def feasibility_markdown(summary: dict[str, Any], primary: dict[str, Any] | None = None) -> str:
    tag = "SYNTHETIC - " if summary.get("synthetic") else ""
    r = summary["recordings"]
    a = summary["artifacts"]

    def pct(x: float | None) -> str:
        return "–" if x is None else f"{100 * x:.1f} %"
    lines = [f"# {tag}Feasibility endpoints", ""]
    if primary:
        lines += ["## Primary endpoint", "",
                  "| model | held-out macro-F1 [95 % CI] | chance | n test subjects |", "|---|---|---|---|",
                  f"| {primary['model']} | {primary['macro_f1']:.3f} [{primary['ci_low']:.2f}, {primary['ci_high']:.2f}] | "
                  f"{primary['chance']:.3f} | {primary['n']} |", ""]
    lines += ["## Pipeline completion and quality control", "",
              "| measure | value |", "|---|---|",
              f"| recordings | {r['total']} |",
              f"| completed end to end (validation, preprocessing, features) | {r['features_extracted']} ({pct(summary['completion_rate'])}) |",
              f"| excluded by QC | {r['total'] - r['features_extracted']} ({pct(summary['qc_exclusion_rate'])}) |",
              f"| epoch rejection rate | {pct(a['epoch_rejection_rate'])} ({a['epochs_dropped']} of {a['epochs_total']}) |",
              f"| ICA components removed, mean per recording | {a['ica_components_removed_mean']:.2f} |" if a["ica_components_removed_mean"] is not None else "| ICA components removed | – |",
              f"| recordings with interpolated channels | {a['recordings_with_interpolation']} |", "",
              "## Median time per stage (seconds)", "", "| stage | median | n |", "|---|---|---|"]
    for k, v in summary["median_stage_seconds"].items():
        lines.append(f"| {k} | {v:.2f} | {summary['n_timed'][k]} |" if v is not None else f"| {k} | – | 0 |")
    lines += ["", "Every number comes from the files the pipeline wrote for this cohort; synthetic recordings say "
              "nothing about clinical feasibility on real patients."]
    return "\n".join(lines) + "\n"
