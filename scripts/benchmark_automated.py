"""WU-50: automated side of the automated-vs-manual benchmark (Stage 4).

    python scripts/benchmark_automated.py --bundle experiments/<bundle-run>          # held-out recordings
    python scripts/benchmark_automated.py --bundle experiments/<bundle-run> --n 4    # quicker

For each held-out recording of the bundle's cohort it measures, on this machine:
  - library      ``predict_subject`` called directly (stage timings from the pipeline's own timing fields)
  - API          ``POST /api/analyze_path`` on a real local server (predict -> recommendation -> report), twice:
                 the second call is the repeat-consistency check (same input, same model)
  - watch folder ``scripts/watch_folder.py``'s ``process`` against the same server (the n8n-equivalent chain)
and writes ``reports/benchmark/automated_benchmark.{json,md}``:
  timing per recording and per stage, repeat agreement (identical predicted class, largest probability difference),
  agreement of the three entry points, and the cost of the agentic part (recommendation + report) next to the
  model part. ``scripts/manual_rating_template.py`` reads ``summary`` from the JSON for the side-by-side table.

Synthetic recordings say nothing about clinical accuracy; the numbers are engineering timings and consistency.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import socket
import statistics
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from qeeg_pipeline.api.app import create_app
from qeeg_pipeline.config import load_config
from qeeg_pipeline.inference import predict_subject
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.paths import REPO_ROOT
from qeeg_pipeline.utils.logging_utils import setup_logging

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _watch_folder_module() -> Any:
    spec = importlib.util.spec_from_file_location("watch_folder", REPO_ROOT / "scripts" / "watch_folder.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["watch_folder"] = mod
    spec.loader.exec_module(mod)
    return mod


def _serve(app: Any) -> tuple[Any, threading.Thread, str]:
    import uvicorn
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(300):
        if server.started:
            break
        time.sleep(0.1)
    return server, t, f"http://127.0.0.1:{port}"


def _median(xs: list[float]) -> float | None:
    return float(statistics.median(xs)) if xs else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, help="experiments/<bundle run> (bundle.json, checkpoint, reference stats)")
    ap.add_argument("--n", type=int, default=None, help="number of held-out recordings (default: all)")
    ap.add_argument("--out", default="reports/benchmark")
    args = ap.parse_args(argv)
    setup_logging()

    bdir = Path(args.bundle) if Path(args.bundle).is_absolute() else REPO_ROOT / args.bundle
    bundle = json.loads((bdir / "bundle.json").read_text(encoding="utf-8"))
    test = json.loads((bdir / "splits.json").read_text(encoding="utf-8"))["test"]
    raw = REPO_ROOT / "data" / "raw" / bundle["cohort"]
    meta = pd.read_csv(raw / "metadata.csv").set_index("subject_id")
    subjects = [s for s in test if s in meta.index and (raw / meta.loc[s, "path"]).exists()][: args.n]
    if not subjects:
        print(f"no held-out recordings found under {raw} (regenerate with scripts/build_cohort.py)", file=sys.stderr)
        return 2

    work = Path(tempfile.mkdtemp(prefix="qeeg_bench_"))
    ckpt = bdir / bundle["final_checkpoint"]
    cfg = load_config(profile=bundle["profile"], overrides=[
        f"api.work_dir={(work / 'api').as_posix()}", f"api.reports_dir={(work / 'reports').as_posix()}",
        "api.allowed_input_roots=[data]"])
    montage = load_montage(bundle["montage"])
    app = create_app(cfg, montage, checkpoint_path=ckpt, reference_stats_path=bdir / "reference_stats.json")
    server, thread, url = _serve(app)
    wf = _watch_folder_module()
    import httpx

    rows: list[dict[str, Any]] = []
    try:
        with httpx.Client(base_url=url, timeout=900) as client:
            for sid in subjects:
                path = raw / meta.loc[sid, "path"]
                t0 = time.perf_counter()
                lib = predict_subject(path, cfg, montage, ckpt, work_dir=work / "lib" / sid, subject_id=sid)
                lib_s = time.perf_counter() - t0
                api_runs = []
                for _ in range(2):
                    r = client.post("/api/analyze_path", json={"path": str(path), "subject_id": sid})
                    r.raise_for_status()
                    api_runs.append(r.json())
                t1 = time.perf_counter()
                res = wf.process(path, wf.RunnerConfig(api_url=url, api_key="", output_folder=work / "watch", notify_url=""), sid)
                watch_s = time.perf_counter() - t1
                a, b = api_runs
                pa, pb = a["prediction"]["class_probabilities"], b["prediction"]["class_probabilities"]
                rows.append({
                    "subject_id": sid, "true_class": str(meta.loc[sid, "archetype"]),
                    "library_class": lib.predicted_subtype, "api_class": a["prediction"]["predicted_subtype"],
                    "api_repeat_class": b["prediction"]["predicted_subtype"],
                    "watch_class": res["summary"]["predicted_subtype"] if res["ok"] else None,
                    "repeat_max_prob_diff": max(abs(pa[k] - pb[k]) for k in pa),
                    "library_s": round(lib_s, 3), "api_total_s": a["timing_s"]["total"], "api_repeat_total_s": b["timing_s"]["total"],
                    "api_predict_s": a["timing_s"]["predict"], "recommend_s": a["timing_s"]["recommend"], "report_s": a["timing_s"]["report"],
                    "watch_s": round(watch_s, 3), "stages_s": lib.timing_s,
                })
                print(f"{sid}: library {lib_s:.1f} s, API {a['timing_s']['total']:.1f} s, watch {watch_s:.1f} s, "
                      f"class {lib.predicted_subtype} / {a['prediction']['predicted_subtype']} / "
                      f"{rows[-1]['watch_class']}", flush=True)
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    stage_keys = sorted({k for r in rows for k in r["stages_s"]})
    agree_entry = [r["library_class"] == r["api_class"] == r["watch_class"] for r in rows]
    agree_repeat = [r["api_class"] == r["api_repeat_class"] for r in rows]
    e2e = [r["api_total_s"] for r in rows]
    summary = {
        "n_recordings": len(rows),
        "median_end_to_end_s": _median(e2e), "min_end_to_end_s": min(e2e), "max_end_to_end_s": max(e2e),
        "repeat_agreement": sum(agree_repeat) / len(rows),
        "repeat_max_prob_diff": max(r["repeat_max_prob_diff"] for r in rows),
        "entry_point_agreement": sum(agree_entry) / len(rows),
        "median_model_s": _median([r["api_predict_s"] for r in rows]),
        "median_recommendation_s": _median([r["recommend_s"] for r in rows]),
        "median_report_s": _median([r["report_s"] for r in rows]),
        "median_watch_folder_s": _median([r["watch_s"] for r in rows]),
        "accuracy_vs_generator_label": sum(r["api_class"] == r["true_class"] for r in rows) / len(rows),
    }
    out = {
        "synthetic": bool(bundle.get("synthetic")), "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bundle": bundle["run_id"], "profile": bundle["profile"], "montage": bundle["montage"],
        "machine": f"{platform.processor() or platform.machine()} · {platform.platform()} · Python {platform.python_version()}",
        "summary": summary,
        "stage_median_s": {k: _median([float(r["stages_s"][k]) for r in rows if k in r["stages_s"]]) for k in stage_keys},
        "recordings": rows,
        "notes": ["Times are wall-clock on this machine with the API server in the same process (threads).",
                  "Agentic cost = recommendation + report time; the model part = validation, preprocessing, features, "
                  "classification.",
                  "Accuracy against the generator's label is shown only to confirm the wiring; synthetic labels are not "
                  "clinical ground truth."],
    }
    od = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    od.mkdir(parents=True, exist_ok=True)
    (od / "automated_benchmark.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    s = summary
    tag = "SYNTHETIC - " if out["synthetic"] else ""
    md = [f"# {tag}Automated pipeline benchmark", "",
          f"Bundle `{out['bundle']}` · profile `{out['profile']}` · montage `{out['montage']}` · {out['created_utc']}",
          f"Machine: {out['machine']}", "",
          "| measure | value |", "|---|---|",
          f"| recordings (held-out subjects) | {s['n_recordings']} |",
          f"| end-to-end time per recording, median (min-max) | {s['median_end_to_end_s']:.1f} s ({s['min_end_to_end_s']:.1f}-{s['max_end_to_end_s']:.1f} s) |",
          f"| of which model part (validate, preprocess, features, classify), median | {s['median_model_s']:.1f} s |",
          f"| of which agentic part: recommendation / report, median | {1000 * s['median_recommendation_s']:.0f} ms / {1000 * s['median_report_s']:.0f} ms |",
          f"| repeat consistency (same input twice): identical class | {100 * s['repeat_agreement']:.0f} % (largest probability difference {s['repeat_max_prob_diff']:.2g}) |",
          f"| library vs API vs watch-folder: identical class | {100 * s['entry_point_agreement']:.0f} % |",
          f"| watch-folder chain per recording, median | {s['median_watch_folder_s']:.1f} s |", "",
          "## Median time per stage (library call)", "", "| stage | median s |", "|---|---|"]
    md += [f"| {k} | {v:.2f} |" for k, v in out["stage_median_s"].items() if v is not None]
    md += ["", "## Per recording", "", "| subject | class (library / API / repeat / watch) | API total s | watch s |", "|---|---|---|---|"]
    md += [f"| {r['subject_id']} | {r['library_class']} / {r['api_class']} / {r['api_repeat_class']} / {r['watch_class']} | "
           f"{r['api_total_s']:.1f} | {r['watch_s']:.1f} |" for r in rows]
    md += ["", *[f"- {n}" for n in out["notes"]]]
    (od / "automated_benchmark.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
