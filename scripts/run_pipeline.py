"""Run one recording through every API stage - the same chain as the n8n workflow, without n8n.

    python scripts/run_pipeline.py --file data/raw/synthetic_std19/sub-001.edf --synthetic
    python scripts/run_pipeline.py --file <recording> --base-url http://127.0.0.1:8000 --out reports/pipeline

Stages: /health -> /validate -> /preprocess -> /features -> /predict -> /recommend -> /report -> copy the
report to --out. Any failure writes errors/<subject>_<stage>.json {stage, file, status, detail} and
exits with code 2 - nothing is skipped silently.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class StageFailure(Exception):
    def __init__(self, stage: str, status: int | None, detail: str) -> None:
        super().__init__(f"{stage}: {detail}")
        self.stage, self.status, self.detail = stage, status, detail


def call(client: httpx.Client, stage: str, path: str, payload: dict | None = None) -> dict:
    try:
        r = client.post(path, json=payload) if payload is not None else client.get(path)
    except httpx.HTTPError as exc:
        raise StageFailure(stage, None, f"request failed: {exc}") from exc
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise StageFailure(stage, r.status_code, str(detail))
    return r.json()


def run(file: Path, base_url: str, out_dir: Path, errors_dir: Path, subject_id: str | None, synthetic: bool | None,
        timeout: float = 600.0) -> dict:
    sid = subject_id or file.stem.replace("_raw", "")
    timing: dict[str, float] = {}
    t_all = time.perf_counter()
    with httpx.Client(base_url=base_url, timeout=timeout) as client:
        try:
            t = time.perf_counter()
            call(client, "health", "/health")
            timing["health"] = time.perf_counter() - t
            t = time.perf_counter()
            v = call(client, "validate", "/validate", {"path": str(file), "subject_id": sid})
            timing["validate"] = time.perf_counter() - t
            if not v["ok"]:
                raise StageFailure("validate", 200, "; ".join(v["reasons"]))
            t = time.perf_counter()
            pre = call(client, "preprocess", "/preprocess", {"path": str(file), "subject_id": sid, "synthetic": synthetic})
            timing["preprocess"] = time.perf_counter() - t
            t = time.perf_counter()
            feat = call(client, "features", "/features", {"processed_path": pre["processed_path"]})
            timing["features"] = time.perf_counter() - t
            t = time.perf_counter()
            pred = call(client, "predict", "/predict", {"path": str(file), "subject_id": sid, "synthetic": synthetic})["prediction"]
            timing["predict"] = time.perf_counter() - t
            t = time.perf_counter()
            rec = call(client, "recommend", "/recommend", {"prediction": pred})["recommendation"]
            timing["recommend"] = time.perf_counter() - t
            t = time.perf_counter()
            rep = call(client, "report", "/report", {"prediction": pred, "recommendation": rec, "output_name": sid})
            timing["report"] = time.perf_counter() - t
        except StageFailure as exc:
            errors_dir.mkdir(parents=True, exist_ok=True)
            record = {"stage": exc.stage, "file": str(file), "subject_id": sid, "status": exc.status, "detail": exc.detail,
                      "at": datetime.now(UTC).isoformat(timespec="seconds"), "timing_s": {k: round(v, 3) for k, v in timing.items()}}
            p = errors_dir / f"{sid}_{exc.stage}.json"
            p.write_text(json.dumps(record, indent=1), encoding="utf-8")
            return {"ok": False, "error_file": str(p), **record}
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{sid}_report.html"
    shutil.copyfile(rep["html_path"], dest)
    (out_dir / f"{sid}_prediction.json").write_text(json.dumps(pred, indent=1), encoding="utf-8")
    (out_dir / f"{sid}_recommendation.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    timing["total"] = time.perf_counter() - t_all
    return {"ok": True, "subject_id": sid, "predicted_subtype": pred["predicted_subtype"],
            "model_confidence": pred["model_confidence"], "low_confidence_flag": rec["low_confidence_flag"],
            "watermark": rec["watermark"], "report": str(dest), "epochs": pre["epochs_kept"], "n_features": feat["n_flat"],
            "timing_s": {k: round(v, 3) for k, v in timing.items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="reports/pipeline")
    ap.add_argument("--errors", default="errors")
    ap.add_argument("--subject-id", default=None)
    ap.add_argument("--synthetic", action="store_true", help="flag the recording as synthetic (watermarks the report)")
    args = ap.parse_args(argv)
    result = run(Path(args.file), args.base_url, Path(args.out), Path(args.errors), args.subject_id,
                 True if args.synthetic else None)
    print(json.dumps(result, indent=1))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
