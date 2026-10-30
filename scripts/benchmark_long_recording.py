"""Per-stage time and peak memory for a protocol-length recording (WU-41).

Generates a SYNTHETIC 10-minute recording on the protocol montage at each requested input rate (1000 Hz per the
problem statement, 512 Hz per the AIIMS protocol PDF), writes it as EDF, then times loading/validation,
filtering + resampling, bad channels, re-reference, ICA, epoching, and the three feature families. With
``--checkpoint`` it also runs the full inference. Peak resident memory is sampled every 50 ms.

    python scripts/benchmark_long_recording.py                       # 1000 and 512 Hz, 10 min, protocol_32ch
    python scripts/benchmark_long_recording.py --fs 1000 --minutes 2  # quick look

Outputs: reports/benchmark/SYNTHETIC_long_recording.{json,md}. The recordings go to data/interim/benchmark/
(git-ignored) and are deleted afterwards unless --keep is given. Timings depend on the machine; the report
records CPU count and the Python/MNE/NumPy versions next to every number.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.synthetic import generate_subject, reference_archetype, subject_seed, to_raw, write_recording
from qeeg_pipeline.features.assembly import extract_subject_features
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.pipeline import preprocess_recording
from qeeg_pipeline.utils.logging_utils import setup_logging

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class PeakMemory:
    """Samples this process's resident set size in a background thread (psutil)."""

    def __init__(self, interval_s: float = 0.05) -> None:
        import psutil
        self._proc, self._interval = psutil.Process(os.getpid()), interval_s
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, self._proc.memory_info().rss / 1e6)
            time.sleep(self._interval)

    def __enter__(self) -> PeakMemory:
        self.peak_mb = self._proc.memory_info().rss / 1e6
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()


def bench_one(cfg: Any, montage: Any, fs: float, minutes: float, work: Path, checkpoint: str | None) -> dict[str, Any]:
    syn = cfg.synthetic
    reference = reference_archetype(syn)
    out: dict[str, Any] = {"input_fs_hz": fs, "minutes": minutes, "montage": montage.name, "n_channels": montage.n_channels}
    t0 = time.perf_counter()
    data, _ = generate_subject(syn, montage, reference, subject_seed(syn.seed, 0, 999), fs=fs, duration_s=60.0 * minutes)
    raw = to_raw(data, montage, fs, syn.meas_date)
    path = write_recording(raw, work / f"long_{int(fs)}Hz", "edf")
    out["generate_s"] = round(time.perf_counter() - t0, 2)
    out["file_mb"] = round(path.stat().st_size / 1e6, 1)
    del data, raw
    with PeakMemory() as mem:
        t0 = time.perf_counter()
        qc = preprocess_recording(path, cfg, montage, out_dir=work / "proc", subject_id=f"long-{int(fs)}")
        out["preprocess_total_s"] = round(time.perf_counter() - t0, 2)
        out["preprocess_stages_s"] = qc.timing_s
        out["qc"] = {k: getattr(qc, k) for k in ("status", "reject_stage", "reject_reason", "sfreq_in", "sfreq_out",
                                                  "duration_s", "epochs_total", "epochs_kept", "ica_n_components")}
        out["qc"]["channels_interpolated"] = list(qc.channels_interpolated)
        out["qc"]["ica_removed"] = len(qc.ica_removed)
        if qc.status != "ok" or qc.output_path is None:
            out["error"] = f"rejected at {qc.reject_stage}: {qc.reject_reason}"
            out["peak_rss_mb"] = round(mem.peak_mb, 0)
            return out
        t0 = time.perf_counter()
        sf = extract_subject_features(qc.output_path, cfg, montage)
        out["features_total_s"] = round(time.perf_counter() - t0, 2)
        out["features_stages_s"] = sf.info["timing_s"]
        out["n_epochs"] = sf.n_epochs
        if checkpoint:
            from qeeg_pipeline.inference import predict_subject
            t0 = time.perf_counter()
            pred = predict_subject(path, cfg, montage, checkpoint, work_dir=work / "infer")
            out["inference_total_s"] = round(time.perf_counter() - t0, 2)
            out["inference_stages_s"] = pred.timing_s
    out["peak_rss_mb"] = round(mem.peak_mb, 0)
    path.unlink(missing_ok=True)
    return out


def markdown(results: list[dict[str, Any]], env: dict[str, Any]) -> str:
    lines = ["# SYNTHETIC - long-recording benchmark (protocol montage)", "",
             "A synthetic recording of protocol length was generated at each input rate and run through the pipeline.",
             "These are engineering timings on this machine, not clinical results.", "",
             f"Machine: {env['cpu_count']} logical CPUs, {env['platform']} · Python {env['python']} · MNE {env['mne']} · "
             f"NumPy {env['numpy']} · profile `{env['profile']}` · {env['date']}", "",
             "| input | file | load + validate | filter + resample | bad channels | reference | ICA | epochs | "
             "spectral | nonlinear | connectivity | total | epochs kept | peak RSS |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['input_fs_hz']:g} Hz, {r['minutes']:g} min | {r['file_mb']} MB | {r['error']} |" + " |" * 11)
            continue
        p, f = r["preprocess_stages_s"], r["features_stages_s"]
        total = r["preprocess_total_s"] + r["features_total_s"]
        lines.append(f"| {r['input_fs_hz']:g} Hz, {r['minutes']:g} min, {r['n_channels']} ch | {r['file_mb']} MB | "
                     f"{p.get('load_validate', 0):.1f} s | {p.get('filter', 0):.1f} s | {p.get('bad_channels', 0):.1f} s | "
                     f"{p.get('reference', 0):.1f} s | {p.get('ica', 0):.1f} s | {p.get('epoching', 0):.1f} s | "
                     f"{f.get('spectral', 0):.1f} s | {f.get('nonlinear', 0):.1f} s | {f.get('connectivity', 0):.1f} s | "
                     f"**{total:.1f} s** | {r['qc']['epochs_kept']}/{r['qc']['epochs_total']} | {r['peak_rss_mb']:.0f} MB |")
    lines += ["", "Stage times come from the pipeline's own QC record and feature-artifact timing fields."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fs", type=float, nargs="+", default=[1000.0, 512.0])
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--profile", default="protocol_32ch")
    ap.add_argument("--montage", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", default="reports/benchmark")
    args = ap.parse_args(argv)
    setup_logging("WARNING")
    logging.getLogger("qeeg_pipeline").setLevel(logging.WARNING)
    cfg = load_config(profile=args.profile)
    montage = load_montage(args.montage or cfg.data.montage)
    work = cfg.resolve("data/interim/benchmark")
    work.mkdir(parents=True, exist_ok=True)
    env = {"cpu_count": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version(),
           "mne": mne.__version__, "numpy": np.__version__, "profile": args.profile,
           "date": time.strftime("%Y-%m-%d %H:%M", time.localtime()), "synthetic": True}
    results = []
    for fs in args.fs:
        print(f"benchmark: {fs:g} Hz, {args.minutes:g} min, {montage.name} ...", flush=True)
        results.append(bench_one(cfg, montage, fs, args.minutes, work, args.checkpoint))
        print(json.dumps({k: v for k, v in results[-1].items() if not isinstance(v, dict)}), flush=True)
    out = cfg.resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "SYNTHETIC_long_recording.json").write_text(json.dumps({"environment": env, "results": results}, indent=1),
                                                       encoding="utf-8")
    md = markdown(results, env)
    (out / "SYNTHETIC_long_recording.md").write_text(md, encoding="utf-8")
    print(md)
    if not args.keep:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    return 0 if all("error" not in r for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
