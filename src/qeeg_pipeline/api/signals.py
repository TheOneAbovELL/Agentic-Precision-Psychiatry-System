"""Signal excerpt of a run, for the viewer and the report (D-045).

An uploaded recording is deleted after its run, so without this a person could never look at the signal behind their own
result. Only the first ``api.signal_excerpt_s`` seconds are kept (raw with the per-channel median removed, and the first
kept epochs after preprocessing), channel names from the montage, under the git-ignored work folder, and they are removed
together with their run record. No file name and no header information is stored.

    GET /api/runs/{id}/signal    same response shape as /api/recordings/{id}/signal
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException

logger = logging.getLogger(__name__)

_RUN_ID = re.compile(r"^[a-f0-9]{1,32}$")
DISPLAY_FS = 250.0
MAX_WINDOW_S = 30.0


def excerpt_path(work_dir: Path, run_id: str) -> Path:
    return Path(work_dir) / "signals" / f"{run_id}.npz"


def save_run_excerpt(state: Any, cfg: Any, montage: Any, run_id: str, recording: str | Path, pred: dict[str, Any]) -> bool:
    """Best effort: a run never fails because its excerpt could not be written. -> whether one was written."""
    seconds = float(getattr(cfg.api, "signal_excerpt_s", 0) or 0)
    processed = (pred.get("qc") or {}).get("output_path")
    if seconds <= 0 or not processed:
        return False
    try:
        from qeeg_pipeline.data.loader import align_to_montage, load_recording, validate_recording
        from qeeg_pipeline.preprocessing.pipeline import load_processed

        raw, info = load_recording(recording)
        res = validate_recording(raw, info, montage, cfg.data)
        raw = align_to_montage(raw, res, montage)
        fs = float(raw.info["sfreq"])
        data = raw.get_data(start=0, stop=min(int(seconds * fs), raw.n_times)) * 1e6
        data = data - np.median(data, axis=1, keepdims=True)
        factor = max(int(round(fs / DISPLAY_FS)), 1)
        n = (data.shape[1] // factor) * factor
        data = data[:, :n].reshape(data.shape[0], n // factor, factor).mean(axis=-1)
        epochs, meta = load_processed(processed)
        proc_fs, length = float(meta["sfreq"]), float(meta["epoch_length_s"])
        keep = max(int(np.ceil(seconds / length)), 1)
        proc = np.concatenate(list(epochs[:keep]), axis=-1)[:, : int(seconds * proc_fs)]
        order = [meta["channels"].index(c) for c in montage.channels]
        scale = float(max(np.abs(data).max(), np.abs(proc).max(), 1e-6) / 32767.0)
        dest = excerpt_path(Path(state.work_dir), run_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, raw=np.round(data / scale).astype(np.int16),
                            processed=np.round(proc[order] / scale).astype(np.int16), scale=np.float64(scale),
                            channels=np.array(montage.channels), raw_fs=np.float64(fs / factor),
                            processed_fs=np.float64(proc_fs), epoch_length_s=np.float64(length),
                            epoch_starts=np.array([k * length for k in meta["kept_indices"][:keep]], dtype=np.float64))
        return True
    except Exception:                                       # noqa: BLE001 - the viewer is optional, the result is not
        logger.exception("signal excerpt of run %s could not be written", run_id)
        return False


def load_excerpt(work_dir: Path, run_id: str) -> dict[str, Any] | None:
    f = excerpt_path(work_dir, run_id)
    if not _RUN_ID.match(run_id or "") or not f.is_file():
        return None
    with np.load(f, allow_pickle=False) as z:
        scale = float(z["scale"])
        return {"channels": [str(c) for c in z["channels"]], "raw": z["raw"].astype(np.float64) * scale,
                "processed": z["processed"].astype(np.float64) * scale, "fs": float(z["raw_fs"]),
                "processed_fs": float(z["processed_fs"]), "epoch_length_s": float(z["epoch_length_s"]),
                "epoch_starts": [float(v) for v in z["epoch_starts"]]}


def prune_excerpts(work_dir: Path, runs_dir: Path) -> int:
    """Remove excerpts whose run record no longer exists."""
    removed = 0
    for f in (Path(work_dir) / "signals").glob("*.npz"):
        if not (Path(runs_dir) / f"{f.stem}.json").is_file():
            f.unlink(missing_ok=True)
            removed += 1
    return removed


def register_run_signals(app: FastAPI, state: Any, load_run: Callable[[Any, str], dict[str, Any]]) -> None:
    @app.get("/api/runs/{run_id}/signal")
    def run_signal(run_id: str, kind: str = "raw", channels: str = "", t0: float = 0.0, dur: float = 10.0) -> dict[str, Any]:
        if kind not in ("raw", "processed"):
            raise HTTPException(400, "kind must be raw or processed")
        load_run(state, run_id)
        ex = load_excerpt(Path(state.work_dir), run_id)
        if ex is None:
            raise HTTPException(404, "no signal excerpt was kept for this run")
        names = [c for c in channels.split(",") if c] or ex["channels"][:8]
        unknown = [c for c in names if c not in ex["channels"]]
        if unknown:
            raise HTTPException(400, f"unknown channels {unknown[:5]}")
        fs = ex["fs"] if kind == "raw" else ex["processed_fs"]
        data = ex[kind][[ex["channels"].index(c) for c in names]]
        total = data.shape[1] / fs
        dur = float(min(max(dur, 1.0), MAX_WINDOW_S))
        start = int(max(min(float(t0), max(total - dur, 0.0)), 0.0) * fs)
        data = data[:, start:start + int(dur * fs)]
        if kind == "raw":                                       # centre each window: slow drift of the raw signal would
            data = data - np.median(data, axis=1, keepdims=True)  # otherwise push whole traces out of view
        t_start = start / fs
        starts: list[float] = []
        if kind == "processed":
            first = int(t_start // ex["epoch_length_s"])
            starts = ex["epoch_starts"][first:first + int(np.ceil(dur / ex["epoch_length_s"])) + 1]
        note = (f"First {total:.0f} s kept with this run: " + (
            "raw as recorded (median of each shown window removed per channel; shown at 250 Hz or below)" if kind == "raw" else
            "after preprocessing (kept epochs joined end to end; not time-aligned with the raw view)"))
        return {"id": run_id, "kind": kind, "fs": round(fs, 2), "t0": round(t_start, 3), "dur_s": round(data.shape[1] / fs, 3),
                "total_s": round(total, 1), "channels": names, "all_channels": ex["channels"], "unit": "uV", "note": note,
                "epoch_starts_s": starts, "data": [np.round(r, 2).tolist() for r in data]}
