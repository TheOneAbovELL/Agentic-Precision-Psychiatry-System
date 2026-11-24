"""Recordings API for the signal viewer and the New Analysis page.

    GET  /api/recordings                    participants of the served data set with split, QC status and data-derived group
    GET  /api/recordings/{id}               one participant: QC record, channels, Stroop measures (independent, not time-locked)
    GET  /api/recordings/{id}/signal        raw or processed traces (channels, window, decimated) for the viewer
    POST /api/validate_upload               validate an uploaded recording (metadata only; stored under a random name, deleted)

Privacy: recordings are addressed by pseudonymous participant id only; the file path is resolved here from the participant
sheet, never taken from the browser, and file names are never returned (some contain personal names, D-028).
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

ID_RULE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
MAX_WINDOW_S = 30.0
DISPLAY_FS = 250.0


def _decimate_mean(x: np.ndarray, factor: int) -> np.ndarray:
    """Block-mean decimation along the last axis (a crude anti-alias low-pass; display only)."""
    if factor <= 1:
        return x
    n = (x.shape[-1] // factor) * factor
    return x[..., :n].reshape(*x.shape[:-1], n // factor, factor).mean(axis=-1)


def register_recordings(app: FastAPI, state: Any, cfg: Any, montage: Any, dataset_context: Any) -> None:
    import pandas as pd

    def _ctx() -> dict[str, Any]:
        ctx = dataset_context()
        if ctx is None or not (ctx["folder"] / "participants.csv").is_file():
            raise HTTPException(404, "the served model has no recordings data set")
        return ctx

    def _sheet(ctx: dict[str, Any]) -> pd.DataFrame:
        return pd.read_csv(ctx["folder"] / "participants.csv", keep_default_na=False, dtype=str)

    def _recording_path(ctx: dict[str, Any], rec_id: str) -> Path:
        import yaml
        if not ID_RULE.match(rec_id):
            raise HTTPException(404, "no such recording")
        sheet = _sheet(ctx)
        hit = sheet[sheet["participant_id"] == rec_id]
        if not len(hit):
            raise HTTPException(404, "no such recording")
        spec = yaml.safe_load((ctx["folder"] / "dataset.yaml").read_text(encoding="utf-8")) or {}
        root = (ctx["folder"] / str(spec.get("recordings_dir", "."))).resolve()
        p = (root / str(hit.iloc[0]["recording_file"])).resolve()
        if root not in p.parents or not p.is_file():
            raise HTTPException(404, "the recording is not available")
        return p

    def _qc_table(ctx: dict[str, Any]) -> pd.DataFrame:
        p = ctx["processed"] / "qc_summary.csv"
        return pd.read_csv(p, keep_default_na=False) if p.is_file() else pd.DataFrame()

    def _groups(ctx: dict[str, Any]) -> dict[str, str]:
        p = ctx["folder"].parent.parent / "metadata" / f"ds_{ctx['name']}" / "subjects.csv"
        if not p.is_file():
            return {}
        t = pd.read_csv(p, usecols=["subject_id", "group"], keep_default_na=False)
        return {str(a): str(b) for a, b in zip(t["subject_id"], t["group"], strict=True) if str(b)}

    def _split(ctx: dict[str, Any]) -> dict[str, str]:
        from qeeg_pipeline.training.splits import load_splits
        f = ctx["bundle_dir"] / "splits.json"
        if not f.is_file():
            return {}
        spec = load_splits(f)
        return {**{str(s): "development" for s in spec.dev}, **{str(s): "held-out test" for s in spec.test}}

    @app.get("/api/recordings")
    def recordings() -> dict[str, Any]:
        ctx = _ctx()
        sheet, qc, groups, split = _sheet(ctx), _qc_table(ctx), _groups(ctx), _split(ctx)
        q = {} if qc.empty else {str(r["subject_id"]): r for _, r in qc.iterrows()}
        items = []
        for pid in sheet["participant_id"]:
            r = q.get(pid)
            items.append({"id": pid, "split": split.get(pid, "not modelled"),
                          "qc": "not processed" if r is None else str(r["status"]),
                          "epochs_kept": None if r is None or r["epochs_kept"] == "" else int(float(r["epochs_kept"])),
                          "duration_s": None if r is None or r["duration_s"] == "" else round(float(r["duration_s"])),
                          "ica_removed": None if r is None or r["ica_n_removed"] == "" else int(float(r["ica_n_removed"])),
                          "group": groups.get(pid) or None})
        return {"dataset": ctx["name"], "items": items, "labels": "data-derived clusters (no clinical labels)"}

    @app.get("/api/recordings/{rec_id}")
    def recording(rec_id: str) -> dict[str, Any]:
        ctx = _ctx()
        _recording_path(ctx, rec_id)
        qc = _qc_table(ctx)
        row = None if qc.empty else qc[qc["subject_id"].astype(str) == rec_id]
        record: dict[str, Any] = {}
        qcj = ctx["processed"] / f"{rec_id}_qc.json"
        if qcj.is_file():
            import json
            d = json.loads(qcj.read_text(encoding="utf-8"))
            record = {k: d.get(k) for k in ("status", "reject_stage", "reject_reason", "sfreq_in", "sfreq_out", "duration_s",
                                            "epochs_total", "epochs_kept", "epochs_dropped", "ica_n_components",
                                            "ica_eog_source", "reference")}
            record["channels_interpolated"] = list((d.get("channels_interpolated") or {}).keys())
            record["ica_removed"] = d.get("ica_removed") or []
        clin = ctx["folder"].parent.parent / "metadata" / f"ds_{ctx['name']}" / "clinical.csv"
        stroop: dict[str, Any] = {}
        if clin.is_file():
            c = pd.read_csv(clin, keep_default_na=False)
            c = c[c["subject_id"].astype(str) == rec_id]
            if len(c):
                stroop = {k: (None if c.iloc[0][k] == "" else float(c.iloc[0][k]))
                          for k in c.columns if k.startswith("stroop_") and k != "stroop_n_trials"}
        return {"id": rec_id, "split": _split(ctx).get(rec_id, "not modelled"), "group": _groups(ctx).get(rec_id),
                "qc": record, "channels": list(montage.channels), "stroop": stroop,
                "has_processed": (ctx["processed"] / f"{rec_id}.npz").is_file(), "in_qc_table": row is not None and len(row) > 0}

    @app.get("/api/recordings/{rec_id}/signal")
    def signal(rec_id: str, kind: str = "raw", channels: str = "", t0: float = 0.0, dur: float = 10.0) -> dict[str, Any]:
        ctx = _ctx()
        if kind not in ("raw", "processed"):
            raise HTTPException(400, "kind must be raw or processed")
        dur = float(min(max(dur, 1.0), MAX_WINDOW_S))
        t0 = max(float(t0), 0.0)
        names = [c for c in channels.split(",") if c] or list(montage.channels)[:8]
        unknown = [c for c in names if c not in montage.channels]
        if unknown or len(names) > len(montage.channels):
            raise HTTPException(400, f"unknown channels {unknown[:5]}")
        path = _recording_path(ctx, rec_id)
        if kind == "raw":
            import mne
            raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
            fs = float(raw.info["sfreq"])
            lookup = {c.strip().lower(): c for c in raw.ch_names}
            picks = []
            for c in names:
                hit = lookup.get(c.lower())
                if hit is None:
                    raise HTTPException(404, f"channel {c} is not in this recording")
                picks.append(hit)
            total = raw.n_times / fs
            start = int(min(t0, max(total - dur, 0.0)) * fs)
            data = raw.get_data(picks=picks, start=start, stop=min(start + int(dur * fs), raw.n_times)) * 1e6
            data = data - np.median(data, axis=1, keepdims=True)           # DC offsets of mV size would hide the signal
            factor = max(int(round(fs / DISPLAY_FS)), 1)
            data, out_fs = _decimate_mean(data, factor), fs / factor
            t_start = start / fs
            note = "raw as recorded (per-channel median removed for display; block-mean decimated to 250 Hz)"
            epoch_starts: list[float] = []
        else:
            from qeeg_pipeline.preprocessing.pipeline import load_processed
            f = ctx["processed"] / f"{rec_id}.npz"
            if not f.is_file():
                raise HTTPException(404, "this recording has no processed data (it was rejected or not processed)")
            epochs, meta = load_processed(f)
            fs = float(meta["sfreq"])
            idx = [meta["channels"].index(c) for c in names]
            length = float(meta["epoch_length_s"])
            cat = np.concatenate(list(epochs[:, idx, :]), axis=-1)             # kept epochs joined, rejected ones are gaps
            total = cat.shape[1] / fs
            start = int(min(t0, max(total - dur, 0.0)) * fs)
            data = cat[:, start:start + int(dur * fs)]
            out_fs, t_start = fs, start / fs
            starts = [round(k * length, 2) for k in meta["kept_indices"]]
            e0 = int(t_start // length)
            epoch_starts = starts[e0:e0 + int(np.ceil(dur / length)) + 1]
            note = (f"processed (filtered, interpolated, average-referenced, ICA-cleaned) - kept {length:g} s epochs joined "
                    "end to end; rejected epochs are not shown")
        return {"id": rec_id, "kind": kind, "fs": round(out_fs, 2), "t0": round(t_start, 3), "dur_s": round(data.shape[1] / out_fs, 3),
                "total_s": round(total, 1), "channels": names, "unit": "uV", "note": note, "epoch_starts_s": epoch_starts,
                "data": [np.round(row.astype(np.float64), 2).tolist() for row in data]}

    @app.post("/api/validate_upload")
    async def validate_upload(file: UploadFile = File(...)) -> dict[str, Any]:
        """Metadata and validation verdict for an upload, before any analysis (nothing is kept)."""
        from starlette.concurrency import run_in_threadpool

        from qeeg_pipeline.data.loader import LoadError, load_recording, validate_recording
        suffix = Path(file.filename or "x.edf").suffix.lower()
        if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix or ""):
            raise HTTPException(400, "the file needs an extension such as .edf, .bdf, .fif or .csv")
        work = Path(state.work_dir) / "uploads"
        work.mkdir(parents=True, exist_ok=True)
        dest = work / f"validate-{uuid.uuid4().hex}{suffix}"
        limit, size = int(cfg.api.max_upload_mb * 1e6), 0
        try:
            with dest.open("wb") as fh:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"upload exceeds api.max_upload_mb = {cfg.api.max_upload_mb}")
                    fh.write(chunk)

            def check() -> dict[str, Any]:
                try:
                    raw, info = load_recording(dest)
                except LoadError as exc:
                    return {"ok": False, "reasons": [str(exc).split(": ", 1)[-1]], "warnings": []}
                res = validate_recording(raw, info, montage, cfg.data)
                mapped = len(res.mapping.mapping) if res.mapping else 0
                return {"ok": res.ok, "reasons": res.reasons, "warnings": res.warnings, "format": info.format,
                        "sfreq": info.sfreq, "duration_s": round(info.duration_s, 1), "n_channels_found": len(info.ch_names),
                        "n_channels_matched": mapped, "n_channels_required": montage.n_channels,
                        "recorded_eog": res.eog_names, "dropped_non_eeg": res.dropped_aux, "bytes": size}
            return await run_in_threadpool(check)
        finally:
            dest.unlink(missing_ok=True)
