"""WU-11: the preprocessing orchestrator and per-subject QC record.

``preprocess_recording(path, cfg, montage)`` chains: load -> validate -> align -> filter/notch/resample
-> bad channels + interpolation -> reference -> ICA -> epochs + rejection, writes the clean epochs to
``data/processed/<cohort>/<subject>.npz`` (int16 with a per-file scale, EDF-grade precision, half the
size of float32) and a QC JSON next to it. A recording that fails at any stage gets a QC record with
``status: rejected``, the failing stage and the reason; nothing is skipped silently.
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

from qeeg_pipeline.config.schema import ProjectConfig
from qeeg_pipeline.data.loader import LoadError, align_to_montage, eog_signals, load_recording, validate_recording
from qeeg_pipeline.montage import Montage
from qeeg_pipeline.preprocessing.bad_channels import detect_bad_channels, interpolate_bad_channels
from qeeg_pipeline.preprocessing.base import PreprocessingError
from qeeg_pipeline.preprocessing.epoching import epochs_to_array_uv, make_epochs, rereference
from qeeg_pipeline.preprocessing.filtering import filter_and_resample
from qeeg_pipeline.preprocessing.ica import run_ica
from qeeg_pipeline.utils.names import safe_name

logger = logging.getLogger(__name__)

PROCESSED_FORMAT_VERSION = 1
PSD_FMAX_HZ = 50.0


@dataclass
class QCRecord:
    subject_id: str
    path: str
    montage: str
    channel_hash: str
    config_hash: str                        # full project config
    preprocess_config_hash: str = ""        # data + preprocess sections only (what actually shaped this file)
    synthetic: bool = False                 # True for generated data; carried into every artifact and report
    session: str = ""
    status: str = "ok"                      # ok | rejected
    reject_stage: str | None = None
    reject_reason: str | None = None
    sfreq_in: float | None = None
    sfreq_out: float | None = None
    duration_s: float | None = None
    channels_found: list[str] = field(default_factory=list)
    validation_notes: list[str] = field(default_factory=list)
    channel_reduction: bool = False
    channels_interpolated: dict[str, list[str]] = field(default_factory=dict)
    reference: str | None = None
    ica_n_components: int | None = None
    ica_removed: list[int] = field(default_factory=list)
    ica_iclabel_available: bool | None = None
    eog_channels: list[str] = field(default_factory=list)   # recorded EOG / derivations available to ICA
    ica_eog_source: str | None = None                        # recorded | proxy | none (what the EOG rule used)
    epochs_total: int | None = None
    epochs_kept: int | None = None
    epochs_dropped: int | None = None
    epoch_drop_reasons: dict[str, list[str]] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)
    ica_decisions: list[dict[str, Any]] = field(default_factory=list)
    timing_s: dict[str, float] = field(default_factory=dict)
    psd_before: dict[str, list[float]] = field(default_factory=dict)   # mean-over-channel PSD, aligned raw
    psd_after: dict[str, list[float]] = field(default_factory=dict)    # same after ICA (continuous)
    output_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_row(self) -> dict[str, Any]:
        """Flat row for the cohort QC table (no missing values for processed subjects)."""
        return {
            "subject_id": self.subject_id, "session": self.session, "synthetic": self.synthetic,
            "status": self.status, "reject_stage": self.reject_stage or "",
            "reject_reason": self.reject_reason or "", "sfreq_in": self.sfreq_in, "sfreq_out": self.sfreq_out,
            "duration_s": self.duration_s, "channel_reduction": self.channel_reduction,
            "n_interpolated": len(self.channels_interpolated),
            "interpolated": "|".join(self.channels_interpolated), "reference": self.reference or "",
            "ica_n_components": self.ica_n_components, "ica_n_removed": len(self.ica_removed),
            "ica_removed": "|".join(map(str, self.ica_removed)),
            "ica_iclabel_available": self.ica_iclabel_available, "ica_eog_source": self.ica_eog_source or "",
            "epochs_total": self.epochs_total, "epochs_kept": self.epochs_kept, "epochs_dropped": self.epochs_dropped,
            "total_time_s": round(sum(self.timing_s.values()), 2), "output_path": self.output_path or "",
        }


def _mean_psd(raw: mne.io.BaseRaw) -> dict[str, list[float]]:
    f, p = welch(raw.get_data() * 1e6, fs=raw.info["sfreq"], nperseg=int(2 * raw.info["sfreq"]), axis=-1)
    sel = f <= PSD_FMAX_HZ
    return {"freqs_hz": [round(float(x), 3) for x in f[sel]], "psd_uv2_hz": [float(x) for x in p.mean(axis=0)[sel]]}


def save_processed(path: Path, epochs_uv: np.ndarray, *, montage: Montage, sfreq: float, epoch_length_s: float,
                   config_hash: str, subject_id: str, kept_indices: list[int], reference: str,
                   preprocess_config_hash: str = "", synthetic: bool = False, bads: list[str] | None = None) -> Path:
    """int16 + scale (like EDF). Precision = max|x| / 32767, ~0.005 µV for a 150 µV signal."""
    scale = float(max(np.abs(epochs_uv).max(), 1e-6) / 32767.0)
    q = np.round(epochs_uv / scale).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, epochs_int16=q, scale_uv=np.float32(scale), channels=np.array(montage.channels),
             sfreq=np.float64(sfreq), epoch_length_s=np.float64(epoch_length_s), montage=montage.name,
             channel_hash=montage.channel_hash, config_hash=config_hash,
             preprocess_config_hash=preprocess_config_hash, subject_id=subject_id,
             kept_indices=np.array(kept_indices, dtype=np.int32), reference=reference,
             synthetic=np.bool_(synthetic), bads=np.array(bads or [], dtype=str),
             format_version=np.int32(PROCESSED_FORMAT_VERSION))
    return path


def load_processed(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Return ``(epochs_uv float32 (n, ch, t), meta)``."""
    with np.load(path, allow_pickle=False) as z:
        epochs = z["epochs_int16"].astype(np.float32) * float(z["scale_uv"])
        meta = {"channels": [str(c) for c in z["channels"]], "sfreq": float(z["sfreq"]),
                "epoch_length_s": float(z["epoch_length_s"]), "montage": str(z["montage"]),
                "channel_hash": str(z["channel_hash"]), "config_hash": str(z["config_hash"]),
                "preprocess_config_hash": str(z["preprocess_config_hash"]) if "preprocess_config_hash" in z else "",
                "subject_id": str(z["subject_id"]), "kept_indices": z["kept_indices"].tolist(),
                "reference": str(z["reference"]), "format_version": int(z["format_version"]),
                "synthetic": bool(z["synthetic"]) if "synthetic" in z else False,
                "bads": [str(b) for b in z["bads"]] if "bads" in z else []}
    return epochs, meta


PREPROCESS_STEPS = ("validate", "filter", "artifacts", "epochs")


class _StepStop(BaseException):
    """Carries an exception raised by ``on_step`` (a cancelled run) past the per-recording error handling."""


def preprocess_recording(path: str | Path, cfg: ProjectConfig, montage: Montage, *, out_dir: str | Path,
                         subject_id: str | None = None, seed: int | None = None, save: bool = True,
                         synthetic: bool = False, session: str = "",
                         on_step: Callable[[str], None] | None = None) -> QCRecord:
    """Run every step; never raises for a bad recording (the QC record says why), only for bugs/config.
    ``on_step(name)`` is called as each of ``PREPROCESS_STEPS`` starts; an exception it raises ends the run."""

    def step(name: str) -> None:
        if on_step is not None:
            try:
                on_step(name)
            except Exception as exc:
                raise _StepStop(exc) from exc

    p = Path(path)
    sid = safe_name(subject_id or p.stem.replace("_raw", ""), "subject_id")
    session = safe_name(session, "session") if session else ""
    pre = cfg.preprocess
    seed = pre.random_seed if seed is None else seed
    qc = QCRecord(subject_id=sid, path=str(p), montage=montage.name, channel_hash=montage.channel_hash,
                  config_hash=cfg.hash, preprocess_config_hash=cfg.preprocess_hash_for(montage),
                  synthetic=synthetic, session=session)
    out = Path(out_dir)
    stem = f"{sid}_{session}" if session else sid

    def fail(stage: str, reason: str) -> QCRecord:
        qc.status, qc.reject_stage, qc.reject_reason = "rejected", stage, reason
        logger.warning("%s rejected at %s: %s", sid, stage, reason)
        if save:
            _write_qc(out, qc)
        return qc

    try:
        step("validate")
        t0 = time.perf_counter()
        raw, info = load_recording(p)
        if (raw.info.get("subject_info") or {}).get("his_id") == "SYNTHETIC":   # written by the generator (WU-05)
            qc.synthetic = synthetic = True
        qc.sfreq_in, qc.duration_s, qc.channels_found = info.sfreq, round(info.duration_s, 3), info.ch_names
        res = validate_recording(raw, info, montage, cfg.data)
        qc.validation_notes, qc.channel_reduction = res.warnings, res.reduced
        if not res.ok:
            return fail("validate", res.reason_text())
        eog = eog_signals(raw, res)
        qc.eog_channels = res.eog_names
        raw = align_to_montage(raw, res, montage)
        qc.timing_s["load_validate"] = round(time.perf_counter() - t0, 3)

        step("filter")
        t0 = time.perf_counter()
        raw, log = filter_and_resample(raw, pre)
        if eog is not None:
            eog, _ = filter_and_resample(eog, pre)     # same filters and rate, so it stays sample-aligned
        qc.steps.append(log.to_dict())
        qc.sfreq_out = log.details["sfreq_out"]
        qc.psd_before = _mean_psd(raw)
        qc.timing_s["filter"] = round(time.perf_counter() - t0, 3)

        step("artifacts")
        t0 = time.perf_counter()
        report = detect_bad_channels(raw, pre.bad_channels, montage)
        raw, log = interpolate_bad_channels(raw, report, pre.bad_channels)
        qc.steps.append(log.to_dict())
        qc.channels_interpolated = {c: report.bads[c] for c in log.details["interpolated"]}
        qc.timing_s["bad_channels"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        raw, log = rereference(raw, pre.reference)
        qc.steps.append(log.to_dict())
        qc.reference = log.details["applied"]
        qc.timing_s["reference"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        raw, log, dec = run_ica(raw, pre.ica, seed=seed, n_interpolated=len(qc.channels_interpolated),
                                average_reference=(pre.reference.lower() == "average"), eog=eog)
        qc.steps.append(log.to_dict())
        if dec is not None:
            qc.ica_n_components, qc.ica_removed = dec.n_components, dec.removed
            qc.ica_iclabel_available, qc.ica_eog_source = dec.iclabel_available, dec.eog_source
            qc.ica_decisions = dec.to_dict()["decisions"]
        else:
            qc.ica_n_components, qc.ica_iclabel_available = 0, False
        qc.psd_after = _mean_psd(raw)
        qc.timing_s["ica"] = round(time.perf_counter() - t0, 3)

        step("epochs")
        t0 = time.perf_counter()
        try:
            epochs, log = make_epochs(raw, pre.epoch, pre.min_clean_epochs_per_subject)
        except PreprocessingError as exc:
            step_log = getattr(exc, "step_log", None)
            if step_log is not None:  # keep the evidence of what was counted and dropped
                qc.steps.append(step_log.to_dict())
                qc.epochs_total, qc.epochs_kept = step_log.details["n_total"], step_log.details["n_kept"]
                qc.epochs_dropped = step_log.details["n_dropped"]
                qc.epoch_drop_reasons = {str(k): v for k, v in step_log.details["dropped"].items()}
            return fail("epoching", str(exc))
        finally:
            qc.timing_s["epoching"] = round(time.perf_counter() - t0, 3)
        qc.steps.append(log.to_dict())
        qc.epochs_total, qc.epochs_kept = log.details["n_total"], log.details["n_kept"]
        qc.epochs_dropped = log.details["n_dropped"]
        qc.epoch_drop_reasons = {str(k): v for k, v in log.details["dropped"].items()}

        if save:
            arr = epochs_to_array_uv(epochs)
            out_path = save_processed(out / f"{stem}.npz", arr, montage=montage, sfreq=float(raw.info["sfreq"]),
                                      epoch_length_s=pre.epoch.length_s, config_hash=cfg.hash, subject_id=sid,
                                      kept_indices=log.details["kept_indices"], reference=qc.reference or "",
                                      preprocess_config_hash=qc.preprocess_config_hash, synthetic=synthetic,
                                      bads=list(raw.info["bads"]))
            qc.output_path = str(out_path)
            _write_qc(out, qc)
        logger.info("%s ok: %d/%d epochs kept, %d interpolated, %d ICA comps removed, %.1f s", sid,
                    qc.epochs_kept, qc.epochs_total, len(qc.channels_interpolated), len(qc.ica_removed),
                    sum(qc.timing_s.values()))
        return qc
    except _StepStop as stop:
        raise stop.args[0] from None
    except LoadError as exc:
        return fail("load", str(exc))
    except PreprocessingError as exc:
        return fail("preprocess", str(exc))
    except Exception as exc:  # noqa: BLE001 - one odd recording must not abort the cohort; log the traceback
        logger.exception("unexpected error while preprocessing %s", sid)
        return fail("preprocess", f"unexpected {type(exc).__name__}: {exc}")


def _write_qc(out: Path, qc: QCRecord) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{qc.subject_id}_{qc.session}" if qc.session else qc.subject_id
    path = out / f"{stem}_qc.json"
    path.write_text(json.dumps(qc.to_dict(), indent=1, default=str), encoding="utf-8")
    return path


# ---- cohort level -----------------------------------------------------------------------------------
def _cached_qc(out: Path, sid: str, session: str, source: Path, config_hash: str) -> QCRecord | None:
    """The QC record of an earlier run of the SAME recording with the SAME preprocessing configuration, if any."""
    stem = f"{sid}_{session}" if session else sid
    p = out / f"{stem}_qc.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if d.get("preprocess_config_hash") != config_hash or Path(d.get("path", "")).resolve() != source.resolve():
        return None
    if d.get("status") == "ok" and not (d.get("output_path") and Path(d["output_path"]).exists()):
        return None
    known = set(QCRecord.__dataclass_fields__)
    return QCRecord(**{k: v for k, v in d.items() if k in known})


def preprocess_cohort(subjects_csv: str | Path, raw_dir: str | Path, cfg: ProjectConfig, montage: Montage,
                      out_dir: str | Path, *, limit: int | None = None, resume: bool = False) -> pd.DataFrame:
    """``resume``: reuse the QC record and output of a recording already processed with this exact preprocessing
    configuration (same source path, same preprocess hash), so an interrupted or repeated run continues."""
    """Preprocess every valid subject in ``subjects.csv``; write ``qc_summary.csv`` and ``qc_summary.json``."""
    try:
        subjects = pd.read_csv(subjects_csv, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise PreprocessingError(f"{subjects_csv} is empty: no recording passed validation (see rejected.csv)") from exc
    subjects = subjects[subjects["status"] == "valid"] if "status" in subjects else subjects
    if subjects.empty:
        raise PreprocessingError(f"{subjects_csv} has no valid subjects (see rejected.csv)")
    key = subjects["subject_id"].astype(str) + ("/" + subjects["session"].astype(str) if "session" in subjects else "")
    if key.duplicated().any():
        dups = sorted(set(key[key.duplicated()]))
        raise PreprocessingError(f"subjects.csv has repeated subject(/session) ids {dups}: outputs would overwrite "
                                 "each other and subject-level splits would leak")
    if limit:
        # round-robin across groups so a small dev run still contains every class
        if "group" in subjects:
            subjects = subjects.assign(_rank=subjects.groupby("group").cumcount()).sort_values(["_rank", "group"])
            subjects = subjects.head(limit).drop(columns="_rank")
        else:
            subjects = subjects.head(limit)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, t_start = [], time.perf_counter()
    phash = cfg.preprocess_hash_for(montage)
    n_reused = 0
    for _, r in subjects.iterrows():
        synthetic = str(r.get("synthetic", "")).lower() in ("true", "1")
        session = str(r.get("session", "") or "")
        source = Path(raw_dir) / r["path"]
        qc = _cached_qc(out, str(r["subject_id"]), session, source, phash) if resume else None
        if qc is not None:
            n_reused += 1
        else:
            qc = preprocess_recording(source, cfg, montage, out_dir=out, subject_id=str(r["subject_id"]),
                                      synthetic=synthetic, session=session)
        row = qc.summary_row()
        row["group"] = r.get("group", "")
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "qc_summary.csv", index=False)
    ok = summary[summary["status"] == "ok"]
    totals = {
        "n_subjects": int(len(summary)), "n_ok": int(len(ok)), "n_rejected": int((summary["status"] != "ok").sum()),
        "rejected": summary.loc[summary["status"] != "ok", ["subject_id", "reject_stage", "reject_reason"]].to_dict("records"),
        "epochs_kept_total": int(ok["epochs_kept"].sum()) if len(ok) else 0,
        "epochs_kept_mean": float(ok["epochs_kept"].mean()) if len(ok) else 0.0,
        "epochs_dropped_mean": float(ok["epochs_dropped"].mean()) if len(ok) else 0.0,
        "subjects_with_interpolation": int((ok["n_interpolated"] > 0).sum()) if len(ok) else 0,
        "ica_removed_mean": float(ok["ica_n_removed"].mean()) if len(ok) else 0.0,
        "iclabel_available": bool(ok["ica_iclabel_available"].all()) if len(ok) else None,
        "total_time_s": round(time.perf_counter() - t_start, 1), "montage": montage.name,
        "channel_hash": montage.channel_hash, "config_hash": cfg.hash,
        "preprocess_config_hash": cfg.preprocess_hash_for(montage),
        "synthetic": bool(summary["synthetic"].all()) if len(summary) else None, "reused_from_earlier_run": n_reused,
    }
    (out / "qc_summary.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
    logger.info("cohort preprocessing: %d ok, %d rejected, %.1f s total", totals["n_ok"], totals["n_rejected"],
                totals["total_time_s"])
    return summary
