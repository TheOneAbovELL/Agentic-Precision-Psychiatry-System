"""The study behind the served model: where its results bundle, data set and comparison features are (D-044).

Used by the report, the evidence endpoint and the validation endpoint so that all three read the same artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qeeg_pipeline.evidence import Reference, build_observations, load_reference, validation_summary
from qeeg_pipeline.paths import REPO_ROOT


class Study:
    def __init__(self, state: Any, cfg: Any) -> None:
        self.cfg = cfg
        self.bundle_dir: Path | None = None
        candidates = []
        if getattr(cfg.api, "results_dir", None):
            candidates.append(Path(cfg.resolve(cfg.api.results_dir)))
        if getattr(state, "checkpoint", None):
            candidates.append(Path(state.checkpoint).parent)
        self.bundle_dir = next((c for c in candidates if (c / "bundle.json").is_file()), None)
        self.cohort = ""
        if self.bundle_dir is not None:
            self.cohort = str(json.loads((self.bundle_dir / "bundle.json").read_text(encoding="utf-8")).get("cohort", ""))
        self.processed_dir = cfg.resolve(cfg.data.processed_dir) / self.cohort if self.cohort else None
        self.dataset_dir = REPO_ROOT / "data" / "datasets" / self.cohort.removeprefix("ds_") if self.cohort else None

    def reference(self) -> Reference | None:
        if self.bundle_dir is None or self.processed_dir is None:
            return None
        return load_reference(str(self.processed_dir / "features"), str(self.bundle_dir / "splits.json"))

    def observe(self, pred: dict[str, Any]) -> dict[str, Any] | None:
        if not pred.get("subject_features"):
            return None
        ica = self.cfg.preprocess.ica
        return build_observations(pred, self.reference(), bands_hz=dict(self.cfg.features.bands_hz),
                                  ica_cap=ica.max_components_removed)

    def validation(self) -> dict[str, Any]:
        return validation_summary(self.bundle_dir, self.processed_dir)


def processing_rows(cfg: Any) -> list[tuple[str, str]]:
    """The processing settings of the served configuration as readable rows."""
    p, ica, ep, f = cfg.preprocess, cfg.preprocess.ica, cfg.preprocess.epoch, cfg.features
    rows = [("Band-pass filter", f"{p.bandpass_hz[0]:g}-{p.bandpass_hz[1]:g} Hz, zero-phase FIR"),
            ("Mains notch", f"{p.notch_hz:g} Hz{' and harmonics' if p.notch_harmonics else ''}" if p.notch_hz else "none"),
            ("Resampling", f"{p.target_fs:g} Hz" if p.target_fs else "input rate"),
            ("Artefact removal (ICA)", f"{ica.method}; at most {ica.max_components_removed} components removed"
             if ica.enabled else "disabled"),
            ("Epochs", f"{ep.length_s:g} s; rejected above {ep.reject_peak_to_peak_uv:g} uV peak to peak"
             if ep.reject_peak_to_peak_uv else f"{ep.length_s:g} s"),
            ("Frequency bands", ", ".join(f"{n} {lo:g}-{hi:g} Hz" for n, (lo, hi) in f.bands_hz.items()))]
    if ep.max_kept:
        rows.append(("Epoch limit", f"first {ep.max_kept} clean epochs"))
    return rows
