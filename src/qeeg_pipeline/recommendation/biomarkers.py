"""WU-26: deterministic biomarker comparison - the agent's "supporting qEEG findings" without any LLM.

For each characteristic biomarker of a profile, resolve it against the subject's flat feature vector and
the feature node set (region/lobe mean of a per-node feature, a homologous-pair asymmetry, a single node or a
bilateral cortical region, or a global connectivity summary), look up the training-cohort reference (mean, sd, n stored at training
time), and report value, z-score and whether the direction matches. Anything that cannot be resolved
on this montage or feature set is reported as ``not_evaluable`` with the reason, never dropped.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qeeg_pipeline.montage import Montage
from qeeg_pipeline.recommendation.knowledge_base import Biomarker, KnowledgeBase, SubtypeProfile

logger = logging.getLogger(__name__)

REFERENCE_STATS_VERSION = 2   # v2: named reference group (D-020)


class ReferenceError(ValueError):
    pass


def resolve_biomarker(bm: Biomarker, flat: Mapping[str, float], montage: Montage) -> tuple[str, float | None, str]:
    """Return ``(resolved_name, value, reason)``; value None means not evaluable (reason says why).

    ``region_or_pair`` may list alternatives separated by ``|`` (e.g. a cortical region and the electrode above it,
    ``caudalanteriorcingulate|Fz``); the first one that resolves on this node set is used, so one knowledge base
    serves cortical (D-033) and electrode nodes. ``montage`` is the FEATURE node set (``cortical.node_space``)."""
    reasons = []
    for target in bm.region_or_pair.split("|"):
        name, value, reason = _resolve_one(bm, target.strip(), flat, montage)
        if value is not None:
            return name, value, ""
        reasons.append(reason)
    first = bm.region_or_pair.split("|")[0].strip()
    return _resolve_one(bm, first, flat, montage)[0], None, " / ".join(reasons)


def _resolve_one(bm: Biomarker, target: str, flat: Mapping[str, float], montage: Montage) -> tuple[str, float | None, str]:
    feature = bm.feature
    # 1) global connectivity summary or any feature that already exists as a flat column
    if feature.startswith("conn_global"):
        name = f"{feature}_{bm.band}" if bm.band and not feature.endswith(bm.band) else feature
        return (name, float(flat[name]), "") if name in flat else (name, None, f"feature '{name}' not in the feature set")
    # 2) homologous pair asymmetry: feature "asym_<band>" + pair "L_R"
    if feature.startswith("asym_"):
        if "_" not in target:
            return (feature, None, f"asymmetry needs a LEFT_RIGHT pair, got '{target}'")
        name = f"{feature}_{target}"
        if name in flat:
            return name, float(flat[name]), ""
        left, right = target.split("_", 1)
        if left not in montage.channels or right not in montage.channels:
            return name, None, f"pair {target} is not in montage '{montage.name}'"
        return name, None, f"asymmetry '{name}' was not computed (pair not in the montage's homologous_pairs)"
    # 3) per-channel feature over a region, a channel, or all channels
    if target == "global":
        chans = list(montage.channels)
    elif target in montage.regions:
        chans = list(montage.regions[target])
    elif target in montage.channels:
        chans = [target]
    elif any(f"{target}-{h}" in montage.channels for h in ("lh", "rh")):          # bilateral cortical region
        chans = [f"{target}-{h}" for h in ("lh", "rh") if f"{target}-{h}" in montage.channels]
    else:
        return (f"{target}:{feature}", None, f"'{target}' is neither a region, a channel nor a pair of montage '{montage.name}'")
    cols = [f"{c}__{feature}" for c in chans]
    present = [c for c in cols if c in flat]
    if not present:
        return (f"{target}:{feature}", None, f"feature '{feature}' is not in the feature set")
    if len(present) < len(cols):
        logger.warning("biomarker %s@%s: %d/%d channels available", feature, target, len(present), len(cols))
    return f"{target}:{feature}", float(np.mean([flat[c] for c in present])), ""


@dataclass
class ReferenceStats:
    """Per resolved-biomarker mean/sd/n from TRAINING subjects, stored at training time.

    ``reference_group`` (D-020): when set, only the training subjects of that class form the reference, so a
    z-score reads "deviation from that group" (the synthetic stand-in for the protocol's healthy-control norm);
    when None, all training subjects form it. The group and its size are printed in every report."""
    stats: dict[str, dict[str, float]] = field(default_factory=dict)
    fitted_on_subjects: list[str] = field(default_factory=list)
    montage: str = ""
    kb_hash: str = ""
    reference_group: str | None = None
    version: int = REFERENCE_STATS_VERSION

    @property
    def description(self) -> str:
        n = len(self.fitted_on_subjects)
        if not self.stats:
            return "no reference statistics fitted"
        if self.reference_group:
            return f"training subjects of class '{self.reference_group}' (n = {n})"
        return f"all training subjects (n = {n})"

    def fit(self, table: pd.DataFrame, train_subjects: Iterable[str], kb: KnowledgeBase, montage: Montage,
            labels: pd.Series | None = None, group: str | None = None) -> ReferenceStats:
        allowed = set(train_subjects)
        if group is not None:
            if labels is None:
                raise ReferenceError("a reference group needs the training labels")
            allowed = {s for s in allowed if str(labels.get(s)) == group}
            if len(allowed) < 2:
                raise ReferenceError(f"reference group '{group}' has {len(allowed)} training subject(s); at least 2 needed")
        rows = table.set_index("subject_id")
        missing = sorted(allowed - set(rows.index))
        if missing:
            raise ReferenceError(f"training subjects without feature rows: {missing[:10]}")
        values: dict[str, list[float]] = {}
        for sid in sorted(allowed):
            flat = rows.loc[sid].to_dict()
            seen: dict[str, float] = {}       # one value per subject and feature, even if several profiles use it
            for p in kb.profiles:
                for bm in p.characteristic_biomarkers:
                    name, v, _ = resolve_biomarker(bm, flat, montage)
                    if v is not None:
                        seen[name] = v
            for name, v in seen.items():
                values.setdefault(name, []).append(v)
        self.stats = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}
                      for k, v in values.items()}
        self.fitted_on_subjects, self.montage, self.kb_hash = sorted(allowed), montage.name, kb.content_hash
        self.reference_group = group
        return self

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> ReferenceStats:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("version") != REFERENCE_STATS_VERSION:
            raise ReferenceError(f"{path}: reference stats version {d.get('version')} != {REFERENCE_STATS_VERSION}")
        return cls(**d)


@dataclass
class BiomarkerFinding:
    feature: str
    region_or_pair: str
    band: str | None
    expected_direction: str
    resolved_name: str
    status: str                       # evaluated | not_evaluable
    value: float | None = None
    reference_mean: float | None = None
    reference_sd: float | None = None
    reference_n: int | None = None
    z: float | None = None
    direction_match: bool | None = None
    meets_threshold: bool | None = None
    reason: str = ""
    note: str = ""
    basis: str = "assumption"          # literature | assumption (from the knowledge-base record)
    source_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolved_target(bm: Biomarker, resolved_name: str) -> str:
    """The alternative of ``region_or_pair`` that ``resolve_biomarker`` used (the first one if none resolved)."""
    options = [t.strip() for t in bm.region_or_pair.split("|")]
    return next((t for t in options if resolved_name in (f"{bm.feature}_{t}", f"{t}:{bm.feature}")), options[0])


def compare_biomarkers(flat: Mapping[str, float], profile: SubtypeProfile, montage: Montage, stats: ReferenceStats,
                       ) -> list[BiomarkerFinding]:
    out: list[BiomarkerFinding] = []
    for bm in profile.characteristic_biomarkers:
        name, value, reason = resolve_biomarker(bm, flat, montage)
        f = BiomarkerFinding(bm.feature, resolved_target(bm, name), bm.band, bm.direction, name, "not_evaluable", note=bm.note,
                             basis=bm.basis, source_note=bm.source_note)
        if value is None:
            f.reason = reason
        elif name not in stats.stats:
            f.value, f.reason = value, f"no training reference for '{name}' (stats fitted on montage {stats.montage})"
        else:
            ref = stats.stats[name]
            sd = ref["std"] if ref["std"] > 1e-12 else None
            f.status, f.value = "evaluated", value
            f.reference_mean, f.reference_sd, f.reference_n = ref["mean"], ref["std"], int(ref["n"])
            if sd is None:
                f.reason = "reference sd is zero; z undefined"
                f.z = None
            else:
                f.z = float((value - ref["mean"]) / sd)
                if bm.direction == "within_norm":            # no substantial deviation from the reference
                    limit = bm.threshold_z if bm.threshold_z is not None else 1.0
                    f.direction_match = f.meets_threshold = abs(f.z) < limit
                else:
                    f.direction_match = (f.z > 0) if bm.direction == "increased" else (f.z < 0)
                    f.meets_threshold = (abs(f.z) >= bm.threshold_z) if bm.threshold_z is not None else None
        out.append(f)
    return out


def findings_summary(findings: list[BiomarkerFinding]) -> dict[str, Any]:
    ev = [f for f in findings if f.status == "evaluated" and f.z is not None]
    return {"n_biomarkers": len(findings), "n_evaluated": len(ev), "n_not_evaluable": len(findings) - len(ev),
            "n_direction_match": sum(1 for f in ev if f.direction_match),
            "mean_abs_z": float(np.mean([abs(f.z) for f in ev if f.z is not None])) if ev else None}
