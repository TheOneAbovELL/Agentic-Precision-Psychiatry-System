"""Whole-dataset runs: recordings -> circuit scores (resumable) -> harmonisation -> z-scores -> assignment -> descriptive gates.

``score_recordings`` is the slow part (cleaning each file); it writes one small JSON per recording and skips recordings that are
already scored with the same protocol hash and measure, so an interrupted run resumes. A recording rejected by preprocessing is
listed in ``failures.csv`` with its reason; it is never dropped silently.

``analyse_scores`` is fast and pure: it takes the score table plus a metadata table (``site``, ``is_control``) and returns every
table the report needs. It does not look at diagnoses except to define controls and the descriptive effect sizes (gate G2).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qeeg_pipeline.circuits.assign import assign_cohort, prevalence
from qeeg_pipeline.circuits.harmonize import HarmonizeError, combat, site_variance_fraction, z_by_site
from qeeg_pipeline.circuits.pipeline import CircuitPipelineError, composite_circuit_scores, recording_scores
from qeeg_pipeline.circuits.protocol import Protocol
from qeeg_pipeline.circuits.validation import g2_descriptive
from qeeg_pipeline.config import ProjectConfig
from qeeg_pipeline.montage import Montage

logger = logging.getLogger(__name__)


def _score_path(out_dir: Path, subject_id: str) -> Path:
    return out_dir / "scores" / f"{subject_id}.json"


def score_recordings(
    files: Sequence[Path],
    ids: Sequence[str],
    cfg: ProjectConfig,
    montage: Montage,
    protocol: Protocol,
    out_dir: str | Path,
    *,
    measure: str | None = None,
    synthetic: bool = False,
    session: str = "",
) -> pd.DataFrame:
    """Score every recording, resuming from earlier runs. Returns the table (recording x ``circuit|band``)."""
    out = Path(out_dir)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    measure = measure or protocol.resting_measures["default"]
    rows: dict[str, dict[str, float]] = {}
    failures: list[dict[str, str]] = []
    for path, sid in zip(files, ids, strict=True):
        cache = _score_path(out, sid)
        if cache.exists():
            old = json.loads(cache.read_text(encoding="utf-8"))
            if old.get("protocol_sha") == protocol.sha and old.get("measure") == measure:
                rows[sid] = old["circuit_band"]
                continue
        try:
            res = recording_scores(
                path, cfg, montage, protocol, subject_id=sid, measure=measure, work_dir=out / "clean", synthetic=synthetic, session=session
            )
        except CircuitPipelineError as exc:
            failures.append({"subject": sid, "file": str(path), "reason": str(exc)})
            logger.warning("%s", exc)
            continue
        flat = {f"{c}|{b}": float(res.circuit_raw.loc[c, b]) for c in res.circuit_raw.index for b in res.circuit_raw.columns}
        cache.write_text(
            json.dumps(
                {"protocol_sha": protocol.sha, "measure": measure, "circuit_band": flat, "fm_theta": res.fm_theta, **res.provenance}
            ),
            encoding="utf-8",
        )
        rows[sid] = flat
    if failures:
        pd.DataFrame(failures).to_csv(out / "failures.csv", index=False)
    return pd.DataFrame.from_dict(rows, orient="index")


def analyse_scores(
    table: pd.DataFrame,
    meta: pd.DataFrame,
    protocol: Protocol,
    *,
    mode: str = "primary",
    protect_group: bool = True,
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Harmonise, standardise, assign. ``meta`` is indexed like ``table`` with columns ``site`` and ``is_control``."""
    missing = table.index.difference(meta.index)
    if len(missing):
        raise ValueError(f"{len(missing)} recordings have no metadata row, e.g. {list(missing[:3])}")
    meta = meta.loc[table.index]
    if table.isna().any().any():
        bad = table.index[table.isna().any(axis=1)]
        raise ValueError(f"missing circuit scores for {len(bad)} recordings, e.g. {list(bad[:3])}; resolve before analysis")
    site = meta["site"].astype(str)
    is_control = meta["is_control"].astype(bool)
    before = float(site_variance_fraction(table.to_numpy(), site).mean())
    harmonised = table
    note = "single site: no harmonisation needed"
    if site.nunique() > 1:
        try:
            cov = is_control.astype(float).to_numpy()[:, None] if protect_group else None
            adj, _ = combat(table.to_numpy(), site, covariates=cov)
            harmonised = pd.DataFrame(adj, index=table.index, columns=table.columns)
            note = "ComBat applied" + (" with the control/patient indicator protected" if protect_group else "")
        except HarmonizeError as exc:
            note = f"ComBat not applied: {exc}"
    after = float(site_variance_fraction(harmonised.to_numpy(), site).mean())
    z, norms = z_by_site(harmonised, site, is_control, min_controls=protocol.min_controls_per_reference)
    circuits = composite_circuit_scores(z, protocol)
    assignments = assign_cohort(circuits, protocol, mode, is_control=is_control)
    out: dict[str, Any] = {
        "circuit_z": circuits,
        "assignments": assignments,
        "prevalence": prevalence(assignments),
        "norms": norms,
        "site_variance_fraction": {"before": before, "after": after},
        "harmonisation": note,
        "mode": mode,
        "protocol_sha": protocol.sha,
    }
    if (~is_control).sum() >= 5 and is_control.sum() >= 5:
        out["g2_descriptive"] = g2_descriptive(circuits, ~is_control, n_boot=n_boot, seed=seed)
    return out


def markdown_table(df: pd.DataFrame, *, index: bool = True) -> str:
    """A pipe table without the optional ``tabulate`` dependency."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in d.iterrows():
        rows.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.tolist()) + " |")
    return "\n".join(rows)


def render_report(result: dict[str, Any], title: str = "Circuit scores and biotype assignment") -> str:
    """A plain markdown summary of an ``analyse_scores`` result."""
    lines = [
        f"# {title}",
        "",
        f"Protocol hash `{result['protocol_sha']}`, mode `{result['mode']}`.",
        f"Harmonisation: {result['harmonisation']}. Share of score variance explained by site: "
        f"{result['site_variance_fraction']['before']:.3f} before, {result['site_variance_fraction']['after']:.3f} after.",
        "",
        "## Reference used for each site",
        "",
        markdown_table(result["norms"], index=False),
        "",
        "A site marked `within_site_all_participants` has no healthy-control reference: its z-scores are positions among its own people.",
        "",
        "## Assignments (hard labels; most people are unresolved when only a few circuits are measured)",
        "",
        markdown_table(result["prevalence"].round(3)),
    ]
    if "g2_descriptive" in result:
        lines += [
            "",
            "## Patients versus controls, per circuit (descriptive, not a gate)",
            "",
            markdown_table(result["g2_descriptive"].round(3)),
        ]
    return "\n".join(lines) + "\n"


def meta_from_columns(ids: Sequence[str], sites: Sequence[str], is_control: Sequence[bool]) -> pd.DataFrame:
    return pd.DataFrame({"site": list(sites), "is_control": np.asarray(is_control, bool)}, index=list(ids))


def run_manifest(
    manifest: str | Path, profile: str, out_dir: str | Path, *, measure: str | None = None, mode: str = "primary", synthetic: bool = False
) -> dict[str, Any]:
    """Run a whole dataset from a CSV manifest with columns ``subject, file, site, is_control`` (one row per recording).

    Writes ``scores.csv`` (the raw score table), ``circuit_z.csv``, ``assignments.csv``, ``failures.csv`` (if any) and ``report.md``
    into ``out_dir`` and returns the ``analyse_scores`` result."""
    from qeeg_pipeline.circuits.protocol import load_protocol
    from qeeg_pipeline.config import load_config
    from qeeg_pipeline.montage import load_montage

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest)
    need = {"subject", "file", "site", "is_control"}
    if not need <= set(df.columns):
        raise ValueError(f"the manifest needs the columns {sorted(need)}; found {list(df.columns)}")
    cfg = load_config(profile=profile)
    montage = load_montage(cfg.data.montage)
    protocol = load_protocol()
    table = score_recordings(
        [Path(f) for f in df["file"]], [str(s) for s in df["subject"]], cfg, montage, protocol, out, measure=measure, synthetic=synthetic
    )
    meta = df.assign(subject=df["subject"].astype(str)).set_index("subject")[["site", "is_control"]]
    result = analyse_scores(table, meta.loc[table.index], protocol, mode=mode)
    table.to_csv(out / "scores.csv")
    result["circuit_z"].to_csv(out / "circuit_z.csv")
    result["assignments"].to_csv(out / "assignments.csv")
    (out / "report.md").write_text(render_report(result, title=f"Circuit scores: {profile}"), encoding="utf-8")
    return result
