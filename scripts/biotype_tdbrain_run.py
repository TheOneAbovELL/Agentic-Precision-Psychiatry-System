"""TDBRAIN from the unpacked folder to reliability (gate G1) and, with a participants file, biotype assignment. Resumable.

    python scripts/biotype_tdbrain_run.py --data C:/qeeg_data/tdbrain --out C:/qeeg_data/results

Each resting recording (first session, eyes closed and eyes open) is cleaned once and scored with both candidate measures.
The protocol's rule then picks the measure from eyes-open/closed agreement, before any group is compared. Without a
participants file the run stops after reliability: with no healthy controls there is no reference and so no biotype.
Outputs name participants by their dataset id, so keep the output folder outside the repository and outside cloud sync.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from qeeg_pipeline.circuits.cohort import analyse_scores, render_report
from qeeg_pipeline.circuits.pipeline import scores_from_epochs
from qeeg_pipeline.circuits.protocol import load_protocol
from qeeg_pipeline.circuits.readers import harmonise_tdbrain_participants
from qeeg_pipeline.circuits.validation import g1_reliability
from qeeg_pipeline.config import load_config
from qeeg_pipeline.cortical import get_operator
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.pipeline import load_processed, preprocess_recording

PROFILE = "biotype_tdbrain"


def find_recordings(root: Path) -> list[tuple[str, str, Path]]:
    """(subject id, 'EC' or 'EO', file) for the first session of every subject."""
    first: dict[tuple[str, str], Path] = {}
    for path in sorted(root.rglob("*_eeg.bdf"), key=lambda p: p.name):
        m = re.match(r"(sub-\w+?)_ses-(\d+)_task-rest(EC|EO)_eeg", path.name)
        if m:
            first.setdefault((m[1], m[3]), path)          # names sort by session, so the first one wins
    return [(sid, cond, path) for (sid, cond), path in sorted(first.items())]


def _flat(res: Any) -> dict[str, float]:
    return {f"{c}|{b}": float(res.circuit_raw.loc[c, b]) for c in res.circuit_raw.index for b in res.circuit_raw.columns}


def score_one(job: tuple[str, str, str, str]) -> dict[str, Any]:
    """Clean one recording and score it (whole and by halves). Cached as one JSON; a rejection is recorded with its reason."""
    sid, cond, path, out = job
    protocol = load_protocol()
    cache = Path(out) / "scores" / f"{sid}_{cond}.json"
    if cache.exists():
        old = json.loads(cache.read_text(encoding="utf-8"))
        if old.get("protocol_sha") == protocol.sha:
            return old
    rec: dict[str, Any] = {"subject": sid, "condition": cond, "protocol_sha": protocol.sha}
    try:
        cfg = load_config(profile=PROFILE)
        montage = load_montage(cfg.data.montage)
        with tempfile.TemporaryDirectory(prefix="tdb_") as work:
            qc = preprocess_recording(path, cfg, montage, out_dir=Path(work), subject_id=f"{sid}-{cond}")
            if qc.status != "ok" or qc.output_path is None:
                raise ValueError(f"rejected at {qc.reject_stage}: {qc.reject_reason}")
            epochs, meta = load_processed(qc.output_path)
        op = get_operator(montage, cfg.features.cortical)
        half = len(epochs) // 2
        parts = {"all": epochs, "first": epochs[:half], "second": epochs[half:]}
        for measure in protocol.resting_measures["candidates"]:
            rec[measure] = {name: _flat(scores_from_epochs(x, float(meta["sfreq"]), op, protocol, subject_id=sid, measure=measure))
                            for name, x in parts.items()}
        rec["n_epochs"] = int(len(epochs))
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop a run of thousands; the reason is kept
        rec["failed"] = f"{type(exc).__name__}: {exc}"
        logging.warning("%s %s: %s", sid, cond, rec["failed"])
        return rec                                        # not cached, so a fixed reader retries it
    cache.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def _table(records: list[dict[str, Any]], measure: str, cond: str, part: str) -> pd.DataFrame:
    return pd.DataFrame.from_dict(
        {r["subject"]: r[measure][part] for r in records if r["condition"] == cond and measure in r}, orient="index")


def reliability(records: list[dict[str, Any]], protocol: Any) -> pd.DataFrame:
    rows = []
    for measure in protocol.resting_measures["candidates"]:
        pairs = {"eyes open vs closed": (("EC", "all"), ("EO", "all")), "split half": (("EC", "first"), ("EC", "second"))}
        for kind, (a, b) in pairs.items():
            ta, tb = _table(records, measure, *a), _table(records, measure, *b)
            for circuit in protocol.resting_circuits:
                cols = [c for c in ta.columns if c.startswith(f"{circuit}|")]
                if cols and not tb.empty:
                    gate = g1_reliability(ta[cols].mean(axis=1), tb[cols].mean(axis=1), name=circuit)
                    rows.append({"measure": measure, "comparison": kind, "circuit": circuit, "icc": gate.value,
                                 "passed": gate.passed, "note": gate.detail})
    return pd.DataFrame(rows)


def choose_measure(rel: pd.DataFrame, protocol: Any) -> str:
    """The protocol's selection rule: higher mean eyes-open/closed ICC; a difference below 0.05 keeps the default."""
    default = protocol.resting_measures["default"]
    mean = rel[rel.comparison == "eyes open vs closed"].groupby("measure")["icc"].mean().dropna()    # no ICC below 10 people
    if mean.empty or default not in mean:
        return default
    best = str(mean.idxmax())
    return best if mean[best] - mean[default] >= 0.05 else default


def read_participants(root: Path) -> pd.DataFrame | None:
    found = sorted(p for p in root.rglob("*articipants*") if p.suffix.lower() in (".tsv", ".csv", ".xlsx"))
    if not found:
        return None
    p = found[0]
    raw = pd.read_excel(p, dtype=str) if p.suffix.lower() == ".xlsx" else pd.read_csv(p, sep="\t" if p.suffix == ".tsv" else ",", dtype=str)
    table, report = harmonise_tdbrain_participants(raw)
    if "indication" in report["columns_missing"]:
        raise ValueError(f"{p.name} has no diagnosis column: {report}")
    table["key"] = table["participant_id"].astype(str).str.extract(r"(\d+)", expand=False)
    return table.drop_duplicates("key").set_index("key")


def analyse(records: list[dict[str, Any]], measure: str, people: pd.DataFrame, protocol: Any, out: Path) -> None:
    table = _table(records, measure, "EC", "all")
    keys = table.index.str.extract(r"(\d+)", expand=False)
    # only people with a recorded indication: blinded or unlabelled people are neither controls nor patients
    known = keys.isin(people.index[people["indication"].fillna("").str.strip().ne("")])
    table, keys = table[known], keys[known]
    meta = pd.DataFrame({"site": "tdbrain", "is_control": people.loc[keys, "is_control"].to_numpy()}, index=table.index)
    result = analyse_scores(table, meta, protocol)
    result["circuit_z"].to_csv(out / "circuit_z.csv")
    result["assignments"].to_csv(out / "assignments.csv")
    (out / "report.md").write_text(render_report(result, title="TDBRAIN circuit scores"), encoding="utf-8")
    print(f"{len(table)} people analysed, {int(meta.is_control.sum())} healthy controls; report: {out / 'report.md'}")


def run(data: Path, out: Path, workers: int, limit: int = 0) -> int:
    recs = find_recordings(data)
    if limit:
        keep = sorted({s for s, _, _ in recs})[:limit]
        recs = [r for r in recs if r[0] in keep]
    if not recs:
        print(f"no TDBRAIN resting .bdf files under {data}")
        return 2
    (out / "scores").mkdir(parents=True, exist_ok=True)
    jobs = [(sid, cond, str(path), str(out)) for sid, cond, path in recs]
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, fut in enumerate(as_completed([pool.submit(score_one, j) for j in jobs]), 1):
            records.append(fut.result())
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} recordings, {sum('failed' in r for r in records)} failed", flush=True)
    return finish(records, data, out)


def finish(records: list[dict[str, Any]], data: Path, out: Path) -> int:
    protocol = load_protocol()
    records = sorted(records, key=lambda r: (r["subject"], r["condition"]))
    failed = [{k: r[k] for k in ("subject", "condition", "failed")} for r in records if "failed" in r]
    pd.DataFrame(failed, columns=["subject", "condition", "failed"]).to_csv(out / "failures.csv", index=False)
    rel = reliability(records, protocol)
    if rel.empty:
        print(f"nothing could be scored; see {out / 'failures.csv'}")
        return 2
    rel.to_csv(out / "reliability.csv", index=False)
    measure = choose_measure(rel, protocol)
    print(rel[rel.measure == measure].to_string(index=False))
    print(f"measure chosen by the protocol rule: {measure}")
    people = read_participants(data)
    if people is None:
        print("no participants file found: stopped after reliability. Put it in the data folder and run the same command again.")
        return 0
    analyse(records, measure, people, protocol, out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="only the first N subjects (a trial run)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    return run(args.data, args.out, args.workers, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
