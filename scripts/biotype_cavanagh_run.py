"""Cavanagh ds003478 (second dataset): eyes-closed and eyes-open minutes of the first rest run -> scores -> biotypes. Resumable.

    python scripts/biotype_cavanagh_run.py --data C:/qeeg_data/ds003478 --out C:/qeeg_data/results/cavanagh

Controls are BDI below 7, patients BDI 13 or more (the study's own recruitment groups); others are left out. The
participants are students selected on a questionnaire, not diagnosed patients. Rules come from the locked protocol.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import mne
import pandas as pd

from biotype_tdbrain_run import _table, choose_measure, reliability, score_one
from qeeg_pipeline.circuits.cohort import analyse_scores, render_report
from qeeg_pipeline.circuits.protocol import load_protocol
from qeeg_pipeline.circuits.validation import g5_clinical
from qeeg_pipeline.montage import load_montage

CODES = {"EC": {1, 3, 5, 11, 13, 15}, "EO": {2, 4, 6, 12, 14, 16}}
EOG = ("HEOG", "VEOG")


def spans(events: pd.DataFrame, codes: set[int], max_gap: float = 3.0) -> list[tuple[float, float]]:
    """Time spans covered by one condition's repeated triggers (every 0.5 to 2 s during each minute)."""
    onsets = sorted(events.loc[pd.to_numeric(events["value"], errors="coerce").isin(codes), "onset"].astype(float))
    out: list[list[float]] = []
    for t in onsets:
        if out and t - out[-1][1] <= max_gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b) for a, b in out if b - a >= 10]


def cut(set_file: Path, out_dir: Path) -> dict[str, Path]:
    """One FIF file per condition from a rest run, with the canonical channel names."""
    sid = set_file.name.split("_")[0]
    targets = {c: out_dir / f"{sid}_{c}_raw.fif" for c in CODES}
    if all(p.exists() for p in targets.values()):
        return targets
    events = pd.read_csv(set_file.with_name(set_file.name.replace("_eeg.set", "_events.tsv")), sep="\t")
    raw = mne.io.read_raw_eeglab(set_file, preload=True, verbose="ERROR")
    canon = {n.upper(): n for n in load_montage("cavanagh_60ch").channels}
    raw.rename_channels({c: canon.get(c.upper(), c.upper()) for c in raw.ch_names})
    raw.set_channel_types({c: "eog" for c in EOG if c in raw.ch_names}, verbose="ERROR")
    made = {}
    for cond, codes in CODES.items():
        parts = [raw.copy().crop(a, min(b + 0.5, raw.times[-1])) for a, b in spans(events, codes)]
        if parts:
            mne.concatenate_raws(parts, verbose="ERROR").save(targets[cond], overwrite=True, verbose="ERROR")
            made[cond] = targets[cond]
    return made


def prepare_and_score(job: tuple[str, str]) -> list[dict[str, Any]]:
    import biotype_tdbrain_run as tdb

    tdb.PROFILE = "biotype_cavanagh"
    set_file, out = Path(job[0]), Path(job[1])
    sid = set_file.name.split("_")[0]
    try:
        files = cut(set_file, out / "cut")
    except Exception as exc:  # noqa: BLE001 - one unreadable file must not stop the run; the reason is kept
        return [{"subject": sid, "condition": "EC", "failed": f"{type(exc).__name__}: {exc}"}]
    return [score_one((sid, cond, str(path), str(out))) for cond, path in files.items()]


def participants(data: Path) -> pd.DataFrame:
    p = pd.read_csv(data / "participants.tsv", sep="\t").set_index("participant_id")
    p["BDI"] = pd.to_numeric(p["BDI"], errors="coerce")
    p["STAI"] = pd.to_numeric(p["STAI"], errors="coerce")
    return p[(p.BDI < 7) | (p.BDI >= 13)]


def analyse(records: list[dict[str, Any]], measure: str, people: pd.DataFrame, out: Path) -> None:
    table = _table(records, measure, "EC", "all")
    table = table[table.index.isin(people.index)]
    meta = pd.DataFrame({"site": "cavanagh", "is_control": people.loc[table.index, "BDI"] < 7}, index=table.index)
    result = analyse_scores(table, meta, load_protocol())
    result["circuit_z"].to_csv(out / "circuit_z.csv")
    result["assignments"].to_csv(out / "assignments.csv")
    g5 = g5_clinical(result["assignments"]["biotype"], people.loc[table.index, ["BDI", "STAI"]])
    g5.to_csv(out / "symptoms.csv", index=False)
    (out / "report.md").write_text(render_report(result, title="Cavanagh ds003478 circuit scores"), encoding="utf-8")
    print(f"{len(table)} people analysed, {int(meta.is_control.sum())} controls; report: {out / 'report.md'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--measure", choices=("wpli", "aec_orth"), help="the measure chosen on TDBRAIN; default: this dataset's rule")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    files = sorted(args.data.glob("sub-*/eeg/*run-01_eeg.set"))
    if not files:
        print(f"no rest recordings under {args.data}")
        return 2
    for sub in ("cut", "scores"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [r for rs in pool.map(prepare_and_score, [(str(f), str(args.out)) for f in files]) for r in rs]
    pd.DataFrame([r for r in records if "failed" in r], columns=["subject", "condition", "failed"]).to_csv(
        args.out / "failures.csv", index=False)
    protocol = load_protocol()
    rel = reliability(records, protocol)
    rel.to_csv(args.out / "reliability.csv", index=False)
    measure = args.measure or choose_measure(rel, protocol)
    print(rel[rel.measure == measure].to_string(index=False))
    analyse(records, measure, participants(args.data), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
