"""Prepare the ICMR qEEG data set for onboarding: inventory, de-duplication, pseudonymous ids, Stroop measures.

    python scripts/prepare_icmr.py [--source ICMR] [--name icmr]

The source folder is only READ (never written, renamed or moved). Output, all in data/datasets/<name>/ (git-ignored):

* ``participants.csv`` - one row per UNIQUE recording (content hash), id ``ICMR<n>`` from the data set's own numbering,
  ``recording_file`` relative to the source folder, and the Stroop measures of the E-Prime log that sits in the same
  ``qEEG/ICMR<n>/`` folder as that recording (only when the folder's EEG is the same recording, so the pairing is
  certain);
* ``dataset.yaml`` - ``recordings_dir`` pointing at the source folder, ``only_listed: true`` (files not in the sheet,
  i.e. duplicate copies, are never read or listed), ``labels: cluster`` (the data set has no diagnostic labels) and the
  Stroop columns as association measures;
* ``source_inventory.json`` and ``DATASET_AUDIT.md`` - counts, recording parameters, duplicates, conflicts and exclusions.
  File names are reported by their pseudonymous id only: some original file names contain personal names.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import mne
import pandas as pd

from qeeg_pipeline.data.eprime import stroop_summary
from qeeg_pipeline.paths import REPO_ROOT

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

NUM = re.compile(r"(\d+)")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def file_number(p: Path, source: Path) -> int | None:
    """The data set's own number: from the qEEG/ICMR<n> folder, else from the file name (``ICMR116.edf``)."""
    rel = p.relative_to(source).parts
    if len(rel) >= 3 and rel[0] == "qEEG" and re.fullmatch(r"ICMR\d+", rel[1]):
        return int(rel[1][4:])
    m = NUM.search(p.stem)
    return int(m.group(1)) if m and re.match(r"(?i)^icmr\s*\d+", p.stem.replace("_", "")) else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="ICMR")
    ap.add_argument("--name", default="icmr")
    args = ap.parse_args(argv)
    source = (REPO_ROOT / args.source).resolve() if not Path(args.source).is_absolute() else Path(args.source)
    out = REPO_ROOT / "data" / "datasets" / args.name
    out.mkdir(parents=True, exist_ok=True)

    edfs = sorted(p for p in source.rglob("*") if p.suffix.lower() == ".edf" and not p.name.startswith("._"))
    task_edfs = [p for p in edfs if p.relative_to(source).parts[0] == "task"]
    edfs = [p for p in edfs if p not in task_edfs]
    print(f"{len(edfs)} EEG files (+{len(task_edfs)} in task/, excluded: not part of the qEEG set); hashing ...", flush=True)
    by_hash: dict[str, list[Path]] = defaultdict(list)
    meta: dict[Path, dict[str, Any]] = {}
    for p in edfs:
        by_hash[sha256(p)].append(p)
    for files in by_hash.values():
        raw = mne.io.read_raw_edf(files[0], preload=False, verbose="ERROR")
        meta[files[0]] = {"sfreq": raw.info["sfreq"], "n_ch": len(raw.ch_names), "dur_s": raw.n_times / raw.info["sfreq"],
                          "channels": raw.ch_names, "n_annotations": len(raw.annotations),
                          "meas_date": str(raw.info["meas_date"])[:10]}

    rows: list[dict[str, Any]] = []
    issues: list[str] = []
    numbers_used: dict[int, list[str]] = defaultdict(list)
    is_top = lambda p: len(p.relative_to(source).parts) == 1  # noqa: E731
    # identity rule: a number in a TOP-LEVEL file name is authoritative; a qEEG/ICMR<n> folder number counts only when
    # no top-level file carries n (some folders hold another participant's EEG)
    top_owner: dict[int, str] = {}
    for h, files in by_hash.items():
        for p in files:
            if is_top(p) and (n := file_number(p, source)) is not None:
                top_owner.setdefault(n, h)
    for h, files in sorted(by_hash.items(), key=lambda kv: min(file_number(p, source) or 10 ** 6 for p in kv[1])):
        top_nums = sorted({n for p in files if is_top(p) and (n := file_number(p, source)) is not None})
        folder_nums = sorted({n for p in files if not is_top(p) and (n := file_number(p, source)) is not None})
        if len(top_nums) > 1:
            # conservative rule (D-039): the same recording filed under several ICMR numbers with equal standing
            # (top-level file names) has no establishable owner - it is excluded, not assigned to one of them
            issues.append(f"EXCLUDED recording claimed by several participants {', '.join(f'ICMR{n}' for n in top_nums)} "
                          "(identical content, equal evidence): owner cannot be established")
            continue
        nums = top_nums or [n for n in folder_nums if n not in top_owner]
        if not nums:
            why = ("its folder number already belongs to a different top-level recording" if folder_nums
                   else "it has no ICMR number in any file or folder name")
            issues.append(f"a recording ({len(files)} file(s)) excluded: {why} (owner unknown)")
            continue
        chosen = (next((p for p in files if is_top(p) and file_number(p, source) == nums[0]), None)
                  or next(p for p in files if file_number(p, source) == nums[0]))
        pid = f"ICMR{nums[0]}"
        remarks = []
        if len(nums) > 1:
            issues.append(f"{pid}: the same recording (identical bytes) is also filed as {', '.join(f'ICMR{n}' for n in nums[1:])}; "
                          "kept once, Stroop not linked (owner ambiguous)")
            remarks.append(f"identical recording also filed as {', '.join(f'ICMR{n}' for n in nums[1:])}")
        if len(files) > 1:
            remarks.append(f"{len(files)} identical copies in the source; one used")
        numbers_used[nums[0]].append(h)
        m = meta[files[0]]
        row: dict[str, Any] = {"participant_id": pid, "session": "", "recording_file": chosen.relative_to(source).as_posix(),
                               "recording_condition": "", "remarks": "; ".join(remarks)}
        # Stroop: only from the qEEG/ICMR<n> folder whose EEG is THIS recording, and only if the number is unambiguous
        folder = source / "qEEG" / pid
        logs = sorted(q for q in folder.glob("*.txt") if not q.name.startswith("._")) if folder.is_dir() else []
        folder_eeg = [q for q in files if q.parent == folder]
        if logs and folder_eeg and len(nums) == 1:
            s = stroop_summary(logs[0])
            row.update({"stroop_accuracy": s.get("accuracy"), "stroop_rt_congruent_ms": s.get("rt_congruent_ms"),
                        "stroop_rt_incongruent_ms": s.get("rt_incongruent_ms"), "stroop_interference_ms": s.get("interference_ms"),
                        "stroop_n_trials": s.get("n_trials")})
        elif logs:
            issues.append(f"{pid}: Stroop log present but not linked (the folder's EEG is not this recording, or the id is ambiguous)")
        row["_hash"], row["_meta"] = h, m
        rows.append(row)

    # one number with two DIFFERENT recordings: two sessions of one participant (kept together in every split)
    for n, hashes in numbers_used.items():
        if len(hashes) > 1:
            sess = [r for r in rows if r["participant_id"] == f"ICMR{n}"]
            for i, r in enumerate(sess, 1):
                r["session"] = str(i)
            issues.append(f"ICMR{n}: {len(hashes)} different recordings under one number - kept as sessions 1..{len(hashes)} "
                          "of one participant (never split across train and test)")

    table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    table.to_csv(out / "participants.csv", index=False)
    rec_dir = Path("..", "..", "..", source.name).as_posix() if source.parent == REPO_ROOT else source.as_posix()
    rec_dir = Path("..", "..", "..", source.name).as_posix() if source.parent == REPO_ROOT else source.as_posix()
    stroop_cols = [c for c in table.columns if c.startswith("stroop_") and c != "stroop_n_trials"]
    (out / "dataset.yaml").write_text(
        "# Generated by scripts/prepare_icmr.py - the ICMR qEEG data set, read in place from the source folder.\n"
        f"name: {args.name}\n"
        f"recordings_dir: {rec_dir}\n"
        "validation: {amplitude_highpass_hz: 0.5, amplitude_percentile: 99.9}   # mV DC offsets and drift (D-040)\n"
        "preprocess:   # D-041: the ICA cap of 4 was binding in 86 % of recordings; muscle calls need p >= 0.99\n"
        "  ica: {max_components_removed: 8, icalabel_class_min_probability: {muscle artifact: 0.99}}\n"
        "only_listed: true          # only the de-duplicated recordings in participants.csv are read\n"
        "montage: auto\nmains_hz: 50\n"
        "labels: cluster            # no diagnostic labels in the source: exploratory subtypes (D-039)\n"
        "cluster_k: [2, 3, 4, 5, 6]\n"
        f"association_measures: {json.dumps(stroop_cols)}\n"
        "experiment_scope: core\n", encoding="utf-8")

    durs = [r["_meta"]["dur_s"] for r in rows]
    durs = [float(d) for d in durs]
    inv = {"source_files_edf": len(edfs), "task_folder_edf_excluded": len(task_edfs), "unique_recordings": len(by_hash),
           "participants": int(table["participant_id"].nunique()), "rows": len(table),
           "sampling_rates": sorted({float(r["_meta"]["sfreq"]) for r in rows}),
           "channel_counts": sorted({r["_meta"]["n_ch"] for r in rows}),
           "channel_layouts": len({tuple(r["_meta"]["channels"]) for r in rows}), "channels": rows[0]["_meta"]["channels"] if rows else [],
           "duration_s": {"min": min(durs), "median": sorted(durs)[len(durs) // 2], "max": max(durs)} if durs else {},
           "with_annotations": sum(r["_meta"]["n_annotations"] > 0 for r in rows),
           "stroop_linked": int(table["stroop_accuracy"].notna().sum()) if "stroop_accuracy" in table else 0,
           "issues": issues}
    (out / "source_inventory.json").write_text(json.dumps(inv, indent=1), encoding="utf-8")
    lines = ["# ICMR data set - audit (generated by scripts/prepare_icmr.py)", "",
             f"* EEG files in the qEEG set: {len(edfs)} ({len(task_edfs)} more in `task/`, excluded); unique recordings by "
             f"content: {len(by_hash)}; participants: {inv['participants']}",
             f"* sampling rate(s): {inv['sampling_rates']} Hz; channels: {inv['channel_counts']} in {inv['channel_layouts']} layout(s); "
             f"duration {inv['duration_s']} s; files with event annotations: {inv['with_annotations']}",
             f"* Stroop logs linked with certainty: {inv['stroop_linked']}", "", "## Issues", ""] + [f"- {i}" for i in issues]
    (out / "DATASET_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in inv.items() if k not in ("issues", "channels")}, indent=1))
    print(f"{len(issues)} issue(s); see {out / 'DATASET_AUDIT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
