"""Dataset intake checks: what a downloaded dataset really contains, compared with what the protocol assumes.

Run these the moment MODMA or TDBRAIN is downloaded (``scripts/biotype_intake_check.py``). Each check returns a list of items
``{name, status, detail}`` with status ``pass`` / ``warn`` / ``fail``; a ``fail`` means the protocol's assumption about that
dataset is wrong and the protocol must be amended (before any result is looked at) or the dataset left out. Nothing is silently
repaired.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from qeeg_pipeline.circuits.readers import (
    CUE_MARKS,
    ReaderError,
    cue_events,
    harmonise_tdbrain_participants,
    modma_group_from_name,
    parse_vhdr,
    read_modma_dotprobe_raw,
    read_modma_resting_mat,
)

TDBRAIN_EEG = (
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "FC3",
    "FCz",
    "FC4",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "CP3",
    "CPz",
    "CP4",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "Oz",
    "O2",
)
_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def item(name: str, status: str, detail: str) -> dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def _canon(ch: str) -> str:
    c = ch.strip()
    return _ALIASES.get(c.upper(), c)


def _header(path: Path) -> dict[str, Any]:
    """Channel names and sampling rate of one recording, without loading its signal (BrainVision or BDF)."""
    if path.suffix.lower() == ".vhdr":
        return parse_vhdr(path)
    import mne

    info = mne.io.read_raw_bdf(path, preload=False, verbose="ERROR").info
    return {"sfreq": float(info["sfreq"]), "channels": list(info["ch_names"])}


def check_tdbrain(folder: str | Path, *, max_headers: int = 40) -> dict[str, Any]:
    root = Path(folder)
    items: list[dict[str, str]] = []
    heads = sorted(root.rglob("*.vhdr")) or sorted(root.rglob("*_eeg.bdf"))
    heads = [h for h in heads if "task-rest" in h.name or ".E" in h.name]
    if not heads:
        return {"dataset": "tdbrain", "ok": False, "items": [item("recordings", "fail", f"no resting .vhdr or .bdf files under {root}")]}
    cond = Counter("EC" if "restEC" in h.name or ".EC" in h.name else "EO" if "restEO" in h.name or ".EO" in h.name else "?" for h in heads)
    items.append(
        item(
            "recordings",
            "pass",
            f"{len(heads)} resting recordings; eyes closed {cond['EC']}, eyes open {cond['EO']}, unlabelled {cond['?']}",
        )
    )
    if cond["?"]:
        items[-1]["status"] = "warn"
    seen_rates: Counter[float | None] = Counter()
    seen_sets: Counter[int] = Counter()
    bad: list[tuple[str, list[str]]] = []
    for h in heads[:max_headers]:
        info = _header(h)
        seen_rates[info["sfreq"]] += 1
        eeg = [_canon(c) for c in info["channels"]]
        present = tuple(c for c in TDBRAIN_EEG if c in eeg)
        seen_sets[len(present)] += 1
        if len(present) != len(TDBRAIN_EEG):
            bad.append((h.name, sorted(set(TDBRAIN_EEG) - set(present))))
    items.append(
        item("sampling rate", "pass" if set(seen_rates) == {500.0} else "warn", f"rates found: {dict(seen_rates)} (paper: 500 Hz)")
    )
    items.append(
        item(
            "26 EEG channels",
            "pass" if not bad else "fail",
            "all checked headers contain the 26 channels" if not bad else f"{len(bad)} headers miss channels, e.g. {bad[0]}",
        )
    )
    extra = sorted({c for h in heads[:5] for c in _header(h)["channels"] if _canon(c) not in TDBRAIN_EEG})
    items.append(item("non-EEG channels", "pass", f"to be listed in dataset.yaml (eog_bipolar / ignore_channels): {extra}"))
    tsv = next(iter(root.rglob("participants.tsv")), None)
    if tsv is None:
        items.append(item("participants.tsv", "fail", "not found"))
    else:
        try:
            _, rep = harmonise_tdbrain_participants(tsv)
            status = "pass" if not rep["columns_missing"] else "warn"
            items.append(
                item(
                    "participants.tsv",
                    status,
                    f"{rep['n_rows']} rows, {rep['n_controls']} controls, {rep['n_mdd']} MDD, "
                    f"{rep['n_replication_blinded']} blinded; columns not found: {rep['columns_missing']}",
                )
            )
        except ReaderError as exc:
            items.append(item("participants.tsv", "fail", str(exc)))
    task_files = [p.name for p in root.rglob("*") if re.search(r"task-(?!rest)", p.name)]
    items.append(
        item(
            "task EEG",
            "pass" if not task_files else "warn",
            "no task EEG files, as expected" if not task_files else f"task files present, the protocol assumed none: {task_files[:3]}",
        )
    )
    return {"dataset": "tdbrain", "ok": all(i["status"] != "fail" for i in items), "items": items}


def check_modma(folder: str | Path, *, read_first: bool = True) -> dict[str, Any]:
    root = Path(folder)
    items: list[dict[str, str]] = []
    mats = sorted(root.rglob("*.mat"))
    raws = sorted(root.rglob("*.raw"))
    groups = Counter(modma_group_from_name(p.name) or "unknown" for p in mats)
    items.append(
        item(
            "resting .mat files",
            "pass" if mats else "fail",
            f"{len(mats)} files; by name prefix {dict(groups)} (paper: 24 MDD, 29 controls in the 128-channel set)",
        )
    )
    items.append(item("dot-probe .raw files", "pass" if raws else "warn", f"{len(raws)} files"))
    sheets = [p.name for p in root.rglob("*") if p.suffix.lower() in (".xlsx", ".xls", ".csv") and "audio" not in p.name.lower()]
    items.append(
        item(
            "clinical sheets",
            "pass" if sheets else "warn",
            f"{sheets[:5]} (scales PHQ-9 / GAD-7 / BDI expected; column names are read at preparation)",
        )
    )
    if read_first and mats:
        try:
            raw = read_modma_resting_mat(mats[0])
            x = raw.get_data() * 1e6
            dur = raw.n_times / raw.info["sfreq"]
            items.append(
                item(
                    "resting file readable",
                    "pass",
                    f"{raw.info['nchan']} channels, {raw.info['sfreq']:g} Hz, {dur:.0f} s (paper: 5 min); "
                    f"median |x| {np.median(np.abs(x)):.1f} uV, 99th percentile "
                    f"{np.percentile(np.abs(x), 99):.0f} uV (a wrong unit scale shows here)",
                )
            )
            if not 5 < np.median(np.abs(x)) < 200:
                items[-1]["status"] = "warn"
        except ReaderError as exc:
            items.append(item("resting file readable", "fail", str(exc)))
    if read_first and raws:
        try:
            ev = cue_events(read_modma_dotprobe_raw(raws[0]))
            counts = {k: len(v) for k, v in ev.items()}
            ok = all(v >= 100 for v in counts.values())
            items.append(
                item(
                    "dot-probe cue marks",
                    "pass" if ok else "warn",
                    f"cue marks per block {counts} (paper: about 160 trials per block, marks {CUE_MARKS})",
                )
            )
        except ReaderError as exc:
            items.append(item("dot-probe file readable", "fail", str(exc)))
    return {"dataset": "modma", "ok": all(i["status"] != "fail" for i in items), "items": items}


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Intake check: {report['dataset']}",
        "",
        f"Overall: {'no blocking problem' if report['ok'] else 'BLOCKING PROBLEM, see the failed items'}",
        "",
        "| check | status | detail |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {i['name']} | {i['status']} | {i['detail']} |" for i in report["items"]]
    return "\n".join(lines) + "\n"
