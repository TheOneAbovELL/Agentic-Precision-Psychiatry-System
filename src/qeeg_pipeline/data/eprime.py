"""E-Prime text logs (``*.txt``, UTF-16) and a Stroop summary per session - behavioural measures, not EEG.

An E-Prime log is a header block and nested ``*** LogFrame Start ***`` / ``End`` blocks of ``Key: value`` lines.
``read_eprime`` returns the header and one dict per frame; ``stroop_summary`` keeps the test trials
(``Procedure: TrialProc``; practice frames are ignored) and reports accuracy and the reaction-time interference
effect (mean correct-trial RT incongruent minus congruent), the standard Stroop measure of cognitive control.
Reaction times outside ``rt_range_ms`` (anticipations, lapses) are excluded from the RT means and counted.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

_KV = re.compile(r"^\s*([A-Za-z][\w.\[\]]*):\s?(.*)$")


def read_eprime(path: str | Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    raw = Path(path).read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", errors="replace")
    header: dict[str, str] = {}
    frames: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    in_header = False
    for line in text.splitlines():
        s = line.strip()
        if s == "*** Header Start ***":
            in_header = True
        elif s == "*** Header End ***":
            in_header = False
        elif s == "*** LogFrame Start ***":
            current = {}
        elif s == "*** LogFrame End ***":
            if current is not None:
                frames.append(current)
            current = None
        else:
            m = _KV.match(line)
            if m:
                target = header if in_header else current
                if target is not None:
                    target[m.group(1)] = m.group(2).strip()
    return header, frames


def stroop_summary(path: str | Path, rt_range_ms: tuple[float, float] = (200.0, 3000.0)) -> dict[str, Any]:
    """Accuracy and reaction-time interference of the test trials of one Stroop session."""
    header, frames = read_eprime(path)
    trials = [f for f in frames if f.get("Procedure") == "TrialProc" and "Stimulus.ACC" in f]
    out: dict[str, Any] = {"experiment": header.get("Experiment"), "session_date": header.get("SessionDate"),
                           "n_trials": len(trials)}
    if not trials:
        return out
    acc = np.array([float(f["Stimulus.ACC"]) for f in trials])
    rt = np.array([float(f.get("Stimulus.RT") or "nan") for f in trials])
    cong = np.array([f.get("Congruency", "") for f in trials])
    ok_rt = (rt >= rt_range_ms[0]) & (rt <= rt_range_ms[1])
    out.update(accuracy=float(acc.mean()), n_rt_excluded=int((~ok_rt).sum()))
    for name in ("Congruent", "Incongruent"):
        sel = cong == name
        out[f"accuracy_{name.lower()}"] = float(acc[sel].mean()) if sel.any() else None
        good = sel & ok_rt & (acc == 1)
        out[f"rt_{name.lower()}_ms"] = float(rt[good].mean()) if good.any() else None
        out[f"n_{name.lower()}"] = int(sel.sum())
    c, i = out.get("rt_congruent_ms"), out.get("rt_incongruent_ms")
    out["interference_ms"] = (i - c) if (c is not None and i is not None) else None
    return out
