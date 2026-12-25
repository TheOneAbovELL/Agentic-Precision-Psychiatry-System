"""Task circuit scores for all six biotypes (protocol 1.2.0): Go/NoGo and passive emotional-face viewing.

* cognitive control (C): theta power 200-500 ms after the stimulus over its -200..0 ms baseline, NoGo minus Go, mean of the
  dorsolateral prefrontal and dorsal anterior cingulate nodes;
* sad and happy (NS, P): source power 300-700 ms over baseline (as for MODMA), emotion minus neutral;
* conscious threat (NT): theta wPLI between dorsal anterior cingulate and insula, fear minus neutral. wPLI is biased upwards
  when trials are few, so both conditions are first cut to the same number of trials.

A condition with fewer than ``MIN_TRIALS`` clean trials leaves its circuit unmeasured; it is never filled in. Input trials
are cortical region time courses ``(trials, regions, times)`` with the stimulus ``t0_s`` seconds into the window.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from qeeg_pipeline.circuits.protocol import Circuit, Protocol
from qeeg_pipeline.circuits.scores import ScoreError
from qeeg_pipeline.circuits.task_pipeline import MIN_TRIALS, block_trials
from qeeg_pipeline.circuits.task_scores import POWER_WINDOW_S, THETA_HZ, cue_power_change, cue_wpli
from qeeg_pipeline.config import ProjectConfig
from qeeg_pipeline.montage import Montage

CONTROL_WINDOW_S = (0.2, 0.5)  # cognitive control: the NoGo response
RESPONSE_WINDOW_S = (0.1, 1.5)  # a response this long after a stimulus answers it
PARADIGMS = ("faces", "gonogo")


@dataclass
class TaskScores:
    values: dict[str, float]  # circuit -> raw score; an unmeasured circuit is absent
    counts: dict[str, dict[str, int]]  # condition -> {found, kept}
    qc: dict[str, Any]


def condition_onsets(raw: Any, marks: Mapping[str, str | Sequence[str]]) -> dict[str, list[float]]:
    """Onsets (seconds) of each condition's event marks, matched exactly and without regard to case."""
    wanted = {cond: {m.lower() for m in ([names] if isinstance(names, str) else names)} for cond, names in marks.items()}
    out: dict[str, list[float]] = {cond: [] for cond in marks}
    t_first = float(getattr(raw, "first_time", 0.0))
    for ann in raw.annotations:
        desc = str(ann["description"]).strip().lower()
        for cond, names in wanted.items():
            if desc in names:
                out[cond].append(float(ann["onset"]) - t_first)
    return out


def correct_onsets(
    onsets: Mapping[str, list[float]], responses_s: Sequence[float], window_s: tuple[float, float] = RESPONSE_WINDOW_S
) -> dict[str, list[float]]:
    """Keep Go trials that were answered and NoGo trials that were not. Without any response mark every trial is kept."""
    if not len(responses_s):
        return {k: list(v) for k, v in onsets.items()}
    resp = np.sort(np.asarray(responses_s, float))

    def answered(t: float) -> bool:
        i = np.searchsorted(resp, t + window_s[0])
        return bool(i < len(resp) and resp[i] <= t + window_s[1])

    return {cond: [t for t in times if answered(t) == (cond != "nogo")] for cond, times in onsets.items()}


def _node_indices(circuit: Circuit, labels: list[str]) -> dict[str, list[int]]:
    missing = sorted({r for regions in circuit.nodes.values() for r in regions} - set(labels))
    if missing:
        raise ScoreError(f"{circuit.name}: regions not in the cortical operator: {missing}")
    return {node: [labels.index(r) for r in regions] for node, regions in circuit.nodes.items()}


def _theta(trials: np.ndarray, sfreq: float) -> np.ndarray:
    sos = butter(4, list(THETA_HZ), btype="band", fs=sfreq, output="sos")
    return sosfiltfilt(sos, trials.astype(np.float64), axis=-1)


def task_circuit_values(
    trials: Mapping[str, np.ndarray],
    sfreq: float,
    labels: Sequence[str],
    protocol: Protocol,
    paradigm: str,
    *,
    t0_s: float = 0.2,
    seed: int = 0,
) -> dict[str, float]:
    """``{circuit: raw score}`` for every circuit of ``paradigm`` whose two conditions have enough trials."""
    if paradigm not in PARADIGMS:
        raise ScoreError(f"unknown paradigm '{paradigm}'; expected one of {PARADIGMS}")
    labels = list(labels)
    circuits = {cid: c for cid, c in protocol.circuits.items() if c.task.get("paradigm") == paradigm}
    if not circuits:
        raise ScoreError(f"protocol {protocol.protocol_version} defines no '{paradigm}' circuit; use 1.2.0 or later")
    if paradigm == "gonogo":
        trials = {k: _theta(v, sfreq) for k, v in trials.items() if len(v) >= MIN_TRIALS}
    window = CONTROL_WINDOW_S if paradigm == "gonogo" else POWER_WINDOW_S
    out: dict[str, float] = {}
    for cid, circuit in circuits.items():
        nodes = _node_indices(circuit, labels)
        a, b = trials.get(circuit.task["condition"]), trials.get(circuit.task["reference"])
        if a is None or b is None or min(len(a), len(b)) < MIN_TRIALS:
            continue
        if circuit.kind == "task_connectivity":
            rng = np.random.default_rng(seed)
            n = min(len(a), len(b))
            a, b = a[rng.permutation(len(a))[:n]], b[rng.permutation(len(b))[:n]]
            values = [cue_wpli(x, sfreq, nodes[p], nodes[q], t0_s=t0_s) for p, q in circuit.pairs for x in (a, b)]
            out[cid] = float(np.mean(values[0::2]) - np.mean(values[1::2]))
        else:
            change = [
                np.mean([cue_power_change(x, sfreq, idx, t0_s=t0_s, window=window) for idx in nodes.values()]) for x in (a, b)
            ]
            out[cid] = float(change[0] - change[1])
    return out


def task_columns(values: Mapping[str, float]) -> dict[str, float]:
    """Score-table columns, beside the resting ``circuit|band`` columns."""
    return {f"{cid}|task": float(v) for cid, v in values.items()}


def task_scores_from_raw(
    raw: mne.io.BaseRaw,
    onsets: Mapping[str, list[float]],
    paradigm: str,
    cfg: ProjectConfig,
    montage: Montage,
    protocol: Protocol,
) -> TaskScores:
    """Clean a continuous task recording, cut it at the condition onsets, project to the cortex and score."""
    cut = block_trials(raw, dict(onsets), cfg, montage)
    values = task_circuit_values(cut.regions, cut.sfreq, cut.region_labels, protocol, paradigm, t0_s=cut.t0_s)
    return TaskScores(values, cut.counts, {**cut.qc, "protocol_sha": protocol.sha, "paradigm": paradigm})
