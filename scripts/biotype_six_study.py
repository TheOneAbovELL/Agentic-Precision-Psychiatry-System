"""How many people would a six-biotype study need, with every circuit measured?

    python scripts/biotype_six_study.py [--reps 100] [--out docs/biotype_replication]

Simulation only, run before any task data exists. Patients are drawn at the paper's biotype proportions; a patient's defining
circuits are shifted by +/- the effect size in healthy-control SDs, every circuit has unit noise (uncorrelated), and scores are
z-scored against the simulated controls. Two assignment rules are compared:

* ``healthy_gate`` - in force from protocol 1.2.0 (see ``biotype_rule_choice.py`` for why);
* ``posterior``    - the protocol 1.0.0 rule, kept for comparison.

The simulation assumes real biotypes look like their sign pattern. It says what could be detected, not that they exist.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from qeeg_pipeline.circuits import load_protocol
from qeeg_pipeline.circuits.assign import assign_cohort
from qeeg_pipeline.circuits.harmonize import z_by_site
from qeeg_pipeline.circuits.protocol import Protocol
from qeeg_pipeline.circuits.simulate import simulate_profile_cohort
from qeeg_pipeline.paths import REPO_ROOT

PROTOCOL = "configs/biotype_protocol_1.2.yaml"
RULES = ("healthy_gate", "posterior")
CIRCUITS = ["D", "S", "A", "NS", "NT", "P", "C"]
SIZES = ((60, 30), (100, 40), (200, 60), (400, 100), (1000, 300))  # (patients, healthy controls)
EFFECTS = (0.8, 1.2)
ENOUGH = 10  # correctly assigned members needed before a biotype's group can be tested at all


def one(protocol: Protocol, n_pat: int, n_ctrl: int, effect: float, seed: int) -> list[dict]:
    sim = simulate_profile_cohort(
        protocol, n_patients=n_pat, n_controls=n_ctrl, sites=("A",), effect_sd=effect, site_shift_sd=0.0, site_scale_sd=0.0, seed=seed
    )
    ctrl = (sim["group"] == "control").to_numpy()
    z, _ = z_by_site(sim[CIRCUITS], sim["site"], sim["group"] == "control", min_controls=protocol.min_controls_per_reference)
    truth = sim["true_biotype"].to_numpy()
    control = sim["group"] == "control"
    rules = {}
    for name in RULES:
        variant = protocol.model_copy(update={"assignment": {**protocol.assignment, "method": name}})
        rules[name] = assign_cohort(z, variant, is_control=control)["biotype"].fillna("unresolved").to_numpy()
    rows = []
    for rule, got in rules.items():
        dys = [b for b, d in protocol.biotypes.items() if d.defining]
        healthy = float(np.isin(got[ctrl], dys).mean())
        for bid in protocol.biotypes:
            members, picked = (truth == bid) & ~ctrl, (got == bid) & ~ctrl
            hits = int((members & picked).sum())
            rows.append(
                {
                    "rule": rule,
                    "biotype": protocol.biotypes[bid].label,
                    "healthy_labelled": healthy,
                    "sensitivity": hits / members.sum() if members.sum() else np.nan,
                    "precision": hits / picked.sum() if picked.sum() else np.nan,
                    "testable": float(hits >= ENOUGH),
                }
            )
    return rows


def study(protocol: Protocol, reps: int, sizes: tuple = SIZES, effects: tuple = EFFECTS) -> pd.DataFrame:
    rows = []
    for (n_pat, n_ctrl), effect, rep in product(sizes, effects, range(reps)):
        for row in one(protocol, n_pat, n_ctrl, effect, 2000 + rep):
            rows.append({"patients": n_pat, "controls": n_ctrl, "effect_sd": effect, **row})
    keys = ["rule", "effect_sd", "patients", "controls", "biotype"]
    return pd.DataFrame(rows).groupby(keys, sort=False).mean().reset_index()


def render(df: pd.DataFrame, protocol: Protocol, reps: int) -> str:
    lines = [
        "# Six-biotype study (simulation)",
        "",
        f"Protocol {protocol.protocol_version} (hash `{protocol.sha}`), all seven circuits measured, {reps} simulated cohorts per cell.",
        "Script: `scripts/biotype_six_study.py`. `healthy_gate` is the rule in force; `posterior` is the 1.0.0 rule, for comparison.",
        "Circuit noise is uncorrelated here; correlated circuits lower sensitivity (`rule_choice.md`).",
        f"Cells show sensitivity / precision, and in brackets the share of simulated studies with at least {ENOUGH} members "
        "correctly assigned.",
        "Precision here is among patients only. The bracket counts correct members, not how trustworthy the label is: a group "
        "with very low precision (DXSXAXNXPXCX) is not testable however often it reaches the count.",
    ]
    for rule, effect in product(RULES, sorted(df["effect_sd"].unique())):
        sub = df[(df["rule"] == rule) & (df["effect_sd"] == effect)]
        sizes = list(dict.fromkeys(zip(sub["patients"], sub["controls"], strict=True)))
        lines += ["", f"## Rule `{rule}`, effect {effect} SD", ""]
        lines.append("| biotype | " + " | ".join(f"{p} + {c}" for p, c in sizes) + " |")
        lines.append("| --- |" + " --- |" * len(sizes))
        for label in dict.fromkeys(sub["biotype"]):
            cells = []
            for p, c in sizes:
                r = sub[(sub["biotype"] == label) & (sub["patients"] == p) & (sub["controls"] == c)].iloc[0]
                prec = "-" if not np.isfinite(r["precision"]) else f"{r['precision']:.2f}"
                cells.append(f"{r['sensitivity']:.2f} / {prec} ({r['testable']:.0%})")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        healthy = [sub[(sub["patients"] == p) & (sub["controls"] == c)]["healthy_labelled"].iloc[0] for p, c in sizes]
        lines.append("| healthy people given a biotype | " + " | ".join(f"{h:.0%}" for h in healthy) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--out", default="docs/biotype_replication")
    args = ap.parse_args()
    protocol = load_protocol(PROTOCOL)
    text = render(study(protocol, args.reps), protocol, args.reps)
    dest = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "six_biotype_study.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
