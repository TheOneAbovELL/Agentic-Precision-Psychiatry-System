"""Which assignment rule should protocol 1.2.0 use? A comparison on simulated data, made before any task data exists.

    python scripts/biotype_rule_choice.py [--out docs/biotype_replication]

The criteria were fixed before the first run:

1. each rule has one knob, set so that 10% of HEALTHY people are given a dysfunction biotype, separately in every condition;
2. the rule with the highest sensitivity averaged over the five dysfunction biotypes wins (averaged over the conditions);
3. rules within 0.02 of each other count as equal, and then the smaller change to protocol 1.0.0 wins.

The rules are written again here in array form so that hundreds of thousands of people can be drawn; the script first checks
that they give the same labels as ``assign_cohort``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from qeeg_pipeline.circuits import load_protocol
from qeeg_pipeline.circuits.assign import assign_cohort
from qeeg_pipeline.paths import REPO_ROOT

PROTOCOL = load_protocol("configs/biotype_protocol_1.2.yaml")
CIRCUITS = ["D", "S", "A", "NS", "NT", "P", "C"]
IDS = list(PROTOCOL.biotypes)
DYS = [i for i, b in enumerate(IDS) if PROTOCOL.biotypes[b].defining]
NORMAL = IDS.index("no_dysfunction")
PRIOR = np.array([PROTOCOL.biotypes[b].n_in_paper for b in IDS], float)
MEANS = np.array([[PROTOCOL.biotypes[b].defining.get(c, 0) for c in CIRCUITS] for b in IDS], float) * PROTOCOL.assignment["delta_sd"]
UNRESOLVED = -1
CONDITIONS = ((0.8, 0.0, 21), (1.2, 0.0, 22), (1.2, 0.3, 23))  # effect (SD), correlation between circuits, seed
SEED_SETS = (0, 100)
TARGET = 0.10
N = 200_000
HEALTHY_PER_PATIENT = 0.3  # the planned study: 60 healthy people for 200 patients


def draw(n_healthy: int, n_patients: int, effect: float, rho: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cov = np.full((len(CIRCUITS),) * 2, rho) + (1 - rho) * np.eye(len(CIRCUITS))
    truth = np.concatenate([np.full(n_healthy, -2), rng.choice(len(IDS), n_patients, p=PRIOR / PRIOR.sum())])
    z = rng.multivariate_normal(np.zeros(len(CIRCUITS)), cov, len(truth))
    for i, b in enumerate(IDS):
        for c, d in PROTOCOL.biotypes[b].defining.items():
            z[truth == i, CIRCUITS.index(c)] += d * effect
    return np.clip(z, -PROTOCOL.assignment["z_clip"], PROTOCOL.assignment["z_clip"]), truth


def posterior(z: np.ndarray, healthy_weight: float = 0.0) -> np.ndarray:
    means, prior = MEANS, PRIOR
    if healthy_weight:
        means = np.vstack([MEANS, np.zeros(len(CIRCUITS))])
        prior = np.append(PRIOR * (1 - healthy_weight), PRIOR.sum() * healthy_weight)
    ll = -0.5 * ((z[:, None, :] - means[None]) ** 2).sum(-1) / PROTOCOL.assignment["sigma_sd"] ** 2 + np.log(prior)
    w = np.exp(ll - ll.max(1, keepdims=True))
    return w / w.sum(1, keepdims=True)


def deviations(z: np.ndarray) -> np.ndarray:
    cols = []
    for i in DYS:
        defining = PROTOCOL.biotypes[IDS[i]].defining
        cols.append(sum(d * z[:, CIRCUITS.index(c)] for c, d in defining.items()) / len(defining))
    return np.stack(cols, axis=1)


def threshold_rule(z: np.ndarray, knob: float, spread: np.ndarray) -> np.ndarray:
    q = posterior(z)
    return np.where(q.max(1) >= knob, q.argmax(1), UNRESOLVED)


def gate_rule(z: np.ndarray, knob: float, spread: np.ndarray, need_probability: bool = False) -> np.ndarray:
    passed = deviations(z) > NormalDist().inv_cdf(1 - knob) * spread
    masked = np.where(passed, posterior(z)[:, DYS], -1.0)
    pick = np.array(DYS)[masked.argmax(1)]
    if need_probability:
        return np.where(passed.any(1) & (masked.max(1) >= 0.5), pick, UNRESOLVED)
    return np.where(passed.any(1), pick, NORMAL)


def gate_and_probability_rule(z: np.ndarray, knob: float, spread: np.ndarray) -> np.ndarray:
    return gate_rule(z, knob, spread, need_probability=True)


def healthy_class_rule(z: np.ndarray, knob: float, spread: np.ndarray) -> np.ndarray:
    q = posterior(z, knob)
    out = np.full(len(z), UNRESOLVED)
    for i in DYS:
        out[q[:, i] >= 0.5] = i
    out[(q[:, NORMAL] + q[:, -1]) >= 0.5] = NORMAL
    return out


# name: (rule, loosest knob, strictest knob), listed from the smallest change to protocol 1.0.0 to the largest
RULES = {
    "higher threshold": (threshold_rule, 0.50, 0.999),
    "gate + threshold 0.5": (gate_and_probability_rule, 0.30, 0.0005),
    "healthy class": (healthy_class_rule, 0.001, 0.999),
    "healthy gate": (gate_rule, 0.20, 0.0005),
}


def check_against_the_implementation() -> None:
    z, truth = draw(100, 400, 1.2, 0.0, 1)
    table = pd.DataFrame(z, columns=CIRCUITS)
    control = pd.Series(truth == -2, index=table.index)
    spread = deviations(z[control.to_numpy()]).std(0, ddof=1)
    versions = {
        "posterior": (threshold_rule(z, 0.5, spread), {**PROTOCOL.assignment, "method": "posterior"}),
        "healthy_gate": (gate_rule(z, PROTOCOL.assignment["gate_false_positive"], spread), PROTOCOL.assignment),
    }
    for name, (mine, assignment) in versions.items():
        real = assign_cohort(table, PROTOCOL.model_copy(update={"assignment": assignment}), is_control=control)
        labels = np.array([IDS[i] if i >= 0 else "unresolved" for i in mine], dtype=object)
        if not np.array_equal(real["biotype"].fillna("unresolved").to_numpy(), labels):
            raise AssertionError(f"the array form of '{name}' does not match assign_cohort")


def compare() -> pd.DataFrame:
    rows = []
    for extra in SEED_SETS:
        for effect, rho, seed in CONDITIONS:
            healthy, _ = draw(N, 0, 0.0, rho, 10 + extra)
            spread = deviations(healthy).std(0, ddof=1)
            z, truth = draw(int(N * HEALTHY_PER_PATIENT), N, effect, rho, seed + extra)
            for name, (rule, lo, hi) in RULES.items():
                for _ in range(30):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if np.isin(rule(healthy, mid, spread), DYS).mean() > TARGET else (lo, mid)
                lab = rule(z, hi, spread)
                for i in DYS:
                    picked, members = lab == i, truth == i
                    rows.append(
                        {
                            "rule": name,
                            "seed_set": extra,
                            "effect": effect,
                            "correlation": rho,
                            "biotype": PROTOCOL.biotypes[IDS[i]].label,
                            "found": float(picked[members].mean()),
                            "label_right": float(members[picked].mean()) if picked.any() else np.nan,
                        }
                    )
    return pd.DataFrame(rows)


def render(df: pd.DataFrame) -> str:
    labels = list(dict.fromkeys(df["biotype"]))
    lines = [
        "# Choosing the assignment rule (simulation)",
        "",
        "Script: `scripts/biotype_rule_choice.py`. Run before any task data existed. All numbers come from simulated people whose",
        "defining circuits are shifted as the biotype predicts; they say which rule detects such shifts best, not that they exist.",
        "",
        "Fixed before the first run: every rule is set to give 10% of healthy people a biotype; the highest sensitivity averaged",
        "over the five dysfunction biotypes wins; rules within 0.02 are equal and then the smaller change wins.",
        "",
        "## Average over the three conditions and two sets of random draws",
        "",
        "Share of patients found. In brackets, how often that label is right (200 patients for every 60 healthy people).",
        "",
        "| rule | " + " | ".join(labels) + " | mean of five | mean without NTCC-CA- |",
        "| --- |" + " --- |" * (len(labels) + 2),
    ]
    for rule in RULES:
        sub = df[df["rule"] == rule].groupby("biotype", sort=False)[["found", "label_right"]].mean()
        cells = [f"{sub.loc[b, 'found']:.2f} ({sub.loc[b, 'label_right']:.2f})" for b in labels]
        five = sub["found"].mean()
        four = sub.drop("NTCC-CA-")["found"].mean()
        lines.append(f"| {rule} | " + " | ".join(cells) + f" | {five:.3f} | {four:.3f} |")
    lines += ["", "## Mean of five, by condition", ""]
    means = df.groupby(["rule", "effect", "correlation"], sort=False)["found"].mean()
    lines.append("| rule | " + " | ".join(f"effect {e}, correlation {r}" for e, r, _ in CONDITIONS) + " |")
    lines.append("| --- |" + " --- |" * len(CONDITIONS))
    for rule in RULES:
        lines.append(f"| {rule} | " + " | ".join(f"{means[(rule, e, r)]:.3f}" for e, r, _ in CONDITIONS) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/biotype_replication")
    args = ap.parse_args()
    check_against_the_implementation()
    text = render(compare())
    dest = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "rule_choice.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
