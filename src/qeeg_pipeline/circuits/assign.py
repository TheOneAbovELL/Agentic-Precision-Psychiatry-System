"""Biotype assignment from circuit z-scores: probabilities first, a label only when the data justify one.

The fMRI paper had every circuit measured and assigned each person to the cluster with the most similar profile. Two things
make that unsafe to copy for EEG:

* EEG data rarely measure all six circuits (resting EEG has no Go/NoGo and no subcortex), so a person who looks normal on the
  measured circuits might still belong to a biotype defined by an unmeasured one;
* with three or six noisy circuits, most healthy people have at least one z-score beyond 0.5 sd by chance. A rule that forces
  everyone into the nearest biotype labels normal variation as a biotype (a first version did that for 94% of simulated
  controls; see docs/biotype_replication/WORK_LOG.md).

So each person gets a probability for every biotype (Gaussian class model, the paper's proportions as prior, unmeasured
circuits left out of the likelihood). A hard label is given only when the top biotype is probable (``posterior_threshold``) AND
all of its defining circuits were measured; a prior alone never assigns a biotype. Otherwise the person is ``unresolved`` and
``not_excluded`` lists the biotypes still plausible. The evidence level of a label is the weakest among its defining circuits.

That is the ``posterior`` method (protocol 1.0.0). With every circuit measured it labels too many healthy people and its prior
can never reach the threshold for "no dysfunction", so protocol 1.2.0 uses ``healthy_gate``: a biotype needs the mean deviation
on its defining circuits, in its direction, to lie beyond the healthy range; the probability only chooses between the biotypes
that pass. If every circuit was measured and none passes, the person is "no dysfunction detected". That is the absence of a
finding, not a positive identification of the sixth biotype.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

from qeeg_pipeline.circuits.protocol import Protocol

INTACT = "no_dysfunction"


@dataclass
class Assignment:
    biotype: str | None
    method: str  # posterior | gate | no_biotype_supported | unresolved | no_data
    evidence: str  # analogue | proxy | exploratory | unmeasurable
    identifiable: bool
    posterior: dict[str, float]
    measured: list[str]
    unmeasured_defining: list[str]
    not_excluded: list[str]
    margin: float | None = None
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def usable_circuits(protocol: Protocol, z: Mapping[str, float], use_proxy: bool) -> list[str]:
    out = []
    for cid in protocol.circuit_ids:
        v = z.get(cid)
        if v is None or not math.isfinite(float(v)):
            continue
        c = protocol.circuits[cid]
        if c.evidence != "unmeasurable" or (use_proxy and c.exploratory_proxy):
            out.append(cid)
    return out


def posteriors(z: Mapping[str, float], protocol: Protocol, measured: list[str]) -> dict[str, float]:
    """P(biotype | measured circuit z-scores)."""
    a = protocol.assignment
    delta, sigma, clip = float(a["delta_sd"]), float(a["sigma_sd"]), float(a["z_clip"])
    logs: dict[str, float] = {}
    for bid, b in protocol.biotypes.items():
        ll = 0.0
        for c in measured:
            mu = b.defining.get(c, 0) * delta
            ll += -0.5 * ((float(np.clip(z[c], -clip, clip)) - mu) / sigma) ** 2
        logs[bid] = math.log(max(b.n_in_paper, 1)) + ll
    m = max(logs.values())
    w = {k: math.exp(v - m) for k, v in logs.items()}
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items()}


def deviation(z: Mapping[str, float], protocol: Protocol, biotype_id: str) -> float:
    """Mean clipped z on the biotype's defining circuits, each turned so that positive means "as the biotype predicts"."""
    clip = float(protocol.assignment["z_clip"])
    defining = protocol.biotypes[biotype_id].defining
    return float(np.mean([d * float(np.clip(z[c], -clip, clip)) for c, d in defining.items()]))


def healthy_spread(controls: pd.DataFrame, protocol: Protocol, mode: str = "primary") -> dict[str, float]:
    """SD of each biotype's ``deviation`` among the healthy controls. Biotypes with too few complete controls are left out."""
    use_proxy = bool(protocol.assignment["modes"][mode]["use_exploratory_proxy"])
    people = [row.to_dict() for _, row in controls.iterrows()]
    out: dict[str, float] = {}
    for bid, b in protocol.biotypes.items():
        if not b.defining:
            continue
        v = [deviation(p, protocol, bid) for p in people if set(b.defining) <= set(usable_circuits(protocol, p, use_proxy))]
        if len(v) >= protocol.min_controls_per_reference and np.std(v, ddof=1) > 0:
            out[bid] = float(np.std(v, ddof=1))
    return out


def assign_person(
    z: Mapping[str, float], protocol: Protocol, mode: str = "primary", spread: Mapping[str, float] | None = None
) -> Assignment:
    """Assign one person from ``{circuit: z}`` (missing or NaN = not measured). ``spread`` (see ``healthy_spread``) is used by
    the healthy-gate method; without it the circuits are taken as independent with unit SD among healthy people."""
    a = protocol.assignment
    use_proxy = bool(a["modes"][mode]["use_exploratory_proxy"])
    measured = usable_circuits(protocol, z, use_proxy)
    if not measured:
        return Assignment(None, "no_data", "unmeasurable", False, {}, [], [], [], flags=["no circuit was measured"])
    post = posteriors(z, protocol, measured)
    skip = set(a.get("intact_excludes", []))

    def needed(bid: str) -> list[str]:
        d = list(protocol.biotypes[bid].defining)
        return d or [c for c in protocol.circuit_ids if c not in skip]

    def unmeasured(bid: str) -> list[str]:
        return [c for c in needed(bid) if c not in measured]

    ranked = sorted(post.items(), key=lambda kv: -kv[1])
    top, p_top = ranked[0]
    margin = p_top - (ranked[1][1] if len(ranked) > 1 else 0.0)
    not_excl = [b for b, p in ranked if p >= float(a["not_excluded_posterior"])]
    flags: list[str] = []
    if a["method"] == "healthy_gate":
        cut = NormalDist().inv_cdf(1 - float(a["gate_false_positive"]))
        passed = [
            b
            for b, d in protocol.biotypes.items()
            if d.defining
            and not unmeasured(b)
            and deviation(z, protocol, b) > cut * (spread or {}).get(b, 1 / math.sqrt(len(d.defining)))
        ]
        if passed:
            pick = max(passed, key=lambda b: post[b])
            ev = protocol.biotype_evidence(pick, use_proxy=use_proxy)
            return Assignment(pick, "gate", ev, True, post, measured, [], [b for b in not_excl if b != pick], None, flags)
        if not unmeasured(INTACT):
            flags.append("no biotype's circuits are beyond the healthy range: this is not evidence of the sixth biotype")
            ev = protocol.biotype_evidence(INTACT, use_proxy=use_proxy)
            return Assignment(INTACT, "no_biotype_supported", ev, False, post, measured, [], not_excl, None, flags)
        flags.append("no measured biotype is beyond the healthy range and some circuits were not measured")
        ev = protocol.biotype_evidence(top, use_proxy=use_proxy)
        return Assignment(None, "unresolved", ev, False, post, measured, unmeasured(INTACT), not_excl, None, flags)
    if p_top >= float(a["posterior_threshold"]) and not unmeasured(top):
        ev = protocol.biotype_evidence(top, use_proxy=use_proxy)
        return Assignment(top, "posterior", ev, True, post, measured, [], [b for b in not_excl if b != top], margin, flags)
    if p_top >= float(a["posterior_threshold"]):
        flags.append(
            f"{top} is the most probable, but its defining circuits {unmeasured(top)} were not measured: "
            "probability comes from the prior alone"
        )
    else:
        flags.append("no biotype reaches the probability threshold on the measured circuits")
    return Assignment(
        None,
        "unresolved",
        protocol.biotype_evidence(top, use_proxy=use_proxy),
        False,
        post,
        measured,
        unmeasured(top),
        not_excl,
        margin,
        flags,
    )


def assign_cohort(
    z: pd.DataFrame, protocol: Protocol, mode: str = "primary", is_control: pd.Series | None = None
) -> pd.DataFrame:
    """Assign every row of a ``(participants x circuits)`` z table. Columns: the label, its method and evidence, the top
    probability, and one ``p_<biotype>`` column per biotype (soft assignment). ``is_control`` marks the healthy rows, from
    which the healthy-gate method takes the spread of each biotype's circuits."""
    spread = None
    if is_control is not None and protocol.assignment["method"] == "healthy_gate":
        spread = healthy_spread(z[is_control.loc[z.index].astype(bool)], protocol, mode)
    rows = []
    for pid, row in z.iterrows():
        r = assign_person(row.to_dict(), protocol, mode, spread)
        base = {
            "participant": pid,
            "biotype": r.biotype,
            "method": r.method,
            "evidence": r.evidence,
            "identifiable": r.identifiable,
            "n_measured": len(r.measured),
            "margin": r.margin,
            "not_excluded": "|".join(r.not_excluded),
        }
        base.update({f"p_{b}": r.posterior.get(b, np.nan) for b in protocol.biotypes})
        rows.append(base)
    return pd.DataFrame(rows).set_index("participant")


def prevalence(assignments: pd.DataFrame) -> pd.DataFrame:
    """Hard counts per biotype plus 'unresolved' and the soft (probability-summed) expected counts."""
    label = assignments["biotype"].fillna("unresolved")
    hard = label.value_counts()
    soft = assignments[[c for c in assignments.columns if c.startswith("p_")]].sum()
    soft.index = [c[2:] for c in soft.index]
    out = pd.DataFrame({"n": hard, "share": hard / max(len(assignments), 1)})
    out["expected_n_soft"] = soft.reindex(out.index)
    return out
