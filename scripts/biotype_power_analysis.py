"""What can each dataset's size and measured circuits reveal? A simulation study run BEFORE the real data.

    python scripts/biotype_power_analysis.py [--reps 150] [--out docs/biotype_replication]

Patients are drawn at the paper's biotype proportions; a patient's defining circuits are shifted by +/- effect_sd control-SDs
and every circuit has unit noise. Controls are N(0,1). Scores are z-scored against the site's controls and assigned by the locked
protocol. Reported, per scenario:

* sensitivity  - of the patients truly in a biotype, the share the protocol assigns to it;
* precision    - of the people assigned to a biotype by the rule, the share truly in it;
* control_fp   - the share of HEALTHY controls the protocol assigns to a dysfunction biotype (false positives);
* unresolved   - the share of all patients left unresolved (not identifiable from the measured circuits).

The simulation assumes the real biotypes look like their sign pattern at the stated effect size. It tells what sample size
and noise can reveal such structure; it does not say that real biotypes look like this.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from qeeg_pipeline.circuits import load_protocol
from qeeg_pipeline.circuits.assign import assign_cohort
from qeeg_pipeline.circuits.harmonize import z_by_site
from qeeg_pipeline.circuits.simulate import simulate_profile_cohort
from qeeg_pipeline.paths import REPO_ROOT

SCENARIOS = {
    # name: (circuits measured, number of patients, number of controls)
    "TDBRAIN-like (resting only)": (("D", "S", "A"), 426, 47),
    "ICMR-like (resting only, no controls)": (("D", "S", "A"), 157, 0),
    "MODMA-like (resting + 3 emotion blocks)": (("D", "S", "A", "NS", "NT", "P"), 24, 29),
}
EFFECTS = (0.5, 0.8, 1.2)


def one(protocol, measured, n_pat, n_ctrl, effect, rep) -> dict:
    n_ctrl_sim = n_ctrl if n_ctrl else 0
    sim = simulate_profile_cohort(
        protocol,
        n_patients=n_pat,
        n_controls=max(n_ctrl_sim, 0),
        sites=("A",),
        effect_sd=effect,
        site_shift_sd=0.0,
        site_scale_sd=0.0,
        measured=measured,
        seed=1000 + rep,
    )
    ctrl = sim["group"] == "control"
    z, _ = z_by_site(sim[list(measured)], sim["site"], ctrl, min_controls=20)
    got = assign_cohort(z, protocol)
    truth = sim["true_biotype"]
    pat = ~ctrl
    out = {}
    for bid in protocol.biotypes:
        if bid == "no_dysfunction":
            continue
        inb = pat & (truth == bid)
        picked = got["biotype"] == bid
        ruled = picked & (got["method"] == "posterior")
        out[f"sens_{bid}"] = float((got.loc[inb, "biotype"] == bid).mean()) if inb.sum() else np.nan
        out[f"prec_{bid}"] = float((truth[ruled] == bid).mean()) if ruled.sum() else np.nan
    out["control_fp"] = (
        float(got.loc[ctrl, "biotype"].isin([b for b in protocol.biotypes if b != "no_dysfunction"]).mean()) if ctrl.sum() else np.nan
    )
    out["unresolved"] = float(got.loc[pat, "biotype"].isna().mean())
    out["assigned_among_identifiable_truth"] = (
        float(
            got.loc[
                pat
                & truth.isin(["dc_sc_ac_plus", "ac_minus", "nsa_pa_plus"])
                & truth.isin([b for b in protocol.biotypes if all(c in measured for c in protocol.biotypes[b].defining)]),
                "biotype",
            ]
            .notna()
            .mean()
        )
        if (pat & truth.isin([b for b in protocol.biotypes if all(c in measured for c in protocol.biotypes[b].defining)])).any()
        else np.nan
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=150)
    ap.add_argument("--out", default="docs/biotype_replication")
    args = ap.parse_args()
    protocol = load_protocol()
    rows = []
    for (name, (measured, n_pat, n_ctrl)), effect in product(SCENARIOS.items(), EFFECTS):
        sims = pd.DataFrame([one(protocol, measured, n_pat, n_ctrl, effect, r) for r in range(args.reps)])
        mean, lo, hi = sims.mean(), sims.quantile(0.025), sims.quantile(0.975)
        for metric in sims.columns:
            rows.append(
                {
                    "scenario": name,
                    "effect_sd": effect,
                    "metric": metric,
                    "mean": float(mean[metric]),
                    "p2_5": float(lo[metric]),
                    "p97_5": float(hi[metric]),
                    "n_patients": n_pat,
                    "n_controls": n_ctrl,
                    "measured": ",".join(measured),
                }
            )
    df = pd.DataFrame(rows)
    dest = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "power_analysis.json").write_text(
        json.dumps({"protocol_sha": protocol.sha, "reps": args.reps, "rows": rows}, indent=1), encoding="utf-8"
    )
    lines = [
        f"# Sample-size study (simulation)\n\nProtocol {protocol.protocol_version} (hash `{protocol.sha}`), "
        f"{args.reps} simulated cohorts per cell. Mean over cohorts, with the 2.5 to 97.5 percentile range in brackets. "
        "Read `docs/biotype_replication/WORK_LOG.md` for what this does and does not show.\n"
    ]
    for name in SCENARIOS:
        lines.append(f"\n## {name}\n")
        sub = df[df["scenario"] == name]
        n_pat, n_ctrl = int(sub["n_patients"].iloc[0]), int(sub["n_controls"].iloc[0])
        lines.append(f"{n_pat} patients, {n_ctrl} controls; circuits measured: {sub['measured'].iloc[0]}.\n")
        keep = [
            m
            for m in sub["metric"].unique()
            if m.startswith("sens_") or m.startswith("prec_") or m in ("control_fp", "unresolved", "assigned_among_identifiable_truth")
        ]
        header = "| metric | " + " | ".join(f"effect {e} SD" for e in EFFECTS) + " |"
        lines += [header, "| --- |" + " --- |" * len(EFFECTS)]
        for m in keep:
            cells = []
            for e in EFFECTS:
                r = sub[(sub["metric"] == m) & (sub["effect_sd"] == e)].iloc[0]
                cells.append("n/a" if not np.isfinite(r["mean"]) else f"{r['mean']:.2f} ({r['p2_5']:.2f}-{r['p97_5']:.2f})")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    (dest / "power_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
