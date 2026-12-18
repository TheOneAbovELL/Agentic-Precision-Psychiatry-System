"""Score a whole dataset and assign biotypes, from a CSV manifest (resumable).

    python scripts/biotype_run_cohort.py --manifest data/datasets/tdbrain/manifest.csv \
        --profile biotype_tdbrain --out data/interim/biotype/tdbrain

The manifest has one row per recording: ``subject, file, site, is_control``. Recordings rejected by preprocessing are listed in
``failures.csv``; everything else is written to the output folder (scores, circuit z-scores, assignments, a markdown report).
Run ``scripts/biotype_intake_check.py`` first. Do not run on ICMR before the protocol is frozen (gate G6 is a single run).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qeeg_pipeline.circuits.cohort import run_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--profile", required=True, help="biotype_tdbrain, biotype_modma or ds_icmr")
    ap.add_argument("--out", required=True)
    ap.add_argument("--measure", choices=("wpli", "aec_orth"), default=None)
    ap.add_argument("--mode", choices=("primary", "proxy_extended"), default="primary")
    args = ap.parse_args()
    result = run_manifest(args.manifest, args.profile, args.out, measure=args.measure, mode=args.mode)
    print((Path(args.out) / "report.md").read_text(encoding="utf-8"))
    print(f"protocol {result['protocol_sha']}; outputs in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
