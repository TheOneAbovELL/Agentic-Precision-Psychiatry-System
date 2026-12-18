"""Check a downloaded MODMA or TDBRAIN folder against the protocol's assumptions.

    python scripts/biotype_intake_check.py --dataset tdbrain --path D:/data/tdbrain
    python scripts/biotype_intake_check.py --dataset modma   --path D:/data/modma

Writes docs/biotype_replication/intake_<dataset>.{json,md}. Read-only on the dataset folder. A failed item means an assumption in
configs/biotype_protocol.yaml is wrong for that dataset: amend the protocol (before any result is seen) or drop the dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qeeg_pipeline.circuits.intake import check_modma, check_tdbrain, render_markdown
from qeeg_pipeline.paths import REPO_ROOT


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", choices=("tdbrain", "modma"), required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--out", default="docs/biotype_replication")
    args = ap.parse_args()
    report = (check_tdbrain if args.dataset == "tdbrain" else check_modma)(args.path)
    dest = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"intake_{args.dataset}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown(report)
    (dest / f"intake_{args.dataset}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
