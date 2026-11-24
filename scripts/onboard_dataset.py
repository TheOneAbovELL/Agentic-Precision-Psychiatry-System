"""Bring a new EEG data set into the pipeline without touching code (docs/DATA_INTEGRATION_GUIDE.md).

    python scripts/onboard_dataset.py new   aiims_2027            # data/datasets/aiims_2027/ with templates
    python scripts/onboard_dataset.py check aiims_2027            # readiness report; writes the dataset's profile
    python scripts/onboard_dataset.py train aiims_2027 [--quick] [--scope full] [--no-activate]
    python scripts/onboard_dataset.py list
    python scripts/onboard_dataset.py activate experiments/<bundle>   # serve another trained model

A name refers to data/datasets/<name>; a path works too. ``train`` refuses unless ``check`` says READY_TO_TRAIN, and
on success marks the new bundle as the served model (``experiments/ACTIVE``), so ``python start.py`` serves it.
Exit codes: 0 ok, 2 not ready / invalid input, 1 unexpected failure.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qeeg_pipeline.onboarding import OnboardingError, check, list_datasets, new_dataset, prepare, set_active, train
from qeeg_pipeline.paths import REPO_ROOT
from qeeg_pipeline.utils.logging_utils import setup_logging

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("new").add_argument("name")
    sub.add_parser("check").add_argument("dataset")
    sub.add_parser("prepare").add_argument("dataset")
    t = sub.add_parser("train")
    t.add_argument("dataset")
    t.add_argument("--quick", action="store_true", help="smoke run: 3 training epochs, fewer controls")
    t.add_argument("--scope", choices=("core", "full"), default=None, help="default: experiment_scope in dataset.yaml")
    t.add_argument("--no-activate", action="store_true", help="do not make the new model the served one")
    sub.add_parser("list")
    sub.add_parser("activate").add_argument("bundle")
    args = ap.parse_args(argv)
    setup_logging("INFO")
    try:
        if args.cmd == "new":
            folder = new_dataset(args.name)
            print(f"created {folder}\nnext: copy recordings into {folder / 'recordings'}, fill participants.csv, then "
                  f"`python scripts/onboard_dataset.py check {args.name}`")
        elif args.cmd == "check":
            rd = check(args.dataset, progress=lambda s: print(f"... {s}", flush=True))
            print(rd.markdown())
            return 0 if rd.verdict != "BLOCKED" else 2
        elif args.cmd == "prepare":
            rd = prepare(args.dataset, progress=lambda s: print(f"=== stage {s}", flush=True))
            print(f"prepared {rd.dataset}: {rd.n_valid} valid recordings; features in data/processed/{rd.cohort}/features")
        elif args.cmd == "train":
            bundle = train(args.dataset, quick=args.quick, activate=not args.no_activate, scope=args.scope,
                           progress=lambda s: print(f"=== stage {s}", flush=True))
            print(f"bundle: {bundle}" + ("" if args.no_activate else " (now the served model; restart `python start.py`)"))
        elif args.cmd == "list":
            print(json.dumps(list_datasets(), indent=1))
        elif args.cmd == "activate":
            p = Path(args.bundle)
            set_active(p if p.is_absolute() else REPO_ROOT / p)
            print(f"served model: {p.name} (restart `python start.py`)")
    except OnboardingError as exc:
        print(f"NOT DONE: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
