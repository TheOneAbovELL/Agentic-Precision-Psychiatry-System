"""Validate every recording in a folder and write subjects.csv / rejected.csv.

Example:
    python scripts/build_subjects_table.py --raw-dir data/raw/synthetic_std19 --profile synthetic_dev
    python scripts/build_subjects_table.py --raw-dir data/raw/synthetic_std32_small --montage std32_1010 \
        --out-dir data/metadata/synthetic_std32_small
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.loader import build_subjects_table
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.utils.logging_utils import setup_logging


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--profile", default="synthetic_dev")
    ap.add_argument("--montage", default=None, help="default: data.montage from config")
    ap.add_argument("--out-dir", default=None, help="default: data/metadata/<raw-dir name>")
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args(argv)

    setup_logging("INFO")
    cfg = load_config(profile=args.profile, overrides=args.override)
    montage = load_montage(args.montage or cfg.data.montage)
    out_dir = Path(args.out_dir) if args.out_dir else cfg.resolve(cfg.data.metadata_dir) / Path(args.raw_dir).name
    subjects, rejected = build_subjects_table(args.raw_dir, montage, cfg.data,
                                              subjects_csv=out_dir / "subjects.csv",
                                              rejected_csv=out_dir / "rejected.csv")
    logging.info("wrote %s (%d rows) and rejected.csv (%d rows)", out_dir / "subjects.csv", len(subjects), len(rejected))
    if len(rejected):
        for _, r in rejected.iterrows():
            logging.warning("REJECTED %s: %s", r["path"], r["reason"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
