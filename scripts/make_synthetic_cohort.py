"""Generate a synthetic EEG cohort (plumbing tests only).

Example:
    python scripts/make_synthetic_cohort.py --profile synthetic_dev --montage std19_1020 \
        --out data/raw/synthetic_std19
    python scripts/make_synthetic_cohort.py --montage std32_1010 --subjects-per-archetype 3 \
        --duration 30 --out data/raw/synthetic_std32_small
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.synthetic import generate_cohort
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.utils.diskguard import check_disk_budget
from qeeg_pipeline.utils.logging_utils import setup_logging


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="synthetic_dev")
    ap.add_argument("--montage", default=None, help="montage name; default data.montage from config")
    ap.add_argument("--out", required=True, help="output folder (created)")
    ap.add_argument("--subjects-per-archetype", type=int, default=None)
    ap.add_argument("--duration", type=float, default=None, help="seconds per subject")
    ap.add_argument("--fs", type=float, default=None, help="sampling rate in Hz")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--override", action="append", default=[], help="dotted config override, e.g. synthetic.seed=3")
    args = ap.parse_args(argv)

    setup_logging("INFO")
    overrides = list(args.override)
    if args.seed is not None:
        overrides.append(f"synthetic.seed={args.seed}")
    cfg = load_config(profile=args.profile, overrides=overrides)
    if cfg.synthetic is None:
        logging.error("configs/synthetic.yaml not found")
        return 2
    montage = load_montage(args.montage or cfg.data.montage)
    t0 = time.perf_counter()
    meta = generate_cohort(cfg.synthetic, montage, args.out, fs=args.fs, duration_s=args.duration,
                           subjects_per_archetype=args.subjects_per_archetype)
    logging.info("generated %d subjects in %.1f s", len(meta), time.perf_counter() - t0)
    size = check_disk_budget()
    logging.info("repository data size now %.1f MB", size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
