"""Fit the biomarker reference statistics (ReferenceStats) on a run's DEVELOPMENT subjects only.

    python scripts/fit_reference_stats.py --run experiments/experiments-synthetic_std19-... --cohort synthetic_std19

Writes <run>/reference_stats.json (mean/sd/n per knowledge-base biomarker, fitted on the dev split - never on the
held-out test subjects). With a reference group (``agent.reference_group`` or --reference-group, D-020) only the
development subjects of that class form the reference; the report states the group and its size.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from qeeg_pipeline.config import load_config
from qeeg_pipeline.cortical import node_space
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats
from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base
from qeeg_pipeline.training.splits import load_splits
from qeeg_pipeline.utils.logging_utils import setup_logging


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="experiment run folder containing splits.json")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--profile", default="synthetic_dev")
    ap.add_argument("--montage", default=None)
    ap.add_argument("--reference-group", default=None, help="class id; default agent.reference_group (none = all)")
    args = ap.parse_args(argv)
    setup_logging("INFO")
    cfg = load_config(profile=args.profile)
    montage = load_montage(args.montage or cfg.data.montage)
    from qeeg_pipeline.biotypes import load_registry
    kb = load_knowledge_base(cfg.agent.knowledge_base_path, cfg.agent.knowledge_base_schema
                             or "knowledge_base/subtype_profiles.schema.json", cfg.agent.mode_literal,
                             registry=load_registry(cfg.model.class_registry))
    spec = load_splits(Path(args.run) / "splits.json")
    table = pd.read_csv(cfg.resolve(cfg.data.processed_dir) / args.cohort / "features" / "subject_table.csv")
    group = args.reference_group or cfg.agent.reference_group
    labels = table.set_index("subject_id")[cfg.train.label_column].astype(str) if group else None
    stats = ReferenceStats().fit(table, spec.dev, kb, node_space(montage, cfg.features), labels=labels, group=group)
    out = stats.save(Path(args.run) / "reference_stats.json")
    print(f"wrote {out}: {len(stats.stats)} biomarkers, reference = {stats.description} "
          f"(test subjects excluded: {len(spec.test)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
