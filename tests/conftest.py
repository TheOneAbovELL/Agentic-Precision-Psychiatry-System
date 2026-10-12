"""Shared fixtures: a tiny end-to-end synthetic cohort (8 channels) with features, built once per session."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.loader import build_subjects_table
from qeeg_pipeline.data.synthetic import generate_cohort
from qeeg_pipeline.features.assembly import extract_cohort_features
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.preprocessing.pipeline import preprocess_cohort


@pytest.fixture(scope="session")
def tiny_cohort(tmp_path_factory) -> dict:
    """test8 montage, 3 archetypes x 4 subjects x 32 s (16 epochs each; the dev profile needs >= 30 s), preprocessed and featurised."""
    cfg = load_config(profile="synthetic_dev")
    m = load_montage("test8")
    d = tmp_path_factory.mktemp("tiny_cohort")
    syn = cfg.synthetic.model_copy(update={"subjects_per_archetype": 4, "archetypes": cfg.synthetic.archetypes[:3],
                                           "artifacts": cfg.synthetic.artifacts.model_copy(update={"bad_channel_prob": 0.0})})
    generate_cohort(syn, m, d, duration_s=32.0)
    build_subjects_table(d, m, cfg.data, subjects_csv=d / "subjects.csv")
    preprocess_cohort(d / "subjects.csv", d, cfg, m, d / "proc")
    subjects = pd.read_csv(d / "subjects.csv")
    groups = dict(zip(subjects["subject_id"], subjects["group"]))
    extract_cohort_features(d / "proc", cfg, m, d / "proc" / "features", groups=groups)
    class_names = [a.name for a in syn.archetypes]
    labels = pd.Series(groups, name="group")
    return {"cfg": cfg, "montage": m, "dir": d, "features_dir": d / "proc" / "features", "labels": labels,
            "class_names": class_names, "subjects": subjects}


@pytest.fixture(scope="session")
def trained_model(tiny_cohort, tmp_path_factory) -> dict:
    """A 2-epoch CNN+GCN model on the tiny cohort, plus biomarker reference stats on its dev split."""
    from qeeg_pipeline.recommendation.biomarkers import ReferenceStats
    from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base
    from qeeg_pipeline.training.splits import make_splits
    from qeeg_pipeline.training.trainer import run_cross_validation

    base = tiny_cohort["cfg"]
    cfg = base.model_copy(update={
        "train": base.train.model_copy(update={"max_epochs": 2, "batch_size": 16}),
        "model": base.model.model_copy(update={"n_classes": 3, "class_names": tiny_cohort["class_names"]})})
    run_dir = tmp_path_factory.mktemp("run")
    spec = make_splits(tiny_cohort["labels"], tiny_cohort["class_names"], test_fraction=0.25, n_folds=2, seed=0)
    run_cross_validation(cfg, tiny_cohort["montage"], tiny_cohort["features_dir"], tiny_cohort["labels"], spec,
                         tiny_cohort["class_names"], branches=["cnn", "gcn"], run_dir=run_dir, tag="t", seed=0)
    kb = load_knowledge_base("knowledge_base/subtype_profiles.placeholder.json",
                             "knowledge_base/subtype_profiles.schema.json", "development")
    table = pd.read_csv(tiny_cohort["features_dir"] / "subject_table.csv")
    stats = ReferenceStats().fit(table, spec.dev, kb, tiny_cohort["montage"])
    stats_path = stats.save(run_dir / "reference_stats.json")
    return {**tiny_cohort, "cfg": cfg, "ckpt": run_dir / "t_final_best.pt", "kb": kb, "stats": stats,
            "stats_path": stats_path, "spec": spec, "run_dir": run_dir}
