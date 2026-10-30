"""WU-22: a short run trains and saves a checkpoint; reloading reproduces the predictions; a mismatched
montage is refused; same seed repeats within tolerance; resume continues; standardiser refuses leakage;
the CV runner never touches test subjects before the final evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from qeeg_pipeline.features.assembly import FeatureArtifactError
from qeeg_pipeline.models.fusion import build_model
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.training.data import EpochDataset, Standardiser, load_subject_arrays
from qeeg_pipeline.training.labels import encode
from qeeg_pipeline.training.splits import make_splits
from qeeg_pipeline.training.trainer import (
    CheckpointError,
    Trainer,
    checkpoint_metadata,
    class_weights,
    load_checkpoint,
    prepare_fold,
    run_cross_validation,
)
from qeeg_pipeline.utils.seeding import set_seed


def small_cfg(cfg, **train_updates):
    train = cfg.train.model_copy(update={"max_epochs": 3, "batch_size": 16, "early_stopping_patience": 5, **train_updates})
    model = cfg.model.model_copy(update={"n_classes": 3, "class_names": ["archetype_0", "archetype_1", "archetype_2"]})
    return cfg.model_copy(update={"train": train, "model": model})


@pytest.fixture(scope="module")
def setup(tiny_cohort):
    cfg = small_cfg(tiny_cohort["cfg"])
    labels = tiny_cohort["labels"]
    spec = make_splits(labels, tiny_cohort["class_names"], test_fraction=0.25, n_folds=2, seed=0)
    return {**tiny_cohort, "cfg": cfg, "spec": spec}


def test_standardiser_and_dataset_shapes(setup) -> None:
    ids = setup["spec"].folds[0].train
    arrays = load_subject_arrays(setup["features_dir"], ids)
    std = Standardiser().fit(arrays, ids)
    labels_int = dict(zip(setup["labels"].index, encode(setup["labels"], setup["class_names"])))
    ds = EpochDataset(arrays, labels_int, std)
    n_ch = setup["montage"].n_channels
    assert ds.epochs.shape[1:] == (n_ch, 500) and ds.node.shape[1] == n_ch and ds.adj.shape[1:] == (5, n_ch, n_ch)
    assert len(ds) == sum(len(a.epochs) for a in arrays.values()) and ds.subjects.shape == (len(ds),)
    assert abs(float(ds.epochs.mean())) < 0.05 and abs(float(ds.node.mean())) < 0.05
    sample = ds[0]
    assert set(sample) == {"epochs", "node", "adj", "y", "index"}
    with pytest.raises(FeatureArtifactError, match="not in the training set"):
        Standardiser().fit(arrays, ids[:-1])
    again = Standardiser.from_dict(json.loads(json.dumps(std.to_dict())))
    assert np.allclose(again.epoch_mean, std.epoch_mean)
    assert torch.allclose(class_weights(np.array([10, 5, 0])), torch.tensor([0.6, 1.2, 1.2]), atol=1e-6)  # inverse freq, absent class neutral, mean 1


def test_train_save_reload_reproduces_predictions(setup, tmp_path: Path) -> None:
    cfg, m, spec = setup["cfg"], setup["montage"], setup["spec"]
    f = spec.folds[0]
    labels_int = dict(zip(setup["labels"].index, encode(setup["labels"], setup["class_names"])))
    train_ds, val_ds, std, any_sub = prepare_fold(setup["features_dir"], f.train, f.val, labels_int)
    set_seed(0)
    model = build_model(cfg.model, n_channels=train_ds.n_channels, n_times=train_ds.n_times,
                        n_node_features=train_ds.n_node_features, branches=["cnn", "gcn"])
    meta = checkpoint_metadata(cfg, m, train_ds, any_sub, std, ["cnn", "gcn"], setup["class_names"], 0)
    trainer = Trainer(cfg, model, n_classes=3, class_counts=train_ds.class_counts(3), run_dir=tmp_path, tag="t", seed=0)
    res = trainer.fit(train_ds, val_ds, setup["class_names"], metadata=meta)
    assert len(res.history) == 3 and res.checkpoint_path and Path(res.checkpoint_path).exists()
    assert res.val_probs.shape == (len(f.val), 3) and (tmp_path / "t_history.jsonl").exists()
    logits_before = trainer.predict_logits(val_ds)
    loaded, meta2, _ = load_checkpoint(res.checkpoint_path, cfg, m)
    assert meta2["montage_name"] == m.name and meta2["channels"] == list(m.channels) and meta2["n_node_features"] == train_ds.n_node_features
    assert meta2["feature_set_version"] and meta2["preprocess_config_hash"] and meta2["standardiser"]["fitted_on_subjects"] == sorted(f.train)
    # the best checkpoint is the best epoch, so compare after reloading the trainer's model with it too
    model.load_state_dict(loaded.state_dict())
    logits_best = trainer.predict_logits(val_ds)
    t2 = Trainer(cfg, loaded, n_classes=3, class_counts=train_ds.class_counts(3), run_dir=tmp_path, tag="t2", seed=0)
    assert np.allclose(t2.predict_logits(val_ds), logits_best, atol=1e-5)
    assert logits_before.shape == logits_best.shape
    with pytest.raises(CheckpointError, match="refusing to run on 'std19_1020'"):
        load_checkpoint(res.checkpoint_path, cfg, load_montage("std19_1020"))
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "nope.pt", cfg, m)


def test_same_seed_repeats_and_resume_continues(setup, tmp_path: Path) -> None:
    cfg, m, spec = setup["cfg"], setup["montage"], setup["spec"]
    f = spec.folds[1]
    labels_int = dict(zip(setup["labels"].index, encode(setup["labels"], setup["class_names"])))
    train_ds, val_ds, std, any_sub = prepare_fold(setup["features_dir"], f.train, f.val, labels_int)

    def run(tag: str, epochs: int, resume=None):
        set_seed(1)
        model = build_model(cfg.model, n_channels=train_ds.n_channels, n_times=train_ds.n_times,
                            n_node_features=train_ds.n_node_features, branches=["gcn"])
        meta = checkpoint_metadata(cfg, m, train_ds, any_sub, std, ["gcn"], setup["class_names"], 1)
        tr = Trainer(cfg, model, n_classes=3, class_counts=train_ds.class_counts(3), run_dir=tmp_path, tag=tag, seed=1)
        return tr.fit(train_ds, val_ds, setup["class_names"], metadata=meta, epochs=epochs, resume_from=resume), tr

    a, _ = run("a", 3)
    b, _ = run("b", 3)
    assert np.allclose(a.val_probs, b.val_probs, atol=1e-4) and [h["train_loss"] for h in a.history] == pytest.approx([h["train_loss"] for h in b.history], abs=1e-4)
    short, _ = run("c", 2)
    resumed, _ = run("c", 3, resume=tmp_path / "c_last.pt")
    assert len(resumed.history) == 3 and resumed.history[:2] == short.history[:2]


@pytest.mark.slow
def test_cross_validation_runner_and_test_once(setup, tmp_path: Path) -> None:
    cfg, m, spec = setup["cfg"], setup["montage"], setup["spec"]
    res = run_cross_validation(cfg, m, setup["features_dir"], setup["labels"], spec, setup["class_names"],
                               branches=["cnn"], run_dir=tmp_path, tag="cnn", seed=0)
    assert len(res["folds"]) == 2 and res["cv"]["macro_f1"]["mean"] is not None
    assert "test" in res and res["test"]["n"] == len(spec.test) and "test_calibrated" in res
    assert res["test_macro_f1_ci"]["ci_low"] <= res["test"]["macro_f1"] <= res["test_macro_f1_ci"]["ci_high"]
    assert (tmp_path / "cnn_results.json").exists() and (tmp_path / "cnn_final_best.pt").exists()
    # the final model's metadata lists only development subjects as training subjects
    _, meta, _ = load_checkpoint(tmp_path / "cnn_final_best.pt", cfg, m)
    assert set(meta["train_subjects"]) == set(spec.dev) and not set(meta["train_subjects"]) & set(spec.test)
    for f in spec.folds:
        _, meta_f, _ = load_checkpoint(tmp_path / f"cnn_fold{f.index}_best.pt", cfg, m)
        assert set(meta_f["train_subjects"]) == set(f.train) and not set(meta_f["train_subjects"]) & (set(f.val) | set(spec.test))
