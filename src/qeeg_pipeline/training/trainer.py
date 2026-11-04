"""WU-22: the training engine - seeding, class-weighted loss, optimiser/scheduler from config, early
stopping on a SUBJECT-level validation metric, gradient clipping, deterministic loading, per-epoch
logging, best-checkpoint saving with full provenance metadata, safe resume, and a cross-validation
runner that never touches the test subjects until the one final evaluation.

Checkpoint metadata (sprint §3.5): montage name, ordered channel list, channel hash, sampling rate,
epoch length, feature-set version, preprocess/features/config hashes, class names, branch set, data
dimensions, standardiser, seed, git commit. ``load_checkpoint`` refuses a different montage.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from qeeg_pipeline.config.schema import ProjectConfig
from qeeg_pipeline.evaluation.metrics import aggregate_epochs, softmax, subject_metrics
from qeeg_pipeline.features.registry import FEATURE_SET_VERSION
from qeeg_pipeline.models.fusion import build_model
from qeeg_pipeline.montage import Montage
from qeeg_pipeline.training.data import EpochDataset, Standardiser, SubjectArrays, load_subject_arrays
from qeeg_pipeline.training.labels import encode
from qeeg_pipeline.training.splits import SplitSpec, check_no_leakage
from qeeg_pipeline.utils.seeding import seed_worker, set_seed
from qeeg_pipeline.utils.tracking import git_info

logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT = 1
MINIMISED_MONITORS = {"log_loss", "ece", "brier"}
ALLOWED_MONITORS = {"accuracy", "macro_f1", "macro_precision", "macro_recall"} | MINIMISED_MONITORS


class CheckpointError(RuntimeError):
    """A checkpoint does not match the montage / features in use, or is malformed."""


@dataclass
class TrainResult:
    best_epoch: int
    best_metric: float
    monitor: str
    history: list[dict[str, Any]]
    checkpoint_path: str | None
    val_subjects: list[str]
    val_probs: np.ndarray          # subject-level (S, C), from the best epoch
    val_logits_epoch: np.ndarray   # epoch-level logits at the best epoch (for temperature scaling)
    val_y_epoch: np.ndarray
    seconds: float
    stopped_early: bool
    metrics: dict[str, Any] = field(default_factory=dict)


def make_loader(ds: EpochDataset, batch_size: int, shuffle: bool, seed: int, num_workers: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, worker_init_fn=seed_worker,
                      num_workers=num_workers, drop_last=False)


def class_weights(counts: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights normalised to mean 1 (classes absent from training get weight 1)."""
    counts = np.asarray(counts, dtype=np.float64)
    w = np.where(counts > 0, counts.sum() / (len(counts) * np.maximum(counts, 1)), 1.0)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def checkpoint_metadata(cfg: ProjectConfig, montage: Montage, ds: EpochDataset, any_subject: SubjectArrays,
                        standardiser: Standardiser, branches: list[str], class_names: list[str], seed: int,
                        extra: dict[str, Any] | None = None) -> dict[str, Any]:
    sf = any_subject.features
    return {
        "checkpoint_format": CHECKPOINT_FORMAT, "montage_name": montage.name, "channels": list(montage.channels),
        "channel_hash": montage.channel_hash, "sampling_rate_hz": sf.sfreq, "epoch_length_s": sf.epoch_length_s,
        "n_times": ds.n_times, "n_channels": ds.n_channels, "n_node_features": ds.n_node_features,
        "n_nodes": ds.n_nodes, "node_definition": sf.node_definition, "graph_node_names": list(sf.graph_node_names),
        "cortical": sf.info.get("cortical"),
        "n_bands": int(ds.adj.shape[1]), "node_names": sf.node_names, "band_names": sf.band_names,
        "feature_set_version": FEATURE_SET_VERSION, "preprocess_config_hash": sf.preprocess_config_hash,
        "features_config_hash": sf.features_config_hash, "config_hash": cfg.hash, "class_names": list(class_names),
        "branches": list(branches), "standardiser": standardiser.to_dict(), "seed": seed, "git": git_info(),
        "synthetic": bool(sf.synthetic), "model_config": cfg.model.model_dump(mode="json"),
        "label_source": cfg.train.label_source, "label_provenance": cfg.train.label_provenance, **(extra or {}),
    }


def save_checkpoint(path: str | Path, model: nn.Module, metadata: dict[str, Any], *, optimizer: torch.optim.Optimizer | None = None,
                    epoch: int | None = None, history: list[dict[str, Any]] | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state = {"metadata": metadata, "model_state": model.state_dict(), "epoch": epoch, "history": history or []}
    if optimizer is not None:
        state["optimizer_state"] = optimizer.state_dict()
    torch.save(state, p)
    return p


def load_checkpoint(path: str | Path, cfg: ProjectConfig, montage: Montage, *, strict_features: bool = True,
                    map_location: str = "cpu") -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    """Rebuild the model from the checkpoint's own metadata; refuse a montage / feature mismatch."""
    p = Path(path)
    if not p.exists():
        raise CheckpointError(f"checkpoint not found: {p}")
    state = torch.load(p, map_location=map_location, weights_only=False)
    meta = state.get("metadata")
    if not meta or meta.get("checkpoint_format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{p.name}: missing or incompatible checkpoint metadata")
    if meta["channel_hash"] != montage.channel_hash:
        raise CheckpointError(f"{p.name} was trained on montage '{meta['montage_name']}' ({meta['n_channels']} channels, hash "
                              f"{meta['channel_hash']}); refusing to run on '{montage.name}' ({montage.n_channels} channels, "
                              f"hash {montage.channel_hash})")
    if strict_features:
        if meta["feature_set_version"] != FEATURE_SET_VERSION:
            raise CheckpointError(f"{p.name}: feature set version {meta['feature_set_version']} != {FEATURE_SET_VERSION}")
        if meta["features_config_hash"] != cfg.features_hash_for(montage):
            raise CheckpointError(f"{p.name}: features config hash {meta['features_config_hash']} != current "
                                  f"{cfg.features_hash_for(montage)} (features must be re-extracted or the config restored)")
    from qeeg_pipeline.config.schema import ModelConfig
    model_cfg = ModelConfig.model_validate(meta["model_config"])
    model = build_model(model_cfg, n_channels=meta["n_channels"], n_times=meta["n_times"],
                        n_node_features=meta["n_node_features"], branches=meta["branches"],
                        n_nodes=meta.get("n_nodes", meta["n_channels"]))
    model.load_state_dict(state["model_state"])
    model.eval()
    return model, meta, state


# ---- the trainer ---------------------------------------------------------------------------------------
class Trainer:
    def __init__(self, cfg: ProjectConfig, model: nn.Module, *, n_classes: int, class_counts: np.ndarray,
                 run_dir: str | Path, tag: str, seed: int) -> None:
        self.cfg, self.model, self.tag, self.seed = cfg, model, tag, seed
        self.run_dir = Path(run_dir)
        self.device = torch.device(cfg.train.device if (cfg.train.device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.model.to(self.device)
        self.n_classes = n_classes
        weights = class_weights(class_counts) if cfg.train.class_imbalance == "class_weights" else None
        self.criterion = nn.CrossEntropyLoss(weight=weights.to(self.device) if weights is not None else None)
        tc = cfg.train
        lr = tc.optimizer.lr or 1e-3
        wd = tc.optimizer.weight_decay or 0.0
        self.optimizer: torch.optim.Optimizer
        if tc.optimizer.name.lower() == "adamw":
            self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        elif tc.optimizer.name.lower() == "adam":
            self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        elif tc.optimizer.name.lower() == "sgd":
            self.optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
        else:
            raise ValueError(f"unknown optimizer '{tc.optimizer.name}'")
        self.max_epochs = tc.max_epochs or 10
        self.scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.max_epochs)
                          if tc.scheduler == "cosine" else None)
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = {k: v.to(self.device) for k, v in batch.items() if k in ("epochs", "node", "adj")}
        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            logits = self.model(inputs)["logits"]
            loss = self.criterion(logits, batch["y"].to(self.device))
        return logits, loss

    def predict_logits(self, ds: EpochDataset, batch_size: int = 256) -> np.ndarray:
        self.model.eval()
        out = []
        with torch.no_grad():
            for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
                inputs = {k: v.to(self.device) for k, v in batch.items() if k in ("epochs", "node", "adj")}
                out.append(self.model(inputs)["logits"].float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.n_classes))

    def evaluate(self, ds: EpochDataset, class_names: list[str]) -> tuple[dict[str, Any], np.ndarray, list[str], np.ndarray]:
        logits = self.predict_logits(ds)
        probs = softmax(logits)
        ids, subj_probs = aggregate_epochs(probs, ds.subjects, self.cfg.model.subject_aggregation)
        subj_y = np.array([int(ds.y[np.where(ds.subjects == s)[0][0]]) for s in ids])
        return subject_metrics(subj_y, subj_probs, class_names), subj_probs, ids, logits

    def fit(self, train_ds: EpochDataset, val_ds: EpochDataset | None, class_names: list[str], *,
            metadata: dict[str, Any], epochs: int | None = None, resume_from: str | Path | None = None) -> TrainResult:
        tc = self.cfg.train
        set_seed(self.seed)
        loader = make_loader(train_ds, tc.batch_size or 32, shuffle=True, seed=self.seed, num_workers=tc.num_workers)  # not-a-channel-count
        history: list[dict[str, Any]] = []
        start_epoch, best_metric, best_epoch, bad_epochs = 0, -math.inf, -1, 0
        ckpt_path = self.run_dir / f"{self.tag}_best.pt"
        last_path = self.run_dir / f"{self.tag}_last.pt"
        if resume_from is not None:
            state = torch.load(resume_from, map_location=self.device, weights_only=False)
            if state["metadata"]["channel_hash"] != metadata["channel_hash"]:
                raise CheckpointError("cannot resume: montage differs")
            self.model.load_state_dict(state["model_state"])
            if "optimizer_state" in state:
                self.optimizer.load_state_dict(state["optimizer_state"])
            history = list(state.get("history", []))
            start_epoch = int(state.get("epoch", -1)) + 1
            if history:
                sign = -1.0 if tc.monitor in MINIMISED_MONITORS else 1.0
                best = max(history, key=lambda h: sign * h.get(f"val_{tc.monitor}", -math.inf * sign))
                best_metric, best_epoch = sign * best.get(f"val_{tc.monitor}", -math.inf * sign), best["epoch"]
            logger.info("resumed %s from epoch %d", self.tag, start_epoch)
        n_epochs = epochs or self.max_epochs
        best_val: tuple[np.ndarray, list[str], np.ndarray, dict[str, Any]] | None = None
        t_start = time.perf_counter()
        stopped_early = False
        log_path = self.run_dir / f"{self.tag}_history.jsonl"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(start_epoch, n_epochs):
            self.model.train()
            total, n_batches, t0 = 0.0, 0, time.perf_counter()
            for batch in loader:
                self.optimizer.zero_grad(set_to_none=True)
                _, loss = self._step(batch)
                self.scaler.scale(loss).backward()
                if tc.grad_clip:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                total += float(loss.detach())
                n_batches += 1
            if self.scheduler is not None:
                self.scheduler.step()
            row: dict[str, Any] = {"epoch": epoch, "train_loss": total / max(n_batches, 1),
                                   "lr": self.optimizer.param_groups[0]["lr"], "seconds": round(time.perf_counter() - t0, 2)}
            if val_ds is not None and len(val_ds):
                m, subj_probs, ids, logits = self.evaluate(val_ds, class_names)
                row.update({f"val_{k}": m[k] for k in ("accuracy", "macro_f1", "log_loss", "ece")})
                if tc.monitor not in ALLOWED_MONITORS:
                    raise ValueError(f"train.monitor must be one of {sorted(ALLOWED_MONITORS)}")
                metric = -m[tc.monitor] if tc.monitor in MINIMISED_MONITORS else m[tc.monitor]   # always maximise
                if metric > best_metric:
                    best_metric, best_epoch, bad_epochs = metric, epoch, 0
                    best_val = (subj_probs, ids, logits, m)
                    save_checkpoint(ckpt_path, self.model, {**metadata, "best_epoch": epoch, f"val_{tc.monitor}": metric},
                                    epoch=epoch, history=history + [row])
                else:
                    bad_epochs += 1
            else:
                best_epoch, best_metric = epoch, float("nan")
            history.append(row)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            save_checkpoint(last_path, self.model, metadata, optimizer=self.optimizer, epoch=epoch, history=history)
            logger.info("%s epoch %d: loss %.4f%s", self.tag, epoch, row["train_loss"],
                        f", val {tc.monitor} {row.get(f'val_{tc.monitor}', float('nan')):.3f}" if val_ds is not None else "")
            if val_ds is not None and tc.early_stopping_patience and bad_epochs >= tc.early_stopping_patience:
                stopped_early = True
                logger.info("%s: early stopping at epoch %d (best %d)", self.tag, epoch, best_epoch)
                break
        if val_ds is None or best_val is None:
            save_checkpoint(ckpt_path, self.model, {**metadata, "best_epoch": best_epoch}, epoch=best_epoch, history=history)
            probs, ids, logits, m = np.zeros((0, self.n_classes)), [], np.zeros((0, self.n_classes)), {}
        else:
            probs, ids, logits, m = best_val
        return TrainResult(best_epoch=best_epoch, best_metric=float(best_metric), monitor=tc.monitor, history=history,
                           checkpoint_path=str(ckpt_path), val_subjects=list(ids), val_probs=probs, val_logits_epoch=logits,
                           val_y_epoch=val_ds.y.numpy() if val_ds is not None else np.zeros(0, np.int64),
                           seconds=round(time.perf_counter() - t_start, 1), stopped_early=stopped_early, metrics=m)


def checkpoint_problem(path: str | Path, cfg: ProjectConfig, montage: Montage) -> str | None:
    """Why this checkpoint cannot be served with this configuration (montage, feature set, feature config,
    preprocessing, cortical operator), or None. Inference would refuse the same things run by run."""
    try:
        _, meta, _ = load_checkpoint(path, cfg, montage)
    except CheckpointError as exc:
        return str(exc)
    if meta["preprocess_config_hash"] != cfg.preprocess_hash_for(montage):
        return (f"{Path(path).name} was trained on differently preprocessed data (hash {meta['preprocess_config_hash']}, "
                f"current {cfg.preprocess_hash_for(montage)}); retrain it")
    from qeeg_pipeline.cortical import CorticalError, get_operator
    wanted = (meta.get("cortical") or {}).get("operator_hash")
    if cfg.features.node_definition == "cortical":
        try:
            current = get_operator(montage, cfg.features.cortical).content_hash
        except CorticalError as exc:
            return str(exc)
        if wanted != current:
            return f"{Path(path).name} was trained with cortical operator {wanted}, the current one is {current}; retrain it"
    return None


# ---- cross-validation runner ------------------------------------------------------------------------------
def prepare_fold(features_dir: str | Path, train_ids: list[str], eval_ids: list[str], labels_int: dict[str, int],
                 *, max_epochs_train: int | None = None, seed: int = 0, band_mode: str | None = None,
                 ) -> tuple[EpochDataset, EpochDataset, Standardiser, SubjectArrays]:
    """Datasets of one fold. ``max_epochs_train`` caps the epochs per TRAINING subject (evaluation always uses every
    epoch); ``band_mode`` pre-combines the adjacency bands like the GCN does (data.reduce_bands)."""
    arrays_tr = load_subject_arrays(features_dir, train_ids, max_epochs=max_epochs_train, seed=seed, band_mode=band_mode)
    std = Standardiser().fit(arrays_tr, train_ids)
    train_ds = EpochDataset(arrays_tr, labels_int, std, subject_order=list(train_ids))
    arrays_ev = load_subject_arrays(features_dir, eval_ids, band_mode=band_mode)
    eval_ds = EpochDataset(arrays_ev, labels_int, std, subject_order=list(eval_ids))
    return train_ds, eval_ds, std, next(iter(arrays_tr.values()))


def run_cross_validation(cfg: ProjectConfig, montage: Montage, features_dir: str | Path, labels, spec: SplitSpec,
                         class_names: list[str], *, branches: list[str], run_dir: str | Path, tag: str,
                         seed: int | None = None, evaluate_test: bool = True) -> dict[str, Any]:
    """Train one model per fold on the fold's training subjects, select on its validation subjects, then
    (optionally) fit once on all development subjects for a fixed number of epochs and evaluate the
    held-out test subjects exactly once."""
    from qeeg_pipeline.evaluation.metrics import TemperatureScaler, bootstrap_ci, fold_summary, macro_f1_metric
    check_no_leakage(spec)
    seed = cfg.train.random_seed if seed is None else seed
    labels_int = dict(zip(labels.index, encode(labels, class_names)))
    run_dir = Path(run_dir)
    fold_results: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    temps: list[float] = []
    pooled_logits: list[np.ndarray] = []
    pooled_y: list[np.ndarray] = []
    oof: dict[str, list[float]] = {}          # every development subject predicted once, by the fold that held it out
    gcn = cfg.model.branches.get("gcn")
    fold_opts: dict[str, Any] = {"max_epochs_train": cfg.train.max_epochs_per_subject, "seed": seed,
                                 "band_mode": gcn.band_mode if gcn is not None else None}
    for f in spec.folds:
        train_ds, val_ds, std, any_sub = prepare_fold(features_dir, f.train, f.val, labels_int, **fold_opts)
        set_seed(seed + f.index)
        model = build_model(cfg.model, n_channels=train_ds.n_channels, n_times=train_ds.n_times,
                            n_node_features=train_ds.n_node_features, branches=branches,
                            n_nodes=train_ds.n_nodes)
        meta = checkpoint_metadata(cfg, montage, train_ds, any_sub, std, branches, class_names, seed + f.index,
                                   extra={"fold": f.index, "tag": tag, "train_subjects": f.train, "val_subjects": f.val})
        trainer = Trainer(cfg, model, n_classes=len(class_names), class_counts=train_ds.class_counts(len(class_names)),
                          run_dir=run_dir, tag=f"{tag}_fold{f.index}", seed=seed + f.index)
        res = trainer.fit(train_ds, val_ds, class_names, metadata=meta)
        ts = TemperatureScaler().fit(res.val_logits_epoch, res.val_y_epoch) if len(res.val_y_epoch) else None
        temps.append(ts.temperature if ts else 1.0)
        if len(res.val_y_epoch):
            pooled_logits.append(res.val_logits_epoch)
            pooled_y.append(res.val_y_epoch)
        oof.update({s: res.val_probs[i].round(6).tolist() for i, s in enumerate(res.val_subjects)})
        fold_metrics.append(res.metrics)
        fold_results.append({"fold": f.index, "best_epoch": res.best_epoch, "best_metric": res.best_metric,
                             "seconds": res.seconds, "stopped_early": res.stopped_early, "n_epochs_run": len(res.history),
                             "checkpoint": res.checkpoint_path, "temperature": temps[-1],
                             "metrics": {k: res.metrics[k] for k in ("accuracy", "macro_f1", "log_loss", "ece", "brier")}})
        logger.info("%s fold %d: best epoch %d, val macro-F1 %.3f (%.0f s)", tag, f.index, res.best_epoch,
                    res.metrics.get("macro_f1", float("nan")), res.seconds)
    # I-014: one temperature fitted on the pooled out-of-fold validation logits (more data than any single fold);
    # the per-fold median is kept for comparison. The rule is fixed in config before the test set is touched.
    t_pooled = (TemperatureScaler().fit(np.concatenate(pooled_logits), np.concatenate(pooled_y)).temperature
                if pooled_logits else 1.0)
    t_median = float(np.median(temps)) if temps else 1.0
    t_used = t_pooled if cfg.train.temperature_rule == "pooled" else t_median
    out: dict[str, Any] = {"tag": tag, "branches": branches, "folds": fold_results, "cv": fold_summary(fold_metrics),
                           "fold_metrics": fold_metrics, "n_parameters": model.n_parameters(),
                           "oof_probabilities": oof,
                           "temperature": {"rule": cfg.train.temperature_rule, "used": t_used, "pooled": t_pooled,
                                           "median_fold": t_median, "per_fold": temps}}
    if evaluate_test and spec.test:
        best_epochs = [int(r["best_epoch"]) for r in fold_results]
        n_epochs = (int(np.median(best_epochs)) + 1) if cfg.train.test_epochs == "median_best" else (cfg.train.max_epochs or 10)
        dev = spec.dev
        train_ds, test_ds, std, any_sub = prepare_fold(features_dir, dev, spec.test, labels_int, **fold_opts)
        set_seed(seed)
        model = build_model(cfg.model, n_channels=train_ds.n_channels, n_times=train_ds.n_times,
                            n_node_features=train_ds.n_node_features, branches=branches,
                            n_nodes=train_ds.n_nodes)
        meta = checkpoint_metadata(cfg, montage, train_ds, any_sub, std, branches, class_names, seed,
                                   extra={"fold": "final", "tag": tag, "train_subjects": dev, "fixed_epochs": n_epochs,
                                          "temperature": t_used, "temperature_rule": cfg.train.temperature_rule})
        trainer = Trainer(cfg, model, n_classes=len(class_names), class_counts=train_ds.class_counts(len(class_names)),
                          run_dir=run_dir, tag=f"{tag}_final", seed=seed)
        trainer.fit(train_ds, None, class_names, metadata=meta, epochs=n_epochs)   # no validation: test is untouched
        m, probs, ids, logits = trainer.evaluate(test_ds, class_names)
        y = np.array([labels_int[s] for s in ids])
        probs_cal = aggregate_epochs(softmax(logits / t_used), test_ds.subjects, cfg.model.subject_aggregation)[1]
        out["test"] = m
        out["test_calibrated"] = subject_metrics(y, probs_cal, class_names)
        out["test_macro_f1_ci"] = bootstrap_ci(y, probs, macro_f1_metric, n_boot=500, seed=seed)
        out["test_probabilities"] = {s: probs[i].round(4).tolist() for i, s in enumerate(ids)}
        out["test_probabilities_calibrated"] = {s: probs_cal[i].round(4).tolist() for i, s in enumerate(ids)}
        out["final"] = {"epochs": n_epochs, "temperature": t_used, "checkpoint": str(run_dir / f"{tag}_final_best.pt")}
        logger.info("%s test: macro-F1 %.3f (acc %.3f, ECE %.3f -> %.3f after temperature %.2f, %s)", tag, m["macro_f1"],
                    m["accuracy"], m["ece"], out["test_calibrated"]["ece"], t_used, cfg.train.temperature_rule)
    (run_dir / f"{tag}_results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out
