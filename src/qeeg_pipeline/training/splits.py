"""WU-16: subject-level splits - a held-out test set plus stratified K-fold cross-validation on the rest.

Rules (Master Prompt §3): a subject appears in exactly one of train / validation / test; nothing that
learns a parameter may see validation or test subjects; the test set is used once. Splits are saved
to JSON with the seed and class balance so a run can be reproduced exactly.

Tiny-class rule: if any class has fewer than ``min_subjects_per_class`` subjects in total, the split
refuses (that class cannot be evaluated); if a class has fewer subjects than folds in the development
set, stratification is replaced by plain K-fold and this is recorded in the spec and logged.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

logger = logging.getLogger(__name__)


class SplitError(ValueError):
    """A split cannot be made or is inconsistent."""


class LeakageError(AssertionError):
    """A subject (or duplicate recording) appears on more than one side of a split."""


@dataclass
class Fold:
    index: int
    train: list[str]
    val: list[str]


@dataclass
class SplitSpec:
    seed: int
    test_fraction: float
    n_folds: int
    class_names: list[str]
    test: list[str]
    folds: list[Fold]
    stratified: bool
    notes: list[str] = field(default_factory=list)
    class_balance: dict[str, dict[str, int]] = field(default_factory=dict)   # split name -> class -> count

    @property
    def dev(self) -> list[str]:
        return sorted(set(s for f in self.folds for s in f.train + f.val))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SplitSpec:
        d = dict(d)
        d["folds"] = [Fold(**f) for f in d["folds"]]
        return cls(**d)


def _balance(ids: Iterable[str], labels: pd.Series, class_names: list[str]) -> dict[str, int]:
    sub = labels.loc[list(ids)]
    return {c: int((sub == c).sum()) for c in class_names}


@dataclass
class ClassPolicyResult:
    labels: pd.Series
    class_names: list[str]
    actions: list[dict[str, Any]]


def apply_small_class_policy(labels: pd.Series, class_names: list[str], *, min_subjects: int, policy: str
                             ) -> ClassPolicyResult:
    """D-024: what happens to a class with fewer than ``min_subjects`` subjects (e.g. NTCC-CA-, n = 15 of 801 in
    the source study). ``refuse`` raises; ``drop`` removes the class and its subjects; ``merge:<id>`` relabels its
    subjects as ``<id>``. Every action is returned so the run bundle and the report can state it."""
    labels = labels.astype(str)
    counts = labels.value_counts()
    small = [c for c in class_names if counts.get(c, 0) < min_subjects]
    actions: list[dict[str, Any]] = []
    if not small:
        return ClassPolicyResult(labels, list(class_names), actions)
    if policy == "refuse":
        raise SplitError(f"classes {small} have fewer than {min_subjects} subjects; cannot split "
                         f"(counts: {counts.to_dict()}); set train.split.small_class_policy to drop or merge:<class>")
    if policy == "drop":
        keep = [c for c in class_names if c not in small]
        for c in small:
            actions.append({"action": "dropped", "class": c, "n_subjects": int(counts.get(c, 0)),
                            "reason": f"fewer than {min_subjects} subjects"})
        out = labels[labels.isin(keep)]
        logger.warning("small-class policy: dropped %s", [(a["class"], a["n_subjects"]) for a in actions])
        return ClassPolicyResult(out, keep, actions)
    target = policy.split(":", 1)[1]
    if target not in class_names or target in small:
        raise SplitError(f"merge target '{target}' must be a class with at least {min_subjects} subjects")
    out = labels.copy()
    for c in small:
        actions.append({"action": "merged", "class": c, "into": target, "n_subjects": int(counts.get(c, 0)),
                        "reason": f"fewer than {min_subjects} subjects"})
        out[out == c] = target
    logger.warning("small-class policy: merged %s into %s", [a["class"] for a in actions], target)
    return ClassPolicyResult(out, [c for c in class_names if c not in small], actions)


def make_splits(labels: pd.Series, class_names: list[str], *, test_fraction: float, n_folds: int, seed: int,
                min_subjects_per_class: int = 2, fixed_test: list[str] | None = None) -> SplitSpec:
    """``labels``: subject_id-indexed class names. Returns a stratified held-out test set and K folds."""
    labels = labels.astype(str)
    ids = np.array(sorted(labels.index))
    y = labels.loc[ids].to_numpy()
    counts = pd.Series(y).value_counts()
    tiny = [c for c in class_names if counts.get(c, 0) < min_subjects_per_class]
    if tiny:
        raise SplitError(f"classes {tiny} have fewer than {min_subjects_per_class} subjects; cannot split "
                         f"(counts: {counts.to_dict()})")
    rng = np.random.default_rng(seed)
    notes: list[str] = []

    # held-out test: per class, round(fraction * n) subjects, at least one per class - or the caller's fixed list
    # (subtype discovery draws the test set BEFORE it clusters, so the labels were fitted without these subjects)
    test: list[str] = []
    if fixed_test is not None:
        unknown = sorted(set(fixed_test) - set(ids))
        if unknown:
            raise SplitError(f"fixed test subjects without a label: {unknown[:5]}")
        notes.append(f"test set fixed by the caller ({len(fixed_test)} subjects)")
    for c in ([] if fixed_test is not None else class_names):
        members = ids[y == c]
        n_test = max(1, int(round(test_fraction * len(members)))) if test_fraction > 0 else 0
        if n_test >= len(members):
            n_test = len(members) - 1
            notes.append(f"class {c}: only {len(members)} subjects, keeping 1 in the development set")
        test.extend(rng.choice(members, size=n_test, replace=False).tolist())
    test = sorted(fixed_test) if fixed_test is not None else sorted(test)
    dev = np.array([s for s in ids if s not in set(test)])
    y_dev = labels.loc[dev].to_numpy()

    dev_counts = pd.Series(y_dev).value_counts()
    stratified = all(dev_counts.get(c, 0) >= n_folds for c in class_names)
    if not stratified:
        small = {c: int(dev_counts.get(c, 0)) for c in class_names if dev_counts.get(c, 0) < n_folds}
        notes.append(f"classes {small} have fewer development subjects than folds ({n_folds}); using plain KFold")
        logger.warning(notes[-1])
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        iterator = splitter.split(dev)
    else:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        iterator = splitter.split(dev, y_dev)
    folds = [Fold(i, sorted(dev[tr].tolist()), sorted(dev[va].tolist())) for i, (tr, va) in enumerate(iterator)]

    spec = SplitSpec(seed=seed, test_fraction=test_fraction, n_folds=n_folds, class_names=list(class_names),
                     test=test, folds=folds, stratified=stratified, notes=notes)
    spec.class_balance = {"all": _balance(ids, labels, class_names), "test": _balance(test, labels, class_names),
                          "dev": _balance(dev, labels, class_names),
                          **{f"fold{f.index}_val": _balance(f.val, labels, class_names) for f in folds}}
    check_no_leakage(spec)
    logger.info("splits: %d subjects -> test %d, dev %d in %d %s folds (seed %d)", len(ids), len(test), len(dev),
                n_folds, "stratified" if stratified else "plain", seed)
    return spec


def check_no_leakage(spec: SplitSpec, epoch_subjects: Iterable[str] | None = None,
                     content_hashes: pd.Series | None = None) -> None:
    """Raise ``LeakageError`` if any subject (or duplicate recording) is on two sides of a split.

    ``epoch_subjects``: the subject id of every epoch-level row that will be fed to a model (checks that
    no epoch of a test subject can be in the development set and vice versa, by construction of the ids).
    ``content_hashes``: subject_id-indexed recording content hashes; two subjects with equal content
    across different splits are a hidden duplicate.
    """
    test = set(spec.test)
    dev = set(spec.dev)
    if test & dev:
        raise LeakageError(f"subjects in both test and development sets: {sorted(test & dev)[:10]}")
    for f in spec.folds:
        tr, va = set(f.train), set(f.val)
        if tr & va:
            raise LeakageError(f"fold {f.index}: subjects in both train and val: {sorted(tr & va)[:10]}")
        if (tr | va) != dev:
            raise LeakageError(f"fold {f.index}: train+val does not equal the development set")
        if (tr | va) & test:
            raise LeakageError(f"fold {f.index}: test subjects inside the fold")
    if epoch_subjects is not None:
        es = set(epoch_subjects)
        unknown = es - test - dev
        if unknown:
            raise LeakageError(f"epochs belong to subjects outside the split: {sorted(unknown)[:10]}")
    if content_hashes is not None:
        h = content_hashes.dropna()
        for _, group in h.groupby(h):
            members = list(group.index)
            if len(members) > 1:
                sides = {("test" if m in test else "dev") for m in members}
                if len(sides) > 1:
                    raise LeakageError(f"duplicate recording content across splits: {members}")


def save_splits(spec: SplitSpec, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(spec.to_dict(), indent=1), encoding="utf-8")
    return p


def load_splits(path: str | Path) -> SplitSpec:
    spec = SplitSpec.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    check_no_leakage(spec)
    return spec


def shuffle_labels(labels: pd.Series, seed: int) -> pd.Series:
    """Label-shuffle control: same label multiset, random assignment to subjects."""
    rng = np.random.default_rng(seed)
    values = labels.to_numpy().copy()
    rng.shuffle(values)
    return pd.Series(values, index=labels.index, name=labels.name)
