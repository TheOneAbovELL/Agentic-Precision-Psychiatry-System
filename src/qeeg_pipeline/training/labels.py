"""WU-16: label providers.

Three ways to get a class label per subject, behind one interface:

* ``FileLabels``   - labels supplied with the data (a column of subjects.csv / metadata.csv). The only
                     provider exercised in this sprint (synthetic archetypes).
* ``RuleLabels``   - deterministic thresholds on subject-level features, to be filled from the owner's
                     authoritative subtype source (D-001 option B). Built and unit-tested on toy rules;
                     ships with NO rules. Note the circularity risk recorded in D-001.
* ``ClusterLabels``- k-means fitted on TRAINING subjects only, then applied to the rest (D-001 option C).
                     Cluster ids map to placeholder names ``cluster_k``; naming them after profiles is a
                     scientific decision the owner must make.

Class names come from config (``model.class_names``) or, later, from the subtype profile file; the
number of classes is never hard-coded.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


class LabelError(ValueError):
    """Labels are missing, inconsistent with the class list, or a provider is misused."""


class LabelProvider(Protocol):
    source: str
    class_names: list[str]

    def labels(self, subject_ids: list[str]) -> pd.Series: ...


def _check_classes(series: pd.Series, class_names: list[str]) -> pd.Series:
    unknown = sorted(set(series.dropna().astype(str)) - set(class_names))
    if unknown:
        raise LabelError(f"labels {unknown} are not in class_names {class_names}")
    missing = series[series.isna() | (series.astype(str) == "")].index.tolist()
    if missing:
        raise LabelError(f"{len(missing)} subject(s) without a label: {missing[:10]}")
    return series.astype(str)


@dataclass
class FileLabels:
    """Labels from a table column keyed by subject_id."""
    table: pd.DataFrame
    class_names: list[str]
    column: str = "group"
    source: str = "file"

    def __post_init__(self) -> None:
        if "subject_id" not in self.table.columns or self.column not in self.table.columns:
            raise LabelError(f"FileLabels needs columns 'subject_id' and '{self.column}'")
        dup = self.table[self.table.duplicated("subject_id", keep=False)]
        if len(dup) and dup.groupby("subject_id")[self.column].nunique().gt(1).any():
            raise LabelError(f"conflicting labels for subjects {sorted(dup['subject_id'].unique())[:10]}")
        self._map = self.table.drop_duplicates("subject_id").set_index("subject_id")[self.column]

    def labels(self, subject_ids: list[str]) -> pd.Series:
        unknown = [s for s in subject_ids if s not in self._map.index]
        if unknown:
            raise LabelError(f"no label row for subjects {unknown[:10]}")
        return _check_classes(self._map.loc[list(subject_ids)], self.class_names)


@dataclass
class Rule:
    name: str                                   # class name assigned when all conditions hold
    conditions: list[dict[str, Any]]            # [{"feature": str, "op": ">"|">="|"<"|"<="|"==", "value": float}]


@dataclass
class RuleLabels:
    """First matching rule wins; ``default`` (or an error) when none matches."""
    rules: list[Rule]
    class_names: list[str]
    default: str | None = None
    source: str = "rule"
    features: pd.DataFrame | None = None        # subject_id-indexed feature table the rules are evaluated on

    _OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal, "==": np.equal}

    @classmethod
    def from_file(cls, path: str | Path, class_names: list[str], features: pd.DataFrame) -> "RuleLabels":
        p = Path(path)
        spec = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix in (".yaml", ".yml") else json.loads(p.read_text(encoding="utf-8"))
        if spec.get("status", "PLACEHOLDER") != "VERIFIED":
            logger.warning("label rules in %s are not marked VERIFIED (status=%s); labels are provisional",
                           p.name, spec.get("status"))
        rules = [Rule(r["name"], r["conditions"]) for r in spec.get("rules", [])]
        return cls(rules, class_names, spec.get("default"), features=features)

    def _match(self, row: pd.Series, rule: Rule) -> bool:
        for c in rule.conditions:
            if c["feature"] not in row.index:
                raise LabelError(f"rule '{rule.name}' needs feature '{c['feature']}' which is absent")
            if c["op"] not in self._OPS:
                raise LabelError(f"rule '{rule.name}': unknown operator '{c['op']}'")
            if not self._OPS[c["op"]](row[c["feature"]], c["value"]):
                return False
        return True

    def labels(self, subject_ids: list[str]) -> pd.Series:
        if self.features is None:
            raise LabelError("RuleLabels needs a subject feature table")
        if not self.rules:
            raise LabelError("RuleLabels has no rules: the authoritative thresholds have not been supplied (D-003)")
        out = {}
        for sid in subject_ids:
            if sid not in self.features.index:
                raise LabelError(f"no feature row for subject {sid}")
            row = self.features.loc[sid]
            matches = [r.name for r in self.rules if self._match(row, r)]
            if matches:
                out[sid] = matches[0]
            elif self.default is not None:
                out[sid] = self.default
            else:
                raise LabelError(f"subject {sid} matches no rule and no default is set")
        return _check_classes(pd.Series(out, name="label"), self.class_names)

    def match_counts(self, subject_ids: list[str]) -> dict[str, int]:
        """How many rules each subject matches (0 and >1 are worth reporting)."""
        assert self.features is not None
        return {sid: sum(self._match(self.features.loc[sid], r) for r in self.rules) for sid in subject_ids}


@dataclass
class ClusterLabels:
    """k-means on standardised subject features, fitted on training subjects ONLY."""
    k: int
    seed: int = 0
    source: str = "cluster"
    class_names: list[str] = field(default_factory=list)
    _model: Any = None
    _mean: np.ndarray | None = None
    _std: np.ndarray | None = None
    fitted_on: list[str] = field(default_factory=list)
    feature_columns: list[str] = field(default_factory=list)

    def fit(self, features: pd.DataFrame, train_subjects: list[str], feature_columns: list[str] | None = None) -> "ClusterLabels":
        from sklearn.cluster import KMeans
        cols = feature_columns or [c for c in features.columns if c != "subject_id"]
        x = features.set_index("subject_id").loc[train_subjects, cols].to_numpy(dtype=np.float64)
        self._mean, self._std = x.mean(0), np.where(x.std(0) > 1e-12, x.std(0), 1.0)
        self._model = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed).fit((x - self._mean) / self._std)
        self.fitted_on, self.feature_columns = sorted(train_subjects), cols
        self.class_names = [f"cluster_{i}" for i in range(self.k)]
        return self

    def labels(self, subject_ids: list[str], features: pd.DataFrame | None = None) -> pd.Series:
        if self._model is None or features is None:
            raise LabelError("ClusterLabels must be fitted on training subjects before labelling, and needs features")
        x = features.set_index("subject_id").loc[list(subject_ids), self.feature_columns].to_numpy(dtype=np.float64)
        pred = self._model.predict((x - self._mean) / self._std)
        return pd.Series([f"cluster_{i}" for i in pred], index=list(subject_ids), name="label")


def encode(labels: pd.Series, class_names: list[str]) -> np.ndarray:
    """Class names -> integer indices in ``class_names`` order."""
    index = {c: i for i, c in enumerate(class_names)}
    return np.array([index[str(v)] for v in labels], dtype=np.int64)


def class_distribution(labels: pd.Series, class_names: list[str]) -> dict[str, int]:
    counts = labels.value_counts()
    return {c: int(counts.get(c, 0)) for c in class_names}
