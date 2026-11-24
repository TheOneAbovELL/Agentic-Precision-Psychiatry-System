"""The biotype registry (decision D-018): the single list of class ids and their source-backed descriptions.

``knowledge_base/biotypes.yaml`` defines the six Tozzi et al. (Nat Med 2024) biotypes. Every other part of the
project asks this module for class ids and names instead of keeping its own list:

* configuration: ``class_names(cfg)`` returns ``model.class_names`` when a run restricts the classes, otherwise
  the registry's ids, and refuses ids the registry does not know;
* the synthetic generator, label providers, knowledge base, report and UI are checked against it by
  ``consistency_problems`` and by ``tests/test_biotype_registry.py``.

The registry also states, per class, how much of the source definition a resting-state, scalp-level EEG
adaptation could recover (``eeg_recoverability``). That judgement is the project's assumption and is shown next
to every prediction of a task-dependent class.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from qeeg_pipeline.paths import REPO_ROOT

DEFAULT_REGISTRY = "knowledge_base/biotypes.yaml"
Recoverability = Literal["resting_plausible", "partially_plausible", "task_dependent", "data_derived"]


class RegistryError(ValueError):
    """The registry is malformed, or another component disagrees with it."""


class Biotype(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    label: str                                  # the source's formal name, e.g. "DC+SC+AC+"
    display_name: str
    description: str
    circuits: list[str]
    defining_measure: str
    definition_condition: Literal["task_free", "task_evoked", "task_free_and_task_evoked"]
    task: str | None = None
    eeg_recoverability: Recoverability
    n_in_source: int = Field(ge=0)
    source_ref: str

    @property
    def task_dependent(self) -> bool:
        return self.eeg_recoverability == "task_dependent"


class BiotypeRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    source: dict[str, str]
    eeg_adaptation: dict[str, str]
    recoverability_levels: dict[str, str]
    biotypes: list[Biotype] = Field(min_length=2)
    path: str = ""

    @model_validator(mode="after")
    def _check(self) -> BiotypeRegistry:
        ids = [b.id for b in self.biotypes]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate biotype ids in {ids}")
        missing = {b.eeg_recoverability for b in self.biotypes} - set(self.recoverability_levels)
        if missing:
            raise ValueError(f"recoverability levels {sorted(missing)} are used but not described")
        return self

    @property
    def ids(self) -> list[str]:
        return [b.id for b in self.biotypes]

    def get(self, biotype_id: str) -> Biotype:
        for b in self.biotypes:
            if b.id == biotype_id:
                return b
        raise RegistryError(f"unknown biotype '{biotype_id}'; the registry defines {self.ids}")

    def recoverability_note(self, biotype_id: str) -> str:
        b = self.get(biotype_id)
        return self.recoverability_levels[b.eeg_recoverability]

    def public(self) -> dict[str, Any]:
        """What the API and UI show: everything except the local file path."""
        return self.model_dump(exclude={"path"})


@lru_cache(maxsize=8)
def _load(path: str) -> BiotypeRegistry:
    p = Path(path)
    if not p.exists():
        raise RegistryError(f"biotype registry not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return BiotypeRegistry(**raw, path=str(p))
    except (yaml.YAMLError, ValueError) as exc:
        raise RegistryError(f"{p.name}: {exc}") from exc


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> BiotypeRegistry:
    p = Path(path)
    return _load(str(p if p.is_absolute() else REPO_ROOT / p))


def class_names(cfg: Any) -> list[str]:
    """The ordered class ids for a run: ``model.class_names`` if set (a run may use a subset), else the registry."""
    reg = load_registry(getattr(cfg.model, "class_registry", DEFAULT_REGISTRY))
    names = list(cfg.model.class_names) if cfg.model.class_names else reg.ids
    unknown = [n for n in names if n not in reg.ids]
    if unknown:
        raise RegistryError(f"class names {unknown} are not in the biotype registry {reg.ids}")
    if len(names) != cfg.model.n_classes:
        raise RegistryError(f"{len(names)} class names but model.n_classes = {cfg.model.n_classes}")
    return names


def consistency_problems(registry: BiotypeRegistry, *, kb_ids: list[str] | None = None,
                         synthetic_ids: list[str] | None = None, config_ids: list[str] | None = None) -> list[str]:
    """Every way another component disagrees with the registry (empty list = consistent)."""
    problems = []
    if kb_ids is not None and sorted(kb_ids) != sorted(registry.ids):
        problems.append(f"knowledge-base profiles {sorted(kb_ids)} != registry {sorted(registry.ids)}")
    for name, ids in (("synthetic archetypes", synthetic_ids), ("model.class_names", config_ids)):
        if ids:
            extra = [i for i in ids if i not in registry.ids]
            if extra:
                problems.append(f"{name} {extra} are not registry biotypes")
    return problems
