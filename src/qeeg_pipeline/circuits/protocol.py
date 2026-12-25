"""The locked biotype-replication protocol (decision D-046): loader, validation and hash.

``configs/biotype_protocol.yaml`` is the single place that says how a recording becomes circuit scores and how a person
becomes one of the six Tozzi et al. (2024) biotypes. It is written before the real-data results are seen and hashed; every
result carries the hash, so a later change of rule is visible. This module only reads and checks it - the rules themselves
are data, not code.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from qeeg_pipeline.paths import REPO_ROOT

DEFAULT_PROTOCOL = "configs/biotype_protocol.yaml"
# strongest first; the evidence level of a biotype is the weakest level among its defining circuits
EVIDENCE_ORDER = ("analogue", "proxy", "exploratory", "unmeasurable")
FMRI_MEASURES = 41


class ProtocolError(ValueError):
    """The protocol file is malformed or internally inconsistent."""


class Circuit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    kind: str
    evidence: str
    fmri_features: list[str]
    fmri_regions: list[str] = []
    nodes: dict[str, list[str]] = {}
    pairs: list[list[str]] = []
    deviations: str = ""
    reason: str = ""
    task: dict[str, str] = {}
    measure: str = ""
    exploratory_proxy: dict[str, Any] | None = None


class BiotypeDef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    n_in_paper: int = Field(ge=0)
    defining: dict[str, int]


class Protocol(BaseModel):
    model_config = ConfigDict(extra="forbid")
    protocol_version: str
    frozen_on: str
    amendments: list[Any] = []
    source: dict[str, Any]
    claim_limits: list[str]
    evidence_levels: dict[str, str]
    bands: dict[str, list[float]]
    primary_condition: str
    resting_measures: dict[str, Any]
    circuit_score: str
    dysfunction_threshold_sd: float = Field(gt=0)
    min_controls_per_reference: int = Field(ge=2)
    circuits: dict[str, Circuit]
    biotypes: dict[str, BiotypeDef]
    assignment: dict[str, Any]
    gates: dict[str, Any]
    labels_of_result: list[str]
    # not part of the file: the hash of its canonical content, set by ``load_protocol``
    sha: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> Protocol:
        problems: list[str] = []
        for cid, c in self.circuits.items():
            if c.evidence not in EVIDENCE_ORDER:
                problems.append(f"circuit {cid}: unknown evidence level '{c.evidence}'")
            for a, b in c.pairs:
                for n in (a, b):
                    if n not in c.nodes:
                        problems.append(f"circuit {cid}: pair uses undefined node '{n}'")
            if c.kind == "resting_connectivity" and not c.pairs:
                problems.append(f"circuit {cid}: a resting connectivity circuit needs pairs")
        total = sum(len(c.fmri_features) for c in self.circuits.values())
        if total != FMRI_MEASURES:
            problems.append(f"the circuits list {total} fMRI measures, the paper has {FMRI_MEASURES}")
        names = [f for c in self.circuits.values() for f in c.fmri_features]
        if len(set(names)) != len(names):
            problems.append("an fMRI measure is listed under two circuits")
        for bid, bt in self.biotypes.items():
            for cid, direction in bt.defining.items():
                if cid not in self.circuits:
                    problems.append(f"biotype {bid}: unknown circuit '{cid}'")
                if direction not in (-1, 1):
                    problems.append(f"biotype {bid}: direction of {cid} must be +1 or -1")
        for band, (lo, hi) in self.bands.items():
            if not 0 < lo < hi:
                problems.append(f"band {band}: need 0 < low < high")
        method = self.assignment.get("method")
        if method not in ("posterior", "healthy_gate"):
            problems.append(f"unknown assignment method '{method}'")
        elif method == "healthy_gate" and not 0 < float(self.assignment.get("gate_false_positive", 0)) < 0.5:
            problems.append("the healthy_gate assignment method needs gate_false_positive between 0 and 0.5")
        if len(self.biotypes) != 6:
            problems.append(f"expected the six biotypes, found {len(self.biotypes)}")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    # ---- convenience -------------------------------------------------------------------------------------
    @property
    def circuit_ids(self) -> list[str]:
        return list(self.circuits)

    @property
    def resting_circuits(self) -> list[str]:
        return [cid for cid, c in self.circuits.items() if c.kind == "resting_connectivity"]

    @property
    def threshold(self) -> float:
        return self.dysfunction_threshold_sd

    def evidence_rank(self, level: str) -> int:
        return EVIDENCE_ORDER.index(level)

    def weakest(self, levels: list[str]) -> str:
        return max(levels, key=self.evidence_rank) if levels else "unmeasurable"

    def biotype_evidence(self, biotype_id: str, *, use_proxy: bool = False) -> str:
        """Weakest evidence level among a biotype's defining circuits (all circuits for the no-dysfunction biotype)."""
        skip = set(self.assignment.get("intact_excludes", []))
        defining = list(self.biotypes[biotype_id].defining) or [c for c in self.circuits if c not in skip]
        return self.weakest([self.circuit_evidence(c, use_proxy=use_proxy) for c in defining])

    def circuit_evidence(self, circuit_id: str, *, use_proxy: bool = False) -> str:
        c = self.circuits[circuit_id]
        if c.evidence == "unmeasurable" and use_proxy and c.exploratory_proxy:
            return "exploratory"
        return c.evidence

    def band_list(self) -> dict[str, list[float]]:
        return {k: list(v) for k, v in self.bands.items()}


def _canonical_hash(raw: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(raw, sort_keys=True, default=str).encode()).hexdigest()[:16]


@lru_cache(maxsize=4)
def _load(path: str) -> Protocol:
    p = Path(path)
    p = p if p.is_absolute() else REPO_ROOT / p
    if not p.is_file():
        raise ProtocolError(f"biotype protocol not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    try:
        proto = Protocol.model_validate({**raw, "sha": _canonical_hash(raw)})
    except ValueError as exc:
        raise ProtocolError(f"{p.name}: {exc}") from exc
    return proto


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> Protocol:
    """Load and validate the protocol; the returned object carries ``sha``, the hash of its content."""
    return _load(str(path))
