"""WU-25: the subtype knowledge base - schema-validated, typed, and mode-aware.

* ``development`` mode accepts PLACEHOLDER / DRAFT content, logs loudly, and marks every output for
  watermarking.
* ``clinical_review`` mode refuses the file unless the root, every profile and every reference are
  VERIFIED. There is no override flag: unverified content cannot enter that mode.

Content rule (Master Prompt §3): nothing in a profile may be invented. The shipped file is a placeholder
whose "biomarkers" describe the ARTIFICIAL synthetic archetypes so the plumbing can be exercised;
``docs/knowledge_base_howto.md`` explains how the owner fills it from the authoritative source.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Literal

import jsonschema
from pydantic import BaseModel, ConfigDict, Field, model_validator

from qeeg_pipeline.paths import REPO_ROOT

logger = logging.getLogger(__name__)

Mode = Literal["development", "clinical_review"]
PLACEHOLDER_MARK = "[PLACEHOLDER"
REFERENCE_PENDING = "[REFERENCE PENDING]"


class KnowledgeBaseError(RuntimeError):
    """The knowledge base is invalid, or not allowed in the requested mode.
    (RuntimeError, not ValueError, so pydantic does not wrap it when a model validator raises it.)"""


class Biomarker(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature: str
    direction: Literal["increased", "decreased"]
    region_or_pair: str
    band: str | None = None
    threshold_z: float | None = None
    note: str = ""


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    citation: str
    verified: bool
    verified_by: str | None = None
    verified_on: str | None = None


class SubtypeProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    name: str
    status: Literal["PLACEHOLDER", "DRAFT", "VERIFIED"]
    characteristic_biomarkers: list[Biomarker] = Field(min_length=1)
    interpretation: str
    pharmacotherapy_class: str
    tms_target_modality: str
    psychotherapy_type: str
    references: list[Reference] = Field(min_length=1)
    notes: str = ""

    @property
    def treatment_terms(self) -> list[str]:
        """The only treatment strings an agent output may contain (checked by the validator)."""
        return [self.pharmacotherapy_class, self.tms_target_modality, self.psychotherapy_type]

    @property
    def is_placeholder(self) -> bool:
        return self.status != "VERIFIED" or any(PLACEHOLDER_MARK in t for t in self.treatment_terms + [self.interpretation])


class SourceDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    reference: str
    verified_by: str | None = None
    verified_on: str | None = None


class KnowledgeBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    status: Literal["PLACEHOLDER", "DRAFT", "VERIFIED"]
    source_document: SourceDocument
    profiles: list[SubtypeProfile]
    mode: Mode = "development"
    path: str = ""
    content_hash: str = ""

    @model_validator(mode="after")
    def _mode_rule(self) -> "KnowledgeBase":
        if self.mode == "clinical_review":
            unverified = self.unverified_items()
            if unverified:
                raise KnowledgeBaseError(
                    f"clinical_review mode refused: {len(unverified)} unverified item(s), e.g. " + "; ".join(unverified[:5])
                    + ". Only a fully VERIFIED knowledge base may be used in clinical_review mode.")
        elif self.mode != "development":
            raise KnowledgeBaseError(f"unknown mode '{self.mode}' (development | clinical_review)")
        return self

    @property
    def class_names(self) -> list[str]:
        return [p.id for p in self.profiles]

    @property
    def watermark(self) -> bool:
        """True whenever outputs must carry the placeholder watermark."""
        return self.mode != "clinical_review" or self.status != "VERIFIED"

    def get_profile(self, subtype_id: str) -> SubtypeProfile:
        for p in self.profiles:
            if p.id == subtype_id:
                return p
        raise KnowledgeBaseError(f"unknown subtype '{subtype_id}'; known: {self.class_names}")

    def unverified_items(self) -> list[str]:
        items = []
        if self.status != "VERIFIED":
            items.append(f"root status {self.status}")
        if not self.source_document.verified_by or not self.source_document.verified_on:
            items.append("source_document not verified")
        for p in self.profiles:
            if p.status != "VERIFIED":
                items.append(f"profile {p.id}: status {p.status}")
            for field_name in ("interpretation", "pharmacotherapy_class", "tms_target_modality", "psychotherapy_type", "name"):
                if PLACEHOLDER_MARK in getattr(p, field_name):
                    items.append(f"profile {p.id}: {field_name} is a placeholder")
            for i, r in enumerate(p.references):
                if not r.verified or REFERENCE_PENDING in r.citation or not r.verified_by:
                    items.append(f"profile {p.id}: reference {i} not verified")
        return items


def load_knowledge_base(path: str | Path, schema_path: str | Path, mode: Mode = "development") -> KnowledgeBase:
    """Validate against the JSON schema, parse, and enforce the mode rule."""
    import hashlib

    p = Path(path) if Path(path).is_absolute() else REPO_ROOT / path
    s = Path(schema_path) if Path(schema_path).is_absolute() else REPO_ROOT / schema_path
    if not p.exists():
        raise KnowledgeBaseError(f"knowledge base not found: {p}")
    raw_text = p.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
        schema = json.loads(s.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise KnowledgeBaseError(f"{p.name}: invalid JSON ({exc})") from exc
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        msgs = [f"{'/'.join(str(x) for x in e.path) or '<root>'}: {e.message}" for e in errors[:10]]
        raise KnowledgeBaseError(f"{p.name} fails the schema:\n  " + "\n  ".join(msgs))
    try:
        kb = KnowledgeBase(**data, mode=mode, path=str(p), content_hash=hashlib.sha256(raw_text.encode()).hexdigest()[:12])
    except KnowledgeBaseError as exc:
        raise KnowledgeBaseError(f"{p.name}: {exc}") from exc
    ids = kb.class_names
    if len(set(ids)) != len(ids):
        raise KnowledgeBaseError(f"{p.name}: duplicate profile ids")
    unverified = kb.unverified_items()
    if mode == "development" and unverified:
        logger.warning("KNOWLEDGE BASE IS NOT VERIFIED (%d items, e.g. %s): development mode, every output will be "
                       "watermarked PLACEHOLDER", len(unverified), unverified[0])
    return kb


