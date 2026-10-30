"""WU-25 / WU-46: the biotype knowledge base - schema-validated, typed, and mode-aware.

* ``development`` mode accepts PLACEHOLDER / DRAFT content, logs loudly, and marks every output for
  watermarking with the status-specific text in ``KnowledgeBase.watermark_text``.
* ``clinical_review`` mode refuses the file unless the root, every profile and every reference are
  VERIFIED and no field still carries the PLACEHOLDER or UNVERIFIED marker. There is no override flag:
  unverified content cannot enter that mode.

Content rule: nothing in a profile may be invented. The shipped file (v1, status DRAFT, decision D-019) holds
only statements from Tozzi et al. (Nat Med 2024) and marks every unsourced treatment field with the literal
``[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]``; every qEEG expectation states its ``basis`` (all are
``assumption`` today). ``docs/knowledge_base_howto.md`` explains the sign-off workflow.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import jsonschema
from pydantic import BaseModel, ConfigDict, Field, model_validator

from qeeg_pipeline.paths import REPO_ROOT

logger = logging.getLogger(__name__)

Mode = Literal["development", "clinical_review"]
PLACEHOLDER_MARK = "[PLACEHOLDER"
UNVERIFIED_MARK = "[UNVERIFIED"
UNVERIFIED_TEXT = "[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]"
REFERENCE_PENDING = "[REFERENCE PENDING]"
UNVERIFIED_MARKS = (PLACEHOLDER_MARK, UNVERIFIED_MARK)
CONTENT_FIELDS = ("interpretation", "pharmacotherapy_class", "tms_target_modality", "psychotherapy_type", "name")
WATERMARK_TEXT = {
    "PLACEHOLDER": "DEVELOPMENT - PLACEHOLDER KNOWLEDGE BASE",
    "DRAFT": "DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED",
    "VERIFIED": "DEVELOPMENT MODE - CLINICAL REVIEW NOT ENABLED",
}


class KnowledgeBaseError(RuntimeError):
    """The knowledge base is invalid, or not allowed in the requested mode.
    (RuntimeError, not ValueError, so pydantic does not wrap it when a model validator raises it.)"""


class Biomarker(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature: str
    direction: Literal["increased", "decreased", "within_norm"]
    region_or_pair: str
    band: str | None = None
    threshold_z: float | None = None
    basis: Literal["literature", "assumption"] = "assumption"
    source_note: str = ""
    reference: str | None = None
    note: str = ""

    @model_validator(mode="after")
    def _literature_needs_reference(self) -> Biomarker:
        if self.basis == "literature" and not (self.reference and len(self.reference) >= 10):
            raise KnowledgeBaseError(f"biomarker {self.feature}@{self.region_or_pair}: basis 'literature' needs a reference")
        return self


class Evidence(BaseModel):
    """A source statement that supports one field of a profile (shown in the report's evidence section)."""
    model_config = ConfigDict(extra="forbid")
    field: Literal["pharmacotherapy_class", "tms_target_modality", "psychotherapy_type", "interpretation"]
    statement: str
    source: str
    page: str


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
    evidence: list[Evidence] = []
    notes: str = ""

    @property
    def treatment_terms(self) -> list[str]:
        """The only treatment strings an agent output may contain (checked by the validator)."""
        return [self.pharmacotherapy_class, self.tms_target_modality, self.psychotherapy_type]

    @property
    def unverified_fields(self) -> list[str]:
        """Content fields that still carry the PLACEHOLDER or UNVERIFIED marker."""
        return [f for f in CONTENT_FIELDS if any(m in getattr(self, f) for m in UNVERIFIED_MARKS)]

    @property
    def is_placeholder(self) -> bool:
        """True unless the profile is VERIFIED and no field carries a placeholder/unverified marker."""
        return self.status != "VERIFIED" or bool(self.unverified_fields)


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
    content_rules: str = ""
    mode: Mode = "development"
    path: str = ""
    content_hash: str = ""

    @model_validator(mode="after")
    def _mode_rule(self) -> KnowledgeBase:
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
        """True whenever outputs must carry a knowledge-base watermark."""
        return self.mode != "clinical_review" or self.status != "VERIFIED"

    @property
    def watermark_text(self) -> str | None:
        """The banner text for this knowledge base, decided here (server side) and nowhere else."""
        return WATERMARK_TEXT[self.status] if self.watermark else None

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
            for field_name in p.unverified_fields:
                items.append(f"profile {p.id}: {field_name} is unverified")
            for i, r in enumerate(p.references):
                if not r.verified or REFERENCE_PENDING in r.citation or not r.verified_by:
                    items.append(f"profile {p.id}: reference {i} not verified")
        return items


def load_knowledge_base(path: str | Path, schema_path: str | Path, mode: Mode = "development",
                        registry: Any = None) -> KnowledgeBase:
    """Validate against the JSON schema, parse, enforce the mode rule and, when a biotype registry is given,
    require exactly one profile per registry biotype (D-018)."""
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
    if registry is not None and sorted(ids) != sorted(registry.ids):
        raise KnowledgeBaseError(f"{p.name}: profiles {sorted(ids)} do not match the biotype registry {sorted(registry.ids)}")
    unverified = kb.unverified_items()
    if mode == "development" and unverified:
        logger.warning("KNOWLEDGE BASE IS NOT VERIFIED (%d items, e.g. %s): development mode, every output will be "
                       "watermarked '%s'", len(unverified), unverified[0], kb.watermark_text)
    return kb


