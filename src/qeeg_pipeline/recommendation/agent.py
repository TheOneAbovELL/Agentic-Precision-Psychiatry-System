"""WU-27: the Recommendation Agent - three stages with JSON contracts between them.

1. **Retrieve** (deterministic): predicted subtype id -> knowledge-base record. Unknown id = error.
2. **Reason** (LLM or offline template): write the rationale and the qEEG-to-biomarker comparison using
   ONLY the retrieved record, the biomarker findings and the model confidence. The LLM never chooses a
   treatment; treatments are copied verbatim from the record before the LLM is called.
3. **Validate**: schema check (Pydantic); every treatment term in the output must appear in the record
   and no other treatment-like statement is allowed; the safety disclaimer is always present; below the
   confidence threshold ``low_confidence_flag`` is set and the review line added; outputs are
   watermarked unless the knowledge base is VERIFIED and in clinical_review mode. If the LLM output
   fails any check, the deterministic template output is used instead and the fallback is recorded.

Every call logs the prompt, the retrieved record, the findings and the output to ``agent.log_dir``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from qeeg_pipeline.config.schema import AgentConfig
from qeeg_pipeline.montage import Montage
from qeeg_pipeline.paths import REPO_ROOT
from qeeg_pipeline.recommendation.biomarkers import ReferenceStats, compare_biomarkers, findings_summary
from qeeg_pipeline.recommendation.knowledge_base import KnowledgeBase, KnowledgeBaseError, SubtypeProfile
from qeeg_pipeline.utils.names import safe_name

logger = logging.getLogger(__name__)

DISCLAIMER = "AI-generated clinical decision support for qualified clinician review."
SYNTHETIC_MARK = "SYNTHETIC DATA"
TASK_DEPENDENT_NOTE = ("EEG-adapted biotype: this class is defined by task-evoked activity in the source fMRI study, which "
                       "resting-state EEG cannot recover. Treat the prediction as a sensor-level proxy only.")
# Words that would signal the LLM is naming a treatment of its own; the rationale may not contain a
# treatment-class noun that is not part of the record. Kept deliberately broad. v1 (D-019) added the drug and
# therapy names of the source study and of the common antidepressant classes: once the knowledge base names a
# real drug, the validator must also recognise every OTHER drug an LLM might add.
TREATMENT_WORDS = re.compile(
    r"\b(ssri|snri|tca|maoi|antidepressant|medication|bupropion|mirtazapine|ketamine|esketamine|lithium|"
    r"escitalopram|citalopram|sertraline|fluoxetine|paroxetine|fluvoxamine|venlafaxine|desvenlafaxine|duloxetine|"
    r"vortioxetine|vilazodone|agomelatine|trazodone|amitriptyline|nortriptyline|clomipramine|imipramine|"
    r"serotonin|noradrenaline|norepinephrine|reuptake|i-care|u-care|problem-solving|"
    r"lamotrigine|valproate|antipsychotic|benzodiazepine|stimulant|methylphenidate|ect|electroconvulsive|"
    r"tms|rtms|itbs|ctbs|tdcs|theta burst|dlpfc|dorsolateral|prefrontal|stimulation|neurofeedback|deep brain|"
    r"vagus|cbt|dbt|act therapy|psychodynamic|interpersonal therapy|emdr|exposure therapy|behaviou?ral activation|"
    r"mg|milligram|dose|dosage|prescribe[sd]?|prescription)\b", re.IGNORECASE)
ALLOWED_CERTAINTY = re.compile(r"not\s+(a\s+)?(clinical\s+)?certaint?y?", re.IGNORECASE)


class AgentError(RuntimeError):
    pass


# ---- contracts -----------------------------------------------------------------------------------------
class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checkpoint_id: str | None = None
    config_hash: str | None = None
    feature_set_version: str | None = None
    preprocess_config_hash: str | None = None
    knowledge_base_hash: str | None = None
    knowledge_base_status: str | None = None
    label_source: str | None = None                  # who made the training labels (train.label_provenance)
    reference_group: str | None = None               # what the biomarker z-scores are relative to (D-020)
    llm_provider: str | None = None
    llm_model: str | None = None
    agent_version: str = "2.0.0"                      # v2: biomarkers on the feature node set (cortical regions)


class AgentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subject_id: str = Field(min_length=1)
    predicted_subtype: str = Field(min_length=1)
    model_confidence: float = Field(ge=0.0, le=1.0)
    class_probabilities: dict[str, float] = {}
    supporting_features: dict[str, float] = {}       # the subject's flat feature vector (subject means)
    qc_summary: dict[str, Any] = {}
    montage: str = ""
    synthetic: bool = False
    provenance: Provenance = Provenance()


class Recommendation(BaseModel):
    """The validated output contract (every field required by the sprint spec)."""
    model_config = ConfigDict(extra="forbid")
    subject_id: str
    predicted_subtype: str
    subtype_name: str
    biotype_label: str = ""                          # the source's formal name, e.g. "DC+SC+AC+" (registry)
    eeg_recoverability: str = ""                     # resting_plausible | partially_plausible | task_dependent
    recoverability_note: str = ""
    task_dependent: bool = False
    task_dependent_note: str | None = None
    model_confidence: float = Field(ge=0.0, le=1.0)
    model_confidence_note: str = "Model confidence is the classifier's probability for the predicted subtype. It is not clinical certainty."
    class_probabilities: dict[str, float]
    supporting_findings: list[dict[str, Any]]
    findings_summary: dict[str, Any]
    interpretation: str
    pharmacotherapy_class: str
    tms_target_modality: str
    psychotherapy_type: str
    rationale: str
    evidence: list[dict[str, Any]] = []
    references: list[dict[str, Any]]
    safety_disclaimer: str
    low_confidence_flag: bool
    low_confidence_text: str | None
    watermark: str | None
    synthetic: bool
    mode: str
    rationale_source: str                              # offline_template | anthropic | fallback_template
    validation: dict[str, Any]
    provenance: Provenance
    generated_at: str


# ---- LLM clients ---------------------------------------------------------------------------------------
class LLMClient(Protocol):
    name: str

    def complete(self, system: str, prompt: str) -> str: ...


class OfflineTemplateClient:
    """Default: no network. Fills a fixed rationale template from the record and findings - deterministic."""
    name = "offline_template"

    def complete(self, system: str, prompt: str) -> str:
        # The prompt carries a JSON payload between markers; the template uses it directly.
        payload = json.loads(prompt.split("<<<PAYLOAD>>>", 1)[1].split("<<<END>>>", 1)[0])
        return render_template(payload)


class AnthropicClient:
    """Thin client over the official SDK. Activates only when ANTHROPIC_API_KEY is present."""
    name = "anthropic"

    def __init__(self, model: str | None, effort: str, max_tokens: int, timeout_s: float) -> None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise AgentError("AnthropicClient needs ANTHROPIC_API_KEY in the environment")
        if not model:
            raise AgentError("agent.llm.model must name the model to use with the anthropic provider")
        try:
            import anthropic
        except ImportError as exc:
            raise AgentError("the 'anthropic' package is not installed (pip install anthropic)") from exc
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(timeout=timeout_s)
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def complete(self, system: str, prompt: str) -> str:
        # No sampling parameters are sent: current models reject them; effort is the depth control.
        response = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            raise AgentError(f"LLM refused the request ({getattr(response.stop_details, 'category', None)})")
        return "".join(b.text for b in response.content if b.type == "text")


def make_client(cfg: AgentConfig) -> LLMClient:
    if cfg.llm.provider == "offline":
        return OfflineTemplateClient()
    if cfg.llm.provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            logger.warning("agent.llm.provider=anthropic but ANTHROPIC_API_KEY is not set: using the offline template")
            return OfflineTemplateClient()
        return AnthropicClient(cfg.llm.model, cfg.llm.effort, cfg.llm.max_tokens, cfg.llm.timeout_s)
    raise AgentError(f"unknown llm.provider '{cfg.llm.provider}' (offline | anthropic)")


# ---- prompt and template -----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You write the rationale section of a clinical decision-support report for a qualified clinician. "
    "You are given a subtype record from a controlled knowledge base and the subject's qEEG findings compared "
    "with that record's biomarkers. Rules: use ONLY the record and the findings; do not add, change or suggest "
    "any treatment, drug, dose, stimulation protocol or therapy beyond the three treatment fields in the record "
    "(copy them verbatim if you mention them); do not diagnose; do not call the model confidence a certainty; "
    "state which biomarkers matched and which did not, with their z-scores; be concise (under 180 words) and "
    "write plain prose, no headings, no JSON."
)


def build_prompt(payload: dict[str, Any]) -> str:
    return ("Write the rationale from this record and these findings only.\n<<<PAYLOAD>>>\n"
            + json.dumps(payload, indent=1, default=str) + "\n<<<END>>>")


def render_template(payload: dict[str, Any]) -> str:
    """Deterministic rationale used by the offline client and as the fallback."""
    rec, f = payload["record"], payload["findings"]
    ev = [x for x in f if x["status"] == "evaluated" and x.get("z") is not None]
    ne = [x for x in f if x["status"] != "evaluated"]
    parts = [f"The classifier assigned subtype '{rec['id']}' ({rec['name']}) with model confidence "
             f"{payload['model_confidence']:.2f}; this is a model probability, not a clinical certainty."]
    if ev:
        matched = [x for x in ev if x["direction_match"]]
        ref = payload.get("reference", "the training reference")
        parts.append(f"{len(matched)} of {len(ev)} evaluable qEEG expectations of the record hold against {ref}: "
                     + "; ".join(f"{x['feature']} at {x['region_or_pair']} (expected "
                                 f"{'within norm' if x['expected_direction'] == 'within_norm' else x['expected_direction']}, "
                                 f"z = {x['z']:+.2f}, {'match' if x['direction_match'] else 'no match'})" for x in ev) + ".")
    if ne:
        parts.append(f"{len(ne)} biomarker(s) could not be evaluated: "
                     + "; ".join(f"{x['feature']} at {x['region_or_pair']} ({x['reason']})" for x in ne) + ".")
    # Wording deliberately avoids every term in TREATMENT_WORDS: the template must pass its own validator.
    parts.append(f"According to the record, the interpretation is: {rec['interpretation']} The record lists "
                 f"pharmacotherapy class '{rec['pharmacotherapy_class']}', neuromodulation target/modality "
                 f"'{rec['tms_target_modality']}' and psychotherapy type '{rec['psychotherapy_type']}'. These are the "
                 f"record's statements, copied for clinician review; this system does not choose or change them.")
    return " ".join(parts)


# ---- validation ----------------------------------------------------------------------------------------
def validate_rationale(text: str, profile: SubtypeProfile) -> list[str]:
    """Return a list of problems (empty = valid)."""
    problems = []
    if not text or len(text.strip()) < 40:
        problems.append("rationale too short or empty")
    allowed = " ".join(profile.treatment_terms)
    for m in TREATMENT_WORDS.finditer(text):
        word = m.group(0)
        # a term is fine only if it appears as a whole word/phrase inside the record's own treatment fields
        if not re.search(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", allowed, re.IGNORECASE):
            problems.append(f"treatment term '{word}' is not in the knowledge-base record")
    lowered = text.lower()
    for bad in ("diagnos", "definitely", "certainly"):          # checked unconditionally
        if bad in lowered:
            problems.append(f"rationale uses '{bad}' (no diagnosis / certainty claims)")
    without_allowed = ALLOWED_CERTAINTY.sub(" ", text).lower()  # the mandated disclaimer phrase is stripped first
    if "certain" in without_allowed:
        problems.append("rationale claims certainty")
    if re.search(r"\b\d+(\.\d+)?\s*(mg|milligrams?|ma|hz|pulses)\b", text, re.IGNORECASE):
        problems.append("rationale contains a dose or stimulation parameter")
    return problems


# ---- the agent -----------------------------------------------------------------------------------------
class RecommendationAgent:
    def __init__(self, cfg: AgentConfig, kb: KnowledgeBase, montage: Montage, stats: ReferenceStats,
                 client: LLMClient | None = None, log_dir: str | Path | None = None, registry: Any = None) -> None:
        from qeeg_pipeline.biotypes import load_registry
        self.cfg, self.kb, self.montage, self.stats = cfg, kb, montage, stats
        self.registry = registry or load_registry()
        if stats.stats:
            if stats.montage != montage.name:
                raise AgentError(f"reference stats were fitted on montage '{stats.montage}', not '{montage.name}'")
            if stats.kb_hash != kb.content_hash:
                raise AgentError(f"reference stats were fitted against knowledge base {stats.kb_hash}, not {kb.content_hash}")
        else:
            logger.warning("no fitted reference statistics: every biomarker will be reported not_evaluable")
        self.client = client or make_client(cfg)
        self.log_dir = Path(log_dir) if log_dir else (REPO_ROOT / cfg.log_dir)

    def recommend(self, inp: AgentInput) -> Recommendation:
        t0 = time.perf_counter()
        # 1) retrieve
        try:
            profile = self.kb.get_profile(inp.predicted_subtype)
        except KnowledgeBaseError as exc:
            raise AgentError(str(exc)) from exc
        # 2) deterministic evidence
        findings = compare_biomarkers(inp.supporting_features, profile, self.montage, self.stats)
        payload = {"record": profile.model_dump(exclude={"evidence"}), "findings": [f.to_dict() for f in findings],
                   "model_confidence": inp.model_confidence, "subject_id": inp.subject_id,
                   "reference": self.stats.description}
        prompt = build_prompt(payload)
        # 3) reason
        source, llm_error = self.client.name, None
        try:
            rationale = self.client.complete(SYSTEM_PROMPT, prompt)
        except Exception as exc:  # noqa: BLE001 - any LLM failure falls back to the template, loudly
            llm_error, rationale, source = f"{type(exc).__name__}: {exc}", render_template(payload), "fallback_template"
            logger.warning("LLM call failed (%s); using the template rationale", llm_error)
        # 4) validate
        problems = validate_rationale(rationale, profile)
        if problems and source != "fallback_template":
            logger.warning("LLM rationale rejected (%s); using the template rationale", "; ".join(problems))
            rationale, source = render_template(payload), "fallback_template"
            problems_after = validate_rationale(rationale, profile)
        else:
            problems_after = problems
        if problems_after:
            raise AgentError(f"template rationale failed validation: {problems_after} (record text itself contains "
                             "treatment words outside its fields?)")
        thr = self.cfg.low_confidence_threshold
        low = thr is not None and inp.model_confidence < thr
        watermarks = []
        if self.kb.watermark_text:
            watermarks.append(self.kb.watermark_text)
        if inp.synthetic:
            watermarks.append(SYNTHETIC_MARK)
        bt = self.registry.get(profile.id)
        rec = Recommendation(
            subject_id=inp.subject_id, predicted_subtype=profile.id, subtype_name=profile.name,
            biotype_label=bt.label, eeg_recoverability=bt.eeg_recoverability,
            recoverability_note=self.registry.recoverability_note(profile.id), task_dependent=bt.task_dependent,
            task_dependent_note=TASK_DEPENDENT_NOTE if bt.task_dependent else None,
            model_confidence=inp.model_confidence, class_probabilities=inp.class_probabilities,
            supporting_findings=[f.to_dict() for f in findings], findings_summary=findings_summary(findings),
            interpretation=profile.interpretation, pharmacotherapy_class=profile.pharmacotherapy_class,
            tms_target_modality=profile.tms_target_modality, psychotherapy_type=profile.psychotherapy_type,
            rationale=rationale, evidence=[e.model_dump() for e in profile.evidence],
            references=[r.model_dump() for r in profile.references],
            safety_disclaimer=self.cfg.disclaimer or DISCLAIMER, low_confidence_flag=low,
            low_confidence_text=self.cfg.low_confidence_text if low else None,
            watermark=" / ".join(watermarks) if watermarks else None, synthetic=inp.synthetic, mode=self.kb.mode,
            rationale_source=source,
            validation={"rationale_problems_llm": problems if source == "fallback_template" and llm_error is None else [],
                        "llm_error": llm_error, "treatment_terms_checked": profile.treatment_terms,
                        "schema_valid": True, "seconds": round(time.perf_counter() - t0, 3)},
            provenance=inp.provenance.model_copy(update={"knowledge_base_hash": self.kb.content_hash,
                                                         "knowledge_base_status": self.kb.status,
                                                         "reference_group": self.stats.description,
                                                         "llm_provider": self.client.name,
                                                         "llm_model": getattr(self.client, "model", None)}),
            generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        self._log(inp, prompt, payload, rec)
        return rec

    def _log(self, inp: AgentInput, prompt: str, payload: dict[str, Any], rec: Recommendation) -> Path:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        p = self.log_dir / f"{safe_name(inp.subject_id, 'subject_id')}_{stamp}.json"
        p.write_text(json.dumps({"input": inp.model_dump(), "system_prompt": SYSTEM_PROMPT, "prompt": prompt,
                                 "retrieved_record": payload["record"], "output": rec.model_dump()},
                                indent=1, default=str), encoding="utf-8")
        return p


def recommendation_from_json(text: str) -> Recommendation:
    """Parse + schema-validate a serialised recommendation (used by the API and tests)."""
    try:
        return Recommendation.model_validate_json(text)
    except ValidationError as exc:
        raise AgentError(f"recommendation fails the schema: {exc}") from exc
