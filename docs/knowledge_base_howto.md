# Knowledge base how-to (for the owner and the clinical guide)

The Recommendation Agent never chooses a treatment. It looks up the predicted biotype's record in
`knowledge_base/subtype_profiles.json`, compares the subject's qEEG features with the record's qEEG
expectations, and only then asks an LLM (or the offline template) to *write the rationale* from those two
inputs. The knowledge base is therefore the whole of the system's clinical content. **Nothing in it may be
invented, and nothing in it is clinically verified today.**

## Files

| File | Role |
|---|---|
| `knowledge_base/biotypes.yaml` | The six biotype ids, the source's own descriptions and the resting-EEG recoverability of each (D-018). The only list of class ids. |
| `knowledge_base/subtype_profiles.json` | v1, status **DRAFT** (D-019): one profile per biotype, sourced only from Tozzi et al., Nat Med 2024 |
| `knowledge_base/subtype_profiles.schema.json` | JSON Schema (version 1.1) every profile file must pass |
| `configs/agent.yaml` → `knowledge_base_path`, `mode`, `reference_group` | which file, which mode, what z-scores are relative to |

## What v1 contains, and what it does not

| Field | Content |
|---|---|
| `interpretation` | The source's definition of the biotype (page cited) and what resting EEG can and cannot recover |
| `psychotherapy_type` for DC+SC+AC+ | I-CARE (behavioural problem-solving therapy with behavioural activation): better relative response in the source (P = 0.037, exploratory) |
| `psychotherapy_type` for AC− | A **caution**: comparatively worse response to I-CARE in the source (P = 0.002); no supported psychotherapy |
| `pharmacotherapy_class` for CA+ | Venlafaxine XR: better relative response in the source (P = 0.034, exploratory) |
| every TMS field, every other treatment field | the literal `[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]` (the source has no TMS data and no other main-text treatment finding) |
| `characteristic_biomarkers` | qEEG expectations, every one `basis: assumption` with a `source_note` saying where the idea comes from; none is a published EEG finding yet |
| `evidence` | the source's own sentence for each sourced field, with the page |

The synthetic generator was built from the same assumptions as the qEEG expectations, so on synthetic data a
"match" is true by construction. On real data the expectations are hypotheses to test, not facts.

## Modes and watermarks (decided by the server, never by the client)

| Knowledge base | Mode | Watermark on every output |
|---|---|---|
| PLACEHOLDER | development | `DEVELOPMENT - PLACEHOLDER KNOWLEDGE BASE` |
| DRAFT (today) | development | `DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED` |
| VERIFIED | development | `DEVELOPMENT MODE - CLINICAL REVIEW NOT ENABLED` |
| VERIFIED, every item | clinical_review | none (synthetic data is still marked `SYNTHETIC DATA`) |

`clinical_review` **refuses to start** while the root status, any profile status, the source document or any
reference is not verified, or while any field still contains `[PLACEHOLDER` or `[UNVERIFIED`. There is no
override flag.

## Sign-off workflow (the clinician's job, step by step)

1. Put each source the record relies on in `docs/sources/` (or cite it by DOI) and check it says what the
   record claims. For Tozzi 2024 the page numbers are in `evidence`.
2. For each profile:
   - read `interpretation` and each treatment field against the source; edit only to match the source;
   - replace an `[UNVERIFIED - REQUIRES CLINICIAN SIGN-OFF]` field only with a sourced statement and add an
     `evidence` entry (field, the source's own sentence, source, page);
   - for each qEEG expectation, either leave `basis: assumption` or, with a primary reference, set
     `basis: literature` and `reference` (the schema refuses `literature` without one);
   - set each reference's `verified: true`, `verified_by`, `verified_on` once checked;
   - set the profile `status: VERIFIED`.
3. Fill `source_document.verified_by` / `verified_on` and set the root `status: VERIFIED`.
4. Check: `python -c "from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base as l; l('knowledge_base/subtype_profiles.json','knowledge_base/subtype_profiles.schema.json','clinical_review')"`
   prints nothing on success and lists every unverified item otherwise.
5. Set `agent.mode: clinical_review` in the profile used for real data. No code change is needed.
6. Re-fit the reference statistics (`scripts/fit_reference_stats.py`) whenever expectations change, and on real
   data set `agent.reference_group` to the normative group once the healthy-control cohort exists.

## Feature names an expectation can use

`feature` is a name from `docs/feature_dictionary.md` with the band filled in (`rel_theta`, `abs_alpha`,
`peak_freq_alpha`, `ratio_theta_beta`, `asym_alpha`, `conn_global_wpli_alpha`, `conn_strength_wpli_alpha`,
`sample_entropy`, ...). `direction` is `increased`, `decreased` or `within_norm` (|z| below `threshold_z`,
default 1.0). `region_or_pair` is a region of the model's feature node set (a lobe such as `frontal` for cortical
nodes, a montage region for electrodes), a node (`Fz`), a bilateral cortical region (`caudalanteriorcingulate`),
a homologous pair written `LEFT_RIGHT` (`F3_F4`, `rostralmiddlefrontal-lh_rostralmiddlefrontal-rh`) or `global`.
Alternatives separated by `|` are tried in order, so one record serves cortical and electrode nodes
(`caudalanteriorcingulate|Fz`). An expectation the node set cannot resolve is reported as `not_evaluable`, never
dropped.

## What the agent does with it (contract)

```
predicted biotype ─► profile record (deterministic lookup; unknown id = error)
subject features  ─► expectation check (deterministic: value, reference mean/sd/n, z, holds or not)
record + findings + model confidence ─► LLM / template writes the rationale ONLY from these
output ─► schema check ─► every treatment word must appear in the record's own fields ─► disclaimer present
       ─► low-confidence flag ─► task-dependence note for task-evoked biotypes ─► watermark (server-decided)
```

The validator knows the source's drugs and therapy, the common antidepressants and their mechanism words, TMS
and stimulation terms, and dose patterns; a rationale naming any of them outside the record is replaced by the
deterministic template and the rejection is recorded.
