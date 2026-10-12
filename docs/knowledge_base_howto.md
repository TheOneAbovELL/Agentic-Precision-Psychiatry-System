# Knowledge base how-to (for the owner)

The Recommendation Agent never chooses a treatment. It looks up the predicted subtype's record in
`knowledge_base/subtype_profiles.json`, compares the subject's qEEG features with the record's
biomarkers, and only then asks an LLM (or an offline template) to *write the rationale* from those two
inputs. So the knowledge base is the whole of the system's clinical content, and it is yours to fill
from the authoritative six-subtype source (D-003). **Nothing in it may be invented by the agent.**

## Files

| File | Role |
|---|---|
| `knowledge_base/subtype_profiles.schema.json` | JSON Schema every profile file must pass |
| `knowledge_base/subtype_profiles.placeholder.json` | Shipped placeholder: six `archetype_k` records, every text field `[PLACEHOLDER - AWAITING AUTHORITATIVE SOURCE]`, references `[REFERENCE PENDING]`, status `PLACEHOLDER`. Its "biomarkers" describe the **artificial** synthetic archetypes so the plumbing can be exercised. |
| `configs/agent.yaml` → `knowledge_base_path`, `mode` | Which file is used and in which mode |

## Modes

- `development` (default): placeholder/draft content is allowed; the loader logs a loud warning and
  **every output is watermarked** `DEVELOPMENT - PLACEHOLDER KNOWLEDGE BASE`.
- `clinical_review`: the loader **refuses** any file in which the root status, any profile status, the
  source document or any reference is not VERIFIED. There is no override. Switching modes requires no
  code change: set `agent.mode: clinical_review` once the file is complete.

## Filling a profile — step by step

1. Put the source (PDF, image, or citation) in `docs/sources/` and fill `source_document`
   (`title`, `reference` = DOI / path, `verified_by` = your name, `verified_on` = date).
2. Copy the placeholder file to `knowledge_base/subtype_profiles.json` and, for each subtype:
   - `id`: a stable lower-case identifier; the order of `profiles` is the class order of the model.
     `model.class_names` should list the same ids (or be `null` to read them from this file).
   - `name`: the subtype's name as the source gives it.
   - `characteristic_biomarkers`: one entry per biomarker the source states. `feature` is a name from
     `docs/feature_dictionary.md` with the band filled in (e.g. `rel_theta`, `abs_alpha`,
     `peak_freq_alpha`, `ratio_theta_beta`, `asym_alpha`, `conn_global_wpli`, `sample_entropy`);
     `direction` is `increased` or `decreased`; `region_or_pair` is a montage region (`frontal`,
     `central`, `temporal`, `parietal`, `occipital`), a channel (`Fz`), a homologous pair written
     `LEFT_RIGHT` (`F3_F4`, for asymmetry features), or `global`; `band` is the band or `null`;
     `threshold_z` is the |z| at which the source calls the finding present, or `null` if the source
     gives a direction only. Add the source's own wording in `note`.
   - `interpretation`, `pharmacotherapy_class`, `tms_target_modality`, `psychotherapy_type`: copy the
     source's statements. These strings are the **only** treatment terms the agent may output; the
     validator rejects anything else.
   - `references`: every citation that supports the record, each with `verified: true`,
     `verified_by` and `verified_on` once a human has checked it exists and says what is claimed.
     Leave `verified: false` and the text `[REFERENCE PENDING]` until then.
   - set the profile `status` to `VERIFIED` only when the guide has reviewed it.
3. Set the root `status` to `VERIFIED` when every profile is.
4. Validate: `python -c "from qeeg_pipeline.recommendation.knowledge_base import load_knowledge_base as l; l('knowledge_base/subtype_profiles.json','knowledge_base/subtype_profiles.schema.json','clinical_review')"`.
   The command prints nothing on success and lists every unverified item otherwise.
5. Point `configs/agent.yaml` at the new file (`knowledge_base_path`) and set `mode: clinical_review`.
6. Re-fit the reference statistics (`ReferenceStats`, written by the training run) if biomarkers changed,
   because z-scores are computed against the training cohort's values of exactly those biomarkers.

## What never changes

The montage (channel layout) does not affect the knowledge base: biomarkers name regions, pairs and
bands, which the montage resolves at run time. A biomarker whose region or pair the montage lacks is
reported as `not_evaluable` in the findings table, never silently dropped.

## What the agent does with it (contract)

```
predicted_subtype ─► profile record (deterministic lookup; unknown id = error)
subject features  ─► biomarker comparison (deterministic: value, reference mean/sd, z, direction match)
record + findings + model confidence ─► LLM / template writes the rationale ONLY from these
output ─► JSON schema check ─► treatment terms must appear verbatim in the record ─► disclaimer present
        ─► low-confidence flag below agent.low_confidence_threshold ─► watermark unless mode is clinical_review
```
