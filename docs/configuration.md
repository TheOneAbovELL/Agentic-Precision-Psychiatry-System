# Configuration

All parameters live in YAML under `configs/`. Pydantic models give engineering defaults for a few
fields (e.g. band-pass 1–45 Hz, 2 s epochs) so a missing key is never a crash, but every base YAML
sets them explicitly and the shipped files are the source of truth; `n_classes` and `data.montage`
have no code default at all.

```
configs/
  data.yaml  preprocess.yaml  features.yaml  model.yaml  train.yaml  agent.yaml  api.yaml
  synthetic.yaml            (optional: the synthetic cohort generator)
  montages/<name>.yaml      (channel layouts, see montage_upgrade.md)
  profiles/<name>.yaml      (overlays that fill in values the base files leave undecided)
```

## How loading works

`load_config(profile=None, overrides=None)` in `qeeg_pipeline.config`:

1. Reads each stage file. A file may start with `_base: other.yaml` to inherit and override.
2. Applies the profile overlay (`configs/profiles/<profile>.yaml`), deep-merged: mappings merge,
   lists and scalars are replaced.
3. Applies overrides: `{"preprocess.epoch.length_s": 4.0}` or `["train.batch_size=8"]`.
4. Validates everything against the Pydantic models in `qeeg_pipeline/config/schema.py`.
   Unknown keys are **rejected** (a typo never silently falls back to a default), and every error
   names the field, the message and the offending value.

`cfg.hash` is a 12-character SHA-256 of the effective configuration. Identical configs give
identical hashes; any changed value changes it. It is written into every run folder and checkpoint.

## Why `null` appears so often

The base files describe the *real-data* pipeline, whose dataset, montage, sampling rate and
thresholds are not yet decided (see `docs/decisions.md`). Those stay `null` on purpose. The
`synthetic_dev` profile supplies concrete values for development on synthetic data only; none of
them is a research choice for the real dataset.

## Changing a default

Any change to a base default is logged in `docs/decisions.md` with the reason, and produces a new
config hash and a new run ID. Never edit a value silently between experiments.
