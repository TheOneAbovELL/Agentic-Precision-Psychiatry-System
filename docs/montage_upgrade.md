# Montage upgrade guide

The project brief says 19 channels, but that is not clinically confirmed and some sources say 32.
So nothing in the code knows the channel count. This page explains how the montage system works
and what to do when the real recording's layout is known.

## What a montage is here

A montage is one YAML file in `configs/montages/`. It is the single source of truth for:

| Key | Meaning |
|---|---|
| `name` | File stem; referenced from `configs/data.yaml` as `data.montage` |
| `status` | `CONFIRMED`, `ASSUMED` or `TEST`. Reports and checkpoints record it. |
| `channels` | Ordered list. **Every array shape in the pipeline is `len(channels)`.** |
| `aliases` | Alternative names -> canonical (`T7: T3`). Matching is case-insensitive and strips `EEG ` prefixes and `-REF`/`-LE`/`-A1`... suffixes. |
| `position_template` / `position_names` | Which MNE template supplies 3-D electrode positions (for bad-channel interpolation and plots), and any renames needed to find them. |
| `homologous_pairs` | Left/right pairs used for asymmetry features. Skipped with a warning if absent. |
| `regions` | Channel groupings for regional features and synthetic spatial profiles. |

Shipped montages: `std19_1020` (ASSUMED), `std32_1010` (ASSUMED, one common 32-channel layout;
real caps differ), `test8` (TEST, used only to prove nothing assumes 19 or 32).

## Adding the real montage

1. Read the channel names from the real recording with the loader (it logs them; never type them from memory).
2. Copy the closest shipped YAML to `configs/montages/<newname>.yaml`, set `channels` to the real
   list in the recording's order, fix `aliases`, `homologous_pairs`, `regions`, and set
   `status: CONFIRMED` once the guide has confirmed it.
3. Set `data.montage: <newname>` in `configs/data.yaml` (or a profile).
4. Run `pytest` — the montage tests are parametrised and will pick up the new file automatically if
   you add its name to `MONTAGES` in `tests/test_montage.py`.
5. Regenerate preprocessing, features and splits, then retrain. Old checkpoints are invalid (below).

## Reducing 32 to 19 channels

`reduce_montage(source, target)` returns the channel names to keep, in target order (a utility for
scripts and tests). The loader itself reduces by name inside `map_channels`/`align_to_montage`: extra
EEG channels are dropped only when `data.validation.allow_channel_reduction: true`, and the QC record
marks `channel_reduction: true`.
A recording that lacks a required channel is rejected with the exact missing names, unless
`max_missing_channels` allows interpolation of that many.

## What invalidates a checkpoint (planned for the training engine, WU-22)

Each checkpoint will store `montage_name`, the ordered channel list, `channel_hash`, `sampling_rate`,
`epoch_length_s`, `feature_set_version` and `config_hash`. Loading with a different channel hash
raises a clear error; it never silently runs on mismatched channels. Changing any of: channel list
or order, target sampling rate, epoch length, or feature set means **retrain**.

## What does not change

The knowledge base (`knowledge_base/`) is keyed by subtype, not by channel. Biomarker entries name
regions, pairs and bands, which the montage resolves at run time. If a biomarker needs a region or
pair the new montage lacks, the comparison reports that biomarker as `not_evaluable` rather than
guessing.
