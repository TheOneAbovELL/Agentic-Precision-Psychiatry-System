# Improvements

Ideas found during the build. Classes (Master Prompt §8): **safe-local** (do it, note it),
**changes-results** (separate experiment, adopt only with evidence), **changes-scope** (owner decides).
Evidence status: `idea` → `measured` → `adopted` / `rejected`.

| ID | Problem | Proposed change | Expected benefit | Cost / risk | How measured | Class | Status |
|---|---|---|---|---|---|---|---|
| I-001 | Repo and data sit inside OneDrive | Move repo to a non-synced path; back up with git | Faster IO, no sync conflicts, health data not in cloud sync | One-time move by owner | n/a | safe-local (needs owner OK) | idea (Q-10) |
| I-002 | Rule-based labels computed from qEEG features are circular with a qEEG classifier | Train the CNN/Transformer branches on raw epochs (not the hand-crafted features) and report the GCN/feature branches separately, so part of the model is tested on signal the rule never saw | Makes RQ1 more defensible | More ablation runs | Compare per-branch results | changes-results | idea |
| I-003 | Canonical `docs/improvements.md` and this file would duplicate | This file is canonical; `docs/improvements.md` now points here | One source of truth | none | n/a | safe-local | adopted |
