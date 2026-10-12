# Improvements

Ideas found during the build. Classes (Master Prompt §8): **safe-local** (do it, note it),
**changes-results** (separate experiment, adopt only with evidence), **changes-scope** (owner decides).
Evidence status: `idea` → `measured` → `adopted` / `rejected`.

| ID | Problem | Proposed change | Expected benefit | Cost / risk | How measured | Class | Status |
|---|---|---|---|---|---|---|---|
| I-001 | Repo and data sit inside OneDrive | Move repo to a non-synced path; back up with git | Faster IO, no sync conflicts, health data not in cloud sync | One-time move by owner | n/a | safe-local (needs owner OK) | idea (Q-10) |
| I-002 | Rule-based labels computed from qEEG features are circular with a qEEG classifier | Train the CNN/Transformer branches on raw epochs (not the hand-crafted features) and report the GCN/feature branches separately, so part of the model is tested on signal the rule never saw | Makes RQ1 more defensible | More ablation runs | Compare per-branch results | changes-results | idea |
| I-003 | Canonical `docs/improvements.md` and this file would duplicate | This file is canonical; `docs/improvements.md` now points here | One source of truth | none | n/a | safe-local | adopted |
| I-004 | Two agent sessions edited the same working tree simultaneously (09:42–09:55); one `git add -A` swept the other's files into a commit | Run exactly one agent per working tree; if parallel work is wanted, use `git worktree` per agent and merge by PR | No clobbered or half-committed files | none | Incident count in PROGRESS.md | safe-local | adopted |
| I-005 | Synthetic artifacts target channels by name prefix (`FP`, `F`, `T`) instead of montage regions | Use `montage.regions` (frontal / temporal) with per-region weights in `configs/synthetic.yaml` | Generator fully montage-driven | small | tests on test8/std32 unchanged | safe-local | idea (audit) |
| I-006 | ICLabel was trained on 1–100 Hz, extended-infomax data; we hand it 1–45 Hz picard(extended) | For real data, fit ICA on a 1–100 Hz high-passed copy at the original rate and apply to the 1–45 Hz data; compare ICLabel agreement with the correlation rule | Better second opinion | ICA fit at higher rate costs time | agreement rate on real recordings | changes-results | idea (audit) |
| I-007 | Default test suite takes ~85 s (budget ~120 s), ICA tests dominate | Mark the 32-channel ICA/pipeline parametrisations `slow` once Block E adds model tests | Keeps the fast loop fast | less default coverage of 32 ch | suite time | safe-local | idea |
| I-008 | Per-epoch wPLI from 2 s epochs is mostly estimator noise (independent pairs ≈ 0.5 for both backends; backend agreement r ≈ 0.5) | Offer a subject-level adjacency (wPLI across all of a subject's epochs, one matrix per subject per band) as a config option for the GCN, and/or 4 s epochs; compare GCN results on both | Less noisy graphs, more defensible RQ2 | one more config path; subject-level adjacency means every epoch of a subject shares a graph | GCN branch ablation on both adjacency types | changes-results | idea (D-012 evidence) |
