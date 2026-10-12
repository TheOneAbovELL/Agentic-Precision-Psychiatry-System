# Decision log (append-only)

Each entry: date, decision, options considered, reason, who decided, status.
Statuses: **OPEN** (needs owner), **ASSUMED** (engineering default by the agent, reversible), **DECIDED**.
Never edit a closed entry; add a new entry that supersedes it.

---

## D-001 — Where the six subtype labels come from — **OPEN** (owner + guide)
*2026-10-12, raised by agent*

**Why it matters.** This is the single biggest scientific risk in the project. No public EEG
dataset we found ships six-subtype labels (see D-002), so labels must be *produced* somehow, and
the choice decides what RQ1 actually measures.

| Option | What it means | Main risk |
|---|---|---|
| A. Clinician-assigned | A clinician labels each subject with a subtype | Not available for any public dataset; would need the guide's clinical partners. Most valid, least feasible. |
| B. Rule-based | Apply the authoritative source's qEEG thresholds to each subject | **Circularity:** labels are a deterministic function of qEEG features, and the model is trained on the same features. High accuracy then shows "the network can learn the rule", not that subtypes exist. Also needs explicit numeric thresholds and a normative reference (z-scores vs. what?). |
| C. Clustering | Cluster training subjects into k=6, then map clusters to profiles | Data may not support 6 clusters; mapping clusters to named profiles is subjective; cluster model must be fitted on training subjects only. |

**Recommendation: B as the primary label, with C as a validity check, and the circularity stated
openly in the write-up.** Concretely: thresholds are fixed constants from the source (no learned
parameters, so no fold leakage); RQ1 is phrased as "can the hybrid model recover rule-defined
qEEG subtypes from (partly) raw signal better than baselines"; and a clustering analysis on
training subjects reports whether the data naturally separates into anything like six groups.
If the source gives only qualitative descriptions (e.g. "elevated frontal theta") without
thresholds, B is not possible and we must discuss A or C with the guide.

**Needed from owner:** choice of A/B/C; if B, the numeric thresholds and the reference they are
measured against.

---

## D-002 — Which dataset — **OPEN** (owner)
*2026-10-12, raised by agent. Facts below verified from primary sources by web research on
2026-10-12; no data downloaded yet. Every fact will be re-checked against the actual files in Phase 1.*

| | Mumtaz (figshare) | TDBRAIN | MODMA | Cavanagh ds003478 | LEMON |
|---|---|---|---|---|---|
| Channels | **19**, 10-20, linked-ear ref | 26 (10-10) + EOG/ECG/EMG; all 19 10-20 sites present | 128 HydroCel (E-numbered) / 3-ch | 64 (10-10), has 19 10-20 sites | 61 (10-10) |
| Sampling rate | 256 Hz | 500 Hz | 250 Hz | 500 Hz | 2500 Hz raw |
| Subjects | 34 MDD / 30 HC | 1,274 people, 1,346 sessions: MDD 426, ADHD 271, SMC 119, OCD 75, HC 47, UNKNOWN 255 | 24 MDD / 29 HC (128-ch) | 122 students (46 BDI≥13, 74 BDI<7) | ~203–217 healthy |
| Resting conditions | EC 5 min, EO 5 min (+P300) | EO 2 min, EC 2 min (+tasks) | EC 5 min | alternating 1-min EO/EC, 2×~8 min | 8×1 min EC, 8×1 min EO |
| Format | EDF | BIDS BrainVision + CSV | .mff/.mat/EDF | BIDS EEGLAB .set | BrainVision / EEGLAB |
| Access | CC BY 4.0, open | ORCID login + Data Use Agreement | Signed EULA | CC0, open | Data-use terms |
| Clinical info | none released | diagnosis/indication, BDI pre/post | MINI diagnosis, PHQ-9 | BDI, STAI, partial SCID/HAM-D | SCID, HAM-D, STAI |

Sources: Mumtaz et al. 2017 PLoS ONE doi:10.1371/journal.pone.0171409, data doi:10.6084/m9.figshare.4244171;
van Dijk et al. 2022 Sci Data doi:10.1038/s41597-022-01409-z;
Cai et al. 2022 Sci Data doi:10.1038/s41597-022-01211-x;
OpenNeuro doi:10.18112/openneuro.ds003478.v1.1.0, Cavanagh et al. 2019 doi:10.1162/cpsy_a_00024;
Babayan et al. 2019 Sci Data doi:10.1038/sdata.2018.308.

Known data hazards (relevant to leakage rules):
- **Mumtaz:** HC and MDD both use IDs S1–S30 → key subjects on group+ID; `H S15 EO.edf` appears
  twice, byte-identical; some filenames have double spaces; some files noticeably shorter;
  12 files lack an MD5 on figshare.
- **TDBRAIN:** ~30% of MDD/ADHD/OCD labels withheld (`sub-19…`, "REPLICATION"); 69 people have
  2–3 sessions → split by participant, not session; multiple indications per person; "UNKNOWN" ≠ healthy;
  anxiety only as small samples.
- **Cavanagh:** EOG channels possibly mislabeled; some channels pre-interpolated; one invalid participant.

**Sample-size reality check.** Six classes need enough subjects *per class* for subject-level
CV. Mumtaz's 34 MDD subjects would give ~6 per subtype, which supports no meaningful
classification claim. TDBRAIN's ~300 labelled MDD participants is the only option here at a
usable scale. No dataset covers anxiety well.

**Recommendation:**
1. **Primary: TDBRAIN**, resting-state EC (and EO), restricted to the 19 10-20 channels, MDD +
   healthy (+ possibly other indications as a later extension). The owner must register (ORCID)
   and accept the DUA personally; the agent cannot create accounts or accept agreements.
2. **Development set: Mumtaz** (open, true 19-ch EDF) so Phases 1–3 can be built and tested
   immediately while TDBRAIN access is pending. Not used for headline results.
3. State in the write-up that the project is depression-focused; anxiety subtypes are out of scope
   unless a suitable dataset is supplied.

---

## D-003 — Authoritative six-subtype source — **OPEN** (owner)
*2026-10-12, raised by agent*

Nothing about the subtypes will be invented. `recommendation/subtype_profiles.json` is an
explicit placeholder. To proceed with Phases 4 (labels) and 8 (knowledge base) the agent needs the
diagram or paper itself (PDF/image into `docs/sources/`), and from it, for **each** of the six subtypes:

1. Name and short description.
2. qEEG biomarkers: which feature, which channels/region, which band, which direction, and the
   **numeric threshold** if any (e.g. "frontal theta z > 1.5").
3. What the threshold is measured against (normative database z-score? healthy controls in the
   same dataset? absolute µV²?) and in which condition (EC/EO).
4. Pharmacotherapy class, TMS target/modality, psychotherapy type.
5. The references supporting each mapping (to be verified by a human before entry).
6. How to resolve subjects matching zero or several subtypes.

---

## D-004 — Deadline, deliverables and hardware — **OPEN** (deadline) / facts recorded
*2026-10-12*

- **Hardware (measured):** AMD Ryzen 5 7530U, 6 cores / 12 threads; 15.3 GB RAM; AMD Radeon
  integrated graphics (no CUDA GPU); ~30 GB free on C:.
- **Implication:** CPU-only PyTorch. Small models (tens to hundreds of thousands of parameters),
  2–4 s epochs, modest batch sizes. Feasible for ~300 subjects × a few hundred epochs. ICA on
  ~1,000 recordings will take hours on CPU, so preprocessing outputs will be cached. Fallback for
  hyperparameter sweeps: a free hosted GPU (e.g. Google Colab), only if needed and stated.
- **Deadline:** plan assumes ~14 weeks from 2026-10-12 (≈ 2027-01-18). **Unconfirmed.** Need: the
  actual submission date, mid-term review dates, and the required deliverables (report format,
  presentation, demo, viva).

---

## D-005 — Python version and venv location — **ASSUMED** (agent, reversible)
*2026-10-12*

- **Python 3.13.3 instead of the spec's 3.11.** Only 3.13 is installed; the full stack
  (MNE, PyTorch 2.x CPU, PyG, numba/antropy) installs on it. Installing 3.11 would mean a
  system-wide install, which the agent did not do without asking. *Conflicts with the master
  prompt's stack table — flagged to owner.* To change: install 3.11, recreate the venv, reinstall from `requirements.txt`.
- **venv at `%USERPROFILE%\.venvs\eeg-minor`, not inside the repo**, because the repo sits in
  OneDrive and syncing a ~1.5 GB venv is slow and error-prone (see I-001).
- **PyTorch CPU wheel** (`--index-url https://download.pytorch.org/whl/cpu`) because there is no CUDA GPU.
- **PyG without optional compiled extensions** (`torch-scatter`, `torch-sparse`): pure-Python
  `torch_geometric` covers GCNConv; add extensions only if profiling shows a need.

## D-006 — Repo root and layout — **ASSUMED** (agent)
*2026-10-12*

The `Minor Project` folder is the repo root (the spec's `project/`). Layout follows master prompt
section 5. Added `docs/phases/` for per-phase notes and `docs/improvements.md` for proposals.
`pytest.ini` sets `tests/` as the test root.

## D-007 — `src/` package layout and sprint restructure — **ASSUMED** (agent)
*2026-10-12*

The sprint prompt (WU-01) requires `pip install -e .`. Flat top-level packages named
`models`, `features`, `api` etc. collide with common names and cannot be installed cleanly, so
all code moved to `src/qeeg_pipeline/<subpackage>/`. Repo-level folders `configs/`, `data/`,
`experiments/`, `reports/`, `models/checkpoints/`, `knowledge_base/`, `orchestration/`, `docs/`,
`tests/`, `scripts/` stay at the root. Progress tracking moved to `docs/progress/` per the sprint
prompt; `docs/decisions.md` remains the append-only decision log.

## D-008 — Sprint runs on synthetic data only — **DECIDED** (owner, via sprint prompt)
*2026-10-12*

No real or sample dataset is downloaded in this session. Six placeholder archetypes
(`archetype_0..5`) with artificial spectral/connectivity differences test the plumbing; nothing
measured on them is a research result. The real dataset, montage, labels and subtype source
remain open (D-001..D-004).

## D-009 — Synthetic background gets a common spatial component — **ASSUMED** (agent)
*2026-10-12, during WU-08*

Calibrating the bad-channel detector showed clean synthetic channels correlated only r≈0.13 with
their neighbours, far below real EEG (0.5–0.9), because the 1/f background was independent per
channel. `common_fraction` (now 0.3) applies to the background as well as the bands, giving
neighbour correlations in a realistic range so the `uncorrelated` detector has a margin. The three
cohorts were regenerated (new synthetic config hash); nothing downstream had used them yet.
Also added `noisy_min_ratio`/`hf_min_ratio` guards to the noisy detector (see docs/preprocessing.md).

## D-010 — Order of preprocessing steps: reference before ICA — **ASSUMED** (agent)
*2026-10-12, WU-09/10*

Order: validate → filter/notch/resample → bad channels + interpolation → **average reference → ICA**
→ epoch → reject. The sprint groups "re-reference" with epoching (WU-10) but the pitfall table requires
the ICA component count to respect the rank drop caused by interpolation and average referencing, and
ICLabel expects average-referenced data. Fitting ICA after the reference makes both exact:
`n_components = rank = n_channels − n_interpolated − 1`. Changing the order means editing
`preprocess_recording` in `preprocessing/pipeline.py` and re-running everything (new config hash).

## D-011 — Bad-channel statistics are windowed medians — **ASSUMED** (agent)
*2026-10-12, Gate C dry run*

The first cohort run rejected sub-008 and sub-009 (no injected bad channel) because all four temporal
channels tripped the high-frequency detector: the generator's muscle bursts (a few seconds per minute
on T* channels) raised the whole-recording HF share ≥ 2× the median. Transient contamination belongs
to epoch rejection/ICA, not channel interpolation, so per-channel std and HF share are now medians over
2 s windows (`bad_channels.metric_window_s`). Thresholds were not loosened. A persistently bad electrode
is bad in most windows and is still caught (tests unchanged and passing).

## D-012 — Connectivity backend: vectorised FFT estimator for development; mne as reference — **ASSUMED** (agent)
*2026-10-12, WU-15*

`mne_connectivity.spectral_connectivity_time` (multitaper, 45 frequencies) costs 780 ms per 19-channel
epoch (23 s per subject, ~25 min per 60-subject cohort, 220 s for the assembly tests alone). A
vectorised Welch-segment estimator (`connectivity.backend: fft`) computes the same wPLI / coherence / PLV
definitions from Hann-windowed 1 s segments in 0.4–1.6 ms per epoch. It is kept **beside** the mne
backend behind a config switch; the dev profile uses `fft`, the base config keeps `mne`.

Evidence (coupled synthetic data, 2 s epochs, 19 ch): coherence subject-mean matrices agree between
backends with r = 0.81–0.90 (alpha–gamma); wPLI only r ≈ 0.45–0.70, because **per-epoch wPLI on 2 s
epochs is dominated by estimator noise under either backend** (independent pairs sit at ≈ 0.5 for both).
On structured coupling (four pairs with graded strengths) both backends rank the pairs identically
(r > 0.9). Consequence for the science, logged as I-008: per-epoch wPLI adjacency is noisy; for real data
consider subject-level connectivity across epochs (`spectral_connectivity_epochs`) or longer epochs.
The GCN's per-epoch adjacency on synthetic data is a plumbing check only.

## D-013 — GCN implementation: dense pure-PyTorch by default, PyG as an optional parity variant — **ASSUMED** (agent)
*2026-10-12, WU-19*

Graphs here have 8–64 nodes and batch cleanly as (batch, N, N) tensors; a dense Kipf-normalised layer
needs no compiled extensions and is identical in output to `torch_geometric.nn.GCNConv` with
`add_self_loops=True, normalize=True` (parity test, max |Δ| < 1e-5 after copying weights). PyG stays in
`requirements-optional.txt` and behind `model.branches.gcn.implementation: pyg` for future sparse/large
graphs. Change by setting that key; the parity test guards equivalence.
