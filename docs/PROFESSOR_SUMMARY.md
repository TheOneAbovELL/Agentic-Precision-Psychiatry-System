# Project summary for the panel (one page)

**Agentic Precision-Psychiatry Recommendation System on Multi-Branch qEEG Subtyping - a feasibility study**

**Problem.** Depression and anxiety are biologically heterogeneous. A resting EEG is cheap and non-invasive; can software
turn a raw recording into a structured, explainable, clinician-facing report, end to end, without ever diagnosing or
choosing a treatment itself?

**Data.** The ICMR resting-state EEG set: 297 files, which are 168 unique recordings of 163 participants after removing
identical copies and recordings whose owner could not be established (such as ICMR28/29, which are filed under several
numbers). 31 channels, 1000 Hz, about 12 minutes each. The set has **no diagnosis, no group label and no rating
scales**. A Stroop task exists for 105 participants but was recorded on other days, so it is not time-locked to the EEG.
157 recordings passed quality control. The original files were never modified.

**Method.** Filtering and ICA artefact removal (ICLabel) → 250 Hz, 2-second epochs → projection onto 68 cortical regions
with an eLORETA template head → spectral, connectivity (wPLI) and nonlinear features → a model with three branches
(1D-CNN, graph network over the cortical regions, Transformer) fused before classification → a recommendation layer
that copies text from a knowledge base and compares the subject with a reference group → an A4 clinician report
(HTML and PDF). The web application opens on the main task, analysing your own EEG recording, with live processing stages; it has Recordings with a signal viewer, Results, Reports and an Advanced menu. For each recording it explains what was measured and where it sits among the study's own development participants (not healthy controls), shows the supporting evidence, states separately whether the software ran, whether a model produced an output and whether anything is scientifically established (it is not), and lists points for a reviewer. It gives no diagnosis and no treatment text. Because the data have no labels, subtypes were *discovered* by hierarchical clustering (the AIIMS
protocol's method) on 118 development participants, with 39 held out before any clustering.

**Honest result.**
1. **No number of subtypes (2-6) passed the validity checks** (silhouette better than a random null *and* reproducible
   across random halves). k = 6 beat the null (p = 0.024) but is not reproducible (r = 0.47); k = 2 is reproducible
   (r = 0.70) but no better than chance (p = 0.41). k = 2 was used only so the pipeline can run; every screen and report
   says the subtypes are unconfirmed.
2. The two groups differ mainly in a noise-sensitive complexity measure and partly track recording quality (rejected
   epochs 3 % vs 8 %, p = 0.007). Stroop reaction times differ between them (exploratory, uncorrected), but not the
   interference effect, which fits general slowing rather than a cognitive-control signature.
3. **The deep fusion model did not beat simple baselines**: macro-F1 0.654 on the 39 held-out participants (95 %
   interval 0.48-0.81, chance 0.50) versus 0.85-0.92 for logistic regression, random forest and gradient boosting. The
   shuffled-label controls sit at chance, so there is no leakage.
4. The labels are built from the same features the models see, so a high score only shows that a model re-learns the
   clustering. It is not evidence about patients.

**What the software demonstrates.** A complete, reproducible, safe workflow: an unlabelled data set goes in (by folder, no
code changes), a trained model and report come out, in one app. Safety is enforced in code and tests: the model never
selects a treatment, treatment fields are copied from the knowledge base and stay marked UNVERIFIED, the watermark and
the data-derived warning are decided by the server, and a rationale that names a treatment or claims a diagnosis is
rejected. Nothing leaves the computer; no paid service is needed.

**Limitations.** No clinical labels, so nothing is clinically validated. Cz was the recording reference and is absent, so
the average reference is over 31 channels. The head model is a template, not the participant's MRI, and 31 electrodes
resolve cortical regions only coarsely (neighbouring regions share signal). Eye artefacts are handled with a frontal-channel
proxy (no EOG was recorded) and ICA removal is capped at 8 components. Stroop is not time-locked to the EEG. The
knowledge base is a DRAFT built from one paper with no treatment evidence for data-derived groups. The held-out set is 39
participants, so intervals are wide.

**Next.** Obtain clinician labels or circuit scores, healthy controls for a normative reference, a time-locked task
recording, and clinician review of the knowledge base; then re-run the same pipeline on the new data folder.
