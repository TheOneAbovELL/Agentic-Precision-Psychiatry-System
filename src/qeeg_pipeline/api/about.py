"""Static content of the UI's Pipeline and About screens (served by ``/api/pipeline`` and ``/api/about``).

The pipeline view is built from the configuration actually loaded, so it shows the parameters this server
runs with, not a description that can drift. The About text states what the system is and is not, what has
been verified, and what is left for the major project (section 9 of the project brief: a short, honest Future
Plans stub; none of those components is built here).
"""
from __future__ import annotations

from typing import Any

from qeeg_pipeline import __version__

TITLE = ("Agentic Precision-Psychiatry Recommendation System on Multi-Branch qEEG Subtyping: "
         "A Feasibility Study")

SOURCE = ("Tozzi L, Zhang X, Pines A, et al. Personalized brain circuit scores identify clinically distinct "
          "biotypes in depression and anxiety. Nat Med. 2024;30:2076-2087. doi:10.1038/s41591-024-03057-9")

WHAT_IT_IS = [
    "A research prototype that tests whether a resting-state qEEG pipeline can be built end to end: "
    "validation, preprocessing, feature extraction, a multi-branch classifier (CNN, graph network, "
    "transformer) and a recommendation step that copies text from a knowledge-base record.",
    "Decision support for a qualified clinician's review. It does not diagnose and it does not prescribe.",
    "The recommendation text is copied from the knowledge-base record of the predicted biotype before any "
    "language model is called; a language model, when enabled, may only write the rationale, and its text "
    "is rejected if it names a treatment.",
]

LIMITATIONS = [
    "Every model in this build was trained and evaluated on SYNTHETIC recordings generated from this "
    "project's own assumptions. The numbers show that the pipeline and the evaluation run correctly; they "
    "say nothing about real patients.",
    "The six biotypes come from Tozzi et al. 2024, who derived them from task-free and task-evoked fMRI. "
    "Three of the defining circuits (negative affect, positive affect, cognitive control) are task-evoked; "
    "resting EEG cannot measure them directly. The paper itself reports that task-free scores alone did "
    "not separate the biotypes better than a null model (p. 2082).",
    "The knowledge base is a DRAFT. Its treatment statements are restricted to what the source reports "
    "(for example, the P values on pp. 2081-2082) and have not been reviewed by a clinician. The source "
    "has no TMS data; the TMS field says so.",
    "No normative healthy-control database is available: biomarker z-scores are computed against a named "
    "group of training subjects (a stand-in, not a norm).",
    "Cortical regions are estimated with a template head (fsaverage) and a few dozen scalp electrodes: "
    "neighbouring regions share signal, and subcortical structures are not estimated at all.",
    "No real recordings, no ethics approval for patient data, and no clinician ratings have been used yet.",
    "Model confidence is the classifier's probability for its predicted class. It is not clinical "
    "certainty.",
]

VERIFIED = [
    "Pipeline runs end to end on the 32-channel protocol montage and on 19 channels (automated tests).",
    "Subject-level splits only; scalers fitted on training subjects only; checkpoints refuse a wrong "
    "montage (regression tests).",
    "Treatment fields cannot be changed by the language model; the clinical_review mode cannot be "
    "bypassed; the watermark and the synthetic flag are decided by the server (regression tests).",
    "Label-shuffle controls stay at chance, so the evaluation shows no sign of leakage (experiment bundle).",
]

NOT_VERIFIED = [
    "Any clinical validity of the biotype predictions.",
    "Whether the knowledge-base treatment statements apply to an EEG-derived biotype.",
    "Agreement of the system with psychiatrists (planned, see Future plans).",
]

FUTURE_PLANS = [
    {"name": "Validation against psychiatrists (Cohen's kappa)",
     "what": "Psychiatrists at AIIMS Patna rate the same recordings independently; agreement between the "
             "system and each rater, and between raters, is reported with Cohen's / Fleiss' kappa. The "
             "export and ingest tools exist (scripts/manual_rating_template.py); the study needs ethics "
             "approval, real recordings and rater time.",
     "status": "planned for the major project - not done"},
    {"name": "Explanation agent",
     "what": "Explains which features and regions drove a prediction, in terms a clinician can check.",
     "status": "planned for the major project - not built"},
    {"name": "Retrieval-augmented evidence (RAG)",
     "what": "Retrieves and cites published evidence for each statement instead of a fixed knowledge base; "
             "every retrieved claim would still need clinician sign-off.",
     "status": "planned for the major project - not built"},
    {"name": "Feedback and outcome agent",
     "what": "Records the clinician's decision and the patient's outcome so the system can be audited and "
             "re-evaluated over time.",
     "status": "planned for the major project - not built"},
    {"name": "Real-data study",
     "what": "Protocol recordings (32 channels, 1000 Hz, 10 min eyes closed) with the Appendix-1 participant "
             "sheet, normative controls, clinician labels, a clinician-verified knowledge base. The pipeline takes "
             "them without code changes (Datasets screen, docs/DATA_INTEGRATION_GUIDE.md).",
     "status": "needs data, ethics approval and clinician review"},
]


WHAT_IT_IS_DERIVED = [
    "A research prototype that runs a resting-state qEEG pipeline end to end: validation, preprocessing, feature "
    "extraction, exploratory clustering, a multi-branch model (CNN, graph network, Transformer) and an evidence report.",
    "A tool for researchers and qualified clinicians to inspect computed findings. It does not diagnose and does not "
    "recommend or select a treatment.",
]

LIMITATIONS_DERIVED = [
    "The data set has no diagnostic labels, rating scales or outcomes. The groups were derived by clustering the EEG "
    "features themselves, so they have no clinical meaning and a model that reproduces them proves nothing about people.",
    "No external data set has been used. All results come from one study sample.",
    "The comparison group in each analysis is the study's own development participants, not healthy controls or a "
    "normative database.",
    "Cortical regions are estimated with a template head (fsaverage) and 31 scalp electrodes: neighbouring regions share "
    "signal, and subcortical structures are not estimated at all.",
    "The recording reference channel (Cz) is absent from the files, no EOG channel was recorded, and recording conditions "
    "such as medication or vigilance are not part of the analysis.",
    "Stroop measures were recorded on other days and are not time-locked to the EEG.",
    "Model confidence is the classifier's probability for its output. It is not clinical certainty.",
]

VERIFIED_DERIVED = [
    "The processing pipeline runs end to end on the study recordings and on test data (automated tests).",
    "Subject-level splits only; the test set was set aside before clustering; scalers are fitted on training participants.",
    "Shuffled-label controls stay at chance, so the evaluation shows no sign of leakage (results bundle).",
]

NOT_VERIFIED_DERIVED = [
    "That any cluster is a real, stable subtype (the validity checks were not passed).",
    "That the model generalises, or has any clinical validity.",
]


def about(label_provenance: str | None = None) -> dict[str, Any]:
    """The About text for the model being served: a data-derived model is not described with the synthetic build's text."""
    if label_provenance == "cluster_derived":
        base = about()
        return {**base, "what_it_is": WHAT_IT_IS_DERIVED, "limitations": LIMITATIONS_DERIVED, "verified": VERIFIED_DERIVED,
                "not_verified": NOT_VERIFIED_DERIVED, "source": "Cluster method: this project's protocol (docs/decisions.md, "
                "D-039 and D-042)."}
    return {"title": TITLE, "version": __version__, "source": SOURCE, "what_it_is": WHAT_IT_IS,
            "limitations": LIMITATIONS, "verified": VERIFIED, "not_verified": NOT_VERIFIED,
            "future_plans": FUTURE_PLANS}


def pipeline(cfg: Any, montage: Any) -> dict[str, Any]:
    """The stages with the parameters of the loaded configuration."""
    pp, ft, md, tr = cfg.preprocess, cfg.features, cfg.model, cfg.train
    ica, ep = pp.ica, pp.epoch
    branches = [n for n, b in md.branches.items() if b.enabled]
    stages = [
        {"id": "validate", "name": "Load and validate",
         "params": {"montage": f"{montage.name} ({montage.n_channels} channels)",
                    "minimum duration": f"{cfg.data.min_duration_s} s" if cfg.data.min_duration_s else "not set",
                    "missing channels allowed": cfg.data.validation.max_missing_channels},
         "does": "Reads EDF/BDF/GDF/BrainVision/EEGLAB/FIF/CSV (and BIDS channel types), maps channel names to the "
                 "montage, keeps recorded EOG aside for ICA, drops other non-EEG channels, rejects files that are "
                 "too short, flat, clipped or duplicated."},
        {"id": "filter", "name": "Filter and resample",
         "params": {"band-pass": f"{pp.bandpass_hz[0]}-{pp.bandpass_hz[1]} Hz",
                    "notch": f"{pp.notch_hz} Hz" if pp.notch_hz else "off",
                    "resample to": f"{pp.target_fs} Hz" if pp.target_fs else "input rate"},
         "does": "Zero-phase FIR band-pass, mains notch, resampling to a common rate."},
        {"id": "bad_channels", "name": "Bad channels",
         "params": {"method": pp.bad_channels.method or "off", "interpolate": pp.bad_channels.interpolate,
                    "max interpolated": pp.bad_channels.max_interpolate},
         "does": "Flags flat, noisy and uncorrelated channels and interpolates them (spherical spline)."},
        {"id": "reference", "name": "Re-reference", "params": {"reference": pp.reference},
         "does": "Average reference, applied before ICA (D-010); removing ICA components keeps the data "
                 "average-referenced, so the result equals the protocol's re-referencing after ICA."},
        {"id": "ica", "name": "ICA artefact removal",
         "params": {"enabled": ica.enabled, "method": ica.method, "fit high-pass": f"{ica.fit_highpass_hz} Hz",
                    "EOG reference": {"auto": "recorded EOG if present, else the Fp proxy", "recorded": "recorded EOG only",
                                      "proxy": "frontal Fp proxy"}[ica.eog_source],
                    "EOG correlation limit": ica.eog_corr_threshold or "off",
                    "ICLabel rejects": ", ".join(ica.icalabel_reject_labels or []) or "off",
                    "max components removed": ica.max_components_removed},
         "does": "Removes artefact components by the rules listed (correlation with the recorded EOG channels, or "
                 "a frontal proxy when the file has none; ICLabel classes when mne-icalabel is installed)."},
        {"id": "epochs", "name": "Epochs",
         "params": {"length": f"{ep.length_s} s", "overlap": f"{ep.overlap_s} s",
                    "peak-to-peak rejection": f"{ep.reject_peak_to_peak_uv} µV" if ep.reject_peak_to_peak_uv else "off",
                    "minimum clean epochs": pp.min_clean_epochs_per_subject},
         "does": "Fixed-length epochs; epochs above the amplitude limit are dropped."},
        {"id": "cortical", "name": "Cortical nodes",
         "params": ({"node set": f"{ft.cortical.atlas} (Desikan-Killiany) cortical regions" if ft.cortical.atlas == "aparc"
                     else ft.cortical.atlas, "inverse": f"{ft.cortical.method}, SNR {ft.cortical.snr:g}",
                     "head model": "fsaverage template (3-layer BEM)", "subcortical": "excluded"}
                    if ft.node_definition == "cortical" else {"node set": ft.node_definition}),
         "does": "Projects the average-referenced epochs onto cortical regions with a fixed template inverse "
                 "operator (one matrix per montage, built once from fsaverage); every feature and the graph use "
                 "these regions. A template head, not the subject's anatomy."},
        {"id": "features", "name": "Features",
         "params": {"families": ", ".join(ft.families_enabled), "bands": ", ".join(f"{k} {v[0]}-{v[1]} Hz" for k, v in ft.bands_hz.items()),
                    "connectivity": ft.connectivity.measure or "off", "graph nodes": ft.node_definition},
         "does": "Absolute and relative band power, ratios, asymmetry, regional power; functional "
                 "connectivity per band; Hjorth parameters, sample entropy, Higuchi fractal dimension."},
        {"id": "model", "name": "Multi-branch model",
         "params": {"branches": ", ".join(branches), "fusion": md.fusion.rule, "subject score": md.subject_aggregation,
                    "calibration": f"temperature ({tr.temperature_rule})"},
         "does": "Each branch reads one view of the epoch (time series, connectivity graph, tokens); the "
                 "fusion layer combines them; epoch probabilities are averaged per subject."},
        {"id": "recommendation", "name": "Interpretation record",
         "params": {"knowledge base mode": cfg.agent.mode, "language model": cfg.agent.llm.provider,
                    "reference group": cfg.agent.reference_group or "all training subjects"},
         "does": "Copies the record of the model's output from the knowledge base, compares the record's features with "
                 "the reference group, and writes a rationale that may not name a treatment. No treatment is shown."},
        {"id": "report", "name": "Analysis report",
         "params": {"format": "HTML (A4 print layout), PDF when a PDF tool is installed"},
         "does": "Self-contained report: quality, observations against the study's development participants, model "
                 "output, validation status, review considerations and limitations; the watermark is decided by the server."},
    ]
    return {"stages": stages, "config_hash": cfg.hash}
