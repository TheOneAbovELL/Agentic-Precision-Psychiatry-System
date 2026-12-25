# Dataset added: Cavanagh ds003478 (written 2026-12-25, before any TDBRAIN group comparison or any Cavanagh score)

- Source: OpenNeuro ds003478 (Cavanagh et al.), CC0. Resting EEG, 122 students, 64 channels, 500 Hz, BDI and trait anxiety.
- Why: MODMA is not available yet, and the TDBRAIN participants file is missing, so no other set has a comparison group.
- Role: the resting-connectivity circuits only (D, S, A), as for TDBRAIN. No biotype rule, threshold or band changes, so the
  protocol file and its hash stay as they are.
- Controls: BDI below 7. Patients: BDI 13 or more. Others are left out. First rest run; eyes-closed minutes for scoring,
  eyes-open for reliability. Cleaning: the TDBRAIN profile with 60 Hz mains and interpolation capped at 12.5% of 60 channels.
- Limits: high scorers are students, mostly without a clinical diagnosis. Results are a separate dataset, not a replacement
  for MODMA, and the emotion-task circuits stay unmeasured.
