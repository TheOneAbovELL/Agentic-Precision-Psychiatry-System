# UI capability map (redesign, v2.1)

Every capability of the earlier ten-screen UI and where it lives now. Nothing was dropped; only the entry points moved.
Primary navigation has five items (Overview, New Analysis, Recordings, Results, Reports) plus one **Advanced** link.

| Capability | Before | Now | Endpoint(s) |
|---|---|---|---|
| Purpose, study facts, honest status | Overview (long) | **Overview**: one lede, four live facts, "Scientific status" (computed from the bundle), details expander | `/api/overview`, `/api/config` |
| Pick a participant and analyse | Overview sample card | **New Analysis** (sample picker) and **Recordings → viewer** ("Analyse this recording") | `/api/samples`, `/api/samples/{id}/analyze` |
| Upload a file / server path | Run | **New Analysis** (upload, or "a file already on the server") | `/api/analyze`, `/api/analyze_path` |
| Check a file before running | none | **New Analysis → Check this file** (metadata and verdict; file deleted at once) | `/api/validate_upload` (new) |
| Subject id, operator, synthetic flag, HAM-A / MADRS, API key | Run | **New Analysis → Advanced options** (collapsed) | same |
| Live stage progress, cancel | Run | **New Analysis** (progress panel) | `/api/runs/{id}`, `/api/runs/{id}/cancel` |
| Browse recordings, QC, split, cluster | Overview sample list | **Recordings** (filterable table) | `/api/recordings` (new) |
| EEG signal explorer (raw / preprocessed, channels, window, scale) | none | **Recordings → one recording** | `/api/recordings/{id}/signal` (new) |
| Preprocessing details, Stroop (independent) | Datasets / Overview | **Recordings → one recording** (expanders) | `/api/recordings/{id}` (new) |
| Assignment, probabilities, caveats | Result | **Results → Summary** | `/api/runs/{id}` |
| Raw vs cleaned spectrum, QC | Result | **Results → Signal quality** | same |
| Cortical map, lobe table | Result | **Results → Features** | same |
| Connectivity heat map | Result | **Results → Connectivity** | same |
| Supporting findings, rationale | Result | **Results → Interpretation** (no treatment fields) | same |
| Provenance, hashes, rating scales | Result | **Results → Details** | same |
| Run history | Results | **Results** (list) | `/api/runs` |
| Report (HTML, PDF), print | Result | **Reports** (list and viewer), also from Results → Summary | `/api/runs/{id}/report`, `.../report.pdf` |
| Subtype discovery, Stroop comparison, data audit | Overview | **Advanced → Subtype discovery** | `/api/overview` |
| Model comparison, controls, ablations, figures | Experiments | **Advanced → Model evaluation** | `/api/experiments` |
| Feature families and counts | none | **Advanced → Feature explorer** | `/api/overview` |
| Pipeline stages, automated benchmark, n8n note | Pipeline, Benchmark | **Advanced → Workflow status** | `/api/pipeline`, `/api/benchmark` |
| Models (serve one), data sets (create, check, train), audit trail, about | Models, Datasets, Audit, About | **Advanced → System information** (tabs); data-set pages `#/dataset/<name>` | `/api/models`, `/api/datasets`, `/api/audit`, `/api/about` |

## Deliberately not shown
Pharmacotherapy, TMS and psychotherapy fields of the knowledge-base record are no longer displayed in the UI or the report, and the
template rationale no longer restates them (they stay in the API payload for clinician-facing integrations and are still validated).
The interpretation layer explains EEG features; it does not prescribe.

## Design decisions
Palette: navy `#172B3A`, teal `#477C78`, off-white `#F4F5F2`, sage `#DCE5E2`, amber `#B98255` (caution only), a restrained red for errors.
One sans-serif family, no gradients, no shadows, no decorative charts. The colours are a styling choice, not a validated clinical scale.
Measured contrast (WCAG 2.x, computed from the token values): body text 13.3:1, muted text 6.2-6.5:1, links 6.6:1, button text 4.75:1,
amber/red messages 7.0-7.4:1 light; 7.8-15.9:1 dark; chart marks >= 3.1:1. State is never colour alone (labels, underlines, icons, text).
