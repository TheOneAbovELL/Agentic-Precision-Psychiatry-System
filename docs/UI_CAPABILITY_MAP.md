# UI capability map (v2.2)

Where every capability lives. Nothing from the earlier ten-screen UI was dropped; entry points moved.
Primary navigation: **Overview, New Analysis, Recordings, Results, Reports**, plus one **Advanced** link.

| Capability | Where | Endpoint(s) |
|---|---|---|
| Purpose, dataset, research status | **Overview**: two actions, a four-row dataset list, and three separate statuses (processing pipeline, model, scientific validation) | `/api/overview`, `/api/validation`, `/api/runs` |
| Pick a study recording, see its quality-control record, analyse | **New Analysis** (steps: Recording, Validation, Processing, Features, Model output, Interpretation, Report) | `/api/samples`, `/api/recordings/{id}`, `/api/samples/{id}/analyze` |
| Upload or server path, check before running | **New Analysis → Analyse your own recording** | `/api/analyze`, `/api/analyze_path`, `/api/validate_upload` |
| Subject id, operator, synthetic flag, HAM-A / MADRS, API key | **Analyse your own recording → Advanced options** | same |
| Live stages, cancel | **New Analysis** progress panel (cancel takes effect after the current stage) | `/api/runs/{id}`, `.../cancel` |
| Recording list and filters | **Recordings** | `/api/recordings` |
| Signal Explorer and Preprocessing Details | **Recordings → one recording** | `/api/recordings/{id}`, `.../signal` |
| Essential result (about 30 seconds) | **Results → Summary**: what was analysed, measured, model output, reliability, first considerations, no diagnosis | `/api/runs/{id}`, `/api/runs/{id}/evidence` |
| Findings with supporting evidence (distribution, lobe table, definition) | **Results → Findings & evidence** | evidence |
| Spectrum before/after, band power by lobe, band distributions | **Results → Spectral** | run, evidence |
| Lobe matrix, full labelled 68 x 68 matrix, connectivity distributions | **Results → Connectivity** | run, evidence |
| Cortical map, largest single-feature differences | **Results → Features** | run, evidence |
| Probabilities, checkpoint, calibration, model comparison | **Results → Model & reliability** | run, evidence |
| Review considerations, interpretation record, rationale, rating scales | **Results → Review & interpretation** | run, evidence |
| Recording metadata, processing configuration, provenance hashes | **Results → Record** | run, evidence |
| Report viewer, PDF, HTML | **Reports** (also from Results → Summary) | `/api/runs/{id}/report`, `.../report.pdf` |
| Run history | **Results** | `/api/runs` |
| Spectral Analysis / Connectivity for the latest run | **Advanced** index (deep links `#/result/<id>/spectral`) | |
| Cluster Validation: method, candidate k, metrics, stability, held-out and baselines, shuffled-label controls, limitations | **Advanced → Cluster Validation** | `/api/validation`, `/api/overview`, `/api/about` |
| Model Evaluation (ablations, confusion matrix, figures) | **Advanced → Model Evaluation** | `/api/experiments` |
| Feature Explorer | **Advanced → Feature Explorer** | `/api/overview` |
| Workflow Information (stages, benchmark, n8n note) | **Advanced → Workflow Information** | `/api/pipeline`, `/api/benchmark` |
| Models, data sets, audit trail, About, technical metadata | **Advanced → System Information** | `/api/models`, `/api/datasets`, `/api/audit`, `/api/about` |

## Wording and boundaries
* An unvalidated group is shown as "exploratory cluster", never as a subtype (UI and report). The knowledge-base record and its
  hash are unchanged.
* Pharmacotherapy, TMS and psychotherapy fields are not shown anywhere in the UI or the report.
* Differences are stated against the study's development participants (not healthy controls) and are never called abnormal.
* Review considerations are triggered by facts of the run or by stated limits of the method. They are not diagnoses.
* Server-decided warnings appear as one compact notice that keeps the full server text.

## Design
One light theme. Off-white `#F7F8F6`, white surfaces, deep slate `#203A43`, teal `#56877F` (rules and marks), soft sage, neutral
borders, amber for caution, restrained red for errors. The teal itself gives 4.1:1 with white, below the 4.5:1 needed for text,
so buttons and links use darker shades of it. The colours are a styling choice, not a validated clinical scale. State is always
written in words; colour only supports it.
