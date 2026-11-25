# UI capability map (final)

Where every capability lives. Nothing from the earlier ten-screen UI was dropped; entry points moved.
Primary navigation: **Overview, New Analysis, Recordings, Results, Reports**, plus the **Advanced** menu.

| Capability | Where | Endpoint(s) |
|---|---|---|
| **Analyse your own recording**: drop or choose a file, automatic check, summary, upload progress | **Overview** (first screen) and **Analyse EEG** | `/api/validate_upload`, `/api/analyze` |
| Study sample with its quality-control record | same screen, right-hand panel | `/api/samples`, `/api/recordings/{id}`, `/api/samples/{id}/analyze` |
| Server path, subject id, operator, synthetic flag, HAM-A / MADRS, API key | **Advanced options** under the drop zone | `/api/analyze_path` |
| Live stages, cancel, retry, recovery after reload | **Analyse EEG** processing screen | `/api/runs/{id}`, `.../cancel` |
| Dataset facts and research status | **Overview**, below the analysis panel | `/api/overview`, `/api/validation`, `/api/runs` |
| EEG traces behind a result (raw and preprocessed) | **Results → EEG signal** | `/api/runs/{id}/signal` |
| Recording list and filters | **Recordings** | `/api/recordings` |
| Signal Explorer and Preprocessing Details | **Recordings → one recording** | `/api/recordings/{id}`, `.../signal` |
| Essential result (about 30 seconds) | **Results → Summary**: what was analysed, measured, model output, reliability, first considerations, no diagnosis | `/api/runs/{id}`, `/api/runs/{id}/evidence` |
| Findings with supporting evidence (distribution, lobe table, definition) | **Results → Findings & evidence** | evidence |
| Spectrum before/after, band power by lobe, band distributions | **Results → Spectral** | run, evidence |
| Lobe matrix, full labelled 68 x 68 matrix, connectivity distributions | **Results → Connectivity** | run, evidence |
| Cortical map, largest single-feature differences | **Results → Features** | run, evidence |
| Probabilities, checkpoint, calibration, model comparison | **Results → Reliability & model** | run, evidence |
| Review considerations, interpretation record, rationale, rating scales | **Results → Review & interpretation** | run, evidence |
| Recording metadata, processing configuration, provenance hashes | **Results → Record** | run, evidence |
| Report viewer, PDF, HTML | **Reports** (also from Results → Summary) | `/api/runs/{id}/report`, `.../report.pdf` |
| Run history | **Results** | `/api/runs` |
| Spectral Analysis / Connectivity for the latest run | **Advanced** index (deep links `#/result/<id>/spectral`) | |
| Subtype Discovery: method, candidate k, metrics, stability, held-out and baselines, shuffled-label controls, limitations | **Advanced → Subtype Discovery** | `/api/validation`, `/api/overview`, `/api/about` |
| Model Evaluation (ablations, confusion matrix, figures) | **Advanced → Model Evaluation** | `/api/experiments` |
| Feature Explorer | **Advanced → Feature Explorer** | `/api/overview` |
| Research Methodology (stages, benchmark, n8n note) | **Advanced → Research Methodology** | `/api/pipeline`, `/api/benchmark` |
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
