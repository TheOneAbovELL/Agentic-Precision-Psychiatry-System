# Participant sheet - data dictionary

Generated from `src/qeeg_pipeline/data/participants.py` (`python scripts/gen_docs.py`). One row per recording session in `participants.csv` next to the recordings. Participant ID only: a sheet with name, contact or identity-number columns is refused. `NA`, `Not known` or an empty cell mean not recorded.


## A. Study and EEG recording

| column | type | allowed values | description |
|---|---|---|---|
| `participant_id` | id |  | Pseudonymous participant ID (the only identifier in the analysis dataset) |
| `session` | text |  | Session label when one participant has several recordings (else empty) |
| `recording_file` | text |  | Recording file, relative to the dataset folder (e.g. recordings/P001.edf) |
| `assessment_date` | date |  | Date of assessment (YYYY-MM-DD) |
| `rater_id` | text |  | Assessing clinician / rater (code, not a name) |
| `consent_obtained` | yesno | yes / no | Informed consent obtained |
| `ethics_reference` | text |  | Ethics approval reference |
| `recording_datetime` | datetime |  | EEG recording date and time (YYYY-MM-DD HH:MM) |
| `recording_condition` | code | resting_eyes_closed / resting_eyes_open / other | EEG recording condition |
| `technician_equipment` | text |  | EEG technician code / equipment |
| `sleep_hours` | float | 0-24 | Hours of sleep the previous night |
| `substances_2h` | codes | none / caffeine / nicotine / alcohol | Caffeine, nicotine or alcohol in the 2 hours before recording (; separated) |
| `participant_state` | code | alert / drowsy / fell_asleep | Participant state during recording |
| `fell_asleep_time` | text |  | If fell asleep: time (mm:ss into the recording) |
| `recording_notes` | text |  | Eyes-closed compliance; notable artefacts / bad channels |

## B. Sociodemographic

| column | type | allowed values | description |
|---|---|---|---|
| `age_years` | float | 0-120 | Age (years) |
| `sex` | code | male / female / other | Sex |
| `handedness` | code | right / left / ambidextrous | Handedness |
| `marital_status` | code | single / married / separated_divorced / widowed | Marital status |
| `education` | text |  | Education (completed years / highest qualification) |
| `occupation_status` | code | employed / unemployed / student / homemaker / retired | Occupation and employment status |
| `residence` | code | urban / semi_urban / rural | Place of residence |
| `family_type` | code | nuclear / joint / living_alone | Family type |
| `income_ses` | text |  | Monthly household income / socioeconomic status |
| `primary_language` | text |  | Primary language |

## C. Clinical history

| column | type | allowed values | description |
|---|---|---|---|
| `primary_diagnosis` | text |  | Primary diagnosis (ICD-10 / DSM-5 code and name) |
| `comorbid_diagnoses` | text |  | Comorbid psychiatric diagnoses |
| `age_at_onset_years` | float | 0-120 | Age at onset (years) |
| `illness_duration_months` | float | >= 0 | Duration of illness (months) |
| `previous_episodes` | int | >= 0 | Number of previous episodes |
| `current_episode_months` | float | >= 0 | Duration of current episode (months) |
| `family_history` | code | none / present | Family history of psychiatric illness |
| `family_history_details` | text |  | If present: relation and diagnosis |
| `suicidality` | code | none / ideation / attempt | History of suicidal ideation / attempt |
| `suicide_attempt_date` | date |  | If attempt: date |
| `previous_treatment` | codes | none / medication / psychotherapy / tms_ect / other | Previous psychiatric treatment (; separated) |
| `substance_use` | code | none / current / past | Substance use (tobacco, alcohol, cannabis, other) |
| `substance_details` | text |  | Substance, quantity, duration |
| `neurological_history` | code | none / present | Neurological history (epilepsy, head injury with LOC, other) |
| `neurological_details` | text |  | If present: specify |
| `medical_conditions` | text |  | Other medical conditions (thyroid, diabetes, hypertension, ...) |
| `sensory_conditions` | text |  | Hearing / vision or other conditions that could affect recording |

## D. Current medication

| column | type | allowed values | description |
|---|---|---|---|
| `medication_status` | code | drug_naive / medication_free / on_medication | Medication status |
| `washout_days` | float | >= 0 | If medication-free: washout (days) |
| `medications` | text |  | Current medication: drug|class|daily dose|duration|last dose; one drug per ';' |

## E. Clinical rating scales

| column | type | allowed values | description |
|---|---|---|---|
| `ham_a_total` | int | 0-56 | Hamilton Anxiety Rating Scale (HAM-A) total score |
| `ham_a_date` | date |  | HAM-A date administered |
| `ham_a_rater` | text |  | HAM-A rater code |
| `madrs_total` | int | 0-60 | Montgomery-Asberg Depression Rating Scale (MADRS) total score |
| `madrs_date` | date |  | MADRS date administered |
| `madrs_rater` | text |  | MADRS rater code |

## F. Subtype assignment and review

| column | type | allowed values | description |
|---|---|---|---|
| `biotype_label` | text |  | Reference biotype assigned (registry id or label, e.g. ca_plus or CA+); empty = not assigned |
| `label_source` | code | clinical_consensus / circuit_score / cluster_derived / other | Source of label / ground truth |
| `label_source_other` | text |  | If other: describe |
| `inclusion_confirmed` | yesno | yes / no | Inclusion / exclusion criteria met (confirmed by clinician) |
| `exclusion_reason` | text |  | If not met: reason |
| `remarks` | text |  | Remarks |
| `completed_by` | text |  | Completed by (code) |
| `completed_date` | date |  | Date completed |

Rating scales are reported as raw totals; the pipeline does not assign severity bands.
