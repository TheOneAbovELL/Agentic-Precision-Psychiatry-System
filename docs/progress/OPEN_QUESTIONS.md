# Open questions for the owner

Each entry: what is unknown, why it matters, options, the agent's recommendation, status.
Work that does not depend on the answer continues. Cross-references `docs/decisions.md` (D-xxx).

| ID | Question | Why it matters | Options | Recommendation | Status |
|---|---|---|---|---|---|
| Q-01 | Montage: 19-channel 10-20 or 32-channel 10-10? (D-002) | Decides which montage YAML is `confirmed`, model input size, and which checkpoints are valid | 19 / 32 / other (supply the real cap's channel list) | Build channel-agnostic (done by contract); confirm with the guide before real data | OPEN |
| Q-02 | Label source: clinician / rule-based thresholds / clustering (D-001) | Defines what RQ1 measures; rule-based labels from qEEG features are circular with a qEEG model | A / B / C | B with C as a validity check, circularity stated in the write-up | OPEN |
| Q-03 | The authoritative six-subtype source (D-003) | Nothing clinical can be entered into the knowledge base without it | PDF / image / paper reference into `docs/sources/` | Supply the document; agent then follows `docs/knowledge_base_howto.md` (WU-25) | OPEN |
| Q-04 | Real dataset choice and access (D-002) | Sample size per class; access terms the owner must accept personally | TDBRAIN (DUA) / Mumtaz (open, small) / other | TDBRAIN primary, Mumtaz for development | OPEN |
| Q-05 | Deadline, review dates, deliverables (D-004) | Sets what can be cut (fallback order in Master Prompt §6) | — | Confirm the ~14-week assumption | OPEN |
| Q-06 | Python 3.13 instead of 3.11 | Both prompts ask for 3.11; only 3.13 is installed and the full stack works on it | keep 3.13 / install 3.11 | Keep 3.13 (A-001); switching costs an hour and gains nothing measurable | OPEN |
| Q-07 | LLM provider and API key supply for the Recommendation Agent (WU-27) | AnthropicClient activates only with a key in the environment | Anthropic / other / offline only | Offline template client is the default; add a key later via `.env` | OPEN |
| Q-08 | A tiny real EEG file (< 5 MB, any format) for loader testing | Synthetic files cannot expose real-world header quirks | — | Place one in `tests/fixtures/real/` when available; agent will not fetch any | OPEN |
| Q-09 | Mains frequency of the eventual recordings | Notch filter setting | 50 Hz (India) / 60 Hz | Default 50 Hz, configurable (A-004) | OPEN |
| Q-10 | Should the repo move out of OneDrive? (I-001) | Sync of data/venv/checkpoints; health data in a cloud folder | move / keep | Move to a non-synced path and back up with git | OPEN |
