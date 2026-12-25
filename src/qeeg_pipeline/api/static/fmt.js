// Pure formatting and decision helpers (no DOM): unit-tested with `node --test` (tests/js/).
// Banner rule: every warning shown in the UI is derived from a field the SERVER set; the browser never
// decides that data are real, that the knowledge base is verified or that a recording passed QC.

export const DASH = "—";

export function pct(x, digits = 1) {
  return typeof x === "number" && Number.isFinite(x) ? (100 * x).toFixed(digits) + " %" : DASH;
}

export function num(x, digits = 3) {
  return typeof x === "number" && Number.isFinite(x) ? x.toFixed(digits) : DASH;
}

export function secs(x) {
  if (typeof x !== "number" || !Number.isFinite(x)) return DASH;
  if (x < 1) return Math.round(x * 1000) + " ms";
  if (x < 120) return x.toFixed(x < 10 ? 2 : 1) + " s";
  return Math.floor(x / 60) + " min " + Math.round(x % 60) + " s";
}

export function utc(ts) {
  return typeof ts === "string" && ts ? ts.replace("T", " ").replace(/Z$/, " UTC") : DASH;
}

export function shortHash(hash, n = 12) {
  return typeof hash === "string" && hash ? hash.slice(0, n) : DASH;
}

export function ci(lo, hi, digits = 2) {
  return typeof lo === "number" && typeof hi === "number" ? "[" + lo.toFixed(digits) + ", " + hi.toFixed(digits) + "]" : "";
}

/** The loud banners for one run, most severe first. Each comes from a server field. */
export function runBanners(run, config) {
  const out = [];
  if (!run) return out;
  const p = run.prediction || {}, rec = run.recommendation || {}, rep = run.report || {};
  const qc = p.qc || {};
  if (run.status === "failed") out.push({ level: "bad", code: "FAILED", text: "RUN FAILED - " + ((run.error || {}).detail || "no result") });
  if (run.status === "cancelled") out.push({ level: "warn", code: "CANCELLED", text: "RUN CANCELLED - no result was produced" });
  if (qc.status && qc.status !== "ok") out.push({ level: "bad", code: "QC_FAILED", text: "QC FAILED - " + (qc.reject_reason || qc.status) });
  if (p.synthetic) out.push({ level: "warn", code: "SYNTHETIC", text: "SYNTHETIC DATA - generated test recording, not a patient" });
  // the report watermark joins its parts with " / "; the synthetic part already has its own banner
  const kbText = (rec.watermark || (config && config.kb_watermark ? config.kb_watermark_text : "") || "")
    .split(" / ").filter((part) => part && !(p.synthetic && /^SYNTHETIC DATA/.test(part))).join(" / ") || null;
  if (kbText) out.push({ level: "warn", code: "KB", text: kbText });
  if (rep.watermarked && !kbText && !p.synthetic) out.push({ level: "warn", code: "WATERMARK", text: "NOT CLINICALLY VERIFIED" });
  if (rec.low_confidence_flag) out.push({ level: "bad", code: "LOW_CONFIDENCE", text: "LOW CONFIDENCE - " + (rec.low_confidence_text || "clinician review required") });
  if (rec.task_dependent) out.push({ level: "warn", code: "TASK_DEPENDENT", text: rec.task_dependent_note || "This biotype is defined by task-evoked circuits that resting EEG cannot measure." });
  return out;
}

/** Banners for the whole application, from /health and /api/config. */
export function appBanners(health, config) {
  const out = [];
  if (!health) return [{ level: "bad", code: "OFFLINE", text: "SERVER UNREACHABLE - the analysis service is not responding" }];
  if (!health.checkpoint_loaded) {
    const why = config && config.checkpoint_error ? ` (${config.checkpoint_error}) - choose or train another on the Models screen` : "";
    out.push({ level: "bad", code: "NO_MODEL", text: "NO MODEL LOADED - analysis is unavailable" + why });
  }
  if (config && config.kb_watermark) out.push({ level: "warn", code: "KB", text: config.kb_watermark_text || "KNOWLEDGE BASE NOT CLINICALLY VERIFIED" });
  const st = config && config.subtype_structure;
  if (st && st.derived) {
    out.push({ level: "warn", code: "DATA_DERIVED", text: st.validated === false
      ? "DATA-DERIVED SUBTYPES - the cluster structure did NOT pass the validity checks; read every subtype as unconfirmed. These are research groupings, not diagnoses."
      : "DATA-DERIVED SUBTYPES - research groupings found by clustering, not diagnoses; no clinical meaning is established." });
  }
  const lp = config && config.provenance ? config.provenance.label_provenance : null;
  if (lp === "synthetic_generator") out.push({ level: "warn", code: "SYNTHETIC_MODEL", text: "SYNTHETIC DATA - the served model was trained on generated recordings" });
  return out;
}

/** Display wording for data-derived groups: an unvalidated cluster is never called a subtype. */
export function clusterWords(text) {
  return String(text ?? "").replace(/Subtype (\d+)(?: \(data-derived\))?/g, "Exploratory cluster $1").replace(/^cluster_(\d+)$/, "Exploratory cluster $1");
}

/** "DC+SC+AC+ - Default-mode ..." without repeating the label when the display name already starts with it. */
export function biotypeTitle(label, name, id) {
  if (!label) return name || id || DASH;
  if (!name || name === label) return label;
  return name.startsWith(label) ? name : label + " - " + name;
}

/** Stage rows for the progress view: [{name, label, status, seconds}] in server order. */
export const STAGE_LABELS = {
  load_model: "Load the trained model", validate: "Recording validation", filter: "Filtering and resampling",
  artifacts: "Artefact handling", epochs: "Epoching and rejection", features: "Feature extraction and connectivity",
  model: "Model inference", recommendation: "Interpretation record", report: "Result and report preparation",
  preprocess: "Signal preprocessing",
};
/** What each real backend step does. */
export const STAGE_DETAILS = {
  validate: "File format, channel names, sampling rate and amplitude.",
  filter: "Band-pass and mains notch filters, then resampling.",
  artifacts: "Bad channels, average reference and ICA removal of eye, muscle and other artefacts.",
  epochs: "Cuts 2-second segments and rejects the ones that still contain artefact.",
  features: "Projection to cortical regions, then spectral, connectivity and nonlinear features.",
  model: "The CNN, graph network and Transformer produce an output.",
  recommendation: "Matches the output to its knowledge-base record. No treatment is chosen.",
  report: "Computes the observations and writes the report.",
};

export function stageRows(run) {
  return ((run && run.stages) || []).map((st) => ({ ...st, label: STAGE_LABELS[st.name] || st.name, detail: STAGE_DETAILS[st.name] || "" }));
}

export function isActive(run) {
  return !!run && (run.status === "queued" || run.status === "running");
}

/** Sorted [label, probability] pairs, highest first. */
export function sortedProbabilities(probs) {
  return Object.entries(probs || {}).filter(([, v]) => typeof v === "number").sort((a, b) => b[1] - a[1]);
}

/** Validate a subject id exactly like the server's safe-name rule (the server re-checks). */
export function validSubjectId(sid) {
  return sid === "" || (/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(sid) && !sid.includes(".."));
}

/** Route from location.hash: "#/result/abc" -> {view: "result", arg: "abc"}. Unknown views fall back to "overview".
 *  Primary screens: overview, run (New analysis), recordings (+ recording/<id>), history (Results, + result/<id>), reports.
 *  Everything technical lives under advanced/<tab>. */
export const VIEWS = ["overview", "run", "recordings", "recording", "result", "history", "reports", "advanced", "dataset", "biotypes"];
export const ADVANCED_TABS = ["validation", "evaluation", "features", "methodology", "system", "spectral", "connectivity"];
export const RESULT_TABS = ["summary", "signal", "findings", "spectral", "connectivity", "features", "model", "review", "record"];
const ARG_RULE = {
  dataset: /^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$/,
  recording: /^[A-Za-z0-9_-]{1,40}$/,
  advanced: /^(validation|evaluation|features|methodology|system|spectral|connectivity)$/,
};

export function parseRoute(hash) {
  const parts = String(hash || "").replace(/^#\/?/, "").split("/").filter(Boolean);
  const view = VIEWS.includes(parts[0]) ? parts[0] : "overview";
  const rule = ARG_RULE[view] || /^[a-f0-9]{1,24}$/;
  const arg = parts[1] && rule.test(parts[1]) ? parts[1] : null;
  const tab = view === "result" && arg && RESULT_TABS.includes(parts[2]) ? parts[2] : null;
  return { view, arg, tab };
}

/** Keep a time window inside a recording: start in [0, total - dur], never negative. */
export function clampWindow(t0, dur, total) {
  const d = Math.min(Math.max(dur, 1), 30);
  return Math.max(0, Math.min(t0, Math.max(0, (total || d) - d)));
}

/** The application banners as one compact notice: a short label per server flag, with the server's full text kept. */
export function noticeItems(banners) {
  const short = { DATA_DERIVED: (t) => /did NOT pass/.test(t) ? "Exploratory clusters: structure not validated" : "Data-derived clusters: no clinical meaning established" };
  return banners.map((b) => ({ level: b.level, code: b.code, label: short[b.code] ? short[b.code](b.text) : b.text, text: b.text }));
}

/**
 * Three separate statements that must never be merged: does the processing run, can a model produce an output, and has
 * the research established anything. health: /health; runs: /api/runs items (newest first); validation: /api/validation.
 */
export function researchStatus(health, runs, validation) {
  const done = (runs || []).filter((r) => r.status === "completed" || r.status === "failed");
  const last = done[0];
  const pipeline = !last ? { state: "Not yet run", level: "idle", detail: "No analysis has finished on this installation." }
    : last.status === "completed" ? { state: "Working", level: "ok", detail: `Last analysis completed ${utc(last.created_at)}.` }
      : { state: "Last run failed", level: "bad", detail: "Open Results to see why the latest analysis did not finish." };
  const model = health && health.checkpoint_loaded
    ? { state: "Loaded", level: "ok", detail: "It can produce an output. That says nothing about whether the output is correct." }
    : { state: "Not loaded", level: "bad", detail: "No model output can be produced." };
  let science = { state: "Results unavailable", level: "warn", detail: "Treat every model output as unvalidated." };
  if (validation && validation.available) {
    const why = [];
    if (validation.structure_validated === false) why.push("no number of clusters passed validation");
    const base = (validation.models || []).filter((m) => m.kind === "baseline" && typeof m.test_macro_f1 === "number");
    if (validation.beats_baselines === false && base.length) {
      why.push(`the deep model (${validation.primary.macro_f1.toFixed(2)}) did not beat the best simple baseline (${Math.max(...base.map((m) => m.test_macro_f1)).toFixed(2)}) on ${validation.primary.n} held-out participants`);
    }
    if (!why.length) why.push("no external or clinical validation exists");
    const text = why.join("; ");
    science = { state: validation.established ? "Established" : "Not established", level: validation.established ? "ok" : "warn",
      detail: text.charAt(0).toUpperCase() + text.slice(1) + "." };
  }
  return [{ id: "pipeline", name: "Processing pipeline", ...pipeline }, { id: "model", name: "Model", ...model },
    { id: "science", name: "Scientific validation", ...science }];
}

/** The step of the linear workflow that a run is in (index into WORKFLOW_STEPS). */
export const WORKFLOW_STEPS = ["Recording", "Validation", "Processing", "Features", "Model output", "Interpretation", "Report"];
export function workflowStep(run) {
  if (!run) return 0;
  if (run.status === "completed") return WORKFLOW_STEPS.length;
  const map = { load_model: 1, validate: 1, filter: 2, artifacts: 2, epochs: 2, preprocess: 2, features: 3, model: 4, recommendation: 5, report: 6 };
  const rows = run.stages || [];
  const current = rows.find((x) => x.status === "running" || x.status === "failed") || [...rows].reverse().find((x) => x.status === "done");
  return current && map[current.name] !== undefined ? map[current.name] : 2;
}

/** A rating-scale total as typed: "" (not entered) or a whole number 0..max (the server re-checks). */
export function validScale(value, max) {
  const v = String(value ?? "").trim();
  return v === "" || (/^\d{1,2}$/.test(v) && Number(v) <= max);
}

export const SCALES = [{ key: "ham_a_total", title: "HAM-A", max: 56 }, { key: "madrs_total", title: "MADRS", max: 60 }];

/** Data-set readiness verdict -> banner level and plain text (the verdict itself comes from the server). */
export function verdictInfo(verdict) {
  const map = {
    READY_TO_TRAIN: { level: "ok", text: "Ready to train" },
    READY_FOR_INFERENCE: { level: "warn", text: "Usable for analysis only - no usable labels for training yet" },
    BLOCKED: { level: "bad", text: "Blocked - fix the listed items, then check again" },
  };
  return map[verdict] || { level: "warn", text: verdict ? String(verdict) : "Not checked yet" };
}

/** Valid data-set name (same rule as the server). */
export function validDatasetName(name) {
  return /^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$/.test(String(name || ""));
}

export const JOB_STAGES = { "check:headers": "Reading recording headers", "check:montage": "Matching the montage",
  "check:cortical": "Cortical operator", "check:validate": "Validating recordings and the participant sheet",
  preprocess: "Preprocessing every recording", features: "Extracting features", experiments: "Training and evaluating models",
  done: "Done", headers: "Reading recording headers", montage: "Matching the montage", cortical: "Cortical operator",
  validate: "Validating recordings and the participant sheet" };

export function jobStage(stage) {
  return stage ? JOB_STAGES[stage] || stage : DASH;
}
