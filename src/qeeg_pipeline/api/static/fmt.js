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

/** "DC+SC+AC+ - Default-mode ..." without repeating the label when the display name already starts with it. */
export function biotypeTitle(label, name, id) {
  if (!label) return name || id || DASH;
  if (!name || name === label) return label;
  return name.startsWith(label) ? name : label + " - " + name;
}

/** Stage rows for the progress view: [{name, label, status, seconds}] in server order. */
export const STAGE_LABELS = {
  load_model: "Load model", preprocess: "Preprocess (filter, bad channels, ICA, epochs)", features: "Extract features",
  model: "Classify (fusion model)", recommendation: "Recommendation (knowledge-base record)", report: "Clinician report",
};

export function stageRows(run) {
  return ((run && run.stages) || []).map((st) => ({ ...st, label: STAGE_LABELS[st.name] || st.name }));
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

/** Route from location.hash: "#/runs/abc" -> {view: "runs", arg: "abc"}. Unknown views fall back to "run". */
export const VIEWS = ["overview", "run", "result", "history", "datasets", "dataset", "models", "pipeline", "experiments", "benchmark",
  "audit", "about"];
const ARG_RULE = { dataset: /^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$/ };

export function parseRoute(hash) {
  const parts = String(hash || "").replace(/^#\/?/, "").split("/").filter(Boolean);
  const view = VIEWS.includes(parts[0]) ? parts[0] : "run";
  const rule = ARG_RULE[view] || /^[a-f0-9]{1,24}$/;
  const arg = parts[1] && rule.test(parts[1]) ? parts[1] : null;
  return { view, arg };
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
