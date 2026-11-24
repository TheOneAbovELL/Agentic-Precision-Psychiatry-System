// qEEG decision-support UI (vanilla ES modules, no build step, works offline; D-026).
// Safety: banners, watermark, synthetic flag and every treatment text come from the server; the browser only
// displays them. Nothing is inserted as markup (dom.js); the report is shown in a sandboxed frame.
import { $, h, clear, kvGrid, table } from "./dom.js";
import { barChart, brainMap, probabilityChart, confusionChart, spectrumChart, heatMap, signalChart } from "./charts.js";
import * as F from "./fmt.js";

const state = { health: null, config: null, chosen: null, poll: null, labels: {}, recordingIds: new Set() };

// ---------------------------------------------------------------- API
function headers() {
  let k = "";
  try { k = sessionStorage.getItem("qeeg_key") || ""; } catch (_) { /* storage blocked */ }
  return k ? { "X-API-Key": k } : {};
}

class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function api(path, opts = {}) {
  let r;
  try {
    r = await fetch(path, { ...opts, headers: { ...(opts.headers || {}), ...headers() } });
  } catch (_) {
    throw new ApiError(0, "The analysis service is not reachable. Is the server running?");
  }
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || r.statusText);
    throw new ApiError(r.status, r.status === 401 ? "This server requires an API key (enter it under Settings)." : d);
  }
  return Object.assign(body, { _status: r.status });
}

async function blobUrl(path) {
  const r = await fetch(path, { headers: headers() });
  if (!r.ok) throw new ApiError(r.status, "not available");
  return URL.createObjectURL(await r.blob());
}

// ---------------------------------------------------------------- shared pieces
const labelOf = (id) => state.labels[id] || id;

function bannerList(items) {
  if (!items.length) return null;
  return h("div", { class: "banners", role: "status" },
    items.map((b) => h("div", { class: "banner " + b.level, dataset: { code: b.code } }, b.text)));
}

function loading(text = "Loading…") {
  return h("p", { class: "muted loading", "aria-busy": "true" }, text);
}

function errorBox(err) {
  return h("div", { class: "error", role: "alert" }, err instanceof Error ? err.message : String(err));
}

function empty(text) {
  return h("p", { class: "empty muted" }, text);
}

function card(title, ...children) {
  return h("section", { class: "card" }, title ? h("h2", title) : null, ...children);
}

function syntheticCaption(isSynthetic) {
  return isSynthetic ? h("p", { class: "caption synthetic" },
    "SYNTHETIC - these numbers come from generated recordings and verify the software and the evaluation design. "
    + "They are not research findings about EEG, biotypes or treatment.") : null;
}

function renderAppBanners() {
  const box = clear($("app-banners"));
  const b = bannerList(F.appBanners(state.health, state.config));
  if (b) box.append(b);
}

function renderStatus() {
  const s = clear($("status"));
  const hl = state.health;
  if (!hl) { s.append(h("span", { class: "bad" }, "The analysis service is not reachable.")); return; }
  s.append(h("span", `${hl.montage} · ${hl.n_channels} channels`),
    h("span", { class: hl.checkpoint_loaded ? "" : "bad" }, hl.checkpoint_loaded ? "Model loaded" : "No model loaded"),
    h("span", `Knowledge base: ${hl.knowledge_base_status} (${hl.knowledge_base_mode})`));
  $("version").textContent = "Version " + hl.version;
}

// ---------------------------------------------------------------- boot / config
async function loadConfig() {
  try {
    const r = await fetch("/health");
    state.health = r.ok ? await r.json() : null;
  } catch (_) { state.health = null; }
  try {
    state.config = await api("/api/config");
    state.labels = Object.fromEntries((state.config.biotypes || []).map((b) => [b.id, b.label || b.id]));
    $("keybox").hidden = !state.config.auth_required;
    $("key-hint").hidden = true;
    api("/api/recordings").then((r) => { state.recordingIds = new Set((r.items || []).map((i) => i.id)); }).catch(() => {});
  } catch (e) {
    state.config = null;
    if (e.status === 401) { $("keybox").hidden = false; $("key-hint").hidden = false; }
  }
  renderStatus();
  renderAppBanners();
}

// ---------------------------------------------------------------- view: run
function setFile(f) {
  const lab = $("file-label"), err = $("run-error");
  err.hidden = true;
  state.chosen = null;
  if (!f) { lab.textContent = "Drop an EEG file here, or press Enter to choose one (EDF, BDF, GDF, FIF, EEGLAB .set, CSV)"; updateGo(); return; }
  const max = state.config ? state.config.max_upload_mb : null;
  if (max && f.size > max * 1e6) {
    err.textContent = `The file is ${(f.size / 1e6).toFixed(1)} MB; the limit is ${max} MB.`;
    err.hidden = false;
  } else {
    state.chosen = f;
  }
  lab.textContent = `${f.name} · ${(f.size / 1e6).toFixed(1)} MB`;
  updateGo();
}

const source = () => (document.querySelector('input[name="source"]:checked') || {}).value || "upload";

function scalesOk() {
  const ok = F.SCALES.every((sc) => F.validScale($(sc.key).value, sc.max));
  $("scale-hint").hidden = ok;
  return ok;
}

function updateGo() {
  const sid = $("subject").value.trim();
  const ok = F.validSubjectId(sid) && scalesOk();
  const fromPath = source() === "path";
  $("subject-hint").hidden = F.validSubjectId(sid);
  $("drop").hidden = fromPath;
  $("path-box").hidden = !fromPath;
  const haveInput = fromPath ? $("server-path").value.trim().length > 0 : !!state.chosen;
  $("check").disabled = fromPath || !state.chosen || !!state.poll;
  $("go").disabled = !haveInput || !ok || !(state.health && state.health.checkpoint_loaded) || !!state.poll;
}

// The panel is built once per run; each poll only updates the heading, the stage rows and the cancel state,
// so the Cancel button keeps its identity (and keyboard focus) while the run progresses.
const STAGE_ICON = { pending: "○", running: "◐", done: "●", failed: "✕", cancelled: "–" };

function renderProgress(run) {
  const box = $("progress");
  box.hidden = false;
  if (box.dataset.run !== run.run_id) {
    clear(box);
    box.dataset.run = run.run_id;
    const cancel = h("button", { type: "button", class: "secondary", id: "cancel" }, "Cancel run");
    cancel.addEventListener("click", async () => {
      cancel.disabled = true;
      cancel.textContent = "Cancelling…";
      try { await api(`/api/runs/${run.run_id}/cancel`, { method: "POST" }); } catch (e) { box.append(errorBox(e)); }
    });
    box.append(h("h3", { id: "progress-title" }), h("ol", { class: "stages", id: "progress-stages" }),
      h("p", { class: "muted small" }, `Run ${run.run_id}`), cancel);
  }
  const titles = { queued: "Queued - waiting for the analysis worker", running: "Running", completed: "Completed",
    failed: "Failed", cancelled: "Cancelled" };
  $("progress-title").textContent = titles[run.status] || run.status;
  clear($("progress-stages")).append(...F.stageRows(run).map((st) =>
    h("li", { class: "stage " + st.status, "aria-current": st.status === "running" ? "step" : null },
      h("span", { class: "stage-icon", "aria-hidden": "true" }, STAGE_ICON[st.status] || "○"),
      h("span", { class: "stage-name" }, st.label),
      h("span", { class: "stage-time" }, st.status === "running" ? "running…" : st.seconds != null ? F.secs(st.seconds) : ""))));
  $("cancel").hidden = !F.isActive(run);
}

function submitRequest() {
  const sid = $("subject").value.trim(), op = $("operator").value.trim(), synthetic = $("synthetic").checked;
  const scales = F.SCALES.map((sc) => [sc.key, $(sc.key).value.trim()]).filter(([, v]) => v !== "");
  if (source() === "path") {
    const q = new URLSearchParams([["wait", "false"], ...scales]);
    return api(`/api/analyze_path?${q}`, {
      method: "POST", headers: { "Content-Type": "application/json", ...(op ? { "X-Operator": op } : {}) },
      body: JSON.stringify({ path: $("server-path").value.trim(), subject_id: sid || null, synthetic: synthetic || null }),
    });
  }
  const fd = new FormData();
  fd.append("file", state.chosen);
  fd.append("mode", "async");
  if (sid) fd.append("subject_id", sid);
  if (synthetic) fd.append("synthetic", "true");
  if (op) fd.append("operator", op);
  for (const [k, v] of scales) fd.append(k, v);
  return api("/api/analyze", { method: "POST", body: fd });
}

async function startRun(ev) {
  ev.preventDefault();
  const err = $("run-error");
  err.hidden = true;
  $("go").disabled = true;
  try {
    const first = await submitRequest();
    await follow(first.run_id);
  } catch (e) {
    err.textContent = e.message;
    err.hidden = false;
  } finally {
    updateGo();
  }
}

function follow(runId) {
  return new Promise((resolve) => {
    const tick = async () => {
      let run;
      try { run = await api(`/api/runs/${runId}`); } catch (e) {
        clearInterval(state.poll); state.poll = null;
        $("run-error").textContent = e.message; $("run-error").hidden = false; resolve(); return;
      }
      renderProgress(run);
      if (!F.isActive(run)) {
        clearInterval(state.poll); state.poll = null;
        updateGo();
        if (run.status === "completed") location.hash = `#/result/${run.run_id}`;
        else {
          const b = bannerList(F.runBanners(run, state.config));
          if (b) $("progress").append(b);
        }
        resolve();
      }
    };
    state.poll = setInterval(tick, 1000);
    tick();
  });
}

// ---------------------------------------------------------------- shared: tabs, report buttons
/** Tab strip + panel. items: [{id, label, render(panel)}]. Buttons, arrow keys move between tabs. */
function tabset(items, initial) {
  const bar = h("div", { class: "subtabs", role: "tablist" });
  const panel = h("div", { class: "tabpanel", role: "tabpanel", tabindex: "-1" });
  const buttons = new Map();
  const select = (id, focus = false) => {
    for (const [k, b] of buttons) { b.setAttribute("aria-selected", String(k === id)); b.tabIndex = k === id ? 0 : -1; }
    clear(panel);
    const it = items.find((x) => x.id === id);
    panel.setAttribute("aria-labelledby", "tab-" + id);
    it.render(panel);
    if (focus) buttons.get(id).focus();
  };
  items.forEach((it, i) => {
    const b = h("button", { type: "button", role: "tab", id: "tab-" + it.id, class: "tabbtn" }, it.label);
    b.addEventListener("click", () => select(it.id));
    b.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (d) { e.preventDefault(); select(items[(i + d + items.length) % items.length].id, true); }
    });
    buttons.set(it.id, b);
    bar.append(b);
  });
  select(initial && items.some((x) => x.id === initial) ? initial : items[0].id);
  return h("div", bar, panel);
}

function pdfButton(runId, label = "Download PDF") {
  const b = h("button", { type: "button", class: "secondary" }, label);
  b.addEventListener("click", async () => {
    b.disabled = true; b.textContent = "Preparing PDF…";
    try {
      const u = await blobUrl(`/api/runs/${runId}/report.pdf`);
      const a = h("a", { href: u, download: `qeeg_report_${runId}.pdf` });
      document.body.append(a); a.click(); a.remove();
      b.textContent = label;
    } catch (_) { b.textContent = "PDF unavailable here - open the HTML report and print it"; }
    b.disabled = false;
  });
  return b;
}

// ---------------------------------------------------------------- view: result
function findingsTable(rec) {
  const rows = rec.supporting_findings || [];
  if (!rows.length) return empty("The knowledge-base record lists no qEEG expectations for this group.");
  return table([
    { label: "Expectation", get: (f) => f.feature },
    { label: "Where", get: (f) => f.region_or_pair },
    { label: "Band", get: (f) => f.band },
    { label: "Expected", get: (f) => f.expected_direction === "within_norm" ? "within norm" : f.expected_direction },
    { label: "Basis", get: (f) => f.basis },
    { label: "Subject", get: (f) => F.num(f.value), cls: "num" },
    { label: "Reference mean ± sd (n)", get: (f) => f.reference_mean != null ? `${F.num(f.reference_mean)} ± ${F.num(f.reference_sd)} (${f.reference_n})` : null, cls: "num" },
    { label: "z", get: (f) => f.z != null ? (f.z >= 0 ? "+" : "") + f.z.toFixed(2) : null, cls: "num" },
    { label: "Holds", get: (f) => f.direction_match == null ? null : f.direction_match ? "yes" : "no" },
  ], rows, { label: "supporting qEEG findings" });
}

async function showReport(runId, box) {
  clear(box).append(loading("Loading the report…"));
  try {
    const r = await fetch(`/api/runs/${runId}/report`, { headers: headers() });
    if (!r.ok) throw new ApiError(r.status, "The report is not available for this run.");
    const html = await r.text();
    const frame = h("iframe", { sandbox: "", title: "Report " + runId, class: "report-frame" });
    frame.srcdoc = html;                                  // sandboxed: no scripts, no same-origin access
    const url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
    const open = h("a", { href: url, target: "_blank", rel: "noopener", class: "button secondary" }, "Open in a new tab to print");
    const dl = h("a", { href: url, download: `qeeg_report_${runId}.html`, class: "button secondary" }, "Download HTML");
    clear(box).append(h("div", { class: "actions" }, pdfButton(runId), dl, open), frame);
  } catch (e) {
    clear(box).append(errorBox(e));
  }
}

function recordingLink(subject) {
  return subject && state.recordingIds.has(subject) ? h("a", { href: `#/recording/${subject}` }, "Open the recording in the viewer") : null;
}

async function viewResult(arg) {
  const root = clear($("view-result"));
  if (!arg) { root.append(card("Result", empty("Choose a run on the Results screen."))); return; }
  root.append(loading());
  let run, ov = null;
  try {
    [run, ov] = await Promise.all([api(`/api/runs/${arg}`), api("/api/overview").catch(() => null)]);
  } catch (e) { clear(root).append(card("Result", errorBox(e))); return; }
  clear(root);
  const p = run.prediction || {}, rec = run.recommendation || {}, qc = p.qc || {};
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Result"),
    h("p", { class: "muted" }, "Run ", h("code", run.run_id), p.subject_id ? ` · subject ${p.subject_id}` : ""));
  const shown = new Set(F.appBanners(state.health, state.config).map((x) => x.text));   // already at the top of the page
  const b = bannerList(F.runBanners(run, state.config).filter((x) => !shown.has(x.text)));
  if (b) root.append(b);
  if (run.status !== "completed") {
    root.append(card("No result", kvGrid([["Status", run.status], ["Error", (run.error || {}).detail], ["Started", F.utc(run.created_at)]])));
    return;
  }
  const derived = !!(state.config && state.config.subtype_structure && state.config.subtype_structure.derived);
  const title = F.biotypeTitle(rec.biotype_label, rec.subtype_name, p.predicted_subtype);
  const pairs = F.sortedProbabilities(p.class_probabilities);
  const summary = (panel) => {
    panel.append(h("div", { class: "result-head" },
      h("div", { class: "muted small" }, derived ? "Model-predicted assignment to an exploratory cluster" : "Model-predicted assignment"),
      h("div", { class: "assign" }, title),
      h("div", { class: "muted" }, `Classifier probability ${F.pct(p.model_confidence)} - not clinical certainty. ${p.n_epochs ?? "—"} clean epochs used.`)),
    h("dl", { class: "kinds" },
      h("div", h("dt", derived ? "Exploratory cluster" : "Biotype"), h("dd", derived
        ? "A group found by clustering this data set's EEG features. It has no clinical label and its structure is not validated."
        : "A research category from the knowledge base, estimated from the EEG.")),
      h("div", h("dt", "Model-predicted assignment"), h("dd", "What the network outputs for this recording. It reproduces the clustering; agreement is not biological validity.")),
      h("div", h("dt", "Clinical diagnosis"), h("dd", "Not provided. This system does not diagnose and does not recommend treatment."))));
    panel.append(h("h3", "Class probabilities"), probabilityChart(pairs, p.predicted_subtype, labelOf));
    const care = F.honestStatus(ov);
    if (care.length) panel.append(h("h3", "Read this result with care"), h("ul", { class: "plain" }, care.map((t) => h("li", t))));
    const actions = h("div", { class: "actions" }, h("a", { href: `#/reports/${run.run_id}`, class: "button" }, "View report"), pdfButton(run.run_id));
    panel.append(actions, rec.safety_disclaimer ? h("p", { class: "disclaimer" }, rec.safety_disclaimer) : null);
  };
  const quality = (panel) => {
    panel.append(kvGrid([["QC status", qc.status], ["Sampling rate in → out", `${qc.sfreq_in ?? "—"} → ${qc.sfreq_out ?? "—"} Hz`],
      ["Duration", qc.duration_s != null ? qc.duration_s + " s" : null],
      ["Channels interpolated", (Array.isArray(qc.channels_interpolated) ? qc.channels_interpolated : Object.keys(qc.channels_interpolated || {})).join(", ") || "none"],
      ["ICA components removed", `${(qc.ica_removed || []).length} of ${qc.ica_n_components ?? "—"}`],
      ["Epochs kept / total", `${qc.epochs_kept ?? "—"} / ${qc.epochs_total ?? "—"}`]]));
    if (qc.psd_before && qc.psd_after) {
      panel.append(h("h3", "Raw vs cleaned spectrum"),
        spectrumChart([{ label: "raw", freqs: qc.psd_before.freqs_hz, values: qc.psd_before.psd_uv2_hz },
          { label: "cleaned", freqs: qc.psd_after.freqs_hz, values: qc.psd_after.psd_uv2_hz }], { xmax: 60, title: "mean spectrum before and after cleaning" }),
        h("p", { class: "muted small" }, "Measured on this recording: the effect of bad-channel handling, ICA artefact removal and epoch rejection."));
    }
    const link = recordingLink(p.subject_id);
    if (link) panel.append(h("p", link));
  };
  const features = (panel) => {
    const c = cortexCard(p);
    if (c) panel.append(c); else panel.append(empty("No cortical-region features were stored for this run."));
  };
  const connectivity = (panel) => {
    if (Array.isArray(p.connectivity_mean) && Array.isArray(p.connectivity_nodes)) {
      panel.append(heatMap(p.connectivity_nodes, p.connectivity_mean, { title: p.connectivity_label || "connectivity" }),
        h("p", { class: "muted small" }, `${p.connectivity_label || "Weighted phase-lag index"} across ${p.connectivity_nodes.length} cortical regions; brighter = stronger coupling. Hover a cell for its value.`));
    } else panel.append(empty("No connectivity matrix was stored for this run."));
  };
  const interpretation = (panel) => {
    panel.append(h("p", { class: "muted" }, "This section explains which EEG features support the assignment. It does not recommend or select any treatment."));
    if (rec.interpretation) panel.append(h("p", rec.interpretation));
    panel.append(h("h3", "Supporting qEEG findings"),
      h("p", { class: "muted small" }, `${(rec.findings_summary || {}).n_direction_match ?? "—"} of ${(rec.findings_summary || {}).n_evaluated ?? "—"} evaluable expectations hold. `
        + `z-scores are relative to ${(rec.provenance || {}).reference_group || "the training cohort"}. Rows with basis "assumption" are hypotheses of this project, not published findings.`),
      findingsTable(rec));
    if (rec.rationale) panel.append(h("h3", "Rationale"), h("p", rec.rationale), h("p", { class: "muted small" }, "Rationale source: " + rec.rationale_source));
    if ((rec.evidence || []).length) {
      const ev = rec.evidence.filter((e) => e.field === "interpretation");
      if (ev.length) panel.append(h("h3", "Source statements"), table([{ label: "Field", get: (e) => e.field }, { label: "Statement", get: (e) => e.statement },
        { label: "Source", get: (e) => `${e.source}, ${e.page}` }], ev, { label: "evidence" }));
    }
  };
  const details = (panel) => {
    const t = run.timing_s || {}, pv = run.provenance || {};
    if ((run.clinical || []).length) panel.append(h("h3", "Rating scales entered by the clinician"),
      kvGrid(run.clinical.map((sc) => [sc.title, `${sc.value} / ${sc.max}`])),
      h("p", { class: "muted small" }, "Raw totals as entered. They are not model inputs and this system assigns no severity band."));
    panel.append(h("h3", "Provenance"), kvGrid([["Started / finished", `${F.utc(run.created_at)} → ${F.utc(run.finished_at)}`],
      ["Operator", run.operator],
      ["Input SHA-256", (run.input || {}).sha256, run.source === "upload"
        ? "uploaded file " + ((run.input || {}).kept === false ? "deleted after the run" : "kept (api.keep_uploads)") : "file read from the server path; not copied"],
      ["Checkpoint", pv.checkpoint_sha256 ? F.shortHash(pv.checkpoint_sha256, 16) : null, pv.label_provenance ? "labels: " + pv.label_provenance : null],
      ["Config / preprocessing / features", `${F.shortHash(pv.config_hash)} / ${F.shortHash(pv.preprocess_hash)} / ${F.shortHash(pv.features_hash)}`],
      ["Knowledge base", `${pv.knowledge_base_status || "—"} · ${F.shortHash(pv.knowledge_base_hash)}`],
      ["Time", `total ${F.secs(t.total)} (model ${F.secs(t.predict)}, recommendation ${F.secs(t.recommend)}, report ${F.secs(t.report)})`]]));
  };
  root.append(tabset([{ id: "summary", label: "Summary", render: summary }, { id: "quality", label: "Signal quality", render: quality },
    { id: "features", label: "Features", render: features }, { id: "connectivity", label: "Connectivity", render: connectivity },
    { id: "interpretation", label: "Interpretation", render: interpretation }, { id: "details", label: "Details", render: details }]));
}

function cortexCard(p) {
  const pos = p.node_positions_mm || {}, rel = p.node_relative_power || {};
  const names = Object.keys(pos);
  if (!names.length) return null;
  const bands = Object.keys(rel[names[0]] || {});
  if (!bands.length) return null;
  const c = p.cortical || {};
  const holder = h("div");
  const pick = h("select", { id: "band-pick", "aria-label": "frequency band" }, bands.map((b) => h("option", { value: b }, b)));
  if (bands.includes("alpha")) pick.value = "alpha";
  const draw = () => {
    const b = pick.value;
    clear(holder).append(brainMap(names.map((n) => ({ name: n, x: pos[n][0], y: pos[n][1], value: (rel[n] || {})[b] })),
      { title: `relative ${b} power by cortical region`, caption: `Relative ${b} power (subject mean over clean epochs).`, fmt: (v) => (100 * v).toFixed(1) + " %" }));
  };
  pick.addEventListener("change", draw);
  draw();
  const lobes = p.band_power_by_region || {};
  return h("div",
    h("p", { class: "muted small" }, `${c.n_labels || names.length} cortical regions (${c.atlas === "aparc" ? "Desikan-Killiany" : c.atlas || "atlas"}), `
      + `${c.method || "inverse"} on the ${c.template || "fsaverage"} template head - not the subject's anatomy. Subcortical structures are not estimated.`),
    h("label", { for: "band-pick", class: "inline" }, "Band ", pick), holder,
    Object.keys(lobes).length ? table([{ label: "Lobe", get: ([k]) => k }, ...bands.map((b) => ({ label: b, get: ([, v]) => F.pct(v[b]), cls: "num" }))],
      Object.entries(lobes), { label: "relative band power by lobe" }) : null);
}

// ---------------------------------------------------------------- view: datasets
async function viewDatasets(_arg, host) {
  const root = clear(host || $("view-datasets"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Datasets"),
    h("p", { class: "muted" }, "Bring a new data set in without code: create it here, copy the recordings and the filled participant sheet into its folder, check it, then train. Details: docs/DATA_INTEGRATION_GUIDE.md."));
  const body = h("div", loading());
  const name = h("input", { id: "ds-name", maxlength: "48", autocomplete: "off", spellcheck: "false", placeholder: "e.g. aiims_patna_2027" });
  const create = h("button", { type: "button" }, "Create data set");
  const msg = h("div", { role: "status" });
  create.addEventListener("click", async () => {
    clear(msg);
    if (!F.validDatasetName(name.value.trim())) { msg.append(errorBox("Use letters, digits, _ or - (up to 48).")); return; }
    try {
      const r = await api("/api/datasets", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: name.value.trim() }) });
      location.hash = `#/dataset/${r.name}`;
    } catch (e) { msg.append(errorBox(e)); }
  });
  root.append(card("New data set", h("div", { class: "fields" }, h("label", { for: "ds-name" }, "Name", name)), h("div", { class: "actions" }, create), msg), body);
  try {
    const d = await api("/api/datasets");
    clear(body);
    body.append(card("Data sets", h("p", { class: "muted small" }, `Folder: ${d.root} · formats ${d.formats.join(" ")} · anatomy template for new caps: ${d.anatomy_template ? "installed" : "not installed (python start.py --setup-anatomy)"}`),
      d.datasets.length ? table([
        { label: "Name", get: (r) => h("a", { href: `#/dataset/${r.name}` }, r.name) },
        { label: "Readiness", get: (r) => h("span", { class: "status " + F.verdictInfo(r.verdict).level }, F.verdictInfo(r.verdict).text) },
        { label: "Valid / recordings", get: (r) => r.n_recordings != null ? `${r.n_valid} / ${r.n_recordings}` : null, cls: "num" },
        { label: "Checked", get: (r) => F.utc(r.checked_utc) },
        { label: "Last trained model", get: (r) => (r.last_training || {}).bundle },
      ], d.datasets, { label: "data sets" }) : empty("No data sets yet. Create one above.")));
  } catch (e) { clear(body).append(errorBox(e)); }
}

function jobPanel(job, onDone) {
  const box = h("div", { class: "progress", "aria-live": "polite" });
  const title = h("h3"), stage = h("p"), log = h("pre", { class: "log", tabindex: "0", "aria-label": "job output" });
  const cancel = h("button", { type: "button", class: "secondary" }, "Cancel");
  cancel.addEventListener("click", async () => { cancel.disabled = true; try { await api(`/api/jobs/${job.job_id}/cancel`, { method: "POST" }); } catch (e) { box.append(errorBox(e)); } });
  box.append(title, stage, cancel, log);
  const tick = async () => {
    let j;
    try { j = await api(`/api/jobs/${job.job_id}`); } catch (e) { clearInterval(timer); box.append(errorBox(e)); return; }
    title.textContent = `${j.kind === "train" ? "Training" : "Check"} · ${j.status}`;
    stage.textContent = "Stage: " + F.jobStage(j.stage);
    log.textContent = (j.log || []).slice(-60).join("\n");
    log.scrollTop = log.scrollHeight;
    cancel.hidden = j.status !== "running";
    if (j.status !== "running") { clearInterval(timer); if (onDone) onDone(j); }
  };
  const timer = setInterval(tick, 1500);
  tick();
  return box;
}

async function viewDataset(name) {
  const root = clear($("view-dataset"));
  if (!name) { root.append(card("Data set", empty("Choose a data set on the Datasets screen."))); return; }
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Data set ", h("code", name)), loading());
  let d;
  try { d = await api(`/api/datasets/${name}`); } catch (e) { root.lastChild.remove(); root.append(errorBox(e)); return; }
  root.lastChild.remove();
  const r = d.readiness, v = F.verdictInfo(r && r.verdict);
  root.append(h("div", { class: "banners" }, h("div", { class: "banner " + v.level, dataset: { code: (r && r.verdict) || "UNCHECKED" } }, v.text)));
  const jobs = h("div");
  const check = h("button", { type: "button" }, "Check data set");
  const train = h("button", { type: "button", disabled: !(r && r.verdict === "READY_TO_TRAIN") }, "Train models");
  const quick = h("input", { type: "checkbox", id: "quick" });
  const run = async (kind) => {
    clear(jobs);
    try {
      const body = kind === "train" ? JSON.stringify({ quick: quick.checked }) : undefined;
      const j = await api(`/api/datasets/${name}/${kind}`, { method: "POST", headers: body ? { "Content-Type": "application/json" } : {}, body });
      jobs.append(jobPanel(j, () => viewDataset(name)));
    } catch (e) { jobs.append(errorBox(e)); }
  };
  check.addEventListener("click", () => run("check"));
  train.addEventListener("click", () => run("train"));
  root.append(card("Steps",
    h("ol", { class: "steps" },
      h("li", "Copy the recordings into ", h("code", d.folder + "\\recordings"), " (EDF, BDF, GDF, BrainVision, EEGLAB, FIF; any sub-folders, BIDS works)."),
      h("li", "Fill ", h("code", "participants.csv"), " (Appendix-1 sheet: participant ID only, HAM-A, MADRS, biotype label and label source). Adjust ", h("code", "dataset.yaml"), " only if needed (mains frequency, EOG / non-EEG channels)."),
      h("li", "Check the data set and fix what the report lists."),
      h("li", "Train. The new model becomes the served model; restart from the Models screen.")),
    h("div", { class: "actions" }, check, train, h("label", { class: "check", for: "quick" }, quick, " quick smoke run (3 epochs)")), jobs));
  if (d.spec_error) root.append(card("dataset.yaml", errorBox(d.spec_error)));
  if (!r) return;
  if ((r.blocking || []).length) root.append(card("Must be fixed", h("ul", r.blocking.map((b) => h("li", b)))));
  if ((r.warnings || []).length) root.append(card("Warnings", h("ul", r.warnings.map((w) => h("li", w)))));
  const m = r.montage || {}, c = r.cortical || {}, pr = r.participants || {};
  root.append(card("Readiness report", kvGrid([
    ["Checked", F.utc(r.checked_utc), `${r.seconds} s · profile ${r.profile}`],
    ["Recordings", `${r.n_valid} valid of ${r.n_recordings}`], ["Sampling rates (Hz: files)", JSON.stringify(r.sampling_rates_hz)],
    ["Duration (s)", r.duration_s && r.duration_s.median != null ? `min ${r.duration_s.min} · median ${r.duration_s.median} · max ${r.duration_s.max}` : null],
    ["Montage", `${m.decision || "—"}: ${m.montage || "—"}`, m.file ? `written to ${m.file} (status ASSUMED - check it)` : null],
    ["Cortical nodes", c.n_labels ? `${c.n_labels} regions · ${c.method} · operator ${F.shortHash(c.operator_hash, 10)}` : null],
    ["Recorded EOG", r.eog ? `${r.eog.files_with_eog} of ${r.eog.files} files` : null],
    ["Participant sheet", r.participants ? `${pr.n_rows} rows · ${pr.n_labelled} labelled · HAM-A ${(pr.n_with_scale || {}).ham_a_total ?? 0} · MADRS ${(pr.n_with_scale || {}).madrs_total ?? 0}` : "none"],
    ["Label provenance", r.label_provenance], ["Class counts", Object.entries(r.class_counts || {}).map(([k, n]) => `${labelOf(k)} ${n}`).join(", ")],
    ["Trainable classes", (r.classes_trainable || []).map(labelOf).join(", ")],
    ["Last training", (d.last_training || {}).bundle, (d.last_training || {}).finished_utc ? F.utc(d.last_training.finished_utc) : null]])));
  if ((r.rejected || []).length) root.append(card(`Rejected recordings (${r.rejected.length})`,
    table([{ label: "File", get: (x) => x.path }, { label: "Reason", get: (x) => x.reason }], r.rejected.slice(0, 200), { label: "rejected recordings", cls: "dense" })));
}

// ---------------------------------------------------------------- view: models
async function viewModels(_arg, host) {
  const root = clear(host || $("view-models"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Models"),
    h("p", { class: "muted" }, "Every results bundle under experiments/. The active model is the one start.py serves; switching restarts the server on it."), loading());
  let d;
  try { d = await api("/api/models"); } catch (e) { root.lastChild.remove(); root.append(errorBox(e)); return; }
  root.lastChild.remove();
  const msg = h("div", { role: "status" });
  const activate = async (name) => {
    clear(msg);
    try {
      const r = await api(`/api/models/${encodeURIComponent(name)}/activate`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ restart: d.supervised }) });
      msg.append(h("div", { class: "banner ok" }, r.message));
      if (r.restarting) setTimeout(() => location.reload(), 12000);
      else viewModels(null, host);
    } catch (e) { msg.append(errorBox(e)); }
  };
  root.append(msg, card(null, d.models.length ? table([
    { label: "Bundle", get: (m) => h("code", m.name) },
    { label: "Data", get: (m) => `${m.cohort}${m.synthetic ? " (SYNTHETIC)" : ""}${m.quick ? " · quick" : ""}` },
    { label: "Montage / nodes", get: (m) => `${m.montage} (${m.n_channels} ch) · ${m.node_definition}` },
    { label: "Subjects / classes", get: (m) => `${m.n_subjects} / ${(m.class_names || []).length}`, cls: "num" },
    { label: "Labels", get: (m) => m.label_provenance },
    { label: "Held-out macro-F1 [95 % CI]", get: (m) => `${F.num(m.primary_macro_f1)} ${F.ci(m.primary_ci[0], m.primary_ci[1])}`, cls: "num" },
    { label: "Created", get: (m) => F.utc(m.created_utc) },
    { label: "", get: (m) => m.served ? h("span", { class: "status ok" }, "served now") : m.problem ? h("span", { class: "status warn", title: m.problem }, "needs retraining") : (() => {
      const b = h("button", { type: "button", class: "secondary" }, m.active ? "Active (restart to serve)" : "Serve this model");
      b.addEventListener("click", () => activate(m.name));
      return b;
    })() },
  ], d.models, { label: "models" }) : empty("No results bundles yet. Train a data set on the Datasets screen.")));
}

// ---------------------------------------------------------------- view: pipeline
async function viewPipeline(_arg, host) {
  const root = clear(host || $("view-pipeline"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Pipeline"), loading());
  try {
    const p = await api("/api/pipeline");
    root.lastChild.remove();
    root.append(h("p", { class: "muted" }, `The stages and parameters of the configuration this server runs (config ${F.shortHash(p.config_hash)}).`),
      h("ol", { class: "pipeline" }, p.stages.map((st) => h("li", { class: "card pipe-stage" },
        h("h2", st.name), h("p", st.does),
        kvGrid(Object.entries(st.params).map(([k, v]) => [k, v === null || v === undefined ? "not set" : String(v)]))))));
    const prov = (state.config || {}).provenance || {};
    root.append(card("Served artefacts", kvGrid([
      ["Montage", `${prov.montage || "—"} · channel hash ${F.shortHash(prov.channel_hash)}`],
      ["Checkpoint SHA-256", F.shortHash(prov.checkpoint_sha256, 16)], ["Training labels", prov.label_provenance],
      ["Knowledge base", `${prov.knowledge_base_status || "—"} · schema ${prov.knowledge_base_schema || "—"} · ${F.shortHash(prov.knowledge_base_hash)}`],
      ["Biomarker reference", prov.reference]])));
  } catch (e) { root.lastChild.remove(); root.append(errorBox(e)); }
}

// ---------------------------------------------------------------- view: experiments
function metric(m, key) {
  const v = m && m[key];
  return v && typeof v === "object" ? v.mean : v;
}

async function figure(name, alt) {
  const img = h("img", { alt, class: "figure" });
  try { img.src = await blobUrl(`/api/experiments/figures/${name}`); } catch (_) { return h("p", { class: "muted" }, `${name}: not available`); }
  return h("figure", img, h("figcaption", alt));
}

async function viewExperiments(_arg, host) {
  const root = clear(host || $("view-experiments"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Experiments"), loading());
  let data;
  try { data = await api("/api/experiments"); } catch (e) { root.lastChild.remove(); root.append(errorBox(e)); return; }
  root.lastChild.remove();
  if (!data.available) { root.append(card(null, empty("No results bundle is available: " + data.reason))); return; }
  const b = data.bundle, pe = b.primary_endpoint || {};
  root.append(syntheticCaption(b.synthetic),
    card("Run", kvGrid([["Bundle", b.run_id], ["Cohort / profile", `${b.cohort} / ${b.profile}`],
      ["Montage", `${b.montage} (${b.n_channels} channels)`], ["Subjects", `${b.n_subjects} (${b.n_test} held out), ${b.n_folds}-fold CV`],
      ["Labels", b.label_provenance], ["Config / git", `${b.config_hash} / ${F.shortHash((b.git || {}).commit, 10)}${(b.git || {}).dirty ? " (uncommitted changes)" : ""}`],
      ["Test policy", b.test_policy], ["Run time", b.minutes + " min"]])),
    card("Primary endpoint", kvGrid([["Model", pe.model], ["Held-out macro-F1", `${F.num(pe.macro_f1)} ${F.ci(pe.ci_low, pe.ci_high)}`, "95 % bootstrap interval over subjects"],
      ["Chance", F.num(pe.chance)], ["Test subjects", pe.n]])));
  const comp = b.comparison || [];
  root.append(card("Model comparison (cross-validation)",
    barChart(comp.map((c) => ({ label: c.model, value: c.cv_macro_f1, lo: c.cv_macro_f1 - (c.cv_macro_f1_sd || 0), hi: c.cv_macro_f1 + (c.cv_macro_f1_sd || 0), highlight: c.kind === "fusion" })),
      { max: 1, ref: (b.chance || {}).macro_f1_guessing, refLabel: "chance", title: "cross-validated macro-F1 (mean ± sd over folds)",
        caption: "Bars: mean macro-F1 across folds; whiskers: ± one standard deviation; line: chance." }),
    table([{ label: "Model", get: (c) => c.model }, { label: "Kind", get: (c) => c.kind },
      { label: "CV macro-F1 ± sd", get: (c) => `${F.num(c.cv_macro_f1)} ± ${F.num(c.cv_macro_f1_sd)}`, cls: "num" },
      { label: "CV accuracy", get: (c) => F.num(c.cv_accuracy), cls: "num" }, { label: "CV AUC", get: (c) => F.num(c.cv_auc), cls: "num" },
      { label: "CV ECE", get: (c) => F.num(c.cv_ece), cls: "num" }, { label: "CV log-loss", get: (c) => F.num(c.cv_log_loss), cls: "num" }], comp, { label: "model comparison" })));
  const tested = Object.entries(b.models || {}).filter(([, m]) => m.test);
  root.append(card("Held-out test (pre-registered models only)",
    barChart(tested.map(([k, m]) => ({ label: k, value: m.test.macro_f1, lo: m.test.ci_low, hi: m.test.ci_high, highlight: m.kind === "fusion" })),
      { max: 1, ref: (b.chance || {}).macro_f1_guessing, refLabel: "chance", title: "held-out macro-F1 with 95 % bootstrap interval" }),
    table([{ label: "Model", get: ([k]) => k }, { label: "Macro-F1 [95 % CI]", get: ([, m]) => `${F.num(m.test.macro_f1)} ${F.ci(m.test.ci_low, m.test.ci_high)}`, cls: "num" },
      { label: "Accuracy", get: ([, m]) => F.num(m.test.accuracy), cls: "num" },
      { label: "ECE raw → calibrated", get: ([, m]) => `${F.num(m.test.ece)}${m.test.calibrated ? " → " + F.num(m.test.calibrated.ece) : ""}`, cls: "num" },
      { label: "n", get: ([, m]) => m.test.n, cls: "num" }], tested, { label: "held-out test" })));
  const fusion = (b.models || {})[pe.model];
  if (fusion && fusion.test && fusion.test.confusion) root.append(card("Confusion matrix (fusion, held-out test)", confusionChart(b.class_names || b.class_labels, fusion.test.confusion, labelOf)));
  const sc = b.shuffle_controls || {};
  root.append(card("Controls and paired comparisons",
    table([{ label: "Shuffled-label control", get: ([k]) => k }, { label: "Seeds", get: ([, v]) => v.n_seeds, cls: "num" },
      { label: "Mean macro-F1 ± sd", get: ([, v]) => `${F.num(v.mean)} ± ${F.num(v.sd)}`, cls: "num" }, { label: "Chance", get: ([, v]) => F.num(v.chance), cls: "num" },
      { label: "Leakage suspected", get: ([, v]) => v.leakage_suspected ? "YES" : "no" }], Object.entries(sc), { label: "shuffle controls" }),
    table([{ label: "Comparison", get: (p) => `${p.a} vs ${p.b}` }, { label: "Where", get: (p) => p.where }, { label: "n", get: (p) => p.mcnemar.n, cls: "num" },
      { label: "McNemar p (discordant)", get: (p) => `${F.num(p.mcnemar.p_value, 4)} (${p.mcnemar.discordant})`, cls: "num" },
      { label: "Δ macro-F1 [95 % CI]", get: (p) => `${F.num(p.bootstrap.diff_macro_f1)} ${F.ci(p.bootstrap.ci_low, p.bootstrap.ci_high)}`, cls: "num" },
      { label: "Bootstrap p", get: (p) => F.num(p.bootstrap.p_value, 4), cls: "num" }], b.paired || [], { label: "paired comparisons" }),
    h("p", { class: "muted small" }, "Small samples: a non-significant comparison means a difference was not shown, not that the models are equal.")));
  const ab = b.ablations || {};
  const abRows = [...(ab.families || []).map((a) => ({ what: "families: " + [].concat(a.families).join("+"), model: "logreg", ...a })),
    ...(ab.connectivity || []).map((a) => ({ what: "connectivity: " + a.measure, ...a }))];
  if (abRows.length) root.append(card("Ablations (cross-validation only)", table([{ label: "Ablation", get: (a) => a.what }, { label: "Model", get: (a) => a.model },
    { label: "CV macro-F1 ± sd", get: (a) => `${F.num(a.cv_macro_f1)} ± ${F.num(a.cv_macro_f1_sd)}`, cls: "num" }, { label: "Features", get: (a) => a.n_features, cls: "num" }], abRows, { label: "ablations" })));
  const fe = b.feasibility;
  if (fe) root.append(card("Feasibility endpoints", kvGrid([
    ["Completed end to end", `${fe.recordings.features_extracted} of ${fe.recordings.total} (${F.pct(fe.completion_rate)})`],
    ["Excluded by QC", F.pct(fe.qc_exclusion_rate)], ["Epoch rejection rate", F.pct(fe.artifacts.epoch_rejection_rate)],
    ["ICA components removed (mean)", F.num(fe.artifacts.ica_components_removed_mean, 2)],
    ["Recordings with interpolated channels", fe.artifacts.recordings_with_interpolation]]),
    table([{ label: "Stage", get: ([k]) => k }, { label: "Median", get: ([, v]) => F.secs(v), cls: "num" }, { label: "n", get: ([k]) => fe.n_timed[k], cls: "num" }],
      Object.entries(fe.median_stage_seconds || {}), { label: "median stage time" })));
  const figs = await Promise.all((b.figures || []).map((f) => figure(f, f.replace(/^fig_|\.png$/g, "").replace(/_/g, " "))));
  if (figs.length) root.append(card("Figures from the bundle", h("div", { class: "figures" }, figs)));
}

// ---------------------------------------------------------------- view: benchmark
async function viewBenchmark(_arg, host) {
  const root = clear(host || $("view-benchmark"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Benchmark: automated vs manual"), loading());
  let d;
  try { d = await api("/api/benchmark"); } catch (e) { root.lastChild.remove(); root.append(errorBox(e)); return; }
  root.lastChild.remove();
  const a = d.automated;
  if (!a) root.append(card("Automated pipeline", empty("The automated benchmark has not been run on this machine yet (scripts/benchmark_automated.py).")));
  else {
    const s = a.summary || {};
    root.append(syntheticCaption(a.synthetic), card("Automated pipeline", kvGrid([
      ["Recordings", s.n_recordings], ["Median end-to-end time", F.secs(s.median_end_to_end_s)],
      ["Repeat agreement (same input twice)", F.pct(s.repeat_agreement)], ["Entry points agree (API, watch folder, library)", F.pct(s.entry_point_agreement)],
      ["Machine", a.machine], ["Measured", F.utc(a.created_utc)]])));
    if ((a.stage_median_s && Object.keys(a.stage_median_s).length))
      root.append(card("Median time per stage", barChart(Object.entries(a.stage_median_s).filter(([k]) => k !== "total").map(([k, v]) => ({ label: k, value: v })),
        { title: "median seconds per stage", fmt: (v) => F.secs(v) })));
  }
  if (!d.raters.length) root.append(card("Manual rating", empty("No rating packet results yet. Export a packet with scripts/manual_rating_template.py export.")));
  for (const r of d.raters) {
    const res = r.results || {}, inter = res.inter_rater || {};
    const raters = Object.entries(res.per_rater || {});
    root.append(card(`Manual rating · ${r.packet}`,
      r.simulated ? h("div", { class: "banner bad", dataset: { code: "SIMULATED" } }, r.watermark || "SIMULATED RATERS - NOT CLINICAL DATA") : null,
      kvGrid([["Raters", inter.n_raters], ["Items rated by every rater", inter.n_items_rated_by_all],
        ["Agreement between raters", inter.kappa != null ? `${inter.statistic === "fleiss" ? "Fleiss'" : "Cohen's"} kappa ${F.num(inter.kappa, 2)} (${inter.band || ""})` : null],
        ["Automated output vs reference label", F.pct(res.automated_accuracy_vs_reference)]]),
      raters.length ? table([{ label: "Rater", get: ([k]) => k }, { label: "Items", get: ([, v]) => v.items, cls: "num" },
        { label: "Median time per item", get: ([, v]) => F.secs(v.median_seconds_per_item), cls: "num" },
        { label: "Agreement with automated", get: ([, v]) => F.pct(v.agreement_with_automated, 0), cls: "num" },
        { label: "Cohen's kappa vs automated", get: ([, v]) => F.num(v.kappa_with_automated, 2), cls: "num" },
        { label: "Accuracy vs reference", get: ([, v]) => F.pct(v.accuracy_vs_reference, 0), cls: "num" }], raters, { label: "per-rater agreement" }) : null,
      h("p", { class: "muted small" }, "Rater time covers reading a prepared qEEG summary, not the full manual workflow (visual review, artefact rejection, report writing).")));
  }
}

// ---------------------------------------------------------------- view: audit
async function viewAudit(_arg, host) {
  const root = clear(host || $("view-audit"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Audit trail"),
    h("p", { class: "muted" }, "Who ran what, on which input (checksum only), with which model, configuration and knowledge base. Operators and subjects are pseudonymous; original file names are not stored."),
    loading());
  try {
    const { rows, total } = await api("/api/audit?limit=200");
    root.lastChild.remove();
    if (!rows.length) { root.append(card(null, empty("No runs recorded yet."))); return; }
    root.append(card(null, h("p", { class: "muted small" }, `${rows.length} of ${total} records.`), table([
      { label: "Started (UTC)", get: (r) => F.utc(r.created_at) }, { label: "Run", get: (r) => h("a", { href: `#/result/${r.run_id}` }, h("code", r.run_id)) },
      { label: "Operator", get: (r) => r.operator }, { label: "Source", get: (r) => r.source }, { label: "Subject", get: (r) => r.subject_id },
      { label: "Input SHA-256", get: (r) => h("code", F.shortHash(r.input_sha256)) }, { label: "Result", get: (r) => r.predicted_subtype ? labelOf(r.predicted_subtype) : null },
      { label: "Status", get: (r) => r.status }, { label: "Checkpoint", get: (r) => h("code", F.shortHash(r.checkpoint_sha256)) },
      { label: "Config", get: (r) => h("code", F.shortHash(r.config_hash)) },
      { label: "Knowledge base", get: (r) => `${r.knowledge_base_status || "—"} ${F.shortHash(r.knowledge_base_hash, 8)}` }, { label: "Mode", get: (r) => r.mode },
    ], rows, { label: "audit trail", cls: "dense" })));
  } catch (e) { root.lastChild.remove(); root.append(errorBox(e)); }
}

// ---------------------------------------------------------------- view: about
async function viewAbout(_arg, host) {
  const root = clear(host || $("view-about"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "About, limitations and future plans"), loading());
  let a;
  try { a = await api("/api/about"); } catch (e) { root.lastChild.remove(); root.append(errorBox(e)); return; }
  root.lastChild.remove();
  const list = (items) => h("ul", items.map((t) => h("li", t)));
  root.append(card(a.title, h("p", { class: "muted small" }, "Version " + a.version), list(a.what_it_is)),
    card("Limitations", list(a.limitations)),
    card("What has been verified", list(a.verified), h("h3", "What has not been verified"), list(a.not_verified)),
    card("Future plans (major project - not built here)", h("ul", a.future_plans.map((f) => h("li", h("b", f.name), " - ", f.what, " ", h("span", { class: "tag" }, f.status))))),
    card("Source", h("p", a.source)));
}

// ---------------------------------------------------------------- overview
function discoveryPanel(o, panel) {
  const d = o.discovery, inv = o.inventory;
  if (!d) { panel.append(empty("No subtype discovery was run for this model.")); return; }
  const ok = d.structure_validated;
  panel.append(h("p", { class: ok ? "" : "verdict warn", role: ok ? null : "status" }, ok ? `The cluster structure passed the validity checks (k = ${d.chosen_k}).`
    : `No number of clusters passed the validity checks (${d.criteria}). k = ${d.chosen_k} was used only so the pipeline can run: read every subtype as unconfirmed.`),
  table([{ label: "k", get: (r) => r.k, cls: "num" }, { label: "Silhouette", get: (r) => F.num(r.silhouette), cls: "num" },
    { label: "Null mean", get: (r) => F.num(r.silhouette_null_mean), cls: "num" }, { label: "p vs null", get: (r) => F.num(r.p_null), cls: "num" },
    { label: "Split-half r", get: (r) => F.num(r.split_half_r, 2), cls: "num" }], d.solutions || [], { label: "cluster validity by k" }),
  h("p", { class: "muted small" }, d.caveat),
  h("p", { class: "muted small" }, `Development set ${d.n_development}, held-out test set ${d.n_test} (drawn before any clustering).`));
  if ((d.associations || []).length) {
    panel.append(h("h3", "Independent behavioural comparison (exploratory)"),
      table([{ label: "Measure", get: (a) => a.measure }, { label: "n", get: (a) => a.n, cls: "num" }, { label: "p (uncorrected)", get: (a) => F.num(a.p_value, 4), cls: "num" }],
        d.associations, { label: "Stroop comparison" }),
      h("p", { class: "muted small" }, "Stroop is an independent behavioural comparison recorded on other days, not event-locked EEG. It is descriptive and uncorrected for multiple tests; it is not validation."));
  }
  if (inv) panel.append(h("h3", "Data audit"), kvGrid([["EEG files found", inv.source_files_edf], ["Unique recordings", inv.unique_recordings],
    ["Participants kept", inv.participants], ["Sampling rate", (inv.sampling_rates || []).join(", ") + " Hz"], ["Channels", (inv.channel_counts || []).join(", ")],
    ["Stroop logs linked", inv.stroop_linked], ["Audit notes", o.n_inventory_issues]]),
  h("p", { class: "muted small" }, "Duplicate copies were removed and recordings whose owner could not be established were excluded; originals were never modified."));
}

function evaluationSummary(o) {
  const rows = o.models || [], pe = o.primary_endpoint || {};
  if (!rows.length) return empty("No model results are available.");
  return h("div",
    barChart(rows.map((m) => ({ label: m.model, value: m.cv_macro_f1, lo: m.cv_macro_f1 - (m.cv_macro_f1_sd || 0), hi: m.cv_macro_f1 + (m.cv_macro_f1_sd || 0), highlight: m.kind === "fusion" })),
      { max: 1, ref: (o.chance || {}).macro_f1_guessing, refLabel: "chance", title: "cross-validated macro-F1 (mean ± sd over folds)" }),
    table([{ label: "Model", get: (m) => m.model }, { label: "CV macro-F1", get: (m) => F.num(m.cv_macro_f1), cls: "num" },
      { label: "Held-out macro-F1", get: (m) => (m.test_macro_f1 === null || m.test_macro_f1 === undefined ? null : F.num(m.test_macro_f1)), cls: "num" }], rows, { label: "model comparison" }),
    h("p", { class: "muted small" }, `Fusion model on the held-out participants: ${F.num(pe.macro_f1)} ${F.ci(pe.ci_low, pe.ci_high)} (n = ${pe.n}). Labels come from the same EEG features, so a score measures re-learning of the clustering, not clinical truth.`));
}

async function viewOverview() {
  const root = clear($("view-overview"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Overview"),
    h("p", { class: "lede" }, "An EEG-based research framework for exploring neurophysiological patterns through signal processing, feature analysis, and computational modelling."),
    h("div", { class: "actions" }, h("a", { href: "#/run", class: "button" }, "Start a new analysis"),
      h("a", { href: "#/recordings" }, "Browse recordings")), loading());
  let o;
  try { o = await api("/api/overview"); } catch (e) { root.lastChild.remove(); root.append(errorBox(e)); return; }
  root.lastChild.remove();
  if (!o.available) { root.append(card("No results bundle", h("p", { class: "muted" }, o.reason))); return; }
  const f = o.features || {};
  const facts = [[f.n_ok ?? o.n_subjects, "recordings analysed"], [o.n_channels, o.sfreq_hz ? `channels at ${o.sfreq_hz} Hz` : "channels"],
    [o.n_regions, "cortical regions"], [f.n_flat != null ? f.n_flat.toLocaleString("en-US") : null, "features per recording"]].filter(([v]) => v != null);
  root.append(h("div", { class: "facts", role: "list", "aria-label": "study facts" },
    facts.map(([v, l]) => h("div", { class: "fact", role: "listitem" }, h("div", { class: "v" }, String(v)), h("div", { class: "l" }, l)))));
  root.append(h("div", { class: "cols" },
    h("section", h("h2", { class: "section-title" }, "What the application does"),
      h("ol", { class: "plain" }, h("li", "Validates and cleans a resting EEG recording (filtering, bad channels, ICA artefact removal)."),
        h("li", "Projects it onto cortical regions and extracts spectral, connectivity and nonlinear features."),
        h("li", "Assigns the recording to a data-derived cluster with a CNN + graph + Transformer model."),
        h("li", "Explains the supporting features and writes a report (HTML and PDF)."))),
    h("section", h("h2", { class: "section-title" }, "Scientific status"),
      h("div", { class: "verdict warn", role: "status" }, h("ul", { class: "plain" }, F.honestStatus(o).map((t) => h("li", t)))))));
  root.append(h("details", { class: "more" }, h("summary", "Study details and model results"),
    h("div", { class: "inner" }, kvGrid([["Data set", o.dataset], ["Participants in the model", `${o.n_subjects} (${o.n_test} held out for the final test)`],
      ["Montage", `${o.montage} · ${o.n_channels} channels`], ["Labels", o.label_provenance === "cluster_derived" ? "data-derived clusters (no clinical labels exist)" : o.label_provenance],
      ["Training time", o.minutes ? `${F.num(o.minutes, 1)} min on CPU` : null]]), evaluationSummary(o),
    h("p", h("a", { href: "#/advanced/discovery" }, "Subtype discovery details"), " · ", h("a", { href: "#/advanced/evaluation" }, "Full model evaluation")))));
}

// ---------------------------------------------------------------- new analysis: sample picker
async function renderSampleBox() {
  const box = clear($("sample-box"));
  let s;
  try { s = await api("/api/samples"); } catch (_) { box.hidden = true; return; }
  const items = s.items || [];
  box.hidden = !s.available || !items.length;
  $("go").classList.toggle("secondary", !box.hidden);
  if (box.hidden) return;
  const sel = h("select", { id: "sample-id", "aria-label": "sample recording" }, items.map((i) => h("option", { value: i.id }, `${i.id} · ${i.split}`)));
  const view = h("a", { href: `#/recording/${items[0].id}` }, "Inspect it first");
  sel.addEventListener("change", () => view.setAttribute("href", `#/recording/${sel.value}`));
  const btn = h("button", { type: "button" }, "Analyse this recording");
  const msg = h("p", { class: "error", role: "alert", hidden: true });
  btn.addEventListener("click", async () => {
    msg.hidden = true; btn.disabled = true;
    try {
      const run = await api(`/api/samples/${encodeURIComponent(sel.value)}/analyze`, { method: "POST" });
      await follow(run.run_id);
    } catch (e) { msg.textContent = e.message; msg.hidden = false; } finally { btn.disabled = false; }
  });
  box.append(h("h2", "Analyse a sample recording"),
    h("p", { class: "muted small" }, `Participants of the served data set (${s.dataset}), by pseudonymous id. Analysis takes about a minute on a laptop CPU. Development participants were seen in training; held-out test participants were not.`),
    h("div", { class: "actions" }, h("label", { for: "sample-id", class: "inline" }, "Recording ", sel), btn, view), msg);
}

// ---------------------------------------------------------------- upload check
async function checkUpload() {
  const out = clear($("check-result"));
  if (!state.chosen) return;
  const btn = $("check");
  btn.disabled = true; btn.textContent = "Checking…";
  try {
    const fd = new FormData();
    fd.append("file", state.chosen);
    const r = await api("/api/validate_upload", { method: "POST", body: fd });
    const level = r.ok ? (r.warnings.length ? "warn" : "") : "bad";
    out.append(h("div", { class: "verdict " + level },
      h("strong", r.ok ? "This recording can be analysed." : "This recording cannot be analysed."),
      r.reasons.length ? h("ul", { class: "plain" }, r.reasons.map((t) => h("li", t))) : null,
      r.warnings.length ? h("ul", { class: "plain" }, r.warnings.map((t) => h("li", t))) : null),
    r.format ? kvGrid([["Format", r.format], ["Sampling rate", r.sfreq + " Hz"], ["Duration", F.secs(r.duration_s)],
      ["Channels matched", `${r.n_channels_matched} of ${r.n_channels_required} required (${r.n_channels_found} in the file)`],
      ["Recorded EOG", (r.recorded_eog || []).join(", ") || "none (a frontal-channel proxy is used)"]]) : null);
  } catch (e) { out.append(errorBox(e)); } finally { btn.textContent = "Check this file"; updateGo(); }
}

// ---------------------------------------------------------------- recordings
async function viewRecordings() {
  const root = clear($("view-recordings"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Recordings"),
    h("p", { class: "lede" }, "Recordings of the served data set, by pseudonymous id. Open one to inspect its signal and preprocessing."), loading());
  let d;
  try { d = await api("/api/recordings"); } catch (e) { root.lastChild.remove(); root.append(errorBox(e.status === 404 ? new Error("The served model has no recordings data set. Use New Analysis to upload a file.") : e)); return; }
  root.lastChild.remove();
  const statuses = [...new Set(d.items.map((i) => i.qc))];
  const q = h("input", { id: "rec-filter", type: "search", placeholder: "Filter by id, e.g. ICMR1", "aria-label": "filter recordings by id", maxlength: "40", autocomplete: "off" });
  const st = h("select", { id: "rec-qc", "aria-label": "filter by quality-control status" }, [h("option", { value: "" }, "All QC states"), ...statuses.map((x) => h("option", { value: x }, x))]);
  const sp = h("select", { id: "rec-split", "aria-label": "filter by split" }, [h("option", { value: "" }, "All splits"), ...[...new Set(d.items.map((i) => i.split))].map((x) => h("option", { value: x }, x))]);
  const holder = h("div"), count = h("p", { class: "muted small", role: "status" });
  const draw = () => {
    const f = q.value.trim().toLowerCase(), rows = d.items.filter((i) => (!f || i.id.toLowerCase().includes(f)) && (!st.value || i.qc === st.value) && (!sp.value || i.split === sp.value));
    count.textContent = `${rows.length} of ${d.items.length} recordings`;
    clear(holder).append(rows.length ? table([
      { label: "Recording", get: (r) => h("a", { href: `#/recording/${r.id}` }, r.id) },
      { label: "Split", get: (r) => r.split }, { label: "QC", get: (r) => r.qc },
      { label: "Duration", get: (r) => r.duration_s != null ? F.secs(r.duration_s) : null, cls: "num" },
      { label: "Clean epochs", get: (r) => r.epochs_kept, cls: "num" }, { label: "ICA removed", get: (r) => r.ica_removed, cls: "num" },
      { label: "Exploratory cluster", get: (r) => r.group },
    ], rows.slice(0, 300), { label: "recordings" }) : empty("No recording matches the filter."));
  };
  [q, st, sp].forEach((el) => el.addEventListener("input", draw));
  root.append(h("div", { class: "viewer-controls" }, h("label", { for: "rec-filter" }, "Find", q), h("label", { for: "rec-qc" }, "Quality control", st), h("label", { for: "rec-split" }, "Split", sp)),
    count, holder, h("p", { class: "muted small" }, d.labels + ". Clusters are exploratory and not validated."));
  draw();
}

const FRONTAL = ["Fp1", "Fp2", "F3", "F4", "Fz", "F7", "F8"];

async function viewRecording(id) {
  const root = clear($("view-recording"));
  if (!id) { root.append(card("Recording", empty("Choose a recording on the Recordings screen."))); return; }
  root.append(h("p", h("a", { href: "#/recordings" }, "← All recordings")), loading());
  let d;
  try { d = await api(`/api/recordings/${id}`); } catch (e) { clear(root).append(h("p", h("a", { href: "#/recordings" }, "← All recordings")), errorBox(e)); return; }
  root.lastChild.remove();
  const qc = d.qc || {};
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Recording ", h("code", d.id)));
  const go = h("button", { type: "button" }, "Analyse this recording"), msg = h("p", { class: "error", role: "alert", hidden: true });
  go.addEventListener("click", async () => {
    msg.hidden = true; go.disabled = true;
    try {
      const run = await api(`/api/samples/${encodeURIComponent(d.id)}/analyze`, { method: "POST" });
      location.hash = "#/run";
      await follow(run.run_id);
    } catch (e) { msg.textContent = e.message; msg.hidden = false; } finally { go.disabled = false; }
  });
  root.append(kvGrid([["Split", d.split, d.split === "held-out test" ? "not seen in training" : null], ["Quality control", qc.status || "not processed", qc.reject_reason],
    ["Duration", qc.duration_s != null ? F.secs(qc.duration_s) : null], ["Clean epochs", qc.epochs_kept != null ? `${qc.epochs_kept} of ${qc.epochs_total}` : null],
    ["Exploratory cluster", d.group, "data-derived, not validated"]]), h("div", { class: "actions" }, go), msg);

  // signal viewer
  const state_ = { kind: "raw", t0: 0, dur: 10, gain: 200, total: null, channels: d.channels.slice(0, 8) };
  const chart = h("div", { "aria-live": "polite" }), note = h("p", { class: "muted small" });
  const kind = h("select", { id: "sv-kind", "aria-label": "signal type" }, [h("option", { value: "raw" }, "Raw as recorded"), d.has_processed ? h("option", { value: "processed" }, "After preprocessing") : null]);
  const dur = h("select", { id: "sv-dur", "aria-label": "window length" }, [5, 10, 20, 30].map((x) => h("option", { value: x }, `${x} s`)));
  dur.value = "10";
  const gain = h("select", { id: "sv-gain", "aria-label": "vertical scale" }, [25, 50, 100, 200, 500].map((x) => h("option", { value: x }, `±${x} µV`)));
  gain.value = "200";
  const t0 = h("input", { id: "sv-t0", type: "number", min: "0", step: "5", value: "0", "aria-label": "start time in seconds" });
  const prev = h("button", { type: "button", class: "secondary" }, "◀ Earlier"), next = h("button", { type: "button", class: "secondary" }, "Later ▶");
  const chans = h("div", { class: "chanlist", role: "group", "aria-label": "channels" });
  const boxes = d.channels.map((c) => {
    const cb = h("input", { type: "checkbox", value: c, checked: state_.channels.includes(c) });
    cb.addEventListener("change", () => { state_.channels = boxes.filter((b) => b.checked).map((b) => b.value); load(); });
    return cb;
  });
  d.channels.forEach((c, i) => chans.append(h("label", { class: "inline" }, boxes[i], c)));
  const setChannels = (list) => { boxes.forEach((b) => { b.checked = list.includes(b.value); }); state_.channels = list.filter((c) => d.channels.includes(c)); load(); };
  let token = 0;
  async function load() {
    const my = ++token;
    if (!state_.channels.length) { clear(chart).append(empty("Select at least one channel.")); return; }
    clear(chart).append(loading("Loading signal…"));
    try {
      const q = new URLSearchParams({ kind: state_.kind, channels: state_.channels.join(","), t0: String(state_.t0), dur: String(state_.dur) });
      const sig = await api(`/api/recordings/${encodeURIComponent(d.id)}/signal?${q}`);
      if (my !== token) return;
      state_.total = sig.total_s;
      note.textContent = `${sig.note}. Showing ${sig.t0.toFixed(0)}–${(sig.t0 + sig.dur_s).toFixed(0)} s of ${sig.total_s.toFixed(0)} s.`;
      clear(chart).append(signalChart(sig, { gain: state_.gain, title: `${state_.kind} EEG of ${d.id}`, caption: sig.kind === "raw" ? "Dashed lines are not drawn for raw data." : "Dashed lines mark the start of each kept epoch." }));
    } catch (e) { if (my === token) clear(chart).append(errorBox(e)); }
  }
  const move = (delta) => { state_.t0 = F.clampWindow(state_.t0 + delta, state_.dur, state_.total); t0.value = String(state_.t0); load(); };
  kind.addEventListener("change", () => { state_.kind = kind.value; state_.t0 = 0; t0.value = "0"; load(); });
  dur.addEventListener("change", () => { state_.dur = Number(dur.value); move(0); });
  gain.addEventListener("change", () => { state_.gain = Number(gain.value); load(); });
  t0.addEventListener("change", () => { state_.t0 = F.clampWindow(Number(t0.value) || 0, state_.dur, state_.total); t0.value = String(state_.t0); load(); });
  prev.addEventListener("click", () => move(-state_.dur));
  next.addEventListener("click", () => move(state_.dur));
  const quick = (label, list) => { const b = h("button", { type: "button", class: "secondary" }, label); b.addEventListener("click", () => setChannels(list)); return b; };
  root.append(h("h2", { class: "section-title" }, "EEG signal"),
    h("div", { class: "viewer-controls" }, h("label", { for: "sv-kind" }, "Signal", kind), h("label", { for: "sv-dur" }, "Window", dur), h("label", { for: "sv-gain" }, "Scale", gain),
      h("label", { for: "sv-t0" }, "Start (s)", t0), prev, next),
    h("div", { class: "actions" }, quick("First 8 channels", d.channels.slice(0, 8)), quick("Frontal", FRONTAL), quick("All channels", d.channels)), chans, chart, note);
  load();

  // preprocessing and independent measures
  const pre = h("div");
  if (qc.status) {
    pre.append(kvGrid([["Sampling rate in → out", `${qc.sfreq_in} → ${qc.sfreq_out} Hz`], ["Reference", qc.reference],
      ["Channels interpolated", (qc.channels_interpolated || []).join(", ") || "none"],
      ["ICA components removed", `${(qc.ica_removed || []).length} of ${qc.ica_n_components}`, `eye-artefact source: ${qc.ica_eog_source === "proxy" ? "frontal-channel proxy (no EOG recorded)" : qc.ica_eog_source}`],
      ["Epochs kept / dropped", `${qc.epochs_kept} / ${qc.epochs_dropped}`]]));
  } else pre.append(empty("This recording has no preprocessing record (not processed or excluded)."));
  root.append(h("details", { class: "more" }, h("summary", "Preprocessing details"), h("div", { class: "inner" }, pre)));
  const st = Object.entries(d.stroop || {}).filter(([, v]) => v !== null);
  if (st.length) root.append(h("details", { class: "more" }, h("summary", "Independent behavioural measures (Stroop)"), h("div", { class: "inner" },
    kvGrid(st.map(([k, v]) => [k.replace(/^stroop_/, "").replace(/_/g, " "), F.num(v, 2)])),
    h("p", { class: "muted small" }, "Recorded on a different day, so it is not time-locked to this EEG. It is an independent behavioural comparison, not an event-related measure."))));
}

// ---------------------------------------------------------------- results (history) and reports
async function viewHistory() {
  const root = clear($("view-history"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Results"));
  const body = h("div", loading());
  root.append(body);
  try {
    const { runs, total } = await api("/api/runs?limit=100");
    clear(body);
    if (!runs.length) { body.append(empty("No analyses yet. Start one on the New Analysis screen.")); return; }
    body.append(h("p", { class: "muted small" }, `${runs.length} of ${total} analyses (newest first).`), table([
      { label: "Started (UTC)", get: (r) => F.utc(r.created_at) },
      { label: "Subject", get: (r) => r.subject_id },
      { label: "Assignment", get: (r) => r.biotype_label || (r.predicted_subtype ? labelOf(r.predicted_subtype) : null) },
      { label: "Probability", get: (r) => F.pct(r.model_confidence, 0), cls: "num" },
      { label: "Notes", get: (r) => [r.synthetic ? "synthetic" : null, r.low_confidence_flag ? "low confidence" : null,
        r.task_dependent ? "task-dependent" : null, r.qc_status && r.qc_status !== "ok" ? "QC failed" : null].filter(Boolean).join(", ") },
      { label: "Status", get: (r) => h("span", { class: "status " + r.status }, r.status + (r.stage ? ` (${r.stage})` : "")) },
      { label: "Time", get: (r) => F.secs(r.total_s), cls: "num" },
      { label: "", get: (r) => h("a", { href: `#/result/${r.run_id}` }, "Open") },
    ], runs, { label: "analyses" }));
  } catch (e) { clear(body).append(errorBox(e)); }
}

async function viewReports(arg) {
  const root = clear($("view-reports"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Reports"));
  if (arg) {
    const box = h("div");
    root.append(h("p", h("a", { href: "#/reports" }, "← All reports"), " · ", h("a", { href: `#/result/${arg}` }, "Open the result")), box);
    await showReport(arg, box);
    return;
  }
  root.append(h("p", { class: "lede" }, "One report per completed analysis, as HTML or PDF. Every report carries the research-prototype statement and the data-quality summary."));
  const body = h("div", loading());
  root.append(body);
  try {
    const { runs } = await api("/api/runs?limit=100");
    const done = runs.filter((r) => r.status === "completed");
    clear(body);
    if (!done.length) { body.append(empty("No reports yet. A report is created when an analysis completes.")); return; }
    body.append(table([{ label: "Created (UTC)", get: (r) => F.utc(r.created_at) }, { label: "Subject", get: (r) => r.subject_id },
      { label: "Assignment", get: (r) => r.biotype_label || (r.predicted_subtype ? labelOf(r.predicted_subtype) : null) },
      { label: "Report", get: (r) => h("span", { class: "actions" }, h("a", { href: `#/reports/${r.run_id}` }, "View"), pdfButton(r.run_id, "PDF")) }], done, { label: "reports" }));
  } catch (e) { clear(body).append(errorBox(e)); }
}

// ---------------------------------------------------------------- advanced analysis
function featuresPanel(o, panel) {
  const f = o.features;
  if (!f) { panel.append(empty("No feature summary is available.")); return; }
  const fam = (n) => n.startsWith("conn_") ? "Connectivity (wPLI)" : /^(sample_entropy|higuchi|hjorth)/.test(n) ? "Nonlinear" : "Spectral";
  const groups = {};
  for (const n of f.node_names || []) (groups[fam(n)] = groups[fam(n)] || []).push(n);
  panel.append(kvGrid([["Recordings with features", `${f.n_ok} of ${f.n_subjects}`], ["Features per recording", f.n_flat], ["Families", (f.families || []).join(", ")],
    ["Connectivity measure", f.connectivity_measure], ["Graph", `top-${(f.graph || {}).top_k} sparsified, ${(f.graph || {}).self_loops ? "with" : "without"} self-loops`],
    ["Feature set / configuration", `${f.feature_set_version} / ${F.shortHash(f.features_config_hash)}`], ["Extraction time per recording", F.secs(f.seconds_per_subject_mean)]]),
  h("h3", "Per-region features"), table([{ label: "Family", get: ([k]) => k }, { label: "Features computed at every cortical region", get: ([, v]) => v.join(", ") }], Object.entries(groups), { label: "feature families" }),
  h("p", { class: "muted small" }, "Values for one recording are on its Result page (Features and Connectivity tabs). The cortical projection uses a template head, so regions are coarse and share signal."));
}

async function viewAdvanced(arg) {
  const root = clear($("view-advanced"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Advanced analysis"),
    h("p", { class: "lede" }, "Study-level evidence and technical detail. Per-recording detail is on the Recordings and Results screens."));
  const tabs = [["discovery", "Subtype discovery"], ["evaluation", "Model evaluation"], ["features", "Feature explorer"], ["workflow", "Workflow status"], ["system", "System information"]];
  const active = arg || "discovery";
  root.append(h("nav", { class: "subtabs", "aria-label": "Advanced sections" }, tabs.map(([id, label]) =>
    h("a", { href: `#/advanced/${id}`, "aria-current": id === active ? "page" : "false" }, label))));
  const body = h("div");
  root.append(body);
  const sub = (items) => body.append(tabset(items.map(([id, label, fn]) => ({ id, label, render: (p) => { const r = fn(null, p); p.querySelector(".view-title")?.remove(); return r; } }))));
  if (active === "evaluation") { await viewExperiments(null, body); body.querySelector(".view-title")?.remove(); return; }
  if (active === "workflow") {
    sub([["pipeline", "Pipeline stages", viewPipeline], ["benchmark", "Automated vs manual", viewBenchmark]]);
    body.append(h("p", { class: "muted small" }, "Automation: n8n and the watch-folder runner are described in docs/n8n_setup.md; they call the same analysis endpoint as this screen."));
    return;
  }
  if (active === "system") {
    const hl = state.health || {};
    body.append(kvGrid([["Version", hl.version], ["Montage", hl.montage ? `${hl.montage} · ${hl.n_channels} channels` : null], ["Checkpoint loaded", hl.checkpoint_loaded ? "yes" : "no"],
      ["Knowledge base", `${hl.knowledge_base_status || "—"} (${hl.knowledge_base_mode || "—"})`], ["Configuration hash", F.shortHash(hl.config_hash)]]));
    const back = h("div");
    body.append(back);
    back.append(tabset([{ id: "models", label: "Models", render: (p) => { viewModels(null, p); p.querySelector(".view-title")?.remove(); } },
      { id: "datasets", label: "Data sets", render: (p) => { viewDatasets(null, p); p.querySelector(".view-title")?.remove(); } },
      { id: "audit", label: "Audit trail", render: (p) => { viewAudit(null, p); p.querySelector(".view-title")?.remove(); } },
      { id: "about", label: "About and limitations", render: (p) => { viewAbout(null, p); p.querySelector(".view-title")?.remove(); } }]));
    return;
  }
  body.append(loading());
  let o;
  try { o = await api("/api/overview"); } catch (e) { clear(body).append(errorBox(e)); return; }
  clear(body);
  if (!o.available) { body.append(empty(o.reason)); return; }
  if (active === "features") featuresPanel(o, body); else discoveryPanel(o, body);
}

// ---------------------------------------------------------------- router
const VIEWS = { overview: viewOverview, run: renderSampleBox, recordings: viewRecordings, recording: viewRecording, result: viewResult,
  history: viewHistory, reports: viewReports, advanced: viewAdvanced, dataset: viewDataset };
const PARENT = { recording: "recordings", result: "history", dataset: "advanced" };

async function route() {
  const { view, arg } = F.parseRoute(location.hash);
  for (const name of Object.keys(VIEWS)) $("view-" + name).hidden = name !== view;
  const current = PARENT[view] || view;
  document.querySelectorAll("header a[data-view]").forEach((a) => a.setAttribute("aria-current", a.dataset.view === current ? "page" : "false"));
  if (VIEWS[view]) await VIEWS[view](arg);
  const title = $("view-" + view).querySelector(".view-title");
  if (title && document.activeElement && document.activeElement.tagName !== "INPUT") title.focus({ preventScroll: false });
}

// ---------------------------------------------------------------- theme
function applyTheme(t) {
  if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
  else document.documentElement.removeAttribute("data-theme");
}

function wireTheme() {
  let t = "";
  try { t = localStorage.getItem("qeeg_theme") || ""; } catch (_) { /* storage blocked */ }
  applyTheme(t);
  $("theme").addEventListener("click", () => {
    const dark = document.documentElement.getAttribute("data-theme") === "dark"
      || (!document.documentElement.getAttribute("data-theme") && matchMedia("(prefers-color-scheme: dark)").matches);
    const next = dark ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("qeeg_theme", next); } catch (_) { /* storage blocked */ }
  });
}

// ---------------------------------------------------------------- wiring
function wire() {
  const drop = $("drop"), file = $("file");
  drop.addEventListener("click", () => file.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } });
  file.addEventListener("change", () => setFile(file.files[0]));
  ["dragenter", "dragover"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
  $("subject").addEventListener("input", updateGo);
  F.SCALES.forEach((sc) => $(sc.key).addEventListener("input", updateGo));
  $("server-path").addEventListener("input", updateGo);
  document.querySelectorAll('input[name="source"]').forEach((r) => r.addEventListener("change", updateGo));
  $("run-form").addEventListener("submit", startRun);
  $("check").addEventListener("click", checkUpload);
  $("apikey").addEventListener("change", async () => {
    try { sessionStorage.setItem("qeeg_key", $("apikey").value); } catch (_) { /* storage blocked */ }
    await loadConfig();
    route();
  });
  window.addEventListener("hashchange", route);
  wireTheme();
}

wire();
loadConfig().then(() => { updateGo(); route(); });
