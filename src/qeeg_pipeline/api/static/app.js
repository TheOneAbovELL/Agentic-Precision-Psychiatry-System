// qEEG decision-support UI (vanilla ES modules, no build step, works offline; D-026).
// Safety: banners, watermark, synthetic flag and every treatment text come from the server; the browser only
// displays them. Nothing is inserted as markup (dom.js); the report is shown in a sandboxed frame.
import { $, h, clear, kvGrid, table } from "./dom.js";
import { barChart, brainMap, probabilityChart, confusionChart, spectrumChart, heatMap } from "./charts.js";
import * as F from "./fmt.js";

const state = { health: null, config: null, chosen: null, poll: null, labels: {} };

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
  if (!hl) { s.append(h("span", { class: "pill bad" }, "server unreachable")); return; }
  s.append(h("span", { class: "pill" }, `${hl.montage} · ${hl.n_channels} ch`),
    h("span", { class: "pill " + (hl.checkpoint_loaded ? "ok" : "bad") }, hl.checkpoint_loaded ? "model loaded" : "no model"),
    h("span", { class: "pill " + (hl.knowledge_base_status === "VERIFIED" ? "ok" : "warn") },
      `knowledge base ${hl.knowledge_base_status} · ${hl.knowledge_base_mode}`));
  $("version").textContent = "version " + hl.version;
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
    $("disclaimer").textContent = state.config.disclaimer;
    $("keybox").hidden = !state.config.auth_required;
    $("key-hint").hidden = true;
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

// ---------------------------------------------------------------- view: result
function findingsTable(rec) {
  const rows = rec.supporting_findings || [];
  if (!rows.length) return empty("The knowledge-base record lists no qEEG expectations for this biotype.");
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
    const frame = h("iframe", { sandbox: "", title: "Clinician report " + runId, class: "report-frame" });
    frame.srcdoc = html;                                  // sandboxed: no scripts, no same-origin access
    const url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
    const open = h("a", { href: url, target: "_blank", rel: "noopener", class: "button secondary" }, "Open in a new tab to print");
    const dl = h("a", { href: url, download: `qeeg_report_${runId}.html`, class: "button secondary" }, "Download HTML");
    const pdf = h("button", { type: "button", class: "secondary" }, "Download PDF");
    pdf.addEventListener("click", async () => {
      pdf.disabled = true; pdf.textContent = "Printing PDF…";
      try {
        const u = await blobUrl(`/api/runs/${runId}/report.pdf`);
        const a = h("a", { href: u, download: `qeeg_report_${runId}.pdf` }); document.body.append(a); a.click(); a.remove();
        pdf.textContent = "Download PDF";
      } catch (e) { pdf.textContent = "PDF unavailable - print the HTML report from the new tab"; }
      pdf.disabled = false;
    });
    clear(box).append(h("div", { class: "actions" }, open, dl, pdf,
      h("span", { class: "muted small" }, "Print from the new tab (A4 layout). The download is the same file the server stored.")), frame);
  } catch (e) {
    clear(box).append(errorBox(e));
  }
}

async function viewResult(arg) {
  const root = clear($("view-result"));
  if (!arg) { root.append(card("Result", empty("Choose a run from the history."))); return; }
  root.append(loading());
  let run;
  try { run = await api(`/api/runs/${arg}`); } catch (e) { clear(root).append(card("Result", errorBox(e))); return; }
  clear(root);
  const p = run.prediction || {}, rec = run.recommendation || {}, qc = p.qc || {};
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Result · run ", h("code", run.run_id)));
  const shown = new Set(F.appBanners(state.health, state.config).map((x) => x.text));   // already at the top of the page
  const b = bannerList(F.runBanners(run, state.config).filter((x) => !shown.has(x.text)));
  if (b) root.append(b);
  if (run.status !== "completed") {
    root.append(card("No result", kvGrid([["Status", run.status], ["Error", (run.error || {}).detail], ["Started", F.utc(run.created_at)]])));
    return;
  }
  const pairs = F.sortedProbabilities(p.class_probabilities);
  root.append(card("Predicted biotype",
    kvGrid([
      ["Subject (pseudonymous)", p.subject_id],
      ["Predicted biotype", F.biotypeTitle(rec.biotype_label, rec.subtype_name, p.predicted_subtype), p.predicted_subtype],
      ["Model confidence", F.pct(p.model_confidence), rec.model_confidence_note || (state.config && state.config.confidence_note)],
      ["Resting-EEG recoverability", rec.eeg_recoverability, rec.recoverability_note],
      ["Epochs used", p.n_epochs], ["Data", p.synthetic ? "SYNTHETIC (generated test data)" : "recording"],
    ]),
    h("h3", "Class probabilities"), probabilityChart(pairs, p.predicted_subtype, labelOf)));
  if ((run.clinical || []).length) root.append(card("Clinical rating scales (entered by the clinician)",
    kvGrid(run.clinical.map((sc) => [sc.title, `${sc.value} / ${sc.max}`])),
    h("p", { class: "muted small" }, "Raw totals as entered. They are not model inputs and this system assigns no severity band.")));
  root.append(card("Supporting qEEG findings",
    h("p", { class: "muted small" }, `Summary: ${(rec.findings_summary || {}).n_direction_match ?? "—"} of ${(rec.findings_summary || {}).n_evaluated ?? "—"} evaluable expectations hold. `
      + `z-scores are relative to ${(rec.provenance || {}).reference_group || "the training cohort"}. Rows with basis "assumption" are hypotheses of this project, not published findings.`),
    findingsTable(rec)));
  const regions = cortexCard(p);
  if (regions) root.append(regions);
  root.append(card("Knowledge-base record (copied, not chosen by the system)",
    kvGrid([["Interpretation", rec.interpretation], ["Pharmacotherapy", rec.pharmacotherapy_class],
      ["TMS target / modality", rec.tms_target_modality], ["Psychotherapy", rec.psychotherapy_type]]),
    (rec.evidence || []).length ? h("div", h("h3", "Source statements"), table([
      { label: "Field", get: (e) => e.field }, { label: "Statement", get: (e) => e.statement },
      { label: "Source", get: (e) => `${e.source}, ${e.page}` }], rec.evidence, { label: "evidence" })) : null,
    h("h3", "Rationale"), h("p", rec.rationale), h("p", { class: "muted small" }, "Rationale source: " + rec.rationale_source)));
  root.append(card("Data quality",
    kvGrid([["QC status", qc.status], ["Sampling rate in → out", `${qc.sfreq_in ?? "—"} → ${qc.sfreq_out ?? "—"} Hz`],
      ["Duration", qc.duration_s != null ? qc.duration_s + " s" : null],
      ["Channels interpolated", (Array.isArray(qc.channels_interpolated) ? qc.channels_interpolated : Object.keys(qc.channels_interpolated || {})).join(", ") || "none"],
      ["ICA components removed", `${(qc.ica_removed || []).length} of ${qc.ica_n_components ?? "—"}`],
      ["Epochs kept / total", `${qc.epochs_kept ?? "—"} / ${qc.epochs_total ?? "—"}`]])));
  if (qc.psd_before && qc.psd_after) {
    root.append(card("Raw vs cleaned EEG (mean spectrum)",
      spectrumChart([{ label: "raw", freqs: qc.psd_before.freqs_hz, values: qc.psd_before.psd_uv2_hz },
        { label: "cleaned", freqs: qc.psd_after.freqs_hz, values: qc.psd_after.psd_uv2_hz }], { xmax: 60, title: "mean spectrum before and after cleaning" }),
      h("p", { class: "muted small" }, "Measured on this recording: the effect of bad-channel handling, ICA artefact removal and epoch rejection.")));
  }
  if (Array.isArray(p.connectivity_mean) && Array.isArray(p.connectivity_nodes)) {
    root.append(card("Functional connectivity (region × region)",
      heatMap(p.connectivity_nodes, p.connectivity_mean, { title: p.connectivity_label || "connectivity" }),
      h("p", { class: "muted small" }, `${p.connectivity_label || "weighted phase-lag index"} across ${p.connectivity_nodes.length} cortical regions; brighter = stronger coupling. Hover a cell for its value.`)));
  }
  const t = run.timing_s || {};
  root.append(card("Provenance",
    kvGrid([["Started / finished", `${F.utc(run.created_at)} → ${F.utc(run.finished_at)}`],
      ["Operator", run.operator],
      ["Input SHA-256", (run.input || {}).sha256, run.source === "upload"
        ? "uploaded file " + ((run.input || {}).kept === false ? "deleted after the run" : "kept (api.keep_uploads)")
        : "file read from the server path; not copied"],
      ["Checkpoint", (run.provenance || {}).checkpoint_sha256 ? F.shortHash(run.provenance.checkpoint_sha256, 16) : null, (run.provenance || {}).label_provenance ? "labels: " + run.provenance.label_provenance : null],
      ["Config / preprocessing / features", `${F.shortHash((run.provenance || {}).config_hash)} / ${F.shortHash((run.provenance || {}).preprocess_hash)} / ${F.shortHash((run.provenance || {}).features_hash)}`],
      ["Knowledge base", `${(run.provenance || {}).knowledge_base_status || "—"} · ${F.shortHash((run.provenance || {}).knowledge_base_hash)}`],
      ["Time", `total ${F.secs(t.total)} (model ${F.secs(t.predict)}, recommendation ${F.secs(t.recommend)}, report ${F.secs(t.report)})`]])));
  const repBox = h("div", { class: "report-box" });
  const show = h("button", { type: "button" }, "Show clinician report");
  show.addEventListener("click", () => showReport(run.run_id, repBox));
  root.append(card("Clinician report", h("div", { class: "actions" }, show), repBox));
  root.append(h("p", { class: "disclaimer" }, rec.safety_disclaimer));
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
  return card("Cortical regions",
    h("p", { class: "muted small" }, `${c.n_labels || names.length} cortical regions (${c.atlas === "aparc" ? "Desikan-Killiany" : c.atlas || "atlas"}), `
      + `${c.method || "inverse"} on the ${c.template || "fsaverage"} template head - not the subject's anatomy. Subcortical structures are not estimated.`),
    h("label", { for: "band-pick", class: "inline" }, "Band ", pick), holder,
    Object.keys(lobes).length ? table([{ label: "Lobe", get: ([k]) => k }, ...bands.map((b) => ({ label: b, get: ([, v]) => F.pct(v[b]), cls: "num" }))],
      Object.entries(lobes), { label: "relative band power by lobe" }) : null);
}

// ---------------------------------------------------------------- view: datasets
async function viewDatasets() {
  const root = clear($("view-datasets"));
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
async function viewModels() {
  const root = clear($("view-models"));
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
      else viewModels();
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

// ---------------------------------------------------------------- view: history
async function viewHistory() {
  const root = clear($("view-history"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Run history"));
  const body = h("div", loading());
  const refresh = h("button", { type: "button", class: "secondary" }, "Refresh");
  refresh.addEventListener("click", viewHistory);
  root.append(card(null, h("div", { class: "actions" }, refresh), body));
  try {
    const { runs, total } = await api("/api/runs?limit=100");
    clear(body);
    if (!runs.length) { body.append(empty("No runs yet. Analyse a recording on the Run screen.")); return; }
    body.append(h("p", { class: "muted small" }, `${runs.length} of ${total} runs (newest first).`), table([
      { label: "Started (UTC)", get: (r) => F.utc(r.created_at) },
      { label: "Subject", get: (r) => r.subject_id },
      { label: "Biotype", get: (r) => r.biotype_label || (r.predicted_subtype ? labelOf(r.predicted_subtype) : null) },
      { label: "Confidence", get: (r) => F.pct(r.model_confidence, 0), cls: "num" },
      { label: "Flags", get: (r) => [r.synthetic ? "synthetic" : null, r.low_confidence_flag ? "low confidence" : null,
        r.task_dependent ? "task-dependent" : null, r.qc_status && r.qc_status !== "ok" ? "QC failed" : null].filter(Boolean).join(", ") },
      { label: "Status", get: (r) => h("span", { class: "status " + r.status }, r.status + (r.stage ? ` (${r.stage})` : "")) },
      { label: "Time", get: (r) => F.secs(r.total_s), cls: "num" },
      { label: "", get: (r) => h("a", { href: `#/result/${r.run_id}` }, "Open") },
    ], runs, { label: "run history" }));
  } catch (e) { clear(body).append(errorBox(e)); }
}

// ---------------------------------------------------------------- view: pipeline
async function viewPipeline() {
  const root = clear($("view-pipeline"));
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

async function viewExperiments() {
  const root = clear($("view-experiments"));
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
async function viewBenchmark() {
  const root = clear($("view-benchmark"));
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
async function viewAudit() {
  const root = clear($("view-audit"));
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
async function viewAbout() {
  const root = clear($("view-about"));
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

// ---------------------------------------------------------------- overview and sample selection
async function viewOverview() {
  const root = clear($("view-overview"));
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Project overview"), loading());
  let o, s;
  try { [o, s] = await Promise.all([api("/api/overview"), api("/api/samples")]); } catch (e) { root.lastChild.remove(); root.append(errorBox(e)); return; }
  root.lastChild.remove();
  if (!o.available) { root.append(card("No results bundle", h("p", { class: "muted" }, o.reason))); return; }
  const d = o.discovery, inv = o.inventory, pe = o.primary_endpoint || {};
  root.append(card("Study",
    h("p", "Resting-state qEEG decision support. The pipeline cleans a recording, projects it onto 68 cortical regions, extracts spectral, connectivity and nonlinear features, and a CNN + GCN + Transformer model assigns a data-derived subtype for clinician review. It never diagnoses and never selects a treatment."),
    kvGrid([["Data set", o.dataset], ["Recordings in the model", `${o.n_subjects} participants (${o.n_test} held out for the final test)`],
      ["Montage", `${o.montage} · ${o.n_channels} channels`], ["Labels", o.label_provenance === "cluster_derived" ? "data-derived clusters (no clinical labels exist)" : o.label_provenance],
      ["Training time", o.minutes ? `${F.num(o.minutes, 1)} min on CPU` : null]])));
  if (inv) {
    root.append(card("Data audit",
      kvGrid([["EEG files found", inv.source_files_edf], ["Unique recordings", inv.unique_recordings], ["Participants kept", inv.participants],
        ["Sampling rate", (inv.sampling_rates || []).join(", ") + " Hz"], ["Channels", (inv.channel_counts || []).join(", ")],
        ["Stroop logs linked", inv.stroop_linked], ["Audit notes", o.n_inventory_issues]]),
      h("p", { class: "muted small" }, "Duplicate copies were removed and recordings whose owner could not be established were excluded; originals were never modified.")));
  }
  if (d) {
    const ok = d.structure_validated;
    root.append(card("Subtype discovery",
      h("p", { class: ok ? "" : "error", role: ok ? null : "status" }, ok ? `Structure passed the validity checks (k = ${d.chosen_k}).`
        : `No number of subtypes passed the validity checks (${d.criteria}). k = ${d.chosen_k} was used only so the pipeline can run: read every subtype as unconfirmed.`),
      table([{ label: "k", get: (r) => r.k, cls: "num" }, { label: "Silhouette", get: (r) => F.num(r.silhouette), cls: "num" },
        { label: "Null mean", get: (r) => F.num(r.silhouette_null_mean), cls: "num" }, { label: "p vs null", get: (r) => F.num(r.p_null), cls: "num" },
        { label: "Split-half r", get: (r) => F.num(r.split_half_r, 2), cls: "num" }], d.solutions || [], { label: "cluster validity by k" }),
      h("p", { class: "muted small" }, d.caveat)));
  }
  const rows = (o.models || []);
  if (rows.length) {
    root.append(card("Model results",
      barChart(rows.map((m) => ({ label: m.model, value: m.cv_macro_f1, lo: m.cv_macro_f1 - (m.cv_macro_f1_sd || 0), hi: m.cv_macro_f1 + (m.cv_macro_f1_sd || 0), highlight: m.kind === "fusion" })),
        { max: 1, ref: (o.chance || {}).macro_f1_guessing, refLabel: "chance", title: "cross-validated macro-F1 (mean ± sd over folds)" }),
      table([{ label: "Model", get: (m) => m.model }, { label: "CV macro-F1", get: (m) => F.num(m.cv_macro_f1), cls: "num" },
        { label: "Held-out test macro-F1", get: (m) => (m.test_macro_f1 === null || m.test_macro_f1 === undefined ? null : F.num(m.test_macro_f1)), cls: "num" }], rows, { label: "model comparison" }),
      h("p", { class: "muted small" }, `Fusion on the held-out subjects: ${F.num(pe.macro_f1)} ${F.ci(pe.ci_low, pe.ci_high)}. Labels are made from the same EEG features, so a high score measures how well the network re-learns the clustering, not clinical truth.`)));
  }
  if (d && (d.associations || []).length) {
    root.append(card("Independent behavioural check (exploratory)",
      table([{ label: "Measure", get: (a) => a.measure }, { label: "n", get: (a) => a.n, cls: "num" }, { label: "p (uncorrected)", get: (a) => F.num(a.p_value, 4), cls: "num" }],
        d.associations, { label: "Stroop association" }),
      h("p", { class: "muted small" }, "Stroop logs were not time-locked to the EEG. This is a descriptive check, not validation.")));
  }
  root.append(sampleCard(s));
}

function sampleCard(s) {
  const sel = h("select", { id: "sample-id", "aria-label": "sample recording" },
    (s.items || []).map((i) => h("option", { value: i.id }, `${i.id} · ${i.split}`)));
  const btn = h("button", { type: "button", class: "primary" }, "Analyse this recording");
  const msg = h("p", { class: "error", role: "alert", hidden: true });
  btn.addEventListener("click", async () => {
    msg.hidden = true; btn.disabled = true;
    try {
      const run = await api(`/api/samples/${encodeURIComponent(sel.value)}/analyze`, { method: "POST" });
      location.hash = "#/run";
      await follow(run.run_id);
    } catch (e) { msg.textContent = e.message; msg.hidden = false; } finally { btn.disabled = false; }
  });
  if (!s.available || !(s.items || []).length) return card("Sample recordings", h("p", { class: "muted" }, "No sample recordings are available for the served model."));
  return card("Sample recordings", h("p", { class: "muted small" }, "Pick a participant of the served data set (pseudonymous id). Analysis takes about a minute on a laptop CPU. Development subjects were seen in training; held-out test subjects were not."),
    h("div", { class: "actions" }, sel, btn), msg);
}

// ---------------------------------------------------------------- router
const VIEWS = { overview: viewOverview, run: null, result: viewResult, history: viewHistory, datasets: viewDatasets, dataset: viewDataset,
  models: viewModels, pipeline: viewPipeline, experiments: viewExperiments, benchmark: viewBenchmark, audit: viewAudit,
  about: viewAbout };
const PARENT = { result: "history", dataset: "datasets" };

async function route() {
  const { view, arg } = F.parseRoute(location.hash);
  for (const name of Object.keys(VIEWS)) {
    $("view-" + name).hidden = name !== view;
    const link = document.querySelector(`nav a[data-view="${name}"]`);
    if (link) link.setAttribute("aria-current", name === view || PARENT[view] === name ? "page" : "false");
  }
  if (VIEWS[view]) await VIEWS[view](arg);
  const title = $("view-" + view).querySelector(".view-title");
  if (title && document.activeElement && document.activeElement.tagName !== "INPUT") title.focus({ preventScroll: false });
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
  $("apikey").addEventListener("change", async () => {
    try { sessionStorage.setItem("qeeg_key", $("apikey").value); } catch (_) { /* storage blocked */ }
    await loadConfig();
    route();
  });
  window.addEventListener("hashchange", route);
}

wire();
loadConfig().then(() => { updateGo(); route(); });
