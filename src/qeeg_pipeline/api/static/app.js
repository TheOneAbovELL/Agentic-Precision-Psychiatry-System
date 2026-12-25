// qEEG decision-support UI (vanilla ES modules, no build step, works offline; D-026).
// Safety: banners, watermark, synthetic flag and every treatment text come from the server; the browser only
// displays them. Nothing is inserted as markup (dom.js); the report is shown in a sandboxed frame.
import { $, h, clear, kvGrid, table } from "./dom.js";
import { barChart, brainMap, probabilityChart, confusionChart, spectrumChart, signalChart, matrixChart, distributionChart, reliabilityChart } from "./charts.js";
import * as F from "./fmt.js";
import { renderBiotypes } from "./biotypes.js";
import { icon } from "./icons.js";

const state = { health: null, config: null, chosen: null, check: null, checkToken: 0, poll: null, busy: false, lastSubmit: null, labels: {}, recordingIds: new Set() };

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
const isDerived = () => !!(state.config && state.config.subtype_structure && state.config.subtype_structure.derived);
const words = (text) => (isDerived() ? F.clusterWords(text) : text);
const labelOf = (id) => words(state.labels[id] || id);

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
    + "They are not research findings about EEG, biotypes or treatment.") : "";   // "": native append() would print "null"
}

function renderAppBanners() {
  const box = clear($("app-banners"));
  const items = F.noticeItems(F.appBanners(state.health, state.config));
  if (!items.length) return;
  const level = items.some((i) => i.level === "bad") ? "bad" : "warn";
  box.append(h("details", { class: "notice " + level },
    h("summary", items.map((i) => h("span", { class: "notice-item", dataset: { code: i.code } }, i.label))),
    h("ul", items.map((i) => h("li", i.text)))));
}

function renderStatus() {
  $("version").textContent = state.health ? "Version " + state.health.version : "";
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
    $("drop-limit").textContent = `, up to ${state.config.max_upload_mb} MB`;
    const need = state.config.channels || [];
    if (need.length) $("channel-need").textContent = `The ${need.length} channels the model was trained on, matched by name: ${need.join(", ")}. Extra non-EEG channels are ignored.`;
    $("key-hint").hidden = true;
    api("/api/recordings").then((r) => { state.recordingIds = new Set((r.items || []).map((i) => i.id)); }).catch(() => {});
  } catch (e) {
    state.config = null;
    if (e.status === 401) { $("keybox").hidden = false; $("key-hint").hidden = false; }
  }
  renderStatus();
  renderAppBanners();
}

// ---------------------------------------------------------------- analyse: file selection and validation
const source = () => (document.querySelector('input[name="source"]:checked') || {}).value || "upload";

/** POST a form with real upload progress (fetch cannot report it). Same errors as api(). */
function uploadForm(url, fd, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", url);
    for (const [k, v] of Object.entries(headers())) x.setRequestHeader(k, v);
    x.upload.addEventListener("progress", (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded, e.total); });
    x.addEventListener("load", () => {
      let body = {};
      try { body = JSON.parse(x.responseText); } catch (_) { /* not JSON */ }
      if (x.status >= 200 && x.status < 300) { resolve(Object.assign(body, { _status: x.status })); return; }
      const d = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || x.statusText);
      reject(new ApiError(x.status, x.status === 401 ? "This server requires an API key (enter it under Advanced options)." : d));
    });
    x.addEventListener("error", () => reject(new ApiError(0, "The upload was interrupted. Check that the server is running and try again.")));
    x.addEventListener("abort", () => reject(new ApiError(0, "The upload was stopped.")));
    x.send(fd);
  });
}

function showUpload(loaded, total, label) {
  const done = total ? loaded / total : 0;
  $("upload-state").hidden = false;
  $("upload-bar").value = Math.round(100 * done);
  $("upload-text").textContent = done >= 1 ? `${label}: file received, being read…` : `${label}: sent ${(loaded / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`;
}

function resetFile() {
  state.chosen = null; state.check = null; state.checkToken = (state.checkToken || 0) + 1;
  $("file").value = "";
  clear($("check-result"));
  $("upload-state").hidden = true;
  $("run-error").hidden = true;
  $("file-label").textContent = "Drop your recording here";
  updateGo();
}

function setFile(f) {
  if (!f) return;
  if (state.busy) return;
  resetFile();
  const max = state.config ? state.config.max_upload_mb : null;
  $("file-label").textContent = `${f.name} · ${(f.size / 1e6).toFixed(1)} MB`;
  if (max && f.size > max * 1e6) {
    $("run-error").textContent = `The file is ${(f.size / 1e6).toFixed(1)} MB; the limit is ${max} MB.`;
    $("run-error").hidden = false;
    updateGo();
    return;
  }
  state.chosen = f;
  checkUpload();
}

/** Every chosen file is validated by the server before it can be analysed; the validation copy is deleted at once. */
async function checkUpload() {
  const out = clear($("check-result")), file = state.chosen, token = ++state.checkToken;
  if (!file) return;
  state.check = null;
  updateGo();
  try {
    const fd = new FormData();
    fd.append("file", file);
    const r = await uploadForm("/api/validate_upload", fd, (a, b) => { if (token === state.checkToken) showUpload(a, b, "Checking"); });
    if (token !== state.checkToken) return;
    state.check = r;
    const level = r.ok ? (r.warnings.length ? "warn" : "") : "bad";
    out.append(h("div", { class: "verdict " + level },
      h("strong", r.ok ? "Recording checked: it can be analysed." : "This recording cannot be analysed."),
      r.reasons.length ? h("ul", { class: "plain" }, r.reasons.map((t) => h("li", t))) : null,
      r.warnings.length ? h("ul", { class: "plain" }, r.warnings.map((t) => h("li", t))) : null));
    if (r.format) out.append(h("h3", "Recording summary"), kvGrid([["Format", r.format], ["Duration", F.secs(r.duration_s)], ["Sampling rate", r.sfreq + " Hz"],
      ["Channels", `${r.n_channels_matched} of ${r.n_channels_required} required`, `${r.n_channels_found} channels in the file`],
      ["Recorded eye channel", (r.recorded_eog || []).join(", ") || "none", (r.recorded_eog || []).length ? null : "frontal channels will stand in"],
      ["File size", `${(file.size / 1e6).toFixed(1)} MB`]]));
  } catch (e) {
    if (token !== state.checkToken) return;
    const again = h("button", { type: "button", class: "secondary" }, "Check again");
    again.addEventListener("click", checkUpload);
    out.append(errorBox(e), h("div", { class: "actions" }, again));
  } finally {
    if (token === state.checkToken) { $("upload-state").hidden = true; updateGo(); }
  }
}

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
  $("clear-file").hidden = fromPath || !state.chosen;
  const haveInput = fromPath ? $("server-path").value.trim().length > 0 : !!(state.chosen && state.check && state.check.ok);
  $("go").disabled = !haveInput || !ok || !(state.health && state.health.checkpoint_loaded) || state.busy;
}

// ---------------------------------------------------------------- analyse: submission and live progress
// The panel is built once per run; each poll only updates the heading, the stage rows and the cancel state,
// so the Cancel button keeps its identity (and keyboard focus) while the run progresses.
const STAGE_ICON = { pending: "○", running: "◐", done: "●", failed: "✕", cancelled: "–" };

function setBusy(busy) {
  state.busy = busy;
  $("analyse-panel").classList.toggle("busy", busy);           // the input area is hidden while a run is active
  document.querySelectorAll("#sample-box button, #view-recording .analyse-this").forEach((b) => { b.disabled = busy || b.dataset.off === "1"; });
  updateGo();
}

function renderProgress(run) {
  drawSteps(F.workflowStep(run));
  const box = $("progress");
  box.hidden = false;
  if (box.dataset.run !== run.run_id) {
    clear(box);
    box.dataset.run = run.run_id;
    const cancel = h("button", { type: "button", class: "secondary", id: "cancel" }, "Cancel run");
    cancel.addEventListener("click", async () => {
      cancel.disabled = true;
      cancel.textContent = "Cancelling after the current step…";
      try { await api(`/api/runs/${run.run_id}/cancel`, { method: "POST" }); } catch (e) { box.append(errorBox(e)); }
    });
    box.append(h("h2", { id: "progress-title" }), h("p", { id: "progress-meta", class: "muted small" }),
      h("p", { id: "progress-now", role: "status" }), h("ol", { class: "stages", id: "progress-stages" }),
      h("div", { id: "progress-end" }), h("div", { class: "actions" }, cancel));
  }
  const rows = F.stageRows(run), active = F.isActive(run), current = rows.find((s) => s.status === "running");
  const titles = { queued: "Waiting for the analysis worker", running: "Analysing your recording", completed: "Analysis complete",
    failed: "The analysis did not finish", cancelled: "Analysis cancelled" };
  $("progress-title").textContent = titles[run.status] || run.status;
  const started = Date.parse(run.created_at), elapsed = active && started ? Math.max(0, (Date.now() - started) / 1000) : null;
  $("progress-meta").textContent = `Run ${run.run_id}` + (elapsed !== null ? ` · ${Math.round(elapsed)} s elapsed` : "")
    + ` · ${rows.filter((s) => s.status === "done").length} of ${rows.length} steps finished`;
  const now = current ? `Now: ${current.label}. ${current.detail || ""}` : "";
  if ($("progress-now").textContent !== now) $("progress-now").textContent = now;   // announced only when it changes
  clear($("progress-stages")).append(...rows.map((st) =>
    h("li", { class: "stage " + st.status, "aria-current": st.status === "running" ? "step" : null },
      h("span", { class: "stage-icon", "aria-hidden": "true" }, STAGE_ICON[st.status] || "○"),
      h("span", { class: "stage-name" }, st.label, st.detail ? h("small", { class: "muted block" }, st.detail) : null),
      h("span", { class: "stage-time" }, st.status === "running" ? "in progress" : st.status === "pending" ? "" : st.seconds != null ? F.secs(st.seconds) : st.status))));
  $("cancel").hidden = !active;
}

/** Retry and start-again buttons under a run that did not finish. */
function endActions(run) {
  const end = clear($("progress-end"));
  const why = (run.error || {}).detail;
  if (why) end.append(h("div", { class: "error", role: "alert" }, why));
  const again = state.lastSubmit ? h("button", { type: "button" }, "Try again") : null;
  if (again) again.addEventListener("click", () => { const fn = state.lastSubmit; $("progress").hidden = true; fn(); });
  const other = h("button", { type: "button", class: "secondary" }, "Choose another recording");
  other.addEventListener("click", () => { $("progress").hidden = true; resetFile(); drawSteps(0); });
  end.append(h("div", { class: "actions" }, again, other));
}

function remember(runId) {
  try { if (runId) sessionStorage.setItem("qeeg_run", runId); else sessionStorage.removeItem("qeeg_run"); } catch (_) { /* storage blocked */ }
}

/** Poll a run until it ends. A dropped connection is retried; the run itself continues on the server. */
function follow(runId) {
  setBusy(true);
  remember(runId);
  return new Promise((resolve) => {
    let misses = 0, stopped = false;
    const stop = () => { stopped = true; clearTimeout(state.poll); state.poll = null; setBusy(false); resolve(); };
    const tick = async () => {
      let run;
      try { run = await api(`/api/runs/${runId}`); misses = 0; } catch (e) {
        misses += 1;
        if (e.status !== 404 && misses < 30) {
          const n = $("progress-now");
          if (n) n.textContent = "Connection lost. The analysis continues on the server; reconnecting…";
          state.poll = setTimeout(tick, 2000);
          return;
        }
        $("run-error").textContent = e.message; $("run-error").hidden = false; $("progress").hidden = true; remember(null); stop(); return;
      }
      if (stopped) return;
      renderProgress(run);
      if (F.isActive(run)) { state.poll = setTimeout(tick, 1000); return; }
      remember(null);
      stop();
      if (run.status === "completed") { $("progress").hidden = true; location.hash = `#/result/${run.run_id}`; }
      else endActions(run);
    };
    tick();
  });
}

/** One submission at a time: shows the processing screen, then follows the run. start() returns the accepted run. */
async function submit(start) {
  if (state.busy) return;
  state.lastSubmit = () => submit(start);
  setBusy(true);
  $("run-error").hidden = true;
  $("progress").hidden = true;
  delete $("progress").dataset.run;
  try {
    const first = await start();
    if (location.hash !== "#/run") location.hash = "#/run";
    await follow(first.run_id);
  } catch (e) {
    $("run-error").textContent = e.message;
    $("run-error").hidden = false;
  } finally {
    if (!state.poll) { $("upload-state").hidden = true; setBusy(false); }
  }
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
  return uploadForm("/api/analyze", fd, (a, b) => showUpload(a, b, "Uploading"));
}

const analyseSample = (id) => submit(() => api(`/api/samples/${encodeURIComponent(id)}/analyze`, { method: "POST" }));

function startRun(ev) {
  ev.preventDefault();
  submit(submitRequest);
}

/** After a reload, pick up the run this tab started if it is still going; otherwise forget it. */
async function recoverRun() {
  let id = null;
  try { id = sessionStorage.getItem("qeeg_run"); } catch (_) { return; }
  if (!id || !/^[a-f0-9]{1,24}$/.test(id)) return;
  try {
    const run = await api(`/api/runs/${id}`);
    if (!F.isActive(run)) { remember(null); return; }
    location.hash = "#/run";
    follow(id);
  } catch (_) { remember(null); }
}

// ---------------------------------------------------------------- shared: tabs, report buttons
/** Tab strip + panel. items: [{id, label, render(panel)}]; arrow keys move between tabs. -> {element, select} */
function tabset(items, initial, onSelect) {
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
    if (onSelect) onSelect(id);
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
  return { element: h("div", bar, panel), select };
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

function findingsTable(rec) {
  const rows = rec.supporting_findings || [];
  if (!rows.length) return empty("The cluster record lists no EEG expectations.");
  return table([
    { label: "Feature", get: (f) => f.feature }, { label: "Where", get: (f) => f.region_or_pair }, { label: "Band", get: (f) => f.band },
    { label: "Expected", get: (f) => f.expected_direction === "within_norm" ? "within norm" : f.expected_direction },
    { label: "Basis", get: (f) => f.basis }, { label: "This recording", get: (f) => F.num(f.value), cls: "num" },
    { label: "Reference mean ± sd (n)", get: (f) => f.reference_mean != null ? `${F.num(f.reference_mean)} ± ${F.num(f.reference_sd)} (${f.reference_n})` : null, cls: "num" },
    { label: "z", get: (f) => f.z != null ? (f.z >= 0 ? "+" : "") + f.z.toFixed(2) : null, cls: "num" },
    { label: "Holds", get: (f) => f.direction_match == null ? null : f.direction_match ? "yes" : "no" },
  ], rows, { label: "features listed in the cluster record" });
}

async function showReport(runId, box) {
  clear(box).append(loading("Loading the report…"));
  try {
    const r = await fetch(`/api/runs/${runId}/report`, { headers: headers() });
    if (!r.ok) throw new ApiError(r.status, "The report is not available for this run.");
    const html = await r.text();
    const frame = h("iframe", { sandbox: "allow-same-origin", title: "Report " + runId, class: "report-frame" });   // no allow-scripts: nothing in it can run
    const url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
    const direct = !(state.config && state.config.auth_required);       // a frame cannot send the API key header
    if (direct) frame.setAttribute("src", `/api/runs/${runId}/report`);   // served with the report's own policy, so it is styled
    else frame.srcdoc = html;                              // key-protected: unstyled preview; the download and PDF are complete
    const open = direct ? h("a", { href: `/api/runs/${runId}/report`, target: "_blank", rel: "noopener", class: "button secondary" }, "Open in a new tab") : null;
    const dl = h("a", { href: url, download: `qeeg_report_${runId}.html`, class: "button secondary" }, "Download HTML");
    clear(box).append(h("div", { class: "actions" }, pdfButton(runId), dl, open), frame);
  } catch (e) {
    clear(box).append(errorBox(e));
  }
}

function recordingLink(subject) {
  return subject && state.recordingIds.has(subject) ? h("a", { href: `#/recording/${subject}` }, "Open this recording in the Signal Explorer") : null;
}

// ---------------------------------------------------------------- EEG signal viewer (recordings and run excerpts)
const FRONTAL = ["Fp1", "Fp2", "F3", "F4", "Fz", "F7", "F8"];

/** opts: {id, channels, hasProcessed, load(URLSearchParams) -> signal}. Raw and processed traces with channel,
 *  window and amplitude controls. */
function signalViewer(opts) {
  const st = { kind: "raw", t0: 0, dur: 10, gain: 200, total: null, channels: opts.channels.slice(0, 8) };
  const chart = h("div", { class: "signal-box" }), note = h("p", { class: "muted small", role: "status" });
  const kind = h("select", { id: "sv-kind" }, [h("option", { value: "raw" }, "Raw as recorded"), opts.hasProcessed ? h("option", { value: "processed" }, "After preprocessing") : null]);
  const dur = h("select", { id: "sv-dur" }, [5, 10, 20, 30].map((x) => h("option", { value: x }, `${x} s`)));
  dur.value = "10";
  const gain = h("select", { id: "sv-gain" }, [25, 50, 100, 200, 500].map((x) => h("option", { value: x }, `±${x} µV`)));
  gain.value = "200";
  const t0 = h("input", { id: "sv-t0", type: "number", min: "0", step: "5", value: "0" });
  const prev = h("button", { type: "button", class: "secondary" }, "◀ Earlier"), next = h("button", { type: "button", class: "secondary" }, "Later ▶");
  const boxes = opts.channels.map((c) => h("input", { type: "checkbox", value: c, checked: st.channels.includes(c) }));
  const chans = h("div", { class: "chanlist", role: "group", "aria-label": "channels" }, opts.channels.map((c, i) => h("label", { class: "inline" }, boxes[i], c)));
  let token = 0;
  async function load() {
    const my = ++token;
    if (!st.channels.length) { clear(chart).append(empty("Select at least one channel.")); return; }
    if (!chart.firstChild) chart.append(loading("Loading signal…"));
    try {
      const sig = await opts.load(new URLSearchParams({ kind: st.kind, channels: st.channels.join(","), t0: String(st.t0), dur: String(st.dur) }));
      if (my !== token) return;
      st.total = sig.total_s;
      note.textContent = `${sig.note}. Showing ${sig.t0.toFixed(0)}–${(sig.t0 + sig.dur_s).toFixed(0)} s of ${sig.total_s.toFixed(0)} s.`;
      clear(chart).append(signalChart(sig, { gain: st.gain, title: `${st.kind} EEG, ${opts.id}`, caption: sig.kind === "raw" ? "" : "Dashed lines mark the start of each kept epoch." }));
    } catch (e) { if (my === token) clear(chart).append(errorBox(e)); }
  }
  const setStart = (v) => { st.t0 = F.clampWindow(v, st.dur, st.total); t0.value = String(Math.round(st.t0)); load(); };
  boxes.forEach((cb) => cb.addEventListener("change", () => { st.channels = boxes.filter((b) => b.checked).map((b) => b.value); load(); }));
  kind.addEventListener("change", () => {                       // cleaned signal is much smaller than raw: rescale with it
    st.kind = kind.value; st.t0 = 0; t0.value = "0"; st.gain = st.kind === "processed" ? 50 : 200; gain.value = String(st.gain); load();
  });
  dur.addEventListener("change", () => { st.dur = Number(dur.value); setStart(st.t0); });
  gain.addEventListener("change", () => { st.gain = Number(gain.value); load(); });
  t0.addEventListener("change", () => setStart(Number(t0.value) || 0));
  prev.addEventListener("click", () => setStart(st.t0 - st.dur));
  next.addEventListener("click", () => setStart(st.t0 + st.dur));
  const quick = (label, list) => {
    const b = h("button", { type: "button", class: "secondary small-button" }, label);
    b.addEventListener("click", () => { boxes.forEach((x) => { x.checked = list.includes(x.value); }); st.channels = opts.channels.filter((c) => list.includes(c)); load(); });
    return b;
  };
  load();
  return h("div",
    h("div", { class: "viewer-controls" }, h("label", { for: "sv-kind" }, "Signal", kind), h("label", { for: "sv-dur" }, "Window", dur),
      h("label", { for: "sv-gain" }, "Amplitude", gain), h("label", { for: "sv-t0" }, "Start (s)", t0), prev, next),
    chart, note,
    h("details", { class: "explain" }, h("summary", "Choose channels"), h("div",
      h("div", { class: "actions" }, quick("First 8", opts.channels.slice(0, 8)), quick("Frontal", FRONTAL), quick("All", opts.channels)), chans)));
}

/** Seven different questions that are never folded into one confidence number. */
function reliabilityTable(run, val) {
  const p = run.prediction || {}, qc = p.qc || {}, cal = (val && val.calibration) || {}, c = (val && val.clusters) || {};
  const chosen = (c.solutions || []).find((x) => x.k === c.chosen_k);
  const total = qc.epochs_total, dropped = qc.epochs_dropped;
  const interp = Array.isArray(qc.channels_interpolated) ? qc.channels_interpolated : Object.keys(qc.channels_interpolated || {});
  const rows = [
    ["Signal quality", "Observed", qc.status === "ok" ? "Passed automatic checks" : String(qc.status || "unknown"),
      `${dropped ?? "—"} of ${total ?? "—"} epochs rejected; ${interp.length} channel(s) interpolated; ${(qc.ica_removed || []).length} artefact component(s) removed. Passing automatic checks does not prove the signal is free of artefact.`],
    ["Model score", "Model output", F.pct(p.model_confidence), "The network's own score for its output among the available classes. It is not the chance that anything is true about the person."],
    ["Calibration", "Validation", cal.ece_raw != null ? `ECE ${F.num(cal.ece_raw)} (${F.num(cal.ece_calibrated)} after scaling), n = ${cal.n}` : "Not available",
      "Measured against cluster labels on a small held-out set, so the score must not be read as a reliable measure of certainty."],
    ["Cluster assignment", "Model output", words(p.predicted_subtype || "—"), "Which exploratory cluster the model chose. The clusters were defined from this study's own EEG features."],
    ["Cluster stability", "Validation", val && val.structure_validated === false ? "Did not pass" : val && val.structure_validated ? "Passed the study's checks" : "Not available",
      chosen ? `For k = ${c.chosen_k}: split-half r ${F.num(chosen.split_half_r, 2)}, p against the null ${F.num(chosen.p_null)}. Rule: ${c.criteria}.` : "No stability result is available."],
    ["Independent validation", "Validation", "None", "No external data set, clinician labels or outcome measure has been used."],
    ["Clinical validity", "Clinical interpretation", "Not established", "Judging what a finding means for a person remains with a qualified professional, using the full clinical picture."],
  ];
  return table([{ label: "Question", get: (r) => r[0] }, { label: "Kind", get: (r) => kindTag(r[1]) }, { label: "Status", get: (r) => h("strong", r[2]) },
    { label: "What it means and does not mean", get: (r) => r[3] }], rows, { label: "reliability, seven separate questions", cls: "reliability" });
}

function performanceCharts(val) {
  const tested = (val.models || []).filter((m) => m.test_macro_f1 != null);
  const out = h("div", { class: "cols" });
  if (tested.length) out.append(h("div", h("h4", "Held-out macro-F1 with 95 % interval"),
    barChart(tested.map((m) => ({ label: m.model, value: m.test_macro_f1, lo: m.test_ci ? m.test_ci[0] : undefined, hi: m.test_ci ? m.test_ci[1] : undefined, highlight: m.kind === "fusion" })),
      { max: 1, ref: val.chance, refLabel: "chance", title: "held-out macro-F1 with 95 % bootstrap interval", labelWidth: 150, caption: `Whiskers: 95 % bootstrap interval over ${val.n_test} participants. The highlighted bar is the deep fusion model.` })));
  const bins = val.calibration && val.calibration.reliability;
  if (bins) out.append(h("div", h("h4", "Calibration on held-out participants"), reliabilityChart(bins, { title: "calibration: stated score against observed agreement" })));
  return out;
}

const KIND_CLASS = { Observed: "observed", "Model output": "model", Validation: "validation", "Clinical interpretation": "clinical" };
function kindTag(kind) {
  return h("span", { class: "kind " + KIND_CLASS[kind] }, kind);
}
function section(title, kind) {
  return h("div", { class: "section-head" }, h("h2", title), kindTag(kind));
}

/** Absolute band power from the cleaned mean spectrum (trapezoid over each band), µV². */
function absoluteBandPower(psd, bands) {
  return bands.map(({ name, lo, hi }) => {
    let sum = 0;
    for (let i = 1; i < psd.freqs_hz.length; i++) {
      const a = psd.freqs_hz[i - 1], b = psd.freqs_hz[i];
      if (a >= lo && b <= hi) sum += (b - a) * (psd.psd_uv2_hz[i] + psd.psd_uv2_hz[i - 1]) / 2;
    }
    return { name, lo, hi, power: sum };
  });
}

// ---------------------------------------------------------------- view: result
const MODEL_EXPLAINED = "The model has three branches that are combined: a convolutional network (CNN) reads the short EEG segments, "
  + "a graph network (GCN) reads connectivity between cortical regions, and a Transformer relates the segments to each other. "
  + "Its probabilities are the network's own scores for the available classes.";

function explain(summary, ...body) {
  return h("details", { class: "explain" }, h("summary", summary), h("div", ...body.map((t) => (typeof t === "string" ? h("p", t) : t))));
}

const measureValue = (v, unit) => (v === null || v === undefined ? "—" : unit === "share" ? F.pct(v) : unit === "Hz" ? `${v.toFixed(2)} Hz` : v.toFixed(3));

function considerationList(items) {
  return h("ul", { class: "considerations" }, items.map((c) => h("li", h("strong", c.topic + ". "), c.text,
    h("span", { class: "muted small block" }, "Listed because: " + c.trigger))));
}

function measureBlock(m, finding, open) {
  const lobes = (m.lobes || []).length ? table([{ label: "Cortical lobe", get: (x) => x.lobe }, { label: "Regions", get: (x) => x.n_regions, cls: "num" },
    { label: "This recording", get: (x) => measureValue(x.value, m.unit), cls: "num" },
    { label: "Comparison median", get: (x) => measureValue(x.median, m.unit), cls: "num" },
    { label: "Percentile", get: (x) => (x.percentile === null ? null : x.percentile.toFixed(0)), cls: "num" }], m.lobes, { label: `${m.title} by lobe` }) : null;
  const d = h("details", { class: "finding", open: open || null },
    h("summary", h("span", { class: "finding-title" }, m.title),
      h("span", { class: "finding-pos" }, m.reference ? `percentile ${m.reference.percentile.toFixed(0)}` : "no comparison")),
    h("div", { class: "inner" }, h("p", finding.statement),
      h("dl", { class: "explain-list" }, [["Where", finding.where], ["Supporting feature", `${m.title.toLowerCase()}, mean over cortical regions${m.band_hz ? `, ${m.band_hz[0]}–${m.band_hz[1]} Hz` : ""}`],
        ["Why it is reported", finding.why], ["Limitations", finding.limitations]].filter(([, v]) => v).map(([k, v]) => h("div", h("dt", k), h("dd", v)))),
      h("div", { class: "cols" }, h("div", h("h4", "Where it sits among the comparison participants"), distributionChart(m)),
        h("div", h("h4", "What this measure is"), h("p", { class: "small" }, m.explanation),
          m.band_hz ? h("p", { class: "small muted" }, `Frequency band: ${m.band_hz[0]}–${m.band_hz[1]} Hz.`) : null)),
      lobes ? h("div", h("h4", "Supporting evidence by cortical lobe"), lobes) : null));
  return d;
}

function deviationsBlock(dev, zText) {
  return h("div", h("p", dev.note), table([{ label: "Cortical region", get: (d) => d.region }, { label: "Feature", get: (d) => d.title },
    { label: "This recording", get: (d) => d.value.toPrecision(4), cls: "num" },
    { label: "Comparison mean ± sd", get: (d) => `${d.reference_mean.toPrecision(4)} ± ${d.reference_sd.toPrecision(3)}`, cls: "num" },
    { label: "z", get: (d) => (d.z >= 0 ? "+" : "") + d.z.toFixed(2), cls: "num" },
    { label: "Percentile", get: (d) => d.percentile.toFixed(0), cls: "num" }], dev.top, { label: "largest differences" }),
  explain("What is a z-score here?", zText));
}

function statusStrip(items) {
  return h("dl", { class: "status-strip" }, items.map((x) => h("div", { class: "status-item " + x.level },
    h("dt", x.name), h("dd", h("strong", x.state), x.detail ? h("span", { class: "muted small block" }, x.detail) : null))));
}

async function viewResult(arg, tab) {
  const root = clear($("view-result"));
  if (!arg) { root.append(card("Result", empty("Choose a run on the Results screen."))); return; }
  root.append(loading());
  let run;
  try { run = await api(`/api/runs/${arg}`); } catch (e) { clear(root).append(card("Result", errorBox(e))); return; }
  let ev = null, evError = null;
  if (run.status === "completed") {
    try { ev = await api(`/api/runs/${arg}/evidence`); } catch (e) { evError = e.message; }
  }
  clear(root);
  const p = run.prediction || {}, rec = run.recommendation || {}, qc = p.qc || {};
  root.append(h("p", { class: "crumbs" }, h("a", { href: "#/history" }, "Results")),
    h("h1", { tabindex: "-1", class: "view-title" }, `Analysis of ${p.subject_id || run.subject_id || "recording"}`),
    h("p", { class: "muted small" }, "Run ", h("code", run.run_id), ` · ${F.utc(run.created_at)}`));
  const shown = new Set(F.appBanners(state.health, state.config).map((x) => x.text));   // already in the page notice
  const b = bannerList(F.runBanners(run, state.config).filter((x) => !shown.has(x.text)));
  if (b) root.append(b);
  if (run.status !== "completed") {
    root.append(card("No result", kvGrid([["Status", run.status], ["Error", (run.error || {}).detail], ["Started", F.utc(run.created_at)]])));
    return;
  }
  const obs = ev && ev.observations, val = ev && ev.validation;
  const derived = !!(state.config && state.config.subtype_structure && state.config.subtype_structure.derived);
  const title = F.biotypeTitle(rec.biotype_label, rec.subtype_name, p.predicted_subtype);
  const outputName = derived ? F.clusterWords(rec.biotype_label || p.predicted_subtype) : title;
  const science = F.researchStatus(state.health, [run], val)[2];
  root.append(statusStrip([
    { name: "This analysis", state: "Completed", level: "ok", detail: "Every processing step finished." },
    { name: "Model output", state: "Produced, exploratory", level: "idle", detail: "An output is not a verified finding." },
    { name: "Scientific validation", state: science.state, level: science.level, detail: "See the Reliability & model tab." }]));

  const missing = () => empty(evError || (ev && ev.unavailable_reason) || "Observations could not be computed for this run.");
  const findingById = obs ? Object.fromEntries(obs.findings.map((f) => [f.id, f])) : {};
  let tabs;
  const go = (id) => () => tabs.select(id, true);
  const linkTo = (id, label) => { const x = h("button", { type: "button", class: "linklike" }, label); x.addEventListener("click", go(id)); return x; };

  const summary = (panel) => {
    const first = obs && (findingById[obs.key_findings[0]] || null);
    panel.append(h("div", { class: "primary-finding" }, kindTag("Observed"),
      h("p", { class: "primary-text" }, first ? first.statement : obs ? obs.headline : "Observations could not be computed for this run."),
      h("p", { class: "muted small" }, "Recording ", h("strong", p.subject_id || "—"), ` · analysed ${F.utc(run.created_at)}. This is the measure furthest from the middle of the comparison group, not a finding of illness.`)));
    panel.append(h("h2", "What was analysed"), h("p", `A ${qc.duration_s != null ? F.secs(qc.duration_s) : ""} resting EEG recording `
      + `(${(p.channels || []).length || "—"} channels, ${qc.sfreq_in ?? "—"} Hz, analysed at ${qc.sfreq_out ?? "—"} Hz). `
      + `${p.n_epochs ?? "—"} clean 2-second segments were used; ${qc.epochs_dropped ?? "—"} of ${qc.epochs_total ?? "—"} were rejected as artefact.`));
    panel.append(section("What was measured", "Observed"));
    if (obs) {
      panel.append(h("p", obs.headline));
      const keys = obs.key_findings.map((id) => findingById[id]).filter(Boolean);
      if (keys.length) panel.append(h("ul", { class: "keyfindings" }, keys.map((f) => h("li", f.statement))));
      if (obs.reference) panel.append(h("p", { class: "muted small" }, "Compared with " + obs.reference.description + " A difference is not an abnormality."));
      panel.append(h("p", linkTo("findings", "See the supporting evidence")));
    } else panel.append(missing());
    panel.append(section("Model output (exploratory)", "Model output"), h("div", { class: "result-head" }, h("div", { class: "assign" }, outputName),
      h("div", { class: "muted" }, `Classifier probability ${F.pct(p.model_confidence)}. This is not clinical certainty.`
        + (derived ? " The cluster has no clinical label and is not a psychiatric subtype." : ""))));
    panel.append(section("How reliable is this?", "Validation"), val && val.available
      ? h("div", { class: "verdict warn" }, h("strong", val.summary), h("ul", { class: "plain" }, val.statements.slice(0, 3).map((t) => h("li", t))),
        linkTo("model", "Validation detail"))
      : empty("Validation results are not available. Treat the model output as unvalidated."));
    if (obs) {
      panel.append(section("Before interpreting", "Clinical interpretation"), considerationList(obs.considerations.slice(0, 2)),
        h("p", linkTo("review", `All ${obs.considerations.length} review considerations`)));
    }
    panel.append(h("p", { class: "diagnosis" }, h("strong", "Clinical diagnosis: not provided. "),
      "The application does not diagnose and does not recommend or select a treatment."),
    h("div", { class: "actions" }, h("a", { href: `#/reports/${run.run_id}`, class: "button" }, "View full report"), pdfButton(run.run_id)));
  };

  const signalTab = (panel) => {
    panel.append(section("The signal behind this result", "Observed"));
    const box = h("div", loading("Looking for the signal…"));
    panel.append(box);
    const chans = p.channels || [];
    const runLoad = (q) => api(`/api/runs/${run.run_id}/signal?${q}`);
    runLoad(new URLSearchParams({ kind: "raw", channels: chans.slice(0, 1).join(","), dur: "1" })).then(() => {
      clear(box).append(signalViewer({ id: p.subject_id, channels: chans, hasProcessed: true, load: runLoad }));
    }).catch((e) => {
      if (e.status === 404 && state.recordingIds.has(p.subject_id)) {
        clear(box).append(signalViewer({ id: p.subject_id, channels: chans, hasProcessed: true,
          load: (q) => api(`/api/recordings/${encodeURIComponent(p.subject_id)}/signal?${q}`) }));
      } else clear(box).append(e.status === 404 ? empty("No signal was kept for this run. The uploaded file is deleted after analysis; runs made now keep a short excerpt.") : errorBox(e));
    });
  };

  const findings = (panel) => {
    if (!obs) { panel.append(missing()); return; }
    panel.append(h("p", obs.headline), h("p", { class: "muted small" }, "Each measure is the mean over the cortical regions. "
      + (obs.reference ? "Comparison group: " + obs.reference.description : "No comparison group is available.")));
    const ordered = [...obs.measures].sort((a, c) => (obs.key_findings.includes(c.id) ? 1 : 0) - (obs.key_findings.includes(a.id) ? 1 : 0));
    panel.append(...ordered.map((m, i) => measureBlock(m, findingById[m.id], i === 0)));
    if (obs.deviations) panel.append(h("h2", "Largest single-feature differences"), deviationsBlock(obs.deviations, obs.z_explanation));
  };

  const spectral = (panel) => {
    const bands = (obs ? obs.measures : []).filter((m) => m.band_hz).map((m) => ({ name: m.id.replace("rel_", ""), lo: m.band_hz[0], hi: m.band_hz[1] }));
    if (qc.psd_before && qc.psd_after) {
      panel.append(section("Power spectrum before and after cleaning", "Observed"),
        spectrumChart([{ label: "before cleaning", freqs: qc.psd_before.freqs_hz, values: qc.psd_before.psd_uv2_hz },
          { label: "after cleaning", freqs: qc.psd_after.freqs_hz, values: qc.psd_after.psd_uv2_hz }], { xmax: 50, bands, title: "mean channel power spectrum before and after cleaning" }),
        h("p", { class: "muted small" }, "Mean over channels. The difference shows what bad-channel handling, artefact removal and epoch rejection changed."));
    } else panel.append(empty("No spectrum was stored for this run."));
    if (bands.length && qc.psd_after) {
      panel.append(h("h2", "Absolute band power after cleaning"), table([{ label: "Band", get: (x) => x.name }, { label: "Range (Hz)", get: (x) => `${x.lo}–${x.hi}` },
        { label: "Power (µV²)", get: (x) => x.power.toPrecision(3), cls: "num" }], absoluteBandPower(qc.psd_after, bands), { label: "absolute band power" }),
      h("p", { class: "muted small" }, "Integrated from the mean spectrum over the scalp channels. It depends on amplitude, reference and electrode contact, so it is not compared between people here."));
    }
    const lobes = p.band_power_by_region || {};
    if (Object.keys(lobes).length) {
      const bands = Object.keys(Object.values(lobes)[0] || {});
      panel.append(h("h2", "Relative band power by cortical lobe"), table([{ label: "Lobe", get: ([k]) => k },
        ...bands.map((x) => ({ label: x, get: ([, v]) => F.pct(v[x]), cls: "num" }))], Object.entries(lobes), { label: "relative band power by lobe" }));
    }
    const bandMeasures = obs ? obs.measures.filter((m) => m.id.startsWith("rel_") || m.id === "peak_freq_alpha") : [];
    if (bandMeasures.length) {
      panel.append(h("h2", "This recording against the comparison participants"), h("div", { class: "cols" },
        bandMeasures.map((m) => h("div", h("h4", m.title), distributionChart(m)))), explain("What is relative band power?", bandMeasures[0].explanation));
    }
  };

  const connectivity = (panel) => {
    const lobeM = obs && obs.connectivity;
    if (lobeM) {
      panel.append(h("h2", "Connectivity between cortical lobes"), matrixChart(lobeM.groups, lobeM.matrix, { title: "connectivity between lobes",
        legend: "mean wPLI, alpha band", caption: "L left, R right. Each cell is the mean over all region pairs of the two groups. A group with a single region has no within-group value (n/a). The colour scale spans only the observed range, so check the numbers: the differences can be small." }));
    }
    if (Array.isArray(p.connectivity_mean) && Array.isArray(p.connectivity_nodes)) {
      const full = h("div");
      const box = h("details", { class: "more" }, h("summary", `Full ${p.connectivity_nodes.length} × ${p.connectivity_nodes.length} region matrix`), h("div", { class: "inner" }, full));
      box.addEventListener("toggle", () => {                           // drawn only when asked for (4,624 cells)
        if (box.open && !full.firstChild) full.append(matrixChart(p.connectivity_nodes, p.connectivity_mean.map((r, i) => r.map((v, j) => (i === j ? null : v))),
          { title: "region by region connectivity", legend: "wPLI", caption: "lh left hemisphere, rh right hemisphere. Hover a cell for the pair and value; scroll to see every label." }));
      });
      panel.append(box);
    } else if (!lobeM) panel.append(empty("No connectivity matrix was stored for this run."));
    const conn = obs ? obs.measures.filter((m) => m.id.startsWith("conn_")) : [];
    if (conn.length) panel.append(h("h2", "Mean connectivity strength against the comparison participants"),
      h("div", { class: "cols" }, conn.map((m) => h("div", h("h4", m.title), distributionChart(m)))), explain("What is the weighted phase-lag index?", conn[0].explanation));
  };

  const features = (panel) => {
    if (obs) panel.append(h("p", `${obs.n_features.toLocaleString("en-US")} per-region features across ${obs.n_regions} cortical regions were extracted `
      + "(spectral, connectivity strength and nonlinear measures), together with channel-pair and regional summaries."));
    const c = cortexCard(p);
    panel.append(h("h2", "Spatial distribution"), c || empty("No cortical-region features were stored for this run."));
    if (obs && obs.deviations) panel.append(h("h2", "Largest single-feature differences"), deviationsBlock(obs.deviations, obs.z_explanation));
  };

  const model = (panel) => {
    const pv = run.provenance || {};
    panel.append(h("h2", "How much weight can this carry?"), h("p", { class: "muted" }, "Seven separate questions. They are deliberately not combined into one confidence figure."),
      reliabilityTable(run, val));
    panel.append(section("Model output", "Model output"), h("p", outputName + `, classifier probability ${F.pct(p.model_confidence)}.`),
      probabilityChart(F.sortedProbabilities(p.class_probabilities), p.predicted_subtype, labelOf),
      kvGrid([["Checkpoint", p.checkpoint_id, pv.checkpoint_sha256 ? "SHA-256 " + F.shortHash(pv.checkpoint_sha256, 16) : null],
        ["Training labels", pv.label_provenance || (val && val.label_provenance)], ["Segments combined", p.n_epochs, p.aggregation],
        ["Temperature scaling", p.temperature ? p.temperature.toFixed(2) : null]]),
      explain("What do the CNN, GCN and Transformer do?", MODEL_EXPLAINED));
    panel.append(section("Validation evidence", "Validation"));
    if (val && val.available) {
      panel.append(performanceCharts(val));
      panel.append(h("div", { class: "verdict warn" }, h("strong", val.summary), h("ul", { class: "plain" }, val.statements.map((t) => h("li", t)))));
      if (val.calibration && val.calibration.ece_raw != null) panel.append(h("p", `Calibration on ${val.calibration.n} held-out participants: expected calibration error `
        + `${F.num(val.calibration.ece_raw)} before and ${F.num(val.calibration.ece_calibrated)} after temperature scaling. Do not read the probability as a precise likelihood.`),
      explain("What is calibration error?", "It is the average gap between the probability a model states and how often it is right. 0 would mean a stated 80 % is right 80 % of the time. With few held-out participants this estimate is itself uncertain."));
      panel.append(table([{ label: "Model", get: (m) => m.model }, { label: "Kind", get: (m) => m.kind },
        { label: "Cross-validation macro-F1", get: (m) => F.num(m.cv_macro_f1), cls: "num" },
        { label: "Held-out macro-F1", get: (m) => (m.test_macro_f1 == null ? "not tested" : F.num(m.test_macro_f1)), cls: "num" }], val.models, { label: "model comparison" }),
      h("p", h("a", { href: "#/advanced/validation" }, "Cluster validation"), " · ", h("a", { href: "#/advanced/evaluation" }, "Full model evaluation")));
    } else panel.append(empty("Validation results are not available for the served model."));
  };

  const review = (panel) => {
    panel.append(h("h2", "Clinical review considerations"), h("p", { class: "muted" }, "Points for a qualified reviewer to check. They are not diagnoses, and no treatment is recommended or selected."),
      obs ? considerationList(obs.considerations) : missing());
    panel.append(h("h2", "Interpretation record"));
    if (rec.interpretation) panel.append(h("p", words(rec.interpretation)));
    if (rec.rationale) panel.append(h("h3", "Why the record lists this output"), h("p", words(rec.rationale)), h("p", { class: "muted small" }, "Rationale source: " + rec.rationale_source));
    panel.append(h("h3", "Features listed in the cluster record"), h("p", { class: "muted small" },
      `${(rec.findings_summary || {}).n_direction_match ?? "—"} of ${(rec.findings_summary || {}).n_evaluated ?? "—"} listed expectations hold. For data-derived clusters these features were chosen because they separate the clusters, so agreement is expected and is not independent evidence.`),
    findingsTable(rec));
    if ((run.clinical || []).length) panel.append(h("h3", "Rating scales entered by the clinician"), kvGrid(run.clinical.map((sc) => [sc.title, `${sc.value} / ${sc.max}`])),
      h("p", { class: "muted small" }, "Raw totals as entered. They are not model inputs and no severity band is assigned."));
  };

  const record = (panel) => {
    const pv = run.provenance || {}, t = run.timing_s || {};
    const interp = Array.isArray(qc.channels_interpolated) ? qc.channels_interpolated : Object.keys(qc.channels_interpolated || {});
    panel.append(h("h2", "Recording"), kvGrid([["Recording identifier", p.subject_id], ["Data", p.synthetic ? "SYNTHETIC (generated test data)" : "EEG recording"],
      ["Duration", qc.duration_s != null ? qc.duration_s + " s" : null], ["Channels analysed", (p.channels || []).length || null, p.montage],
      ["Sampling rate, recorded → analysed", `${qc.sfreq_in ?? "—"} → ${qc.sfreq_out ?? "—"} Hz`], ["Quality control", qc.status],
      ["Epochs kept / rejected / total", `${qc.epochs_kept ?? "—"} / ${qc.epochs_dropped ?? "—"} / ${qc.epochs_total ?? "—"}`, "clean epochs beyond the configured limit are not used"],
      ["Channels interpolated", interp.join(", ") || "none"], ["ICA components removed", `${(qc.ica_removed || []).length} of ${qc.ica_n_components ?? "—"}`]]));
    const link = recordingLink(p.subject_id);
    if (link) panel.append(h("p", link, " (raw and preprocessed traces)"));
    if (ev) panel.append(h("h2", "Processing configuration"), kvGrid(ev.processing.map(([k, v]) => [k, v])));
    panel.append(h("h2", "Provenance"), kvGrid([["Started / finished", `${F.utc(run.created_at)} → ${F.utc(run.finished_at)}`], ["Operator", run.operator],
      ["Input SHA-256", (run.input || {}).sha256, run.source === "upload" ? "uploaded file " + ((run.input || {}).kept === false ? "deleted after the run" : "kept (api.keep_uploads)") : "file read on the server; not copied"],
      ["Checkpoint SHA-256", F.shortHash(pv.checkpoint_sha256, 16)],
      ["Config / preprocessing / features", `${F.shortHash(pv.config_hash)} / ${F.shortHash(pv.preprocess_hash)} / ${F.shortHash(pv.features_hash)}`],
      ["Knowledge base", `${pv.knowledge_base_status || "—"} · ${F.shortHash(pv.knowledge_base_hash)}`],
      ["Time", `total ${F.secs(t.total)} (analysis ${F.secs(t.predict)}, record ${F.secs(t.recommend)}, report ${F.secs(t.report)})`]]));
  };

  tabs = tabset([{ id: "summary", label: "Summary", render: summary }, { id: "signal", label: "EEG signal", render: signalTab },
    { id: "findings", label: "Findings & evidence", render: findings },
    { id: "spectral", label: "Spectral", render: spectral }, { id: "connectivity", label: "Connectivity", render: connectivity },
    { id: "features", label: "Features", render: features }, { id: "model", label: "Reliability & model", render: model },
    { id: "review", label: "Review & interpretation", render: review }, { id: "record", label: "Record", render: record }],
  tab, (id) => history.replaceState(null, "", `#/result/${run.run_id}${id === "summary" ? "" : "/" + id}`));
  root.append(tabs.element);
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

// ---------------------------------------------------------------- study panels
function discoveryPanel(o, panel) {
  const d = o.discovery, inv = o.inventory;
  if (!d) { panel.append(empty("No subtype discovery was run for this model.")); return; }
  const ok = d.structure_validated;
  panel.append(h("p", { class: ok ? "" : "verdict warn", role: ok ? null : "status" }, ok ? `The cluster structure passed the validity checks (k = ${d.chosen_k}).`
    : `k = ${d.chosen_k} is used only so the pipeline can run; no number of clusters passed the checks. Read every cluster as unconfirmed.`),
  table([{ label: "k", get: (r) => r.k, cls: "num" }, { label: "Silhouette", get: (r) => F.num(r.silhouette), cls: "num" },
    { label: "Null mean", get: (r) => F.num(r.silhouette_null_mean), cls: "num" }, { label: "p vs null", get: (r) => F.num(r.p_null), cls: "num" },
    { label: "Split-half r", get: (r) => F.num(r.split_half_r, 2), cls: "num" }], d.solutions || [], { label: "cluster validity by k" }),
  h("p", { class: "muted small" }, words(d.caveat)),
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
      { max: 1, ref: (o.chance || {}).macro_f1_guessing, refLabel: "chance", title: "cross-validated macro-F1 (mean ± sd over folds)",
        caption: "Bars: cross-validation on the development participants (mean ± sd over folds). Held-out results are in the table." }),
    table([{ label: "Model", get: (m) => m.model }, { label: "CV macro-F1", get: (m) => F.num(m.cv_macro_f1), cls: "num" },
      { label: "Held-out macro-F1", get: (m) => (m.test_macro_f1 === null || m.test_macro_f1 === undefined ? null : F.num(m.test_macro_f1)), cls: "num" }], rows, { label: "model comparison" }),
    h("p", { class: "muted small" }, `Fusion model on the held-out participants: ${F.num(pe.macro_f1)} ${F.ci(pe.ci_low, pe.ci_high)} (n = ${pe.n}). Labels come from the same EEG features, so a score measures re-learning of the clustering, not clinical truth.`));
}

// ---------------------------------------------------------------- overview
async function viewOverview() {
  renderSampleBox();
  const root = $("home-info");
  clear(root).append(loading("Loading the study overview…"));
  let o, v = null, runs = [];
  try {
    [o, v, runs] = await Promise.all([api("/api/overview"), api("/api/validation").catch(() => null),
      api("/api/runs?limit=20").then((r) => r.runs).catch(() => [])]);
  } catch (e) { clear(root).append(errorBox(e)); return; }
  const columns = h("div", { class: "overview-grid" });
  clear(root).append(studyTiles(o, runs), columns);
  if (o.available) {
    const f = o.features || {}, dur = (o.inventory || {}).duration_s;
    const rows = [["Study data", o.synthetic ? `${o.dataset} (SYNTHETIC recordings)` : `${String(o.dataset).toUpperCase()} resting-state EEG`],
      ["Recordings in the study", `${f.n_ok ?? o.n_subjects}${o.n_test ? ` (${o.n_test} held out for testing)` : ""}`],
      ["Recording", `${o.n_channels} channels, analysed at ${o.sfreq_hz ?? "—"} Hz${dur ? `, median ${(dur.median / 60).toFixed(0)} minutes` : ""}`],
      ["Diagnostic labels", o.label_provenance === "cluster_derived" ? "None. Groups were derived from the EEG itself." : o.label_provenance]];
    columns.append(h("section", { "aria-labelledby": "ov-data" }, h("h2", { id: "ov-data" }, "What the model learned from"),
      h("dl", { class: "facts-list" }, rows.map(([k, val]) => h("div", h("dt", k), h("dd", val ?? "—"))))));
  } else columns.append(h("section", h("h2", "Study data"), empty(o.reason)));
  columns.append(h("section", { "aria-labelledby": "ov-status" }, h("h2", { id: "ov-status" }, "Research status"),
    statusStrip(F.researchStatus(state.health, runs, v)), h("p", h("a", { href: "#/advanced/validation" }, "View the validation evidence"))));
}

/** Headline counts for the home screen, all taken from the server's overview and run list. */
function studyTiles(o, runs) {
  const f = o.features || {};
  const tile = (ic, value, text) => h("div", { class: "tile" }, icon(ic), h("strong", value ?? "—"), h("span", text));
  return h("div", { class: "tiles" },
    tile("users", o.available ? String(f.n_ok ?? o.n_subjects ?? "—") : "—", "recordings in the study"),
    tile("wave", o.available ? String(o.n_channels ?? "—") : "—", "EEG channels"),
    tile("layers", o.available && f.n_features ? String(f.n_features) : "—", "features per recording"),
    tile("activity", String(runs.length), "recent analyses"));
}

// ---------------------------------------------------------------- new analysis: steps and sample picker
function drawSteps(current) {
  const box = clear($("steps"));
  box.append(...F.WORKFLOW_STEPS.map((name, i) => h("li", { class: i < current ? "done" : i === current ? "current" : "",
    "aria-current": i === current ? "step" : null }, h("span", { class: "step-n", "aria-hidden": "true" }, i < current ? "✓" : String(i + 1)), name)));
}

async function renderSampleBox() {
  const box = $("sample-box");
  if (box.dataset.ready === "1") return;
  let s;
  try { s = await api("/api/samples"); } catch (_) { box.hidden = true; return; }
  const items = (s.items || []).filter((i) => !/rejected/.test(i.split));
  box.hidden = !s.available || !items.length;
  if (box.hidden) return;
  box.dataset.ready = "1";
  const sel = h("select", { id: "sample-id" }, h("option", { value: "" }, "Choose a sample…"), items.map((i) => h("option", { value: i.id }, `${i.id} · ${i.split}`)));
  const info = h("div", { role: "status" });
  const btn = h("button", { type: "button", class: "secondary", disabled: true, dataset: { off: "1" } }, "Analyse sample");
  const off = (v) => { btn.disabled = v || state.busy; btn.dataset.off = v ? "1" : "0"; };
  let token = 0;
  sel.addEventListener("change", async () => {
    const my = ++token, id = sel.value;
    clear(info); off(true);
    if (!id) return;
    info.append(loading("Reading the quality-control record…"));
    try {
      const d = await api(`/api/recordings/${encodeURIComponent(id)}`);
      if (my !== token) return;
      const qc = d.qc || {}, ok = qc.status === "ok";
      clear(info).append(h("div", { class: "verdict " + (ok ? "" : "warn") },
        h("strong", ok ? "Passed quality control in the study processing." : `Quality control: ${qc.status || "not processed"}. ${qc.reject_reason || ""}`)));
      if (qc.status) info.append(h("dl", { class: "facts-list compact" }, [["Duration", F.secs(qc.duration_s)], ["Sampling rate", `${qc.sfreq_in} Hz`],
        ["Channels", `${d.channels.length} required channels`], ["Clean epochs", `${qc.epochs_kept} (${qc.epochs_dropped} rejected of ${qc.epochs_total})`],
        ["In model development", d.split === "held-out test" ? "No, held out" : d.split === "development" ? "Yes: expect an optimistic output" : "No"]]
        .map(([k, v]) => h("div", h("dt", k), h("dd", v)))));
      info.append(h("p", h("a", { href: `#/recording/${id}` }, "Inspect the signal first")));
      off(!ok);
    } catch (e) { if (my === token) clear(info).append(errorBox(e)); }
  });
  btn.addEventListener("click", () => analyseSample(sel.value));
  clear(box).append(h("h2", "Or explore a sample recording"),
    h("p", { class: "muted small" }, `Recordings of the study (${String(s.dataset).toUpperCase()}), listed by pseudonymous identifier.`),
    h("label", { for: "sample-id" }, "Sample recording", sel), info, h("div", { class: "actions" }, btn),
    h("p", { class: "small" }, h("a", { href: "#/recordings" }, "Browse all recordings")));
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
      { label: "Exploratory cluster", get: (r) => (r.group ? F.clusterWords(r.group) : null) },
    ], rows.slice(0, 300), { label: "recordings" }) : empty("No recording matches the filter."));
  };
  [q, st, sp].forEach((el) => el.addEventListener("input", draw));
  root.append(h("div", { class: "viewer-controls" }, h("label", { for: "rec-filter" }, "Find", q), h("label", { for: "rec-qc" }, "Quality control", st), h("label", { for: "rec-split" }, "Split", sp)),
    count, holder, h("p", { class: "muted small" }, d.labels + ". Clusters are exploratory and not validated."));
  draw();
}

async function viewRecording(id) {
  const root = clear($("view-recording"));
  if (!id) { root.append(card("Recording", empty("Choose a recording on the Recordings screen."))); return; }
  root.append(h("p", h("a", { href: "#/recordings" }, "← All recordings")), loading());
  let d;
  try { d = await api(`/api/recordings/${id}`); } catch (e) { clear(root).append(h("p", h("a", { href: "#/recordings" }, "← All recordings")), errorBox(e)); return; }
  root.lastChild.remove();
  const qc = d.qc || {};
  root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Recording ", h("code", d.id)));
  const go = h("button", { type: "button", class: "analyse-this", disabled: state.busy }, "Analyse this recording");
  go.addEventListener("click", () => { location.hash = "#/run"; analyseSample(d.id); });
  root.append(kvGrid([["Split", d.split, d.split === "held-out test" ? "not seen in training" : null], ["Quality control", qc.status || "not processed", qc.reject_reason],
    ["Duration", qc.duration_s != null ? F.secs(qc.duration_s) : null], ["Clean epochs", qc.epochs_kept != null ? `${qc.epochs_kept} of ${qc.epochs_total}` : null],
    ["Exploratory cluster", d.group ? F.clusterWords(d.group) : null, "data-derived, not validated"]]), h("div", { class: "actions" }, go));

  root.append(h("h2", { class: "section-title" }, "EEG signal"), signalViewer({ id: d.id, channels: d.channels, hasProcessed: d.has_processed,
    load: (q) => api(`/api/recordings/${encodeURIComponent(d.id)}/signal?${q}`) }));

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
      { label: "Assignment", get: (r) => (r.biotype_label ? words(r.biotype_label) : r.predicted_subtype ? labelOf(r.predicted_subtype) : null) },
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
      { label: "Assignment", get: (r) => (r.biotype_label ? words(r.biotype_label) : r.predicted_subtype ? labelOf(r.predicted_subtype) : null) },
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

const ADVANCED = [["validation", "Subtype Discovery", "How exploratory clusters were made and tested, and why they are unconfirmed"],
  ["evaluation", "Model Evaluation", "Held-out results, baselines, shuffled-label controls and ablations"],
  ["features", "Feature Explorer", "The feature families computed at every cortical region"],
  ["methodology", "Research Methodology", "Processing stages, validation method, automation and limitations"],
  ["system", "System Information", "Served model, data sets, audit trail and technical details"]];

async function advancedIndex(root) {
  let latest = null;
  try { latest = (await api("/api/runs?limit=50")).runs.find((r) => r.status === "completed") || null; } catch (_) { /* index still works */ }
  const item = (href, label, text) => h("li", href ? h("a", { href }, label) : h("span", { class: "muted" }, label), h("span", { class: "muted small block" }, text));
  const per = latest ? `latest analysis (${latest.subject_id})` : "run an analysis first";
  root.append(h("div", { class: "cols" },
    h("section", h("h2", "For one recording"), h("ul", { class: "index-list" },
      item("#/recordings", "Signal Explorer", "Choose a recording to view raw and preprocessed traces"),
      item("#/recordings", "Preprocessing Details", "Choose a recording to see its quality-control record"),
      item(latest ? `#/result/${latest.run_id}/spectral` : null, "Spectral Analysis", "Spectra and band power: " + per),
      item(latest ? `#/result/${latest.run_id}/connectivity` : null, "Connectivity Analysis", "Labelled matrices: " + per))),
    h("section", h("h2", "For the study"), h("ul", { class: "index-list" }, ADVANCED.map(([id, label, text]) => item(`#/advanced/${id}`, label, text))))));
}

function validationPage(o, v, body) {
  if (!v || !v.available) { body.append(empty((v && v.summary) || "Validation results are not available.")); return; }
  body.append(h("div", { class: "verdict warn" }, h("strong", v.summary), h("ul", { class: "plain" }, v.statements.map((t) => h("li", t)))));
  const c = v.clusters;
  body.append(h("h2", "How the clusters were validated"));
  if (c) {
    body.append(h("ol", { class: "plain" },
      h("li", `${c.n_test} test participants were set aside before any clustering; ${c.n_development} development participants were clustered.`),
      h("li", "Participants were grouped by hierarchical clustering (distance 1 − correlation of their features, Ward linkage) for each candidate number of clusters k."),
      h("li", "Each solution's silhouette was compared with a null distribution drawn without cluster structure (p vs null)."),
      h("li", "Stability was measured as the agreement between clusters found in random halves of the data (split-half r, averaged over repeated splits)."),
      h("li", `A solution counts as validated only if ${c.criteria}.`)));
  } else body.append(empty("The cluster validation file is not available, so the method's results cannot be shown."));
  if (o && o.available) discoveryPanel(o, body);
  if (c && (c.solutions || []).length) {
    body.append(h("h2", "Stability and separation by number of clusters"), h("div", { class: "cols" },
      barChart(c.solutions.map((x) => ({ label: `k = ${x.k}`, value: Math.max(0, x.split_half_r) })), { max: 1, ref: 0.5, refLabel: "needed", title: "split-half r by k", labelWidth: 60, caption: "Split-half r (stability). Needed: at least 0.5." }),
      barChart(c.solutions.map((x) => ({ label: `k = ${x.k}`, value: x.p_null })), { max: Math.max(0.5, ...c.solutions.map((x) => x.p_null)), ref: 0.05, refLabel: "limit", title: "p against the null by k", labelWidth: 60, caption: "p against the null (separation). Needed: at most 0.05, together with stability." })));
  }
  body.append(h("h2", "Held-out evaluation and baselines"), o && o.available ? evaluationSummary(o) : empty("Not available."), performanceCharts(v));
  body.append(h("h2", "Shuffled-label controls (leakage check)"));
  const sc = Object.entries(v.shuffle_controls || {});
  body.append(sc.length ? table([{ label: "Control", get: ([k]) => k }, { label: "Seeds", get: ([, x]) => x.n_seeds, cls: "num" },
    { label: "Mean macro-F1 ± sd", get: ([, x]) => `${F.num(x.mean)} ± ${F.num(x.sd)}`, cls: "num" }, { label: "Chance", get: ([, x]) => F.num(x.chance), cls: "num" },
    { label: "Leakage suspected", get: ([, x]) => (x.leakage_suspected ? "YES" : "no") }], sc, { label: "shuffled-label controls" })
    : empty("No shuffled-label control results are available."));
  const limits = h("div", loading());
  body.append(h("h2", "Limitations"), limits);
  api("/api/about").then((a) => clear(limits).append(h("ul", { class: "plain" }, a.limitations.map((t) => h("li", t)))))
    .catch((e) => clear(limits).append(errorBox(e)));
}

async function viewAdvanced(arg) {
  const root = clear($("view-advanced"));
  if (arg === "spectral" || arg === "connectivity") {                    // shortcuts to the latest finished analysis
    root.append(h("h1", { tabindex: "-1", class: "view-title" }, arg === "spectral" ? "Spectral Analysis" : "Connectivity Analysis"), loading());
    let latest = null;
    try { latest = (await api("/api/runs?limit=50")).runs.find((r) => r.status === "completed") || null; } catch (e) { root.lastChild.remove(); root.append(errorBox(e)); return; }
    if (latest) { location.replace(`#/result/${latest.run_id}/${arg}`); return; }
    root.lastChild.remove();
    root.append(empty("This is shown for a finished analysis. None exists yet."), h("div", { class: "actions" }, h("a", { href: "#/overview", class: "button" }, "Analyse a recording")));
    return;
  }
  const entry = ADVANCED.find(([id]) => id === arg);
  if (!entry) {
    root.append(h("h1", { tabindex: "-1", class: "view-title" }, "Advanced analysis"),
      h("p", { class: "lede" }, "Detailed evidence and technical tools."));
    await advancedIndex(root);
    return;
  }
  root.append(h("p", { class: "crumbs" }, h("a", { href: "#/advanced" }, "Advanced")),
    h("h1", { tabindex: "-1", class: "view-title" }, entry[1]),
    h("nav", { class: "subtabs", "aria-label": "Advanced sections" }, ADVANCED.map(([id, label]) =>
      h("a", { href: `#/advanced/${id}`, "aria-current": id === arg ? "page" : "false" }, label))));
  const body = h("div");
  root.append(body);
  const nested = (items) => tabset(items.map(([id, label, fn]) => ({ id, label, render: (p) => { fn(null, p); p.querySelector(".view-title")?.remove(); } }))).element;
  if (arg === "evaluation") { const done = viewExperiments(null, body); body.querySelector(".view-title")?.remove(); await done; return; }
  if (arg === "methodology") {
    body.append(h("p", "Each recording is validated, filtered, cleaned of artefacts and cut into 2-second epochs; it is projected onto cortical regions, described by spectral, connectivity and nonlinear features, and scored by the model. Findings are then placed against the study's development participants."),
      nested([["pipeline", "Processing stages", viewPipeline], ["benchmark", "Timing benchmark", viewBenchmark], ["about", "Scope and limitations", viewAbout]]),
      h("p", h("a", { href: "#/advanced/validation" }, "How the exploratory clusters were validated")),
      h("p", { class: "muted small" }, "Automation: the n8n workflow and the watch-folder runner call the same analysis endpoint as this application (docs/n8n_setup.md)."));
    return;
  }
  if (arg === "system") {
    const hl = state.health || {};
    body.append(kvGrid([["Version", hl.version], ["Montage", hl.montage ? `${hl.montage} · ${hl.n_channels} channels` : null], ["Model checkpoint loaded", hl.checkpoint_loaded ? "yes" : "no"],
      ["Knowledge base", `${hl.knowledge_base_status || "—"} (${hl.knowledge_base_mode || "—"})`], ["Configuration hash", F.shortHash(hl.config_hash)]]),
    nested([["models", "Models", viewModels], ["datasets", "Data sets", viewDatasets], ["audit", "Audit trail", viewAudit], ["about", "About and limitations", viewAbout]]));
    return;
  }
  body.append(loading());
  let o, v;
  try { [o, v] = await Promise.all([api("/api/overview"), api("/api/validation")]); } catch (e) { clear(body).append(errorBox(e)); return; }
  clear(body);
  if (arg === "features") { if (o.available) featuresPanel(o, body); else body.append(empty(o.reason)); } else validationPage(o, v, body);
}

function viewRun() {
  if (!state.busy && $("progress").hidden) drawSteps(0);
  return renderSampleBox();
}

// ---------------------------------------------------------------- router
const VIEWS = { overview: viewOverview, run: viewRun, recordings: viewRecordings, recording: viewRecording, result: viewResult,
  history: viewHistory, reports: viewReports, advanced: viewAdvanced, dataset: viewDataset,
  biotypes: () => renderBiotypes($("view-biotypes"), api) };
const PARENT = { recording: "recordings", result: "history", dataset: "advanced" };

async function route() {
  const { view, arg, tab } = F.parseRoute(location.hash);
  const swap = () => {
    for (const name of Object.keys(VIEWS)) $("view-" + name).hidden = name !== view;
    if (view === "overview" || view === "run") {
      const slot = $(view === "run" ? "slot-run" : "slot-home");
      if ($("analyse-panel").parentNode !== slot) slot.append($("analyse-panel"));
    }
    $("more-menu").open = false;
    const current = PARENT[view] || view;
    document.querySelectorAll("header [data-view]").forEach((a) => a.setAttribute("aria-current", a.dataset.view === current ? "page" : "false"));
  };
  // a cross-fade between screens where the browser supports it and the user has not asked for reduced motion
  if (document.startViewTransition && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    await document.startViewTransition(swap).updateCallbackDone;
  } else swap();
  window.scrollTo(0, 0);
  if (VIEWS[view]) await VIEWS[view](arg, tab);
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
  $("clear-file").addEventListener("click", resetFile);
  const menu = $("more-menu");
  document.addEventListener("click", (e) => { if (menu.open && !menu.contains(e.target)) menu.open = false; });
  menu.addEventListener("keydown", (e) => { if (e.key === "Escape") { menu.open = false; menu.querySelector("summary").focus(); } });
  menu.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => { menu.open = false; }));
  window.addEventListener("dragover", (e) => e.preventDefault());                // a file dropped outside the box must not
  window.addEventListener("drop", (e) => e.preventDefault());                    // navigate away from the application
  $("apikey").addEventListener("change", async () => {
    try { sessionStorage.setItem("qeeg_key", $("apikey").value); } catch (_) { /* storage blocked */ }
    await loadConfig();
    route();
  });
  window.addEventListener("hashchange", route);
}

wire();
loadConfig()
  .then(() => { updateGo(); return Promise.race([route(), new Promise((r) => setTimeout(r, 4000))]); })
  .finally(() => { $("boot").classList.add("done"); setTimeout(() => $("boot").remove(), 250); recoverRun(); });
