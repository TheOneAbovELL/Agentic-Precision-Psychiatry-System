"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined && text !== null) e.textContent = String(text); if (cls) e.className = cls; return e; };
let cfg = null, chosen = null;
const hdrs = () => { const k = $("apikey").value || sessionStorage.getItem("qk"); return k ? { "X-API-Key": k } : {}; };
async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { ...(opts.headers || {}), ...hdrs() } });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(r.status === 401 ? "API key required or invalid." : (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || r.statusText)));
  return body;
}
const pill = (t, c) => el("span", t, "pill " + c);
async function loadConfig() {
  try {
    const h = await (await fetch("/health")).json();
    let authErr = null;
    cfg = await api("/api/config").catch((e) => { authErr = e; return null; });
    const s = $("status"); s.replaceChildren(
      pill("montage: " + h.montage + " (" + h.n_channels + " ch)", "ok"),
      pill(h.checkpoint_loaded ? "model loaded" : "no model", h.checkpoint_loaded ? "ok" : "bad"),
      pill("KB: " + h.knowledge_base_status + " / " + h.knowledge_base_mode, h.knowledge_base_status === "PLACEHOLDER" ? "warn" : "ok"));
    const b = $("banner");
    if (h.knowledge_base_status === "PLACEHOLDER") { b.hidden = false; b.textContent = "Placeholder knowledge base: subtype definitions and treatment mappings are NOT clinically verified. Output is for software demonstration only."; }
    if (cfg) { $("disclaimer").textContent = cfg.disclaimer; $("keybox").hidden = !cfg.auth_required; showErr(""); }
    else if (authErr && /API key/.test(authErr.message)) {
      // The server requires a key: the key box must be visible even though /api/config itself is protected.
      $("keybox").hidden = false; showErr("This server requires an API key. Enter it in the API key field to load the configuration and run history.");
    } else if (authErr) showErr(authErr.message);
    if (!h.checkpoint_loaded) showErr("No model checkpoint is configured on the server; analysis is unavailable.");
    updateGo();
  } catch (e) { $("status").replaceChildren(pill("server unreachable", "bad")); }
}
function showErr(m) { const e = $("err"); e.hidden = !m; e.textContent = m || ""; }
function updateGo() { $("go").disabled = !chosen || !(cfg ? cfg.checkpoint_loaded : true); }
function setFile(f) {
  if (!f) return; chosen = f; $("file-label").textContent = f.name + " (" + (f.size / 1e6).toFixed(1) + " MB)";
  if (cfg && f.size > cfg.max_upload_mb * 1e6) { showErr("File exceeds the " + cfg.max_upload_mb + " MB limit."); chosen = null; } else showErr("");
  updateGo();
}
const drop = $("drop");
drop.onclick = () => $("file").click();
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } };
$("file").onchange = (e) => setFile(e.target.files[0]);
["dragenter", "dragover"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
$("apikey").onchange = () => { try { sessionStorage.setItem("qk", $("apikey").value); } catch (_) {} loadConfig().then(loadRuns); };
$("form").onsubmit = async (e) => {
  e.preventDefault(); if (!chosen) return; showErr(""); $("go").disabled = true; $("progress").hidden = false;
  const fd = new FormData(); fd.append("file", chosen);
  if ($("subject").value.trim()) fd.append("subject_id", $("subject").value.trim());
  if ($("synthetic").checked) fd.append("synthetic", "true");
  try { const r = await api("/api/analyze", { method: "POST", body: fd }); renderResult(r); }
  catch (err) { showErr(err.message); }
  finally { $("progress").hidden = true; updateGo(); loadRuns(); }
};
function renderResult(r) {
  const p = r.prediction, rec = r.recommendation, body = $("result-body"); body.replaceChildren();
  // Server-decided flags first: the watermark (placeholder KB / synthetic data) and the low-confidence flag
  // must be visible before any treatment text, and model confidence is never a clinical certainty.
  if (rec.watermark) body.append(el("div", rec.watermark + " — not for clinical use", "banner inline"));
  if (rec.low_confidence_flag) body.append(el("div", rec.low_confidence_text || "low confidence - clinician review required", "error"));
  body.append(el("p", rec.model_confidence_note || "Model confidence is the classifier's probability for the predicted subtype. It is not clinical certainty.", "muted"));
  const g = el("div", null, "grid");
  const kv = (k, v) => { const d = el("div", null, "kv"); d.append(el("b", k), el("span", v)); g.append(d); };
  kv("Subject", p.subject_id); kv("Predicted subtype", p.predicted_subtype);
  kv("Model confidence", (p.model_confidence * 100).toFixed(1) + "% (model confidence ≠ clinical certainty)");
  kv("Pharmacotherapy class (from the knowledge-base record)", rec.pharmacotherapy_class);
  kv("TMS target / modality (from the knowledge-base record)", rec.tms_target_modality);
  kv("Psychotherapy type (from the knowledge-base record)", rec.psychotherapy_type);
  kv("Mode", rec.mode + (p.synthetic ? " · SYNTHETIC DATA" : ""));
  kv("Total time", r.timing_s.total + " s");
  body.append(g);
  body.append(el("p", rec.safety_disclaimer || (cfg && cfg.disclaimer) || "AI-generated clinical decision support for qualified clinician review.", "muted"));
  if (rec.interpretation) { body.append(el("h3", "Neurophysiological interpretation"), el("p", rec.interpretation)); }
  const probs = p.class_probabilities || {}; body.append(el("h3", "Class probabilities"));
  Object.entries(probs).sort((a, b) => b[1] - a[1]).forEach(([k, v]) => {
    const row = el("div", null, "prob"), bar = el("div"), i = el("i"); i.style.width = (v * 100) + "%"; bar.append(i);
    row.append(el("span", k), bar, el("span", (v * 100).toFixed(1) + "%")); body.append(row); });
  const a = el("a", "Open full clinician report"); a.href = "#"; a.onclick = (ev) => { ev.preventDefault(); openReport(r.run_id); };
  body.append(el("p"), a); $("result").hidden = false; $("result").scrollIntoView({ behavior: "smooth" });
}
async function openReport(id) {
  try { const r = await fetch("/api/runs/" + id + "/report", { headers: hdrs() }); if (!r.ok) throw new Error("report unavailable");
    const html = await r.text(), url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
    // Popup blockers (and embedded browser panes) make window.open return null: then show the report inline
    // in a sandboxed frame (no scripts, no same-origin access) instead of failing silently.
    if (!window.open(url, "_blank", "noopener")) showReportInline(html, id); }
  catch (e) { showErr(e.message); }
}
function showReportInline(html, id) {
  const box = $("report-box"); box.replaceChildren();
  const f = el("iframe"); f.setAttribute("sandbox", ""); f.title = "Clinician report " + id; f.srcdoc = html;
  const close = el("button", "Close report", "ghost"); close.type = "button"; close.onclick = () => { box.replaceChildren(); box.hidden = true; };
  box.append(el("p", "Pop-up blocked - showing the report inline (sandboxed).", "muted"), close, f);
  box.hidden = false; f.scrollIntoView({ behavior: "smooth" });
}
async function loadRuns() {
  try {
    const { runs } = await api("/api/runs"); const tb = $("runs"); tb.replaceChildren(); $("empty").hidden = runs.length > 0;
    runs.forEach((r) => { const tr = el("tr");
      [r.created_at.replace("T", " ").replace("Z", ""), r.filename || "", r.predicted_subtype || "—",
       r.model_confidence != null ? (r.model_confidence * 100).toFixed(0) + "%" : "—", r.status + (r.synthetic ? " (synthetic)" : "")]
        .forEach((t) => tr.append(el("td", t)));
      const td = el("td"); if (r.status === "completed") { const b = el("button", "View", "ghost"); b.onclick = async () => { renderResult(await api("/api/runs/" + r.run_id)); }; td.append(b); }
      tr.append(td); tb.append(tr); });
  } catch (e) { /* history is best-effort */ }
}
$("refresh").onclick = loadRuns;
loadConfig().then(loadRuns);
