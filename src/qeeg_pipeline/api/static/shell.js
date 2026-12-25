// The application shell: icons, theme, sidebar, live service status, command palette and entrance motion.
// Progressive enhancement only - every screen works without this file; app.js owns data and routing.
import { $, h, clear } from "./dom.js";
import { icon } from "./icons.js";

const root = document.documentElement;
const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (_) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (_) { /* storage blocked: the choice lasts for this page only */ } },
};

// ---------------------------------------------------------------- icons declared in the page
function paintIcons(scope = document) {
  scope.querySelectorAll("[data-icon]").forEach((el) => {
    if (el.dataset.painted) return;
    el.dataset.painted = "1";
    el.prepend(icon(el.dataset.icon));
  });
}

// ---------------------------------------------------------------- theme
function setTheme(theme) {
  root.dataset.theme = theme;
  const btn = $("theme-toggle");
  clear(btn).append(icon(theme === "dark" ? "sun" : "moon"));
  btn.setAttribute("aria-label", theme === "dark" ? "Switch to light theme" : "Switch to dark theme");
  btn.title = btn.getAttribute("aria-label");
}

function initTheme() {
  const saved = store.get("qeeg_theme");
  setTheme(saved || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  $("theme-toggle").addEventListener("click", () => {
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    store.set("qeeg_theme", next);
    const apply = () => setTheme(next);
    if (document.startViewTransition && !reduced()) document.startViewTransition(apply); else apply();
  });
}

// ---------------------------------------------------------------- sidebar
function initSidebar() {
  const app = document.body;
  const collapse = $("collapse"), open = $("drawer-open"), scrim = $("scrim");
  app.classList.toggle("rail", store.get("qeeg_rail") === "1");
  collapse.addEventListener("click", () => {
    const rail = app.classList.toggle("rail");
    collapse.setAttribute("aria-pressed", String(rail));
    store.set("qeeg_rail", rail ? "1" : "0");
  });
  const drawer = (on) => { app.classList.toggle("drawer", on); open.setAttribute("aria-expanded", String(on)); };
  open.addEventListener("click", () => drawer(!app.classList.contains("drawer")));
  scrim.addEventListener("click", () => drawer(false));
  window.addEventListener("hashchange", () => drawer(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") drawer(false); });
}

// ---------------------------------------------------------------- live service status (top bar)
function pill(label, level, iconName) {
  return h("span", { class: "pill " + level }, icon(iconName), h("span", label));
}

async function refreshStatus() {
  let health = null;
  try {
    const r = await fetch("/health", { cache: "no-store" });
    if (r.ok) health = await r.json();
  } catch (_) { /* unreachable */ }
  const box = clear($("status-pills"));
  if (!health) { box.append(pill("Service unreachable", "bad", "alert")); return; }
  box.append(pill("Service online", "ok", "check"));
  box.append(health.checkpoint_loaded ? pill("Model loaded", "ok", "cpu") : pill("No model", "warn", "cpu"));
  box.append(pill("Research use only", "info", "shield"));
}

// ---------------------------------------------------------------- command palette (Ctrl/Cmd + K)
const COMMANDS = [
  ["Overview", "#/overview", "home"], ["Analyse a recording", "#/run", "upload"], ["Recordings", "#/recordings", "folder"],
  ["Results history", "#/history", "clock"], ["Reports", "#/reports", "file"], ["Six biotypes", "#/biotypes", "brain"],
  ["Model evaluation", "#/advanced/evaluation", "chart"], ["Subtype discovery", "#/advanced/validation", "network"],
  ["Feature explorer", "#/advanced/features", "sliders"], ["Spectral analysis", "#/advanced/spectral", "wave"],
  ["Connectivity analysis", "#/advanced/connectivity", "network"], ["Research methodology", "#/advanced/methodology", "book"],
  ["System information", "#/advanced/system", "cpu"],
];

function initPalette() {
  const dlg = $("palette"), input = $("palette-input"), list = $("palette-list");
  let rows = [], active = 0;
  const go = (hash) => { dlg.close(); location.hash = hash; };
  const paint = () => {
    const q = input.value.trim().toLowerCase();
    rows = COMMANDS.filter(([name]) => name.toLowerCase().includes(q));
    active = Math.min(active, Math.max(rows.length - 1, 0));
    clear(list).append(...rows.map(([name, hash, ic], i) => {
      const b = h("button", { type: "button", role: "option", "aria-selected": i === active ? "true" : "false" }, icon(ic), h("span", name), icon("arrow", "go"));
      b.addEventListener("click", () => go(hash));
      return b;
    }));
    if (!rows.length) list.append(h("p", { class: "muted small" }, "Nothing matches."));
  };
  const show = () => { if (dlg.open) return; input.value = ""; active = 0; paint(); dlg.showModal(); input.focus(); };
  $("palette-open").addEventListener("click", show);
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); if (dlg.open) dlg.close(); else show(); }
  });
  input.addEventListener("input", () => { active = 0; paint(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); active = (active + 1) % Math.max(rows.length, 1); paint(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); active = (active - 1 + rows.length) % Math.max(rows.length, 1); paint(); }
    else if (e.key === "Enter" && rows[active]) { e.preventDefault(); go(rows[active][1]); }
  });
  dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
}

// ---------------------------------------------------------------- title bar and entrance motion
function syncTitle() {
  const current = document.querySelector('#sidebar [aria-current="page"]');
  $("crumb").textContent = current ? current.textContent.trim() : "Overview";
}

function initMotion() {
  const main = $("main");
  const show = new IntersectionObserver((entries) => {
    entries.forEach((en, i) => {
      if (!en.isIntersecting) return;
      en.target.classList.add("in", "d" + Math.min(i, 5));
      show.unobserve(en.target);
    });
  }, { rootMargin: "0px 0px -5% 0px" });
  const watch = () => main.querySelectorAll(".card:not(.reveal), .tile:not(.reveal), .overview-grid > section:not(.reveal)").forEach((el) => {
    el.classList.add("reveal");
    if (reduced()) el.classList.add("in"); else show.observe(el);
  });
  new MutationObserver(() => { watch(); paintIcons(main); }).observe(main, { childList: true, subtree: true });
  watch();
  new MutationObserver(syncTitle).observe($("sidebar"), { attributes: true, subtree: true, attributeFilter: ["aria-current"] });
}

paintIcons();
initTheme();
initSidebar();
initPalette();
initMotion();
syncTitle();
refreshStatus();
setInterval(() => { if (!document.hidden) refreshStatus(); }, 15000);
