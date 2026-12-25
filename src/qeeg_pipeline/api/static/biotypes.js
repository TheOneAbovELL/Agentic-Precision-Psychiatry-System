// The six biotypes screen: everything shown comes from GET /api/biotype_protocol (the locked protocol), nothing is typed in here.
import { h, clear, table } from "./dom.js";
import { icon } from "./icons.js";

const LEVEL = {
  analogue: ["Analogue", "ok", "check"], proxy: ["Proxy", "warn", "info"],
  exploratory: ["Exploratory", "warn", "alert"], unmeasurable: ["Not measurable", "bad", "alert"],
};
const DATASET = { modma: "MODMA", tdbrain: "TDBRAIN", icmr: "ICMR" };

const badge = (level) => {
  const [text, cls, ic] = LEVEL[level] || [level, "info", "info"];
  return h("span", { class: "pill " + cls }, icon(ic), h("span", text));
};

function direction(defining, circuits) {
  const parts = Object.entries(defining);
  if (!parts.length) return [h("span", { class: "chip" }, "All circuits within the normal range")];
  return parts.map(([c, d]) => h("span", { class: "chip " + (d > 0 ? "up" : "down") },
    `${d > 0 ? "▲" : "▼"} ${(circuits[c] ? circuits[c].name : c).replaceAll("_", " ")}`));
}

function biotypeCard(b, circuits, datasets, n) {
  const identifiable = Object.entries(datasets).filter(([, d]) =>
    Object.keys(b.defining).length ? Object.keys(b.defining).every((c) => d.circuits.includes(c)) : false).map(([k]) => DATASET[k] || k);
  return h("article", { class: "card biotype" },
    h("div", { class: "biotype-head" }, h("span", { class: "biotype-n" }, String(n)), h("h3", b.label), badge(b.evidence)),
    h("div", { class: "chips" }, direction(b.defining, circuits)),
    h("p", { class: "small muted" }, `${b.n_in_paper} of 801 patients in the fMRI study`),
    h("p", { class: "small" }, icon("database"), " ", identifiable.length ? `Fully measurable in ${identifiable.join(", ")}` : "No current dataset measures every defining circuit"));
}

export async function renderBiotypes(root, api) {
  clear(root).append(h("h1", { class: "view-title", tabindex: "-1" }, "The six biotypes"),
    h("p", { class: "lede" }, "An EEG adaptation of the six brain-circuit biotypes reported from fMRI by Tozzi and colleagues (2024). This screen describes the locked rules. It is not a result about any person."));
  const body = h("div", { class: "stack" }, h("p", { class: "loading muted", "aria-busy": "true" }, "Loading the protocol…"));
  root.append(body);
  let p;
  try { p = await api("/api/biotype_protocol"); } catch (e) { clear(body).append(h("div", { class: "error", role: "alert" }, e.message)); return; }
  const circuits = Object.fromEntries(p.circuits.map((c) => [c.circuit, c]));
  const count = (level) => p.biotypes.filter((b) => b.evidence === level).length;
  const flow = [["wave", "EEG recording", "rest or task"], ["filter", "Cleaning", "same recipe for every site"], ["brain", "68 cortical regions", "estimated sources"],
    ["network", "Circuit scores", "against controls"], ["target", "Biotype probability", "or unresolved"]];
  clear(body).append(
    h("div", { class: "tiles" },
      h("div", { class: "tile" }, icon("brain"), h("strong", String(p.biotypes.length)), h("span", "biotypes defined")),
      h("div", { class: "tile" }, icon("network"), h("strong", String(p.circuits.length)), h("span", "brain circuits")),
      h("div", { class: "tile" }, icon("check"), h("strong", String(count("analogue"))), h("span", "with analogue evidence")),
      h("div", { class: "tile" }, icon("lock"), h("strong", p.protocol_version), h("span", `protocol ${p.protocol_sha.slice(0, 8)}`))),
    h("div", { class: "notice warn static" }, icon("alert"), h("div", h("strong", "What this cannot claim"), h("ul", p.claim_limits.map((t) => h("li", t))))),
    h("section", { class: "card" }, h("h2", "How a recording becomes a biotype"),
      h("ol", { class: "flow" }, flow.map(([ic, name, sub]) => h("li", icon(ic), h("strong", name), h("small", sub))))),
    h("div", { class: "biotype-grid" }, p.biotypes.map((b, i) => biotypeCard(b, circuits, p.datasets, i + 1))),
    h("section", { class: "card" }, h("h2", "Circuits and how EEG measures them"),
      table([
        { label: "Circuit", get: (c) => c.name.replaceAll("_", " ") },
        { label: "Evidence", get: (c) => badge(c.evidence) },
        { label: "fMRI measures", cls: "num", get: (c) => String(c.n_fmri_measures) },
        { label: "What differs in EEG", get: (c) => c.deviation },
      ], p.circuits, { label: "circuits" })),
    h("section", { class: "card" }, h("h2", "Datasets"), h("div", { class: "datasets" }, Object.entries(p.datasets).map(([k, d]) =>
      h("div", { class: "dataset" }, h("h3", icon("database"), " ", DATASET[k] || k), h("p", { class: "small muted" }, d.note),
        h("div", { class: "chips" }, d.circuits.map((c) => h("span", { class: "chip" }, (circuits[c] ? circuits[c].name : c).replaceAll("_", " ")))))))),
    h("p", { class: "small muted" }, p.evidence_levels.proxy ? Object.entries(p.evidence_levels).map(([k, v]) => `${k}: ${v}`).join(" · ") : ""));
}
