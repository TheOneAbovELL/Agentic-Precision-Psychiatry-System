// DOM helpers. Every node is built with createElement / createElementNS and every text goes through
// textContent, so no server or user string is ever parsed as markup (scripts/tasks.py ui-guard enforces it).
const SVG_NS = "http://www.w3.org/2000/svg";

function append(node, children) {
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function setAttrs(node, attrs) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) throw new Error("event handlers are attached with addEventListener, not attributes");
    if (k === "class") node.setAttribute("class", Array.isArray(v) ? v.filter(Boolean).join(" ") : v);
    else if (k === "dataset") Object.assign(node.dataset, v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  return node;
}

/** h("p", {class: "muted"}, "text", child, ...) */
export function h(tag, attrs, ...children) {
  if (attrs instanceof Node || typeof attrs !== "object" || attrs === null || Array.isArray(attrs)) {
    children.unshift(attrs);
    attrs = {};
  }
  return append(setAttrs(document.createElement(tag), attrs), children);
}

/** s("rect", {x: 0, y: 0}) - SVG element */
export function s(tag, attrs, ...children) {
  return append(setAttrs(document.createElementNS(SVG_NS, tag), attrs || {}), children);
}

export const $ = (id) => document.getElementById(id);

export function clear(node) {
  node.replaceChildren();
  return node;
}

/** A definition-list style key/value grid: rows = [[label, value, note?], ...] */
export function kvGrid(rows) {
  return h("dl", { class: "kv" }, rows.filter(Boolean).map(([k, v, note]) =>
    h("div", { class: "kv-row" }, h("dt", k), h("dd", v === null || v === undefined || v === "" ? "—" : v,
      note ? h("small", { class: "muted block" }, note) : null))));
}

/** A table from column specs [{label, get, cls}] and rows. */
export function table(columns, rows, opts = {}) {
  return h("div", { class: "table-wrap", role: "region", "aria-label": opts.label || "table", tabindex: "0" },
    h("table", { class: opts.cls || "" },
      opts.caption ? h("caption", opts.caption) : null,
      h("thead", h("tr", columns.map((c) => h("th", { scope: "col", class: c.cls }, c.label)))),
      h("tbody", rows.map((r) => h("tr", columns.map((c) => {
        const v = c.get(r);
        return h("td", { class: c.cls }, v === null || v === undefined || v === "" ? "—" : v);
      }))))));
}
