// Small SVG charts built node by node (no chart library, works offline). Every chart has a text
// alternative: a <title>/<desc> and, where it matters, the numbers printed next to the marks.
import { h, s } from "./dom.js";

const W = 640;

/**
 * Horizontal bars with optional interval whiskers and a reference line.
 * rows: [{label, value, lo?, hi?, note?, highlight?}], opts: {max, ref, refLabel, title, fmt}
 */
export function barChart(rows, opts = {}) {
  const fmt = opts.fmt || ((v) => v.toFixed(3));
  const max = opts.max || Math.max(1e-9, ...rows.map((r) => Math.max(r.value || 0, r.hi || 0)));
  const labelW = opts.labelWidth || 190, valueW = 120, rowH = 24, top = 8;
  const plotW = W - labelW - valueW - 16;
  const height = top + rows.length * rowH + 26;
  const x = (v) => labelW + (Math.max(0, Math.min(v, max)) / max) * plotW;
  const svg = s("svg", { viewBox: `0 0 ${W} ${height}`, class: "chart", role: "img", "aria-label": opts.title || "bar chart" },
    s("title", opts.title || "bar chart"),
    s("desc", rows.map((r) => `${r.label}: ${fmt(r.value)}`).join("; ")));
  rows.forEach((r, i) => {
    const y = top + i * rowH;
    svg.append(
      s("text", { x: labelW - 8, y: y + 15, "text-anchor": "end", class: "chart-label" }, r.label),
      s("rect", { x: labelW, y: y + 5, width: Math.max(1, x(r.value || 0) - labelW), height: 13, rx: 2,
                  class: r.highlight ? "chart-bar hi" : "chart-bar" }));
    if (typeof r.lo === "number" && typeof r.hi === "number") {
      svg.append(s("line", { x1: x(r.lo), x2: x(r.hi), y1: y + 11.5, y2: y + 11.5, class: "chart-whisker" }),
        s("line", { x1: x(r.lo), x2: x(r.lo), y1: y + 6, y2: y + 17, class: "chart-whisker" }),
        s("line", { x1: x(r.hi), x2: x(r.hi), y1: y + 6, y2: y + 17, class: "chart-whisker" }));
    }
    svg.append(s("text", { x: labelW + plotW + 8, y: y + 15, class: "chart-value" }, fmt(r.value) + (r.note ? " " + r.note : "")));
  });
  const axisY = top + rows.length * rowH + 4;
  svg.append(s("line", { x1: labelW, x2: labelW + plotW, y1: axisY, y2: axisY, class: "chart-axis" }),
    s("text", { x: labelW, y: axisY + 16, class: "chart-tick" }, "0"),
    s("text", { x: labelW + plotW, y: axisY + 16, "text-anchor": "end", class: "chart-tick" }, fmt(max)));
  if (typeof opts.ref === "number") {
    svg.append(s("line", { x1: x(opts.ref), x2: x(opts.ref), y1: top, y2: axisY, class: "chart-ref" }),
      s("text", { x: x(opts.ref) + 4, y: axisY + 16, class: "chart-tick ref" }, opts.refLabel || "reference"));
  }
  return h("figure", { class: "chart-fig" }, svg, opts.caption ? h("figcaption", opts.caption) : null);
}

/** Probability bars for one subject; the predicted class is highlighted. */
export function probabilityChart(pairs, predicted, labelOf = (k) => k) {
  return barChart(pairs.map(([k, v]) => ({ label: labelOf(k), value: v, highlight: k === predicted })),
    { max: 1, title: "class probabilities", fmt: (v) => (100 * v).toFixed(1) + " %", labelWidth: 210 });
}

/** Confusion matrix as a shaded grid with counts. labels: class ids, m: rows = true, cols = predicted. */
export function confusionChart(labels, m, labelOf = (k) => k) {
  const n = labels.length, cell = 34, left = 150, top = 120;
  const size = left + n * cell + 10, height = top + n * cell + 10;
  const max = Math.max(1, ...m.flat());
  const svg = s("svg", { viewBox: `0 0 ${size} ${height}`, class: "chart confusion", role: "img", "aria-label": "confusion matrix" },
    s("title", "confusion matrix (rows: true class, columns: predicted class)"));
  labels.forEach((lab, i) => {
    svg.append(s("text", { x: left - 6, y: top + i * cell + cell / 2 + 4, "text-anchor": "end", class: "chart-label" }, labelOf(lab)),
      s("text", { x: 0, y: 0, transform: `translate(${left + i * cell + cell / 2 + 4},${top - 6}) rotate(-50)`, class: "chart-label" }, labelOf(lab)));
    labels.forEach((_, j) => {
      const v = m[i][j];
      svg.append(s("rect", { x: left + j * cell, y: top + i * cell, width: cell - 2, height: cell - 2,
                              class: i === j ? "cm diag" : "cm", "fill-opacity": (0.08 + 0.92 * v / max).toFixed(3) }),
        s("text", { x: left + j * cell + cell / 2 - 1, y: top + i * cell + cell / 2 + 4, "text-anchor": "middle", class: "cm-n" }, String(v)));
    });
  });
  return h("figure", { class: "chart-fig" }, svg, h("figcaption", "Rows: true class. Columns: predicted class. Counts are subjects."));
}
