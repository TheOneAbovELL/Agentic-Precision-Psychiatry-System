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

/**
 * Top-down map of cortical regions: nodes [{name, x, y, value}] with x = left-right and y = posterior-anterior
 * (fsaverage / MNI millimetres, anterior at the top). Shade = value relative to the shown range; every dot has a
 * <title> with its name and value, and the description lists the five highest regions.
 */
export function brainMap(nodes, opts = {}) {
  const fmt = opts.fmt || ((v) => v.toFixed(3));
  const vals = nodes.map((n) => n.value).filter((v) => typeof v === "number");
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const size = 360, pad = 24, span = 150;                 // +-75 mm covers the cortex left-right
  const px = (x) => size / 2 + (x / span) * (size - 2 * pad);
  const py = (y) => size / 2 - ((y + 18) / (span + 30)) * (size - 2 * pad);   // the cortex spans ~ -105..+70 mm
  const top5 = [...nodes].filter((n) => typeof n.value === "number").sort((a, b) => b.value - a.value).slice(0, 5);
  const svg = s("svg", { viewBox: `0 0 ${size} ${size}`, class: "chart brainmap", role: "img", "aria-label": opts.title || "cortical map" },
    s("title", opts.title || "cortical map"),
    s("desc", "Highest: " + top5.map((n) => `${n.name} ${fmt(n.value)}`).join("; ")),
    s("ellipse", { cx: size / 2, cy: size / 2, rx: size / 2 - 8, ry: size / 2 - 4, class: "brain-outline" }),
    s("line", { x1: size / 2, x2: size / 2, y1: 6, y2: size - 6, class: "brain-midline" }),
    s("text", { x: size / 2, y: 14, "text-anchor": "middle", class: "chart-tick" }, "anterior"),
    s("text", { x: 10, y: size / 2, class: "chart-tick" }, "L"),
    s("text", { x: size - 18, y: size / 2, class: "chart-tick" }, "R"));
  for (const n of nodes) {
    const t = typeof n.value === "number" && hi > lo ? (n.value - lo) / (hi - lo) : 0;
    svg.append(s("circle", { cx: px(n.x).toFixed(1), cy: py(n.y).toFixed(1), r: 7, class: "brain-node", "fill-opacity": (0.12 + 0.88 * t).toFixed(3) },
      s("title", `${n.name}: ${typeof n.value === "number" ? fmt(n.value) : "—"}`)));
  }
  return h("figure", { class: "chart-fig" }, svg,
    h("figcaption", `${opts.caption || ""} Shade: lowest ${vals.length ? fmt(lo) : "—"} (light) to highest ${vals.length ? fmt(hi) : "—"} (dark). `
      + "Medial regions overlap in this top-down view; hover a dot for its name."));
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

/**
 * Two spectra on a log power axis (e.g. before and after cleaning).
 * series: [{label, freqs, values, cls}], opts: {title, xmax}
 */
export function spectrumChart(series, opts = {}) {
  const w = 640, ht = 220, l = 52, r = 12, t = 10, b = 34;
  const xmax = opts.xmax || Math.max(...series.flatMap((x) => x.freqs));
  const vals = series.flatMap((x) => x.values.filter((v) => v > 0)).map(Math.log10);
  const lo = Math.floor(Math.min(...vals)), hi = Math.ceil(Math.max(...vals));
  const X = (f) => l + (Math.min(f, xmax) / xmax) * (w - l - r);
  const Y = (v) => t + (1 - (Math.log10(Math.max(v, 1e-12)) - lo) / Math.max(1e-9, hi - lo)) * (ht - t - b);
  const svg = s("svg", { viewBox: `0 0 ${w} ${ht}`, class: "chart", role: "img", "aria-label": opts.title || "spectrum" },
    s("title", opts.title || "spectrum"), s("desc", series.map((x) => x.label).join(" vs ")));
  for (let e = lo; e <= hi; e++) {
    svg.append(s("line", { x1: l, x2: w - r, y1: Y(10 ** e), y2: Y(10 ** e), class: "chart-grid" }),
      s("text", { x: l - 6, y: Y(10 ** e) + 4, "text-anchor": "end", class: "chart-tick" }, `1e${e}`));
  }
  for (let f = 0; f <= xmax; f += 10) {
    svg.append(s("text", { x: X(f), y: ht - b + 16, "text-anchor": "middle", class: "chart-tick" }, String(f)));
  }
  svg.append(s("line", { x1: l, x2: w - r, y1: ht - b, y2: ht - b, class: "chart-axis" }),
    s("text", { x: (l + w - r) / 2, y: ht - 4, "text-anchor": "middle", class: "chart-tick" }, "frequency (Hz) · power (µV²/Hz, log)"));
  series.forEach((x, i) => {
    const d = x.freqs.map((f, k) => `${k ? "L" : "M"}${X(f).toFixed(1)},${Y(x.values[k]).toFixed(1)}`).join("");
    svg.append(s("path", { d, class: i === 0 ? "chart-line a" : "chart-line b", fill: "none" }),
      s("text", { x: l + 8 + i * 110, y: t + 12, class: "chart-tick" }, (i === 0 ? "— " : "- - ") + x.label));
  });
  return h("figure", { class: "chart-fig" }, svg, opts.caption ? h("figcaption", opts.caption) : null);
}

/** Square matrix as a colour grid (values 0..max) with the region names as a text alternative. */
export function heatMap(labels, m, opts = {}) {
  const n = labels.length, size = 520, cell = size / n;
  const max = opts.max || Math.max(1e-9, ...m.flat());
  const svg = s("svg", { viewBox: `0 0 ${size} ${size}`, class: "chart heat", role: "img", "aria-label": opts.title || "matrix" },
    s("title", opts.title || "matrix"), s("desc", `${n} x ${n} matrix of ${labels.join(", ")}`));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = Math.max(0, Math.min(1, m[i][j] / max));
      svg.append(s("rect", { x: j * cell, y: i * cell, width: cell + 0.3, height: cell + 0.3,
        fill: `hsl(215 ${Math.round(20 + 70 * v)}% ${Math.round(14 + 52 * v)}%)` }, s("title", `${labels[i]} - ${labels[j]}: ${m[i][j].toFixed(3)}`)));
    }
  }
  return h("figure", { class: "chart-fig" }, svg, opts.caption ? h("figcaption", opts.caption) : null);
}

/**
 * Stacked EEG traces on a shared time axis (viewer). sig: {fs, t0, channels, data[ch][sample], epoch_starts_s}.
 * Each trace is scaled by one common gain (opts.gain, µV per row) so amplitudes stay comparable across channels.
 */
export function signalChart(sig, opts = {}) {
  const w = 900, left = 56, right = 12, top = 10, rowH = 34, bottom = 28;
  const n = sig.channels.length, len = sig.data[0].length, ht = top + n * rowH + bottom;
  const gain = opts.gain || 100;
  const dur = len / sig.fs;
  const X = (i) => left + (i / Math.max(1, len - 1)) * (w - left - right);
  const svg = s("svg", { viewBox: `0 0 ${w} ${ht}`, class: "chart signal", role: "img",
    "aria-label": opts.title || "EEG traces" }, s("title", opts.title || "EEG traces"),
  s("desc", `${n} channels, ${dur.toFixed(1)} seconds from ${sig.t0.toFixed(1)} s; scale ${gain} microvolts per row`));
  const step = dur > 12 ? 2 : 1;
  for (let t = 0; t <= dur + 1e-9; t += step) {
    const x = left + (t / dur) * (w - left - right);
    svg.append(s("line", { x1: x, x2: x, y1: top, y2: top + n * rowH, class: "chart-grid" }),
      s("text", { x, y: ht - 10, "text-anchor": "middle", class: "chart-tick" }, (sig.t0 + t).toFixed(0)));
  }
  (sig.epoch_starts_s || []).forEach((es) => {
    const t = es - sig.t0;
    if (t > 0 && t < dur) svg.append(s("line", { x1: left + (t / dur) * (w - left - right), x2: left + (t / dur) * (w - left - right),
      y1: top, y2: top + n * rowH, class: "epoch-mark" }));
  });
  sig.channels.forEach((name, c) => {
    const mid = top + c * rowH + rowH / 2, k = (rowH * 0.9) / gain;
    const d = sig.data[c].map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${(mid - Math.max(-gain, Math.min(gain, v)) * k).toFixed(1)}`).join("");
    svg.append(s("text", { x: left - 6, y: mid + 4, "text-anchor": "end", class: "chart-label" }, name),
      s("path", { d, class: "trace", fill: "none" }));
  });
  svg.append(s("line", { x1: left, x2: w - right, y1: top + n * rowH, y2: top + n * rowH, class: "chart-axis" }),
    s("text", { x: left - 6, y: ht - 10, "text-anchor": "end", class: "chart-tick" }, "seconds"));
  return h("figure", { class: "chart-fig" }, svg,
    h("figcaption", `${opts.caption || ""} Vertical range: ±${gain} µV per channel row (values beyond it are clipped in the drawing, not in the data).`));
}
