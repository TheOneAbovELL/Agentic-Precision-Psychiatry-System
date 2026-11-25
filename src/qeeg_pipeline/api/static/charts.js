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
  const w = 640, ht = 250, l = 66, r = 12, t = 12, b = 42;
  const xmax = opts.xmax || Math.max(...series.flatMap((x) => x.freqs));
  const vals = series.flatMap((x) => x.values.filter((v) => v > 0)).map(Math.log10);
  const lo = Math.floor(Math.min(...vals)), hi = Math.ceil(Math.max(...vals));
  const X = (f) => l + (Math.min(f, xmax) / xmax) * (w - l - r);
  const Y = (v) => t + (1 - (Math.log10(Math.max(v, 1e-12)) - lo) / Math.max(1e-9, hi - lo)) * (ht - t - b);
  const svg = s("svg", { viewBox: `0 0 ${w} ${ht}`, class: "chart", role: "img", "aria-label": opts.title || "spectrum" },
    s("title", opts.title || "spectrum"), s("desc", series.map((x) => x.label).join(" vs ")));
  (opts.bands || []).forEach((band, i) => {                      // frequency bands behind the lines
    if (band.lo >= xmax) return;
    svg.append(s("rect", { x: X(band.lo), y: t, width: X(band.hi) - X(band.lo), height: ht - t - b, class: i % 2 ? "band-shade odd" : "band-shade" }),
      s("text", { x: (X(band.lo) + X(band.hi)) / 2, y: ht - b - 5, "text-anchor": "middle", class: "chart-tick" }, band.name));
  });
  for (let e = lo; e <= hi; e++) {
    svg.append(s("line", { x1: l, x2: w - r, y1: Y(10 ** e), y2: Y(10 ** e), class: "chart-grid" }),
      s("text", { x: l - 6, y: Y(10 ** e) + 4, "text-anchor": "end", class: "chart-tick" }, `1e${e}`));
  }
  for (let f = 0; f <= xmax; f += 10) {
    svg.append(s("text", { x: X(f), y: ht - b + 16, "text-anchor": "middle", class: "chart-tick" }, String(f)));
  }
  svg.append(s("line", { x1: l, x2: w - r, y1: ht - b, y2: ht - b, class: "chart-axis" }),
    s("line", { x1: l, x2: l, y1: t, y2: ht - b, class: "chart-axis" }),
    s("text", { x: (l + w - r) / 2, y: ht - 6, "text-anchor": "middle", class: "chart-label" }, "Frequency (Hz)"),
    s("text", { transform: `translate(14,${(t + ht - b) / 2}) rotate(-90)`, "text-anchor": "middle", class: "chart-label" },
      "Power spectral density (µV²/Hz, log)"));
  series.forEach((x, i) => {
    const d = x.freqs.map((f, k) => `${k ? "L" : "M"}${X(f).toFixed(1)},${Y(x.values[k]).toFixed(1)}`).join("");
    svg.append(s("path", { d, class: i === 0 ? "chart-line a" : "chart-line b", fill: "none" }),
      s("text", { x: l + 8 + i * 110, y: t + 12, class: "chart-tick" }, (i === 0 ? "— " : "- - ") + x.label));
  });
  return h("figure", { class: "chart-fig" }, svg, opts.caption ? h("figcaption", opts.caption) : null);
}

/**
 * Stacked EEG traces on a shared time axis (viewer). sig: {fs, t0, channels, data[ch][sample], epoch_starts_s}.
 * Each trace is scaled by one common gain (opts.gain, µV per row) so amplitudes stay comparable across channels.
 */
export function signalChart(sig, opts = {}) {
  const w = 900, left = 56, right = 62, top = 10, rowH = 34, bottom = 44;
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
      s("text", { x, y: ht - 28, "text-anchor": "middle", class: "chart-tick" }, (sig.t0 + t).toFixed(0)));
  }
  (sig.epoch_starts_s || []).forEach((es) => {
    const t = es - sig.t0;
    if (t > 0 && t < dur) svg.append(s("line", { x1: left + (t / dur) * (w - left - right), x2: left + (t / dur) * (w - left - right),
      y1: top, y2: top + n * rowH, class: "epoch-mark" }));
  });
  sig.channels.forEach((name, c) => {
    const mid = top + c * rowH + rowH / 2, k = (rowH * 0.45) / gain;      // +-gain fills the row; matches the scale bar
    const d = sig.data[c].map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${(mid - Math.max(-gain, Math.min(gain, v)) * k).toFixed(1)}`).join("");
    svg.append(s("text", { x: left - 6, y: mid + 4, "text-anchor": "end", class: "chart-label" }, name),
      s("path", { d, class: "trace", fill: "none" }));
  });
  svg.append(s("line", { x1: left, x2: w - right, y1: top + n * rowH, y2: top + n * rowH, class: "chart-axis" }),
    s("text", { x: (left + w - right) / 2, y: ht - 8, "text-anchor": "middle", class: "chart-label" }, "Time (s)"));
  const bx = w - right + 14, half = rowH * 0.45;                       // scale bar: from the row centre up to +gain µV
  svg.append(s("line", { x1: bx, x2: bx, y1: top + rowH / 2 - half, y2: top + rowH / 2, class: "scale-bar" }),
    s("line", { x1: bx - 4, x2: bx + 4, y1: top + rowH / 2 - half, y2: top + rowH / 2 - half, class: "scale-bar" }),
    s("line", { x1: bx - 4, x2: bx + 4, y1: top + rowH / 2, y2: top + rowH / 2, class: "scale-bar" }),
    s("text", { x: bx + 7, y: top + rowH / 2 - half / 2 + 4, class: "chart-tick" }, `${gain} µV`));
  return h("figure", { class: "chart-fig" }, svg,
    h("figcaption", `${opts.caption || ""} Vertical range: ±${gain} µV per channel row (values beyond it are clipped in the drawing, not in the data).`));
}

/**
 * A labelled square matrix with a colour legend. values: n x n, null = not defined (drawn as "n/a").
 * The colour scale spans the observed off-diagonal range (stated in the legend); cell values are printed when n <= 16.
 */
export function matrixChart(labels, m, opts = {}) {
  const n = labels.length, cell = n <= 16 ? 38 : 11, font = n <= 16 ? 11 : 8;
  const left = Math.round(Math.max(...labels.map((x) => x.length)) * font * 0.56) + 10, top = left;
  const size = n * cell, w = left + size + 12, ht = top + size + 48;
  const seen = m.flatMap((row, i) => row.filter((v, j) => v !== null && (n <= 16 || i !== j)));
  const lo = Math.min(...seen), hi = Math.max(...seen);
  const level = (v) => Math.max(0, Math.min(1, (v - lo) / Math.max(1e-9, hi - lo)));
  const shade = (x) => (n <= 16 ? 0.05 + 0.45 * x : 0.06 + 0.94 * x).toFixed(3);   // with numbers printed, stay light enough for dark text (4.5:1)
  const svg = s("svg", { viewBox: `0 0 ${w} ${ht}`, width: w, height: ht, class: n <= 16 ? "chart matrix" : "chart matrix full", role: "img",
    "aria-label": opts.title || "connectivity matrix" }, s("title", opts.title || "connectivity matrix"),
  s("desc", `${n} by ${n} matrix; values from ${lo.toFixed(3)} to ${hi.toFixed(3)}`));
  labels.forEach((name, i) => {
    svg.append(s("text", { x: left - 5, y: top + i * cell + cell / 2 + font / 3, "text-anchor": "end", class: "matrix-label", "font-size": font }, name),
      s("text", { transform: `translate(${left + i * cell + cell / 2 + font / 3},${top - 5}) rotate(-90)`, class: "matrix-label", "font-size": font }, name));
  });
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = m[i][j], x = left + j * cell, y = top + i * cell;
      if (v === null) svg.append(s("rect", { x, y, width: cell - 0.5, height: cell - 0.5, class: "cell-na" }, s("title", `${labels[i]} – ${labels[j]}: not defined`)));
      else svg.append(s("rect", { x, y, width: cell - 0.5, height: cell - 0.5, class: "cell", "fill-opacity": shade(level(v)) },
        s("title", `${labels[i]} – ${labels[j]}: ${v.toFixed(3)}`)));
      if (n <= 16) svg.append(s("text", { x: x + cell / 2, y: y + cell / 2 + 4, "text-anchor": "middle", class: "cell-text" },
        v === null ? "n/a" : v.toFixed(2)));
    }
  }
  for (let k = 0; k <= 20; k++) svg.append(s("rect", { x: left + k * 9, y: top + size + 14, width: 9.4, height: 10, class: "cell", "fill-opacity": shade(k / 20) }));
  svg.append(s("text", { x: left, y: top + size + 38, class: "chart-tick" }, lo.toFixed(3)),
    s("text", { x: left + 189, y: top + size + 38, "text-anchor": "end", class: "chart-tick" }, hi.toFixed(3)),
    s("text", { x: left + 198, y: top + size + 23, class: "chart-tick" }, opts.legend || "index"));
  return h("figure", { class: "chart-fig" }, h("div", { class: "matrix-scroll", tabindex: "0", role: "region", "aria-label": opts.title || "matrix" }, svg),
    opts.caption ? h("figcaption", opts.caption) : null);
}

/** Histogram of the comparison participants with this recording marked. m: a measure from the evidence endpoint. */
export function distributionChart(m) {
  const ref = m.reference;
  if (!ref) return h("p", { class: "muted small" }, "No comparison group is available for this measure.");
  const scale = m.unit === "share" ? 100 : 1, unit = m.unit === "share" ? "% of 1–45 Hz power" : m.unit === "Hz" ? "Hz" : "index";
  const edges = ref.histogram.edges.map((e) => e * scale), counts = ref.histogram.counts, value = m.value * scale;
  const w = 460, ht = 170, l = 40, r = 12, t = 20, b = 40;
  const lo = edges[0], hi = edges[edges.length - 1], top = Math.max(...counts, 1);
  const X = (v) => l + ((v - lo) / Math.max(1e-9, hi - lo)) * (w - l - r), Y = (c) => t + (1 - c / top) * (ht - t - b);
  const fmt = (v) => (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3));
  const label = `${m.title}: this recording ${fmt(value)}, comparison median ${fmt(ref.median * scale)} (${unit})`;
  const svg = s("svg", { viewBox: `0 0 ${w} ${ht}`, class: "chart dist", role: "img", "aria-label": label }, s("title", label));
  counts.forEach((c, i) => svg.append(s("rect", { x: X(edges[i]) + 0.5, y: Y(c), width: Math.max(0.5, X(edges[i + 1]) - X(edges[i]) - 1), height: ht - b - Y(c), class: "dist-bar" })));
  const anchor = X(value) > w * 0.7 ? "end" : X(value) < w * 0.3 ? "start" : "middle";
  svg.append(s("line", { x1: l, x2: w - r, y1: ht - b, y2: ht - b, class: "chart-axis" }),
    s("line", { x1: X(value), x2: X(value), y1: t - 4, y2: ht - b, class: "dist-mark" }),
    s("text", { x: X(value), y: 11, "text-anchor": anchor, class: "chart-label" }, "this recording"),
    s("text", { x: l, y: ht - b + 14, class: "chart-tick" }, fmt(lo)),
    s("text", { x: w - r, y: ht - b + 14, "text-anchor": "end", class: "chart-tick" }, fmt(hi)),
    s("text", { x: (l + w - r) / 2, y: ht - 6, "text-anchor": "middle", class: "chart-label" }, unit),
    s("text", { x: l - 5, y: Y(top) + 4, "text-anchor": "end", class: "chart-tick" }, String(top)),
    s("text", { transform: `translate(11,${(t + ht - b) / 2}) rotate(-90)`, "text-anchor": "middle", class: "chart-tick" }, "participants"));
  return h("figure", { class: "chart-fig" }, svg);
}

/** Reliability diagram: for each score bin, the mean stated score against the share that agreed with the label. */
export function reliabilityChart(bins, opts = {}) {
  const w = 300, ht = 284, l = 46, r = 16, t = 24, b = 40;
  const X = (v) => l + v * (w - l - r), Y = (v) => t + (1 - v) * (ht - t - b);
  const svg = s("svg", { viewBox: `0 0 ${w} ${ht}`, class: "chart calib", role: "img", "aria-label": opts.title || "calibration" },
    s("title", opts.title || "calibration"), s("desc", bins.confidence.map((c, i) => `score ${c.toFixed(2)}: agreement ${bins.accuracy[i].toFixed(2)} (n=${bins.count[i]})`).join("; ")));
  [0, 0.5, 1].forEach((v) => svg.append(s("text", { x: X(v), y: ht - b + 14, "text-anchor": "middle", class: "chart-tick" }, String(v)),
    s("text", { x: l - 6, y: Y(v) + 4, "text-anchor": "end", class: "chart-tick" }, String(v)),
    s("line", { x1: l, x2: w - r, y1: Y(v), y2: Y(v), class: "chart-grid" })));
  svg.append(s("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), class: "chart-ref" }));
  bins.confidence.forEach((c, i) => svg.append(
    s("circle", { cx: X(c), cy: Y(bins.accuracy[i]), r: 3 + Math.sqrt(bins.count[i]), class: "calib-point" }, s("title", `stated ${c.toFixed(2)}, agreed ${bins.accuracy[i].toFixed(2)}, ${bins.count[i]} participants`)),
    s("text", { x: X(c), y: Y(bins.accuracy[i]) - 9, "text-anchor": "middle", class: "chart-tick" }, `n=${bins.count[i]}`)));
  svg.append(s("text", { x: (l + w - r) / 2, y: ht - 6, "text-anchor": "middle", class: "chart-label" }, "Stated score"),
    s("text", { transform: `translate(11,${(t + ht - b) / 2}) rotate(-90)`, "text-anchor": "middle", class: "chart-label" }, "Share agreeing with label"));
  return h("figure", { class: "chart-fig" }, svg, h("figcaption", "Dashed line: perfect calibration. Dot size follows the number of participants; bins this small are very uncertain."));
}
