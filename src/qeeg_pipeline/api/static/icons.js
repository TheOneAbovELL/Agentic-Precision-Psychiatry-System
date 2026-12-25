// Inline icon set (no icon font, no network). 24x24, stroke = currentColor. Built with s(), never parsed from markup.
import { s } from "./dom.js";

const P = {
  home: ["M3 11.5 12 4l9 7.5", "M5.5 10v10h13V10", "M10 20v-5h4v5"],
  activity: ["M3 12h4l3-8 4 16 3-8h4"],
  folder: ["M3 6.5h6l2 2.5h10v10.5H3z"],
  clock: ["M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18", "M12 7.5V12l3 2"],
  file: ["M6 3h8l4 4v14H6z", "M14 3v5h4", "M9 13h6", "M9 17h6"],
  brain: ["M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 6 1V6a2 2 0 0 0-3-2", "M15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-6 1", "M8 10h4", "M12 14h4"],
  sliders: ["M4 7h10", "M18 7h2", "M16 5v4", "M4 17h4", "M12 17h8", "M10 15v4"],
  layers: ["M12 3 3 8l9 5 9-5z", "M3 13l9 5 9-5", "M3 17l9 5 9-5"],
  cpu: ["M7 7h10v10H7z", "M10 10h4v4h-4z", "M9 3v4", "M15 3v4", "M9 17v4", "M15 17v4", "M3 9h4", "M3 15h4", "M17 9h4", "M17 15h4"],
  shield: ["M12 3 5 6v5c0 5 3.5 8.5 7 10 3.5-1.5 7-5 7-10V6z", "M9 12l2 2 4-4"],
  search: ["M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14", "M16.5 16.5 21 21"],
  sun: ["M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8", "M12 2v3", "M12 19v3", "M2 12h3", "M19 12h3", "M5 5l2 2", "M17 17l2 2", "M19 5l-2 2", "M7 17l-2 2"],
  moon: ["M20 14.5A8.5 8.5 0 0 1 9.5 4 8.5 8.5 0 1 0 20 14.5z"],
  menu: ["M4 7h16", "M4 12h16", "M4 17h16"],
  collapse: ["M4 4h16v16H4z", "M9 4v16", "M16 9l-3 3 3 3"],
  upload: ["M12 16V4", "M7 9l5-5 5 5", "M4 16v4h16v-4"],
  wave: ["M2 12c2 0 2-6 4-6s2 12 4 12 2-9 4-9 2 6 4 6 2-3 4-3"],
  filter: ["M4 5h16l-6 8v6l-4-2v-4z"],
  network: ["M12 4a2 2 0 1 0 0 4 2 2 0 0 0 0-4", "M5 16a2 2 0 1 0 0 4 2 2 0 0 0 0-4", "M19 16a2 2 0 1 0 0 4 2 2 0 0 0 0-4", "M11 8l-5 8", "M13 8l5 8", "M7 18h10"],
  chart: ["M4 20V4", "M4 20h16", "M8 16v-4", "M12 16V8", "M16 16v-6"],
  check: ["M5 12.5 10 17 19 7"],
  alert: ["M12 4 3 20h18z", "M12 10v4", "M12 17v.5"],
  info: ["M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18", "M12 11v6", "M12 7.5V8"],
  target: ["M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18", "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8", "M12 12h.01"],
  arrow: ["M5 12h14", "M13 6l6 6-6 6"],
  lock: ["M6 11h12v10H6z", "M8.5 11V8a3.5 3.5 0 0 1 7 0v3"],
  users: ["M9 5a3 3 0 1 0 0 6 3 3 0 0 0 0-6", "M3 20c0-4 3-6 6-6s6 2 6 6", "M16 6a3 3 0 0 1 0 5", "M18 14c2 1 3 3 3 6"],
  database: ["M4 6c0-4 16-4 16 0s-16 4-16 0", "M4 6v12c0 4 16 4 16 0V6", "M4 12c0 4 16 4 16 0"],
  book: ["M4 5c3-1 6-1 8 1 2-2 5-2 8-1v14c-3-1-6-1-8 1-2-2-5-2-8-1z", "M12 6v14"],
};

/** icon("home") -> <svg class="icon"> ; decorative unless a label is given. */
export function icon(name, cls = "", label = "") {
  const attrs = { class: "icon " + cls, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "1.7",
    "stroke-linecap": "round", "stroke-linejoin": "round" };
  if (label) Object.assign(attrs, { role: "img", "aria-label": label });
  else attrs["aria-hidden"] = "true";
  return s("svg", attrs, (P[name] || P.info).map((d) => s("path", { d })));
}

export const ICON_NAMES = Object.keys(P);
