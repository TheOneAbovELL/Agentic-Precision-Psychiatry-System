"""WU-51: the manual-rater harness for the automated-vs-manual benchmark.

    python scripts/manual_rating_template.py export   --bundle experiments/<run> [--n-items 12]
    python scripts/manual_rating_template.py ingest   --packet benchmark/rating_packet_<run> --sheets r1.csv r2.csv
    python scripts/manual_rating_template.py simulate --packet benchmark/rating_packet_<run> --raters 3

``export`` writes a blinded rating packet for the held-out subjects of a results bundle:
  * ``items/<item>.html``  - one qEEG summary page per recording (band power by region, frontal asymmetry,
                              connectivity) WITHOUT the model's prediction, the label or the subject id;
  * ``rating_form.html``   - an offline form: six biotype options per item, a start/stop timer, notes, and a
                              "Download ratings (CSV)" button (no network, no server);
  * ``rating_sheet.csv``   - the same as a spreadsheet for raters who prefer it;
  * ``key.csv``            - PRIVATE: item -> subject, automated prediction, reference label. Never give it to raters.
``ingest`` reads completed sheets (item_id, rater_id, chosen_class, seconds, ...) and computes time per recording,
inter-rater agreement (Cohen's kappa for two raters, Fleiss' for more), and agreement with the automated output and
with the reference label, written to ``<packet>/results.{json,md}``.
``simulate`` creates simulated raters (configurable accuracy and timing noise) to prove the machinery works. Every
simulated output is watermarked SIMULATED RATERS - NOT CLINICAL DATA and must never be presented as a finding.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from qeeg_pipeline.biotypes import load_registry
from qeeg_pipeline.evaluation.agreement import rater_summary
from qeeg_pipeline.paths import REPO_ROOT

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SIM_MARK = "SIMULATED RATERS - NOT CLINICAL DATA"
BANDS = ("delta", "theta", "alpha", "beta", "gamma")
SHEET_COLUMNS = ["item_id", "rater_id", "chosen_class", "seconds", "confidence_1to5", "notes", "started_utc", "finished_utc"]


def _summary_rows(row: pd.Series, regions: dict[str, list[str]]) -> list[tuple[str, str]]:
    out = []
    for region, chans in regions.items():
        vals = []
        for b in BANDS:
            cols = [f"{c}__rel_{b}" for c in chans if f"{c}__rel_{b}" in row]
            vals.append(f"{b} {100 * float(np.mean([row[c] for c in cols])):.1f} %" if cols else f"{b} –")
        out.append((f"relative power, {region}", " · ".join(vals)))
    for pair in ("F3_F4", "F7_F8", "P3_P4", "O1_O2"):
        if f"asym_alpha_{pair}" in row:
            out.append((f"alpha asymmetry ln(R) - ln(L), {pair.replace('_', '/')}", f"{float(row[f'asym_alpha_{pair}']):+.3f}"))
    for b in BANDS:
        for measure in ("wpli", "coh", "plv"):
            col = f"conn_global_{measure}_{b}"
            if col in row:
                out.append((f"mean {measure.upper()} connectivity, {b}", f"{float(row[col]):.3f}"))
    if "Fz__rel_theta" in row:
        out.append(("frontal midline theta (Fz), relative", f"{100 * float(row['Fz__rel_theta']):.1f} %"))
    return out


def _page(title: str, body: str) -> str:
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>" + html.escape(title) + "</title>"
            "<style>body{font:14px/1.45 system-ui,Segoe UI,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#1d2733}"
            "table{border-collapse:collapse;width:100%}td,th{border:1px solid #cdd5de;padding:4px 8px;text-align:left;vertical-align:top}"
            "th{background:#eef2f6}.note{color:#5b6773;font-size:12px}.mark{border:2px solid #9a6b00;color:#6b4a00;padding:6px 10px;"
            "font-weight:600;margin-bottom:12px}fieldset{margin:12px 0;border:1px solid #cdd5de}label{display:block}</style>"
            "</head><body>" + body + "</body></html>")


def export(args: argparse.Namespace) -> int:
    bundle_dir = Path(args.bundle)
    bundle = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
    from qeeg_pipeline.config import load_config
    from qeeg_pipeline.montage import load_montage
    cfg = load_config(profile=bundle["profile"])
    montage = load_montage(bundle["montage"])
    table = pd.read_csv(cfg.resolve(cfg.data.processed_dir) / bundle["cohort"] / "features" / "subject_table.csv").set_index("subject_id")
    registry = load_registry(cfg.model.class_registry)
    fusion = bundle["models"]["cnn+gcn+transformer"]
    subjects = list(fusion["test_probabilities"])[: args.n_items]
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(subjects))
    out = Path(args.out) if args.out else REPO_ROOT / "benchmark" / f"rating_packet_{bundle['run_id']}"
    (out / "items").mkdir(parents=True, exist_ok=True)
    names = bundle["class_names"]
    key_rows, items = [], []
    for k, idx in enumerate(order, 1):
        sid = subjects[idx]
        item = f"item{k:03d}"
        probs = fusion["test_probabilities"][sid]
        key_rows.append({"item_id": item, "subject_id": sid, "automated_class": names[int(np.argmax(probs))],
                         "reference_class": str(table.loc[sid, "group"]) if "group" in table else ""})
        rows = _summary_rows(table.loc[sid], {r: list(c) for r, c in montage.regions.items()})
        body = (f"<div class='mark'>{'SYNTHETIC RECORDING - ' if bundle['synthetic'] else ''}rating item {item}: "
                "qEEG summary only; no model output is shown</div><h1>qEEG summary " + html.escape(item) + "</h1><table>"
                "<tr><th>measure</th><th>value</th></tr>" + "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>"
                                                                    for a, b in rows) +
                "</table><p class='note'>Values are subject means over clean 2 s epochs; relative power sums to 100 % across bands.</p>")
        (out / "items" / f"{item}.html").write_text(_page(f"qEEG summary {item}", body), encoding="utf-8")
        items.append(item)
    pd.DataFrame(key_rows).to_csv(out / "key.csv", index=False)
    pd.DataFrame([{c: (i if c == "item_id" else "") for c in SHEET_COLUMNS} for i in items]).to_csv(out / "rating_sheet.csv", index=False)
    options = "".join(
        f"<label><input type='radio' name='{{item}}' value='{html.escape(b.id)}'> "
        f"{html.escape(b.label)} - {html.escape(b.display_name)}</label>"
        for b in registry.biotypes if b.id in names)
    blocks = "".join(
        f"<fieldset data-item='{i}'><legend><a href='items/{i}.html' target='_blank' rel='noopener'>{i}</a></legend>"
        + options.replace("{item}", i) +
        f"<button type='button' data-start='{i}'>Start timer</button> <button type='button' data-stop='{i}'>Stop</button> "
        f"<span data-time='{i}'>0 s</span><label>Confidence 1-5 <input type='number' min='1' max='5' data-conf='{i}'></label>"
        f"<label>Notes <input type='text' size='60' data-notes='{i}'></label></fieldset>" for i in items)
    script = """<script>
'use strict';
const t0 = {}, secs = {};
document.querySelectorAll('[data-start]').forEach(b => b.addEventListener('click', () => { t0[b.dataset.start] = Date.now(); }));
document.querySelectorAll('[data-stop]').forEach(b => b.addEventListener('click', () => {
  const i = b.dataset.stop; if (!t0[i]) return;
  secs[i] = (secs[i] || 0) + (Date.now() - t0[i]) / 1000; t0[i] = 0;
  document.querySelector('[data-time="' + i + '"]').textContent = Math.round(secs[i]) + ' s'; }));
document.getElementById('download').addEventListener('click', () => {
  const rater = document.getElementById('rater').value.trim();
  if (!rater) { document.getElementById('msg').textContent = 'Enter your rater ID first.'; return; }
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const lines = ['item_id,rater_id,chosen_class,seconds,confidence_1to5,notes,started_utc,finished_utc'];
  document.querySelectorAll('fieldset[data-item]').forEach(f => {
    const i = f.dataset.item; const c = f.querySelector('input[type=radio]:checked');
    lines.push([i, rater, c ? c.value : '', Math.round(secs[i] || 0), f.querySelector('[data-conf]').value,
                f.querySelector('[data-notes]').value, '', ''].map(q).join(','));
  });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\\n')], {type: 'text/csv'}));
  a.download = 'ratings_' + rater + '.csv'; a.click();
  document.getElementById('msg').textContent = 'Saved ratings_' + rater + '.csv';
});
</script>"""
    form = (f"<div class='mark'>{'SYNTHETIC RECORDINGS - ' if bundle['synthetic'] else ''}blinded rating form: "
            "choose the biotype each qEEG summary suggests; time each item with Start/Stop</div>"
            "<h1>Manual subtyping form</h1><p>Rater ID <input id='rater' size='12'> "
            "<button type='button' id='download'>Download ratings (CSV)</button> <span id='msg'></span></p>"
            "<p class='note'>Three biotypes are defined by task-evoked fMRI in the source study and cannot be recovered "
            "from resting EEG; choose the closest option and note your uncertainty.</p>" + blocks + script)
    (out / "rating_form.html").write_text(_page("Manual subtyping form", form), encoding="utf-8")
    (out / "README.txt").write_text(
        "Blinded rating packet.\nGive raters: rating_form.html, rating_sheet.csv and items/. KEEP key.csv PRIVATE.\n"
        "Collect each rater's ratings_<id>.csv, then run:\n  python scripts/manual_rating_template.py ingest --packet "
        f"{out} --sheets <files>\n", encoding="utf-8")
    print(f"packet: {out} ({len(items)} items)")
    return 0


def _write_results(packet: Path, sheets: pd.DataFrame, simulated: bool) -> dict:
    key = pd.read_csv(packet / "key.csv")
    registry = load_registry()
    seen = set(key["automated_class"]) | set(sheets["chosen_class"].dropna()) | set(key["reference_class"].dropna())
    cats = [c for c in registry.ids if c in seen]
    res = rater_summary(sheets, key, cats)
    res["simulated"] = simulated
    res["watermark"] = SIM_MARK if simulated else None
    bench = REPO_ROOT / "reports" / "benchmark" / "automated_benchmark.json"
    auto = json.loads(bench.read_text(encoding="utf-8")) if bench.exists() else None
    res["automated"] = auto.get("summary") if auto else None
    (packet / ("results_simulated.json" if simulated else "results.json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
    mark = f"# {SIM_MARK}\n\n" if simulated else ""
    lines = [mark + "# Automated vs manual subtyping", "",
             "| measure | automated pipeline | manual raters |", "|---|---|---|"]
    a = res["automated"] or {}
    manual_t = [r["median_seconds_per_item"] for r in res["per_rater"].values() if r["median_seconds_per_item"] is not None]
    auto_t = f"{a['median_end_to_end_s']:.1f} s" if a.get("median_end_to_end_s") is not None else "[NOT MEASURED]"
    auto_rep = f"{100 * a['repeat_agreement']:.0f} %" if a.get("repeat_agreement") is not None else "[NOT MEASURED]"
    lines.append(f"| time per recording (median) | {auto_t} | "
                 f"{np.median(manual_t):.0f} s (median of rater medians) |" if manual_t else "| time per recording | – | – |")
    lines.append(f"| consistency | {auto_rep} identical outputs on repeat runs | "
                 f"{res['inter_rater'].get('statistic', '–')} kappa {res['inter_rater'].get('kappa', float('nan')):.2f} "
                 f"({res['inter_rater'].get('band', '–')}) |")
    for r, v in res["per_rater"].items():
        lines.append(f"| rater {r}: agreement with automated output | | {100 * v['agreement_with_automated']:.0f} % "
                     f"(kappa {v['kappa_with_automated']:.2f}) |")
    lines += ["", "Limitations: " + ("simulated raters prove only that the harness runs; " if simulated else "")
              + "rater time covers reading a prepared qEEG summary, not the full manual workflow (visual review, artifact "
                "rejection, report writing); a small number of items gives wide uncertainty."]
    (packet / ("results_simulated.md" if simulated else "results.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return res


def ingest(args: argparse.Namespace) -> int:
    packet = Path(args.packet)
    sheets = pd.concat([pd.read_csv(s) for s in args.sheets], ignore_index=True)
    missing = set(SHEET_COLUMNS[:4]) - set(sheets.columns)
    if missing:
        print(f"sheets lack columns {sorted(missing)}", file=sys.stderr)
        return 2
    if sheets["rater_id"].astype(str).str.startswith("SIM-").any():
        print("refusing: sheets from simulated raters must go through 'simulate' (watermarked)", file=sys.stderr)
        return 2
    _write_results(packet, sheets, simulated=False)
    return 0


def simulate(args: argparse.Namespace) -> int:
    packet = Path(args.packet)
    key = pd.read_csv(packet / "key.csv")
    registry = load_registry()
    cats = [b.id for b in registry.biotypes]
    rng = np.random.default_rng(args.seed)
    rows = []
    for r in range(1, args.raters + 1):
        for _, item in key.iterrows():
            truth = item["reference_class"]
            chosen = truth if rng.uniform() < args.accuracy else rng.choice([c for c in cats if c != truth])
            rows.append({"item_id": item["item_id"], "rater_id": f"SIM-{r}", "chosen_class": chosen,
                         "seconds": float(rng.lognormal(np.log(args.mean_minutes * 60), 0.35)),
                         "confidence_1to5": int(rng.integers(2, 5)), "notes": SIM_MARK, "started_utc": "", "finished_utc": ""})
    sheets = pd.DataFrame(rows)
    sheets.to_csv(packet / "simulated_sheets.csv", index=False)
    _write_results(packet, sheets, simulated=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--bundle", required=True)
    e.add_argument("--n-items", type=int, default=12)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default=None)
    i = sub.add_parser("ingest")
    i.add_argument("--packet", required=True)
    i.add_argument("--sheets", nargs="+", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--packet", required=True)
    s.add_argument("--raters", type=int, default=3)
    s.add_argument("--accuracy", type=float, default=0.6)
    s.add_argument("--mean-minutes", type=float, default=4.0)
    s.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    return {"export": export, "ingest": ingest, "simulate": simulate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
