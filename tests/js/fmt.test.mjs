// node --test tests/js/  (run by `python scripts/tasks.py js-test`)
import test from "node:test";
import assert from "node:assert/strict";
import * as F from "../../src/qeeg_pipeline/api/static/fmt.js";

test("number formatting never prints NaN or undefined", () => {
  assert.equal(F.pct(0.1234), "12.3 %");
  assert.equal(F.pct(undefined), F.DASH);
  assert.equal(F.pct(NaN), F.DASH);
  assert.equal(F.num(null), F.DASH);
  assert.equal(F.num(0.5, 2), "0.50");
  assert.equal(F.secs(0.25), "250 ms");
  assert.equal(F.secs(77.5), "77.5 s");
  assert.equal(F.secs(229), "3 min 49 s");
  assert.equal(F.utc("2026-10-31T03:00:00Z"), "2026-10-31 03:00:00 UTC");
  assert.equal(F.ci(0.47, 0.83), "[0.47, 0.83]");
  assert.equal(F.ci(undefined, 1), "");
});

test("run banners come only from server fields, most severe first", () => {
  const run = {
    status: "completed",
    prediction: { synthetic: true, qc: { status: "ok" } },
    recommendation: { watermark: "DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED", low_confidence_flag: true,
                      low_confidence_text: "low confidence - clinician review required", task_dependent: true, task_dependent_note: "task note" },
    report: { watermarked: true },
  };
  const codes = F.runBanners(run, null).map((b) => b.code);
  assert.deepEqual(codes, ["SYNTHETIC", "KB", "LOW_CONFIDENCE", "TASK_DEPENDENT"]);
  assert.match(F.runBanners(run, null)[1].text, /NOT CLINICALLY VERIFIED/);
});

test("a clean, verified, real-data run shows no banner; a watermarked report still does", () => {
  const clean = { status: "completed", prediction: { synthetic: false, qc: { status: "ok" } }, recommendation: { watermark: null }, report: { watermarked: false } };
  assert.deepEqual(F.runBanners(clean, null), []);
  const marked = { ...clean, report: { watermarked: true } };
  assert.deepEqual(F.runBanners(marked, null).map((b) => b.code), ["WATERMARK"]);
});

test("failed QC, failed and cancelled runs are loud", () => {
  const qc = { status: "completed", prediction: { qc: { status: "rejected", reject_reason: "too few clean epochs" } }, recommendation: {}, report: {} };
  assert.equal(F.runBanners(qc, null)[0].code, "QC_FAILED");
  assert.match(F.runBanners(qc, null)[0].text, /too few clean epochs/);
  assert.equal(F.runBanners({ status: "failed", error: { detail: "could not be read" } }, null)[0].text, "RUN FAILED - could not be read");
  assert.equal(F.runBanners({ status: "cancelled" }, null)[0].code, "CANCELLED");
});

test("application banners", () => {
  assert.equal(F.appBanners(null, null)[0].code, "OFFLINE");
  const codes = F.appBanners({ checkpoint_loaded: false }, { kb_watermark: true, kb_watermark_text: "DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED",
    provenance: { label_provenance: "synthetic_generator" } }).map((b) => b.code);
  assert.deepEqual(codes, ["NO_MODEL", "KB", "SYNTHETIC_MODEL"]);
  assert.deepEqual(F.appBanners({ checkpoint_loaded: true }, { kb_watermark: false, provenance: { label_provenance: "clinician" } }), []);
});

test("subject ids follow the server's safe-name rule", () => {
  for (const ok of ["", "sub-001", "Patient_01", "a.b"]) assert.ok(F.validSubjectId(ok), ok);
  for (const bad of ["../x", "-lead", "a..b", "with space", "x".repeat(65), "日本"]) assert.ok(!F.validSubjectId(bad), bad);
});

test("routes", () => {
  assert.deepEqual(F.parseRoute("#/result/abc123"), { view: "result", arg: "abc123", tab: null });
  assert.deepEqual(F.parseRoute("#/experiments"), { view: "overview", arg: null, tab: null });     // old routes are not primary screens
  assert.deepEqual(F.parseRoute("#/nope"), { view: "overview", arg: null, tab: null });
  assert.deepEqual(F.parseRoute("#/result/../../etc"), { view: "result", arg: null, tab: null });
  assert.deepEqual(F.parseRoute(""), { view: "overview", arg: null, tab: null });
  assert.deepEqual(F.parseRoute("#/recording/ICMR10"), { view: "recording", arg: "ICMR10", tab: null });
  assert.deepEqual(F.parseRoute("#/recording/../x"), { view: "recording", arg: null, tab: null });
  assert.deepEqual(F.parseRoute("#/advanced/validation"), { view: "advanced", arg: "validation", tab: null });
  assert.deepEqual(F.parseRoute("#/result/abc123/spectral"), { view: "result", arg: "abc123", tab: "spectral" });
  assert.deepEqual(F.parseRoute("#/result/abc123/evil"), { view: "result", arg: "abc123", tab: null });
  assert.deepEqual(F.parseRoute("#/result/abc123/signal"), { view: "result", arg: "abc123", tab: "signal" });
  assert.deepEqual(F.parseRoute("#/advanced/methodology"), { view: "advanced", arg: "methodology", tab: null });
  assert.deepEqual(F.parseRoute("#/advanced/evil"), { view: "advanced", arg: null, tab: null });
  assert.deepEqual(F.parseRoute("#/reports/abc123"), { view: "reports", arg: "abc123", tab: null });
});

test("stages and probabilities", () => {
  const rows = F.stageRows({ stages: [{ name: "artifacts", status: "running", seconds: null }, { name: "x", status: "pending" }] });
  assert.equal(rows[0].label, "Artefact handling");
  assert.match(rows[0].detail, /ICA/);
  assert.equal(rows[1].label, "x");
  assert.ok(F.isActive({ status: "queued" }) && !F.isActive({ status: "completed" }));
  assert.deepEqual(F.sortedProbabilities({ a: 0.2, b: 0.7, c: "x" }), [["b", 0.7], ["a", 0.2]]);
});

test("the synthetic part of the report watermark is not shown twice", () => {
  const run = { status: "completed", prediction: { synthetic: true, qc: { status: "ok" } },
    recommendation: { watermark: "DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED / SYNTHETIC DATA" }, report: { watermarked: true } };
  const texts = F.runBanners(run, null).map((b) => b.text);
  assert.equal(texts.filter((t) => t.includes("SYNTHETIC DATA")).length, 1);
  assert.ok(texts.includes("DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED"));
  // real data: the watermark is kept whole
  const real = { ...run, prediction: { synthetic: false, qc: { status: "ok" } } };
  assert.ok(F.runBanners(real, null).some((b) => b.text.endsWith("/ SYNTHETIC DATA")));
});

test("biotype titles do not repeat the label", () => {
  assert.equal(F.biotypeTitle("CA+", "CA+ - Cognitive control hyperactivation", "ca_plus"), "CA+ - Cognitive control hyperactivation");
  assert.equal(F.biotypeTitle("CA+", "Cognitive control", "ca_plus"), "CA+ - Cognitive control");
  assert.equal(F.biotypeTitle("", "", "ca_plus"), "ca_plus");
});

test("data-set routes, names, verdicts and rating scales", () => {
  assert.deepEqual(F.parseRoute("#/dataset/aiims_2027"), { view: "dataset", arg: "aiims_2027", tab: null });
  assert.deepEqual(F.parseRoute("#/dataset/../x"), { view: "dataset", arg: null, tab: null });
  assert.deepEqual(F.parseRoute("#/models"), { view: "overview", arg: null, tab: null });
  assert.ok(F.validDatasetName("site-A_1") && !F.validDatasetName("-x") && !F.validDatasetName("a b") && !F.validDatasetName(""));
  assert.equal(F.verdictInfo("READY_TO_TRAIN").level, "ok");
  assert.equal(F.verdictInfo("BLOCKED").level, "bad");
  assert.match(F.verdictInfo(null).text, /Not checked/);
  for (const ok of ["", "0", "18", "56"]) assert.ok(F.validScale(ok, 56), ok);
  for (const bad of ["57", "-1", "12.5", "abc", "100"]) assert.ok(!F.validScale(bad, 56), bad);
  assert.ok(F.validScale("60", 60) && !F.validScale("61", 60));
  assert.equal(F.jobStage("experiments"), "Training and evaluating models");
  assert.equal(F.jobStage(null), F.DASH);
});

test("data-derived subtypes always carry a server-driven banner, louder when the structure is not validated", () => {
  const h = { checkpoint_loaded: true };
  const none = F.appBanners(h, { kb_watermark: false, subtype_structure: { derived: false, validated: null } });
  assert.deepEqual(none.map((b) => b.code), []);
  const bad = F.appBanners(h, { subtype_structure: { derived: true, validated: false } });
  assert.equal(bad[0].code, "DATA_DERIVED");
  assert.match(bad[0].text, /did NOT pass/);
  assert.doesNotMatch(F.appBanners(h, { subtype_structure: { derived: true, validated: true } })[0].text, /did NOT pass/);
});

test("signal window is clamped inside the recording", () => {
  assert.equal(F.clampWindow(-5, 10, 100), 0);
  assert.equal(F.clampWindow(95, 10, 100), 90);
  assert.equal(F.clampWindow(20, 10, 100), 20);
  assert.equal(F.clampWindow(5, 10, 4), 0);
});

test("pipeline, model and scientific validation are reported separately", () => {
  const v = { available: true, established: false, structure_validated: false, beats_baselines: false,
    primary: { macro_f1: 0.654, n: 39 }, models: [{ kind: "baseline", test_macro_f1: 0.92 }, { kind: "baseline", test_macro_f1: 0.85 }] };
  const [p, m, sci] = F.researchStatus({ checkpoint_loaded: true }, [{ status: "completed", created_at: "2026-11-25T00:00:00Z" }], v);
  assert.equal(p.state, "Working");
  assert.equal(m.state, "Loaded");
  assert.match(m.detail, /says nothing about whether the output is correct/);
  assert.equal(sci.state, "Not established");                       // a loaded model and a working pipeline do not change this
  assert.match(sci.detail, /passed validation.*0\.65.*0\.92.*39 held-out/);
  const none = F.researchStatus(null, [], null);
  assert.deepEqual(none.map((x) => x.state), ["Not yet run", "Not loaded", "Results unavailable"]);
  assert.equal(F.researchStatus({ checkpoint_loaded: true }, [{ status: "failed" }], v)[0].level, "bad");
});

test("the compact notice keeps the server's full text and every flag", () => {
  const banners = F.appBanners({ checkpoint_loaded: true }, { kb_watermark: true, kb_watermark_text: "DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED",
    subtype_structure: { derived: true, validated: false } });
  const items = F.noticeItems(banners);
  assert.deepEqual(items.map((i) => i.code), banners.map((b) => b.code));
  assert.equal(items[0].label, "DRAFT KNOWLEDGE BASE - NOT CLINICALLY VERIFIED");
  assert.equal(items[1].label, "Exploratory clusters: structure not validated");
  assert.equal(items[1].text, banners[1].text);
});

test("workflow steps follow the run stages", () => {
  assert.equal(F.workflowStep(null), 0);
  assert.equal(F.workflowStep({ status: "running", stages: [{ name: "validate", status: "running" }] }), 1);
  assert.equal(F.workflowStep({ status: "running", stages: [{ name: "artifacts", status: "running" }] }), 2);
  assert.equal(F.workflowStep({ status: "running", stages: [{ name: "preprocess", status: "done" }, { name: "features", status: "running" }] }), 3);
  assert.equal(F.workflowStep({ status: "completed", stages: [] }), F.WORKFLOW_STEPS.length);
});

test("an unvalidated cluster is never displayed as a subtype", () => {
  assert.equal(F.clusterWords("Subtype 0"), "Exploratory cluster 0");
  assert.equal(F.clusterWords("assigned 'cluster_0' (Subtype 1 (data-derived)) ..."), "assigned 'cluster_0' (Exploratory cluster 1) ...");
  assert.equal(F.clusterWords("cluster_1"), "Exploratory cluster 1");
});

test("the EEG scale bar and the traces use the same microvolts per pixel", async () => {
  const { readFileSync } = await import("node:fs");
  const src = readFileSync(new URL("../../src/qeeg_pipeline/api/static/charts.js", import.meta.url), "utf8");
  const trace = Number(/k = \(rowH \* ([0-9.]+)\) \/ gain/.exec(src)[1]), bar = Number(/half = rowH \* ([0-9.]+);/.exec(src)[1]);
  assert.equal(trace, bar);                 // `gain` microvolts must be as tall as the bar labelled with `gain`
});
