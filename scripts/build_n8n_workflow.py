"""Generate orchestration/n8n/qeeg_pipeline_automation.json (single source of truth for the automation workflow).

Run: python scripts/build_n8n_workflow.py   (re-run after editing; tests/test_n8n_workflow.py checks the committed file
matches this generator). Env vars read by n8n at run time: QEEG_API_URL, QEEG_API_KEY, QEEG_WATCHED_FOLDER,
QEEG_OUTPUT_FOLDER, QEEG_NOTIFY_URL (all optional).
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "orchestration" / "n8n" / "qeeg_pipeline_automation.json"
nodes: list[dict] = []
conns: dict = {}
_x = {"v": 0}


def node(name: str, type_: str, params: dict, pos: tuple[int, int], version: float = 1, **extra) -> str:
    nodes.append({"id": f"n{len(nodes)+1}", "name": name, "type": type_, "typeVersion": version,
                  "position": list(pos), "parameters": params, **extra})
    return name


def link(src: str, dst: str, out: int = 0) -> None:
    c = conns.setdefault(src, {"main": []})["main"]
    while len(c) <= out:
        c.append([])
    c[out].append({"node": dst, "type": "main", "index": 0})


BASE = "={{ $json.base_url }}"
KEY = {"sendHeaders": True, "headerParameters": {"parameters": [{"name": "X-API-Key", "value": "={{ $json.api_key }}"}]}}
ENV = "$env.QEEG_API_URL || 'http://127.0.0.1:8000'"
# subject id: explicit (manual/webhook) or the dropped file's name without extension
RAW_SUBJECT = ("(($json.subject_id || ($json.body && $json.body.subject_id)) || String($json.path || ($json.body && "
               "$json.body.path) || 'subject').split(/[\\\\/]/).pop().replace(/\\.[^.]+$/, ''))")


def sanitise(expr: str) -> str:
    """JS expression: any value -> [A-Za-z0-9][A-Za-z0-9_.-]{0,63} without '..' (the rule in utils/names.py)."""
    return (f"(String({expr}).replace(/[^A-Za-z0-9_.-]+/g, '_').replace(/[.]{{2,}}/g, '_')"
            ".replace(/^[^A-Za-z0-9]+/, '').slice(0, 64) || 'subject')")

t1 = node("Watch folder", "n8n-nodes-base.localFileTrigger",
          {"triggerOn": "folder", "path": "={{ $env.QEEG_WATCHED_FOLDER || 'data/watched' }}", "events": ["add"],
           "options": {"awaitWriteFinish": True, "ignoreInitial": True}}, (0, 120))
t2 = node("Webhook", "n8n-nodes-base.webhook",
          {"httpMethod": "POST", "path": "qeeg-analyze", "responseMode": "onReceived",
           "responseData": "allEntries", "options": {}}, (0, 300), 2, webhookId="qeeg-analyze")
t3 = node("Manual test", "n8n-nodes-base.manualTrigger", {}, (0, 480))

norm = node("Normalize request", "n8n-nodes-base.set", {"assignments": {"assignments": [
    {"id": "a1", "name": "path", "type": "string",
     "value": "={{ $json.path || ($json.body && $json.body.path) || '' }}"},
    {"id": "a2", "name": "requested_subject_id", "type": "string", "value": "={{ " + RAW_SUBJECT + " }}"},
    # The id becomes part of file names below, so it is sanitised to the API's own rule (utils/names.py
    # SAFE_NAME): a webhook caller cannot write outside the output folder (audit M5, kept from the retired
    # stage-wise workflow). The value that was asked for is kept in requested_subject_id.
    {"id": "a6", "name": "subject_id", "type": "string", "value": "={{ " + sanitise(RAW_SUBJECT) + " }}"},
    {"id": "a3", "name": "base_url", "type": "string", "value": "={{ " + ENV + " }}"},
    {"id": "a4", "name": "api_key", "type": "string", "value": "={{ $env.QEEG_API_KEY || '' }}"},
    {"id": "a5", "name": "started_at", "type": "string", "value": "={{ $now.toISO() }}"}]}, "options": {}},
    (240, 300), 3.4)
for t in (t1, t2, t3):
    link(t, norm)

health = node("Service health", "n8n-nodes-base.httpRequest",
              {"method": "GET", "url": BASE + "/health", "options": {"timeout": 10000}},
              (480, 300), 4.2, retryOnFail=True, maxTries=3, waitBetweenTries=3000, onError="continueErrorOutput")
link(norm, health)
ready = node("Model ready?", "n8n-nodes-base.if", {"conditions": {
    "options": {"caseSensitive": True, "leftValue": "", "typeValidation": "strict"},
    "conditions": [{"id": "c1", "leftValue": "={{ $json.checkpoint_loaded }}", "rightValue": True,
                    "operator": {"type": "boolean", "operation": "true"}}], "combinator": "and"}, "options": {}},
    (700, 300), 2)
link(health, ready, 0)

analyze = node("Analyze recording", "n8n-nodes-base.httpRequest", {
    "method": "POST", "url": "={{ $('Normalize request').item.json.base_url }}/api/analyze_path",
    "sendHeaders": True, "headerParameters": {"parameters": [
        {"name": "X-API-Key", "value": "={{ $('Normalize request').item.json.api_key }}"}]},
    "sendBody": True, "specifyBody": "json",
    "jsonBody": "={{ JSON.stringify({path: $('Normalize request').item.json.path, subject_id: $('Normalize request').item.json.subject_id}) }}",
    "options": {"timeout": 600000}}, (920, 200), 4.2,
    retryOnFail=True, maxTries=2, waitBetweenTries=5000, onError="continueErrorOutput")
link(ready, analyze, 0)

summary = node("Build summary", "n8n-nodes-base.set", {"assignments": {"assignments": [
    {"id": "s1", "name": "run_id", "type": "string", "value": "={{ $json.run_id }}"},
    {"id": "s2", "name": "subject_id", "type": "string", "value": "={{ $json.prediction.subject_id }}"},
    {"id": "s3", "name": "predicted_subtype", "type": "string", "value": "={{ $json.prediction.predicted_subtype }}"},
    {"id": "s4", "name": "model_confidence", "type": "number", "value": "={{ $json.prediction.model_confidence }}"},
    {"id": "s5", "name": "synthetic", "type": "boolean", "value": "={{ !!$json.prediction.synthetic }}"},
    {"id": "s6", "name": "watermarked", "type": "boolean", "value": "={{ !!$json.report.watermarked }}"},
    {"id": "s7", "name": "kb_mode", "type": "string", "value": "={{ $json.recommendation.mode }}"},
    {"id": "s8", "name": "total_s", "type": "number", "value": "={{ $json.timing_s.total }}"},
    {"id": "s9", "name": "status", "type": "string", "value": "completed"},
    {"id": "s10", "name": "disclaimer", "type": "string",
     "value": "AI-generated clinical decision support for qualified clinician review."}]}, "options": {}},
    (1140, 120), 3.4)
link(analyze, summary, 0)

fetch = node("Download report", "n8n-nodes-base.httpRequest", {
    "method": "GET", "url": "={{ $('Normalize request').item.json.base_url }}/api/runs/{{ $json.run_id }}/report",
    "sendHeaders": True, "headerParameters": {"parameters": [
        {"name": "X-API-Key", "value": "={{ $('Normalize request').item.json.api_key }}"}]},
    "options": {"response": {"response": {"responseFormat": "file", "outputPropertyName": "report"}}}},
    (1360, 40), 4.2, onError="continueErrorOutput")
link(summary, fetch)
save_rep = node("Save report", "n8n-nodes-base.readWriteFile", {
    "operation": "write",
    "fileName": "={{ ($env.QEEG_OUTPUT_FOLDER || 'reports/n8n') + '/' + " + sanitise("$('Build summary').item.json.subject_id") + " + '_' + $('Build summary').item.json.run_id + '_report.html' }}",
    "dataPropertyName": "report", "options": {}}, (1580, 40), 1)
link(fetch, save_rep, 0)

to_file = node("Summary to JSON file", "n8n-nodes-base.convertToFile",
               {"operation": "toJson", "mode": "each", "options": {"fileName": "summary.json"}}, (1360, 200), 1.1)
link(summary, to_file)
save_sum = node("Save summary", "n8n-nodes-base.readWriteFile", {
    "operation": "write",
    "fileName": "={{ ($env.QEEG_OUTPUT_FOLDER || 'reports/n8n') + '/' + " + sanitise("$('Build summary').item.json.subject_id") + " + '_' + $('Build summary').item.json.run_id + '_summary.json' }}",
    "dataPropertyName": "data", "options": {}}, (1580, 200), 1)
link(to_file, save_sum)

# ---- failure paths (health unreachable, model not ready, analyze failed) ----
fail = node("Format failure", "n8n-nodes-base.set", {"assignments": {"assignments": [
    {"id": "f1", "name": "status", "type": "string", "value": "failed"},
    {"id": "f2", "name": "path", "type": "string", "value": "={{ $('Normalize request').item.json.path }}"},
    {"id": "f3", "name": "subject_id", "type": "string", "value": "={{ $('Normalize request').item.json.subject_id }}"},
    {"id": "f6", "name": "requested_subject_id", "type": "string", "value": "={{ $('Normalize request').item.json.requested_subject_id }}"},
    {"id": "f4", "name": "reason", "type": "string",
     "value": "={{ ($json.error && ($json.error.message || JSON.stringify($json.error))) || ($json.checkpoint_loaded === false ? 'model checkpoint not loaded' : 'pipeline failed') }}"},
    {"id": "f5", "name": "failed_at", "type": "string", "value": "={{ $now.toISO() }}"}]}, "options": {}},
    (1140, 480), 3.4)
link(health, fail, 1)
link(ready, fail, 1)
link(analyze, fail, 1)
link(fetch, fail, 1)
fail_file = node("Failure to JSON file", "n8n-nodes-base.convertToFile",
                 {"operation": "toJson", "mode": "each", "options": {"fileName": "failure.json"}}, (1360, 480), 1.1)
link(fail, fail_file)
save_fail = node("Save failure", "n8n-nodes-base.readWriteFile", {
    "operation": "write",
    "fileName": "={{ ($env.QEEG_OUTPUT_FOLDER || 'reports/n8n') + '/errors/' + $('Format failure').item.json.subject_id + '_' + $now.toMillis() + '_error.json' }}",
    "dataPropertyName": "data", "options": {}}, (1580, 480), 1)
link(fail_file, save_fail)

# ---- optional notification (success and failure) ----
for src, label, y in ((save_sum, "Notify success", 200), (save_fail, "Notify failure", 480)):
    gate = node(label + "?", "n8n-nodes-base.if", {"conditions": {
        "options": {"caseSensitive": True, "leftValue": "", "typeValidation": "loose"},
        "conditions": [{"id": "g1", "leftValue": "={{ $env.QEEG_NOTIFY_URL || '' }}", "rightValue": "",
                        "operator": {"type": "string", "operation": "notEmpty"}}], "combinator": "and"}, "options": {}},
        (1800, y), 2)
    post = node(label, "n8n-nodes-base.httpRequest", {
        "method": "POST", "url": "={{ $env.QEEG_NOTIFY_URL }}", "sendBody": True, "specifyBody": "json",
        "jsonBody": "={{ JSON.stringify({event: '" + ("qeeg.completed" if "success" in label else "qeeg.failed") +
                    "', summary: $('" + ("Build summary" if "success" in label else "Format failure") + "').item.json}) }}",
        "options": {"timeout": 10000}}, (2020, y - 40), 4.2, onError="continueRegularOutput")
    link(src, gate)
    link(gate, post, 0)

# a fixed id: n8n 2.x refuses an import without one, and re-importing the same id updates the workflow in place
doc = {"id": "qeegPipelineAuto1", "name": "qEEG pipeline - automation (UI/API run endpoint)", "nodes": nodes, "connections": conns,
       "settings": {"executionOrder": "v1"}, "active": False,
       "meta": {"generator": "scripts/build_n8n_workflow.py",
                "notes": "Disclaimer: AI-generated clinical decision support for qualified clinician review."}}

if __name__ == "__main__":
    OUT.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(nodes)} nodes)")
