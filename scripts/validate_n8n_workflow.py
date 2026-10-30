"""Structural validation of an n8n workflow export (no n8n needed). Exit 1 on problems.  python scripts/validate_n8n_workflow.py [file]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

TRIGGERS = {"n8n-nodes-base.localFileTrigger", "n8n-nodes-base.webhook", "n8n-nodes-base.manualTrigger"}
SECRET_HINTS = ("password", "apikey=", "bearer ", "sk-")


def validate(doc: dict) -> list[str]:
    errs: list[str] = []
    nodes = doc.get("nodes", [])
    names = [n.get("name") for n in nodes]
    ids = [n.get("id") for n in nodes]
    if len(set(names)) != len(names):
        errs.append("duplicate node names")
    if len(set(ids)) != len(ids):
        errs.append("duplicate node ids")
    for n in nodes:
        for k in ("id", "name", "type", "typeVersion", "position", "parameters"):
            if k not in n:
                errs.append(f"node {n.get('name')!r} missing {k}")
        if not str(n.get("type", "")).startswith("n8n-nodes-base."):
            errs.append(f"node {n.get('name')!r} has unexpected type {n.get('type')}")
    nameset = set(names)
    targets: set[str] = set()
    for src, outs in doc.get("connections", {}).items():
        if src not in nameset:
            errs.append(f"connection from unknown node {src!r}")
        for branch in outs.get("main", []):
            for c in branch:
                if c["node"] not in nameset:
                    errs.append(f"{src!r} -> unknown node {c['node']!r}")
                targets.add(c["node"])
    trig = [n["name"] for n in nodes if n["type"] in TRIGGERS]
    if not trig:
        errs.append("no trigger node")
    for n in nodes:
        if n["name"] not in targets and n["name"] not in trig:
            errs.append(f"orphan node {n['name']!r}")
    # nodes that continue on error must have a second output wired
    for n in nodes:
        if n.get("onError") == "continueErrorOutput":
            outs = doc["connections"].get(n["name"], {}).get("main", [])
            if len(outs) < 2 or not outs[1]:
                errs.append(f"{n['name']!r} uses continueErrorOutput but its error output is not connected")
    blob = json.dumps(doc).lower()
    for h in SECRET_HINTS:
        if h in blob:
            errs.append(f"possible hard-coded secret ({h!r})")
    return errs


def main() -> int:
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "orchestration/n8n/qeeg_pipeline_automation.json"
    errs = validate(json.loads(p.read_text(encoding="utf-8")))
    for e in errs:
        print("ERROR:", e)
    print(f"{p.name}: {'OK' if not errs else str(len(errs)) + ' problem(s)'}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
