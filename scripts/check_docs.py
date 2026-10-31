"""Check every relative link and referenced file in README.md and docs/**/*.md exists. Exit 1 on a broken one."""
from __future__ import annotations

import re
import sys

from qeeg_pipeline.paths import REPO_ROOT

LINK = re.compile(r"\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)")
CODE_PATH = re.compile(r"`((?:configs|docs|scripts|src|tests|knowledge_base|orchestration|reports)/[A-Za-z0-9_./<>*+-]+)`")
# Paths that documentation legitimately names before they exist: generated outputs and files the owner
# creates when the real data / authoritative source arrives.
FUTURE_OK = ("reports/pipeline", "reports/n8n", "reports/benchmark", "errors/",
             "knowledge_base/subtype_profiles.json", "tests/fixtures/real/", "scripts/watch_folder.py",
             "configs/profiles/protocol_32ch.yaml", "knowledge_base/biotypes.yaml")   # v1 plan: created in Stages 1-5
# Files removed on purpose. Historical logs (PROGRESS.md, gates, audits) may still name them; anywhere else a
# mention is a broken reference. Each entry says which decision retired it.
RETIRED = {
    "orchestration/n8n/qeeg_pipeline_workflow.json": "D-029 (single generated workflow)",
    "scripts/make_feature_dictionary.py": "v1 Stage 0 (scripts/gen_docs.py)",
    "scripts/export_openapi.py": "v1 Stage 0 (scripts/gen_docs.py)",
    "scripts/make_config_reference.py": "v1 Stage 0 (scripts/gen_docs.py)",
    "experiments/bundle-synthetic_protocol32-20261030-222911-7c2f57/": "v1 Stage 7 (identical clean rerun, 20261031-051151)",
    "scripts/benchmark.py": "v1 Stage 7 (scripts/benchmark_automated.py)",
    "scripts/run_baselines.py": "v1 Stage 7 (scripts/run_experiments.py runs the baselines)",
    "scripts/make_synthetic_cohort.py": "v1 Stage 7 (scripts/build_cohort.py)",
    "docs/real_data_checklist.md": "v1 Stage 7 (docs/REAL_DATA_READINESS.md)",
    "knowledge_base/subtype_profiles.placeholder.json": "D-019 (DRAFT knowledge base v1.1 replaced the placeholder)",
}
HISTORICAL = ("docs/progress/", "docs/ENGINEERING_PLAN.md")


def main() -> int:
    files = [REPO_ROOT / "README.md"] + sorted((REPO_ROOT / "docs").rglob("*.md"))
    broken: list[str] = []
    checked = 0
    for md in files:
        text = md.read_text(encoding="utf-8")
        for m in LINK.finditer(text):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            checked += 1
            if not (md.parent / target).exists() and not (REPO_ROOT / target).exists():
                broken.append(f"{md.relative_to(REPO_ROOT)}: link -> {target}")
        for m in CODE_PATH.finditer(text):
            target = m.group(1)
            if any(ch in target for ch in "<>*") or target.startswith(FUTURE_OK):
                continue
            if target in RETIRED and md.relative_to(REPO_ROOT).as_posix().startswith(HISTORICAL):
                continue
            checked += 1
            if not (REPO_ROOT / target).exists():
                broken.append(f"{md.relative_to(REPO_ROOT)}: path -> {target}")
    print(f"checked {checked} links/paths in {len(files)} files")
    for b in broken:
        print("BROKEN", b)
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
