"""Check every relative link and referenced file in README.md and docs/**/*.md exists. Exit 1 on a broken one."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from qeeg_pipeline.paths import REPO_ROOT

LINK = re.compile(r"\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)")
CODE_PATH = re.compile(r"`((?:configs|docs|scripts|src|tests|knowledge_base|orchestration|reports)/[A-Za-z0-9_./<>*+-]+)`")
# Paths that documentation legitimately names before they exist: generated outputs and files the owner
# creates when the real data / authoritative source arrives.
FUTURE_OK = ("reports/pipeline", "reports/n8n", "reports/benchmark", "errors/",
             "knowledge_base/subtype_profiles.json", "tests/fixtures/real/")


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
            checked += 1
            if not (REPO_ROOT / target).exists():
                broken.append(f"{md.relative_to(REPO_ROOT)}: path -> {target}")
    print(f"checked {checked} links/paths in {len(files)} files")
    for b in broken:
        print("BROKEN", b)
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
