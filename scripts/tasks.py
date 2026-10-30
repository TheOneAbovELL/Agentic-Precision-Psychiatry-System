"""Task runner (standard library only, works on Windows without `make`).

    python scripts/tasks.py check        # everything a commit must pass: lint, types, generated docs,
                                         # workflow, UI guards, JS unit tests (if node exists), fast tests
    python scripts/tasks.py lint | typecheck | test | test-all | docs | docs-check | workflow | ui-guard | js-test
    python scripts/tasks.py demo         # start the whole application (same as `python start.py`)

`test-all` runs the slow tests too and writes a coverage report to reports/coverage/. Each task prints its
command; `check` ends with a pass/fail table and exits non-zero if anything failed. The Makefile in the repo
root forwards to this file for people who have `make`.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*cmd: str) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(list(cmd), cwd=ROOT).returncode


def lint() -> int:
    return run(PY, "-m", "ruff", "check", ".")


def typecheck() -> int:
    return run(PY, "-m", "mypy")


def test() -> int:
    return run(PY, "-m", "pytest", "-p", "no:cacheprovider")


def test_all() -> int:
    return run(PY, "-m", "pytest", "-m", "slow or not slow", "-p", "no:cacheprovider", "--cov=qeeg_pipeline",
               "--cov-report=term", "--cov-report=html:reports/coverage", "--cov-report=json:reports/coverage/coverage.json")


def docs() -> int:
    return run(PY, "scripts/gen_docs.py")


def docs_check() -> int:
    return run(PY, "scripts/gen_docs.py", "--check") or run(PY, "scripts/check_docs.py")


def workflow() -> int:
    return run(PY, "scripts/validate_n8n_workflow.py")


UNSAFE_DOM = re.compile(r"\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML\s*\(|document\.write\s*\(|\beval\s*\(|new\s+Function\s*\(")


def ui_guard() -> int:
    """The browser UI must never build markup from strings (XSS); this guard fails on any such API."""
    static = ROOT / "src" / "qeeg_pipeline" / "api" / "static"
    bad = []
    for p in sorted(static.rglob("*.js")):
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if UNSAFE_DOM.search(line):
                bad.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()}")
    print(f"ui-guard: {len(list(static.rglob('*.js')))} JS files scanned, {len(bad)} unsafe DOM call(s)")
    for b in bad:
        print("  UNSAFE", b)
    return 1 if bad else 0


def js_test() -> int:
    tests = sorted((ROOT / "src" / "qeeg_pipeline" / "api" / "static").rglob("*.test.mjs"))
    if not tests:
        print("js-test: no JS unit tests")
        return 0
    if shutil.which("node") is None:
        print("js-test: node is not installed - skipped (the Python UI tests still run)")
        return 0
    return run("node", "--test", *[str(t.relative_to(ROOT)) for t in tests])


def demo() -> int:
    return run(PY, "start.py", *sys.argv[2:])


def check() -> int:
    steps: list[tuple[str, Callable[[], int]]] = [("lint", lint), ("typecheck", typecheck), ("docs-check", docs_check),
                                                  ("workflow", workflow), ("ui-guard", ui_guard), ("js-test", js_test),
                                                  ("test", test)]
    results = []
    for name, fn in steps:
        t0 = time.perf_counter()
        code = fn()
        results.append((name, code, time.perf_counter() - t0))
    print("\n| step | result | seconds |\n|---|---|---|")
    for name, code, secs in results:
        print(f"| {name} | {'pass' if code == 0 else 'FAIL'} | {secs:.1f} |")
    failed = [n for n, c, _ in results if c]
    print("check:", "all passed" if not failed else "FAILED: " + ", ".join(failed))
    return 1 if failed else 0


TASKS: dict[str, Callable[[], int]] = {
    "check": check, "lint": lint, "typecheck": typecheck, "test": test, "test-all": test_all, "docs": docs,
    "docs-check": docs_check, "workflow": workflow, "ui-guard": ui_guard, "js-test": js_test, "demo": demo,
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        print(__doc__)
        print("tasks:", ", ".join(TASKS))
        return 2
    return TASKS[sys.argv[1]]()


if __name__ == "__main__":
    sys.exit(main())
