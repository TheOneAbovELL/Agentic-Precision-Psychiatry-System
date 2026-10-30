"""Generated documents are current: feature dictionary, config reference, OpenAPI and the n8n export.

The same check runs in `python scripts/tasks.py check` and in pre-commit; having it in pytest means a stale
document also fails the plain test run.
"""
from __future__ import annotations

import importlib.util

from qeeg_pipeline.config.reference import config_reference_markdown
from qeeg_pipeline.paths import REPO_ROOT


def _gen_docs():
    spec = importlib.util.spec_from_file_location("gen_docs", REPO_ROOT / "scripts" / "gen_docs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_generated_documents_are_current(capsys) -> None:
    assert _gen_docs().main(["--check"]) == 0, capsys.readouterr().out


def test_config_reference_lists_every_stage_and_new_options() -> None:
    md = config_reference_markdown()
    for stage in ("data.", "preprocess.", "features.", "model.", "train.", "agent.", "api.", "synthetic."):
        assert f"| `{stage}" in md, stage
    assert "| `api.max_runs` |" in md and "| `model.branches` |" in md
