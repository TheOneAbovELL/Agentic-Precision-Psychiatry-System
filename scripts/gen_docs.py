"""Regenerate every generated document, or check that the committed copies are current.

    python scripts/gen_docs.py            # write docs/feature_dictionary.md, docs/config_reference.md,
                                          # docs/openapi.json, docs/participants_data_dictionary.md and
                                          # orchestration/n8n/qeeg_pipeline_automation.json
    python scripts/gen_docs.py --check    # exit 1 (and name the files) if any committed copy is stale

The sources of truth are code: the feature registry, the config schema, the FastAPI app and the n8n workflow
generator. The check runs in ``scripts/tasks.py check`` and in pre-commit, so a stale document cannot be committed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable

from qeeg_pipeline.paths import REPO_ROOT


def feature_dictionary() -> str:
    from qeeg_pipeline.features.registry import feature_dictionary_markdown
    return feature_dictionary_markdown()


def config_reference() -> str:
    from qeeg_pipeline.config.reference import config_reference_markdown
    return config_reference_markdown()


def openapi() -> str:
    from qeeg_pipeline.api.app import create_app
    from qeeg_pipeline.config import load_config
    from qeeg_pipeline.montage import load_montage
    cfg = load_config(profile="synthetic_dev")
    return json.dumps(create_app(cfg, load_montage(cfg.data.montage)).openapi(), indent=1)


def participants_dictionary() -> str:
    from qeeg_pipeline.data.participants import data_dictionary_markdown
    return data_dictionary_markdown()


def n8n_workflow() -> str:
    spec = importlib.util.spec_from_file_location("build_n8n_workflow", REPO_ROOT / "scripts" / "build_n8n_workflow.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return json.dumps(mod.doc, indent=2) + "\n"


TARGETS: dict[str, Callable[[], str]] = {
    "docs/feature_dictionary.md": feature_dictionary,
    "docs/config_reference.md": config_reference,
    "docs/openapi.json": openapi,
    "docs/participants_data_dictionary.md": participants_dictionary,
    "orchestration/n8n/qeeg_pipeline_automation.json": n8n_workflow,
}


def _normalise(text: str) -> str:
    return text.replace("\r\n", "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare instead of writing; exit 1 if stale")
    args = ap.parse_args(argv)
    stale = []
    for rel, render in TARGETS.items():
        path = REPO_ROOT / rel
        text = render()
        if args.check:
            current = path.read_text(encoding="utf-8") if path.exists() else ""
            if _normalise(current) != _normalise(text):
                stale.append(rel)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            print("wrote", rel)
    if args.check:
        for rel in stale:
            print(f"STALE {rel} - run: python scripts/gen_docs.py")
        print(f"generated documents: {len(TARGETS) - len(stale)}/{len(TARGETS)} current")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
