"""Write docs/feature_dictionary.md from the feature registry."""
from pathlib import Path

from qeeg_pipeline.features.registry import feature_dictionary_markdown
from qeeg_pipeline.paths import REPO_ROOT

if __name__ == "__main__":
    out: Path = REPO_ROOT / "docs" / "feature_dictionary.md"
    out.write_text(feature_dictionary_markdown(), encoding="utf-8")
    print("wrote", out.relative_to(REPO_ROOT))
