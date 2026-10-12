"""Write docs/openapi.json from the FastAPI app (no checkpoint needed)."""
import json
from pathlib import Path

from qeeg_pipeline.api.app import create_app
from qeeg_pipeline.config import load_config
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.paths import REPO_ROOT

if __name__ == "__main__":
    cfg = load_config(profile="synthetic_dev")
    app = create_app(cfg, load_montage(cfg.data.montage))
    out = REPO_ROOT / "docs" / "openapi.json"
    out.write_text(json.dumps(app.openapi(), indent=1), encoding="utf-8")
    print("wrote", out.relative_to(REPO_ROOT), "with", len(app.openapi()["paths"]), "paths")
