"""Build the FastAPI app from the config for uvicorn:

    uvicorn qeeg_pipeline.api.main:app --host 127.0.0.1 --port 8000

Environment: QEEG_PROFILE (default synthetic_dev), QEEG_OVERRIDES (semicolon-separated dotted overrides,
e.g. "api.checkpoint_path=experiments/<run>/cnn+gcn+transformer_final_best.pt").
"""
from __future__ import annotations

import os

from qeeg_pipeline.api.app import create_app
from qeeg_pipeline.config import load_config
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.utils.logging_utils import setup_logging

setup_logging(os.environ.get("QEEG_LOG_LEVEL", "INFO"))
_overrides = [o for o in os.environ.get("QEEG_OVERRIDES", "").split(";") if o.strip()]
cfg = load_config(profile=os.environ.get("QEEG_PROFILE", "synthetic_dev"), overrides=_overrides)
montage = load_montage(cfg.data.montage)
app = create_app(cfg, montage)
