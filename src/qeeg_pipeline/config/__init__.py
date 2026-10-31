"""Typed configuration: Pydantic models validated from configs/*.yaml with profile overlays."""
from qeeg_pipeline.config.schema import (  # noqa: F401
    ConfigError,
    ProjectConfig,
    config_hash,
    deep_merge,
    load_config,
)
