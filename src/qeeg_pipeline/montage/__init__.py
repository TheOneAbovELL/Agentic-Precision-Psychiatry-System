"""Montage registry and channel mapping: the single source of truth for channel layout."""
from qeeg_pipeline.montage.core import (  # noqa: F401
    ChannelMapping,
    ChannelMappingError,
    Montage,
    MontageError,
    dig_montage,
    list_montages,
    load_montage,
    map_channels,
    normalise_name,
    reduce_montage,
)
