"""D-021 regression: the preprocessing and feature hashes follow the montage CONTENT actually used.

Before v1 the preprocessing hash contained only ``data.montage`` (a name), so (a) editing a montage YAML
without renaming it left every cached artifact looking valid, and (b) a script that passed another montage
than ``data.montage`` (``preprocess_cohort.py --montage std32_1010`` with the 19-channel default) stamped the
32-channel data with the 19-channel hash.
"""
from __future__ import annotations

import dataclasses

import pytest

from qeeg_pipeline.config import load_config
from qeeg_pipeline.montage import load_montage


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="synthetic_dev")


def test_hash_depends_on_the_montage_used_not_the_configured_name(cfg) -> None:
    m19, m32 = load_montage("std19_1020"), load_montage("std32_1010")
    assert cfg.preprocess_hash_for(m19) != cfg.preprocess_hash_for(m32)
    assert cfg.preprocess_hash == cfg.preprocess_hash_for(load_montage(cfg.data.montage))


@pytest.mark.parametrize("field, value", [
    ("aliases", {"T7": "T3", "T8": "T4", "P7": "T5"}),            # one alias removed
    ("position_names", {"T3": "T7"}),                              # interpolation positions change
    ("position_template", "standard_1020"),
])
def test_editing_signal_content_without_renaming_changes_the_preprocess_hash(cfg, field: str, value) -> None:
    m = load_montage("std19_1020")
    edited = dataclasses.replace(m, **{field: value})
    assert edited.name == m.name
    assert cfg.preprocess_hash_for(edited) != cfg.preprocess_hash_for(m)
    assert cfg.features_hash_for(edited) == cfg.features_hash_for(m)       # regions/pairs untouched


def test_channel_order_changes_both_hashes_via_signal_and_channel_hash(cfg) -> None:
    m = load_montage("test8")
    reordered = dataclasses.replace(m, channels=tuple(reversed(m.channels)))
    assert cfg.preprocess_hash_for(reordered) != cfg.preprocess_hash_for(m)
    assert reordered.channel_hash != m.channel_hash


def test_editing_regions_or_pairs_changes_only_the_features_hash(cfg) -> None:
    m = load_montage("std19_1020")
    fewer_regions = dataclasses.replace(m, regions={k: v for k, v in m.regions.items() if k != "temporal"})
    fewer_pairs = dataclasses.replace(m, homologous_pairs=m.homologous_pairs[:-1])
    for edited in (fewer_regions, fewer_pairs):
        assert cfg.features_hash_for(edited) != cfg.features_hash_for(m)
        assert cfg.preprocess_hash_for(edited) == cfg.preprocess_hash_for(m)


def test_unrelated_config_changes_leave_both_hashes_alone(cfg) -> None:
    m = load_montage("std19_1020")
    other = load_config(profile="synthetic_dev", overrides={"api.port": 9001, "train.max_epochs": 3})
    assert other.preprocess_hash_for(m) == cfg.preprocess_hash_for(m)
    assert other.features_hash_for(m) == cfg.features_hash_for(m)
    changed = load_config(profile="synthetic_dev", overrides={"features.connectivity.measure": "coh"})
    assert changed.features_hash_for(m) != cfg.features_hash_for(m)
