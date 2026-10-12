"""WU-02: typed config loading, inheritance, overrides, validation messages and stable hashing."""
from __future__ import annotations

from pathlib import Path

import pytest

from qeeg_pipeline.config import ConfigError, ProjectConfig, config_hash, load_config
from qeeg_pipeline.config.schema import _read_yaml, deep_merge


def test_base_configs_validate() -> None:
    cfg = load_config()
    assert isinstance(cfg, ProjectConfig)
    assert cfg.model.n_classes == 6
    assert cfg.profile is None


def test_profile_overlay_fills_undecided_values() -> None:
    base = load_config()
    dev = load_config(profile="synthetic_dev")
    assert base.preprocess.target_fs is None and dev.preprocess.target_fs == 250.0
    assert dev.profile == "synthetic_dev"
    assert dev.data.montage == base.data.montage  # overlay does not touch the montage


def test_identical_configs_identical_hash_and_change_alters_it() -> None:
    a, b = load_config(profile="synthetic_dev"), load_config(profile="synthetic_dev")
    assert a.hash == b.hash and len(a.hash) == 12
    c = load_config(profile="synthetic_dev", overrides={"preprocess.epoch.length_s": 4.0})
    assert c.hash != a.hash
    assert c.preprocess.epoch.length_s == 4.0


def test_string_overrides_are_yaml_parsed() -> None:
    cfg = load_config(profile="synthetic_dev", overrides=["train.batch_size=8", "train.device=cpu"])
    assert cfg.train.batch_size == 8 and cfg.train.device == "cpu"


def test_invalid_value_gives_useful_message() -> None:
    with pytest.raises(ConfigError) as exc:
        load_config(profile="synthetic_dev", overrides={"preprocess.epoch.overlap_s": 5.0})
    assert "overlap_s" in str(exc.value) and "length_s" in str(exc.value)


def test_unknown_key_is_rejected() -> None:
    with pytest.raises(ConfigError) as exc:
        load_config(overrides={"preprocess.bandpas_hz": [1, 45]})
    assert "bandpas_hz" in str(exc.value)


def test_bandpass_must_be_ordered_pair() -> None:
    with pytest.raises(ConfigError, match="bandpass_hz"):
        load_config(overrides={"preprocess.bandpass_hz": [45.0, 1.0]})


def test_yaml_inheritance_and_cycle(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text("a: 1\nnested: {x: 1, y: 2}\n", encoding="utf-8")
    (tmp_path / "child.yaml").write_text("_base: base.yaml\nnested: {y: 3}\nb: 2\n", encoding="utf-8")
    merged = _read_yaml(tmp_path / "child.yaml")
    assert merged == {"a": 1, "b": 2, "nested": {"x": 1, "y": 3}}

    (tmp_path / "loop1.yaml").write_text("_base: loop2.yaml\n", encoding="utf-8")
    (tmp_path / "loop2.yaml").write_text("_base: loop1.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="circular"):
        _read_yaml(tmp_path / "loop1.yaml")


def test_deep_merge_replaces_lists_and_scalars() -> None:
    out = deep_merge({"l": [1, 2], "s": 1, "m": {"k": 1}}, {"l": [9], "m": {"j": 2}})
    assert out == {"l": [9], "s": 1, "m": {"k": 1, "j": 2}}


def test_config_hash_is_order_independent() -> None:
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_missing_config_dir_is_clear(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(config_dir=tmp_path)
