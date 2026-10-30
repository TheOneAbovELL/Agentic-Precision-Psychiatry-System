"""WU-04: montage loading, channel mapping, reduction and the no-hard-coded-channel-count scan.

Every shape-sensitive test runs on all three shipped montages (8, 19 and 32 channels).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from qeeg_pipeline.montage import (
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
from qeeg_pipeline.paths import MONTAGE_DIR, REPO_ROOT

MONTAGES = ["test8", "std19_1020", "std32_1010"]


@pytest.fixture(params=MONTAGES)
def montage(request: pytest.FixtureRequest) -> Montage:
    return load_montage(request.param)


def test_all_three_montages_ship() -> None:
    assert set(MONTAGES) <= set(list_montages())


def test_channel_count_comes_from_yaml(montage: Montage) -> None:
    spec = yaml.safe_load((MONTAGE_DIR / f"{montage.name}.yaml").read_text(encoding="utf-8"))
    assert montage.n_channels == len(spec["channels"])
    assert montage.status in {"ASSUMED", "CONFIRMED", "TEST"}


def test_channel_hash_is_stable_and_order_sensitive(montage: Montage) -> None:
    again = load_montage(montage.name)
    assert montage.channel_hash == again.channel_hash
    reordered = Montage(name="r", channels=tuple(reversed(montage.channels)), status="TEST")
    assert reordered.channel_hash != montage.channel_hash


def test_every_channel_has_a_3d_position(montage: Montage) -> None:
    dig = dig_montage(montage)
    pos = dig.get_positions()["ch_pos"]
    assert set(pos) == set(montage.channels)


def test_pairs_and_regions_use_known_channels(montage: Montage) -> None:
    chans = set(montage.channels)
    for left, right in montage.homologous_pairs:
        assert {left, right} <= chans
    assert set().union(*montage.regions.values()) <= chans


@pytest.mark.parametrize(
    "raw, expected",
    [("EEG Fp1-REF", "FP1"), ("eeg fz", "FZ"), ("T7-LE", "T7"), ("  C3 ", "C3"), ("EEG_O2_A2", "O2")],
)
def test_normalise_name(raw: str, expected: str) -> None:
    assert normalise_name(raw) == expected


def test_mixed_case_and_aliases_map_correctly() -> None:
    m19 = load_montage("std19_1020")
    found = ["EEG Fp1-REF", "fp2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "Cz", "C4", "t8",
             "P7", "P3", "Pz", "P4", "P8", "O1", "O2", "ECG", "EOG"]
    res = map_channels(found, m19)
    assert res.ok, res.describe()
    assert res.mapping["T7"] == "T3" and res.mapping["P8"] == "T6" and res.mapping["EEG Fp1-REF"] == "Fp1"
    assert res.extra == ["ECG", "EOG"]
    assert res.found_in_montage_order()[:3] == ["EEG Fp1-REF", "fp2", "F7"]


def test_missing_channels_reported_precisely() -> None:
    m19 = load_montage("std19_1020")
    found = [c for c in m19.channels if c not in ("Cz", "O1")]
    res = map_channels(found, m19)
    assert res.missing == ["Cz", "O1"] and not res.ok
    with pytest.raises(ChannelMappingError) as exc:
        res.require(max_missing=1)
    assert "Cz" in str(exc.value) and "O1" in str(exc.value)
    res.require(max_missing=2)  # explicitly allowed


def test_duplicate_names_are_ambiguous() -> None:
    m19 = load_montage("std19_1020")
    res = map_channels(list(m19.channels) + ["t3", "T7"], m19)
    assert "T3" in res.duplicates and not res.ok


def test_reduce_32_to_19_keeps_target_order() -> None:
    m32, m19 = load_montage("std32_1010"), load_montage("std19_1020")
    keep = reduce_montage(m32, m19)
    assert keep == list(m19.channels)
    with pytest.raises(ChannelMappingError, match="missing"):
        reduce_montage(load_montage("test8"), m19)


def test_subset_keeps_structure() -> None:
    m32 = load_montage("std32_1010")
    sub = m32.subset(["Fp1", "Fp2", "O1", "O2"], new_name="four")
    assert sub.channels == ("Fp1", "Fp2", "O1", "O2")
    assert set(sub.pairs_present()) == {("Fp1", "Fp2"), ("O1", "O2")}
    assert set(sub.regions) == {"frontal", "occipital"}


def test_invalid_montages_raise() -> None:
    with pytest.raises(MontageError, match="no channels"):
        Montage(name="x", channels=())
    with pytest.raises(MontageError, match="duplicate"):
        Montage(name="x", channels=("Fp1", "fp1"))
    with pytest.raises(MontageError, match="alias"):
        Montage(name="x", channels=("Fp1",), aliases={"T7": "T3"})
    with pytest.raises(MontageError, match="not found"):
        load_montage("does_not_exist")


# ---- the section-3 contract scan -------------------------------------------------------------------
# Numeric tokens 19 or 32 in CODE (strings, docstrings and comments are not code). A line may opt out
# with the marker below when the number is provably not a channel count (e.g. 2**32 for a seed).
CHANNEL_COUNT_LITERALS = {"19", "32"}
OPT_OUT = "not-a-channel-count"
SCAN_DIRS = ["src/qeeg_pipeline", "scripts", "tests"]


def hard_coded_channel_counts(path: Path) -> list[str]:
    import io
    import tokenize

    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    hits = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.NUMBER and tok.string in CHANNEL_COUNT_LITERALS:
            line = lines[tok.start[0] - 1]
            if OPT_OUT not in line:
                rel = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path.name
                hits.append(f"{rel}:{tok.start[0]}: {line.strip()}")
    return hits


def test_no_hard_coded_channel_count_in_code() -> None:
    offenders = [h for d in SCAN_DIRS for p in (REPO_ROOT / d).rglob("*.py") for h in hard_coded_channel_counts(p)]
    assert not offenders, "literal channel count found:\n" + "\n".join(offenders)


def test_scanner_catches_a_literal(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text('x = 19\ny = "19 channels"\nz = 2**32  # not-a-channel-count\n', encoding="utf-8")
    hits = [h for h in hard_coded_channel_counts(bad)]
    assert len(hits) == 1 and hits[0].endswith("x = 19")
