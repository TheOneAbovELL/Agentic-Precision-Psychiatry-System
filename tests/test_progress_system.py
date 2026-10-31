"""The progress system itself is tested: status.json is well-formed and the dashboard renders."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import status as status_mod  # noqa: E402

VALID_STATUSES = set(status_mod.STATUS_ICON)
VALID_GATE_RESULTS = set(status_mod.GATE_RESULTS)


@pytest.fixture()
def status_data() -> dict:
    return json.loads((ROOT / "docs" / "progress" / "status.json").read_text(encoding="utf-8"))


def test_work_unit_ids_are_contiguous_and_unique(status_data: dict) -> None:
    """Units are numbered WU-01..WU-N without gaps or repeats (the sprint's 33 plus later blocks)."""
    ids = [u["id"] for u in status_data["work_units"]]
    assert ids == [f"WU-{i:02d}" for i in range(1, len(ids) + 1)]
    assert len(ids) >= 33                      # the original sprint's units are never dropped


def test_blocks_gates_and_statuses_are_consistent(status_data: dict) -> None:
    blocks = status_data["blocks"]
    assert set("ABCDEF") <= set(blocks)        # the six passed sprint gates stay on record
    for u in status_data["work_units"]:
        assert u["status"] in VALID_STATUSES, u
        assert u["block"] in blocks, u
    gate_ids = [g["id"] for g in status_data["gates"]]
    assert len(gate_ids) == len(set(gate_ids)) and set(gate_ids) <= set(blocks)
    for g in status_data["gates"]:
        assert g["result"] in VALID_GATE_RESULTS, g
        if g["result"] == "pass":
            assert g.get("evidence"), f"gate {g['id']} passed without evidence"
    assert {g["id"]: g["result"] for g in status_data["gates"] if g["id"] in "ABCDEF"} == dict.fromkeys("ABCDEF", "pass")


def test_dashboard_renders_all_units(status_data: dict) -> None:
    md = status_mod.render(status_data)
    for u in status_data["work_units"]:
        assert u["id"] in md
    assert "## Gates" in md and "## Next three units" in md


def test_measure_disk_returns_total() -> None:
    sizes = status_mod.measure_disk()
    assert "total" in sizes and sizes["total"] >= 0
    assert sizes["total"] == pytest.approx(sum(v for k, v in sizes.items() if k != "total"), abs=0.05)


def test_dashboard_is_current(status_data: dict) -> None:
    """The committed dashboard must match status.json (guards against stale hand edits)."""
    md = (ROOT / "docs" / "progress" / "STATUS_DASHBOARD.md").read_text(encoding="utf-8")
    for u in status_data["work_units"]:
        assert f"| {u['id']} | {u['block']} | {u['title']} | {status_mod.STATUS_ICON[u['status']]} {u['status']} |" in md
