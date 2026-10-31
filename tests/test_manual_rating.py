"""WU-51: the manual-rating harness - simulated raters are always watermarked and can never pass as real ones."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

from qeeg_pipeline.biotypes import load_registry
from qeeg_pipeline.paths import REPO_ROOT

_spec = importlib.util.spec_from_file_location("manual_rating_template", REPO_ROOT / "scripts" / "manual_rating_template.py")
mrt = importlib.util.module_from_spec(_spec)
sys.modules["manual_rating_template"] = mrt
_spec.loader.exec_module(mrt)


def _packet(tmp_path: Path) -> Path:
    ids = load_registry().ids
    pk = tmp_path / "rating_packet_x"
    pk.mkdir()
    pd.DataFrame([{"item_id": f"item{i:03d}", "subject_id": f"sub-{i}", "automated_class": ids[i % len(ids)],
                   "reference_class": ids[i % len(ids)]} for i in range(1, 13)]).to_csv(pk / "key.csv", index=False)
    return pk


def test_simulated_results_are_watermarked(tmp_path: Path) -> None:
    pk = _packet(tmp_path)
    assert mrt.main(["simulate", "--packet", str(pk), "--raters", "3", "--accuracy", "0.7", "--seed", "1"]) == 0
    res = json.loads((pk / "results_simulated.json").read_text(encoding="utf-8"))
    assert res["simulated"] is True and res["watermark"] == "SIMULATED RATERS - NOT CLINICAL DATA"
    assert set(res["per_rater"]) == {"SIM-1", "SIM-2", "SIM-3"} and res["inter_rater"]["statistic"] == "fleiss"
    md = (pk / "results_simulated.md").read_text(encoding="utf-8")
    assert md.startswith("# SIMULATED RATERS - NOT CLINICAL DATA")
    assert not (pk / "results.json").exists()                 # never written under the real-results name


def test_ingest_refuses_simulated_sheets_and_accepts_real_ones(tmp_path: Path) -> None:
    pk = _packet(tmp_path)
    mrt.main(["simulate", "--packet", str(pk), "--raters", "2", "--seed", "2"])
    assert mrt.main(["ingest", "--packet", str(pk), "--sheets", str(pk / "simulated_sheets.csv")]) == 2
    key = pd.read_csv(pk / "key.csv")
    real = pd.DataFrame([{"item_id": r.item_id, "rater_id": rid, "chosen_class": r.reference_class, "seconds": 200.0}
                         for rid in ("R1", "R2") for r in key.itertuples()])
    real.to_csv(tmp_path / "r.csv", index=False)
    assert mrt.main(["ingest", "--packet", str(pk), "--sheets", str(tmp_path / "r.csv")]) == 0
    res = json.loads((pk / "results.json").read_text(encoding="utf-8"))
    assert res["simulated"] is False and res["watermark"] is None
    assert res["inter_rater"]["statistic"] == "cohen" and res["inter_rater"]["kappa"] == 1.0
    assert all(v["agreement_with_automated"] == 1.0 for v in res["per_rater"].values())
