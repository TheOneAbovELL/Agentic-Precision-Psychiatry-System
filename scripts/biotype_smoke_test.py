"""End-to-end check of the circuit pipeline on a SYNTHETIC recording (no patient data, no ICMR file).

    python scripts/biotype_smoke_test.py [--recording data/demo/SYNTHETIC_demo_31ch.edf] [--out docs/biotype_replication/smoke_test.json]

recording -> same preprocessing as the app -> cortical regions -> circuit scores (both connectivity measures) -> split-half
scores -> result record. It proves the chain runs and is deterministic; the numbers have no meaning (synthetic signal).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from qeeg_pipeline.circuits import load_protocol
from qeeg_pipeline.circuits.pipeline import recording_scores, scores_from_epochs, split_halves
from qeeg_pipeline.config import load_config
from qeeg_pipeline.cortical import get_operator
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.paths import REPO_ROOT
from qeeg_pipeline.preprocessing.pipeline import load_processed


def run(recording: Path, profile: str = "ds_icmr", montage_name: str = "ds_icmr_31ch") -> dict:
    cfg = load_config(profile=profile)
    montage = load_montage(montage_name)
    protocol = load_protocol()
    work = REPO_ROOT / "data" / "interim" / "biotype_smoke"
    out: dict = {"protocol_sha": protocol.sha, "montage": montage_name, "synthetic": True, "measures": {}}
    t0 = time.perf_counter()
    first = recording_scores(recording, cfg, montage, protocol, subject_id="smoke", work_dir=work, synthetic=True)
    out["preprocess_and_score_s"] = round(time.perf_counter() - t0, 1)
    out["n_epochs"] = first.n_epochs
    epochs, meta = load_processed(work / "smoke.npz")
    op = get_operator(montage, cfg.features.cortical)
    for measure in protocol.resting_measures["candidates"]:
        t1 = time.perf_counter()
        full = scores_from_epochs(epochs, meta["sfreq"], op, protocol, subject_id="smoke", measure=measure)
        again = scores_from_epochs(epochs, meta["sfreq"], op, protocol, subject_id="smoke", measure=measure)
        a, b = split_halves(epochs)
        ha = scores_from_epochs(a, meta["sfreq"], op, protocol, measure=measure).circuit_raw
        hb = scores_from_epochs(b, meta["sfreq"], op, protocol, measure=measure).circuit_raw
        out["measures"][measure] = {
            "seconds": round(time.perf_counter() - t1, 1),
            "deterministic": bool(np.allclose(full.circuit_raw.to_numpy(), again.circuit_raw.to_numpy(), equal_nan=True)),
            "finite": bool(np.isfinite(full.circuit_raw.to_numpy()).all()),
            "circuit_raw": {c: {k: round(float(v), 4) for k, v in row.items()} for c, row in full.circuit_raw.to_dict("index").items()},
            "split_half_max_abs_difference": round(float(np.nanmax(np.abs(ha.to_numpy() - hb.to_numpy()))), 4),
            "fm_theta_log10": round(full.fm_theta, 4) if full.fm_theta is not None else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recording", default="data/demo/SYNTHETIC_demo_31ch.edf")
    ap.add_argument("--out", default="docs/biotype_replication/smoke_test.json")
    args = ap.parse_args()
    rec = Path(args.recording)
    rec = rec if rec.is_absolute() else REPO_ROOT / rec
    result = run(rec)
    dest = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
