"""Write a SYNTHETIC demo recording on the ICMR cap (31 channels, 1000 Hz, 150 s) for trying the app without patient data.

    python scripts/make_demo_recording.py          # -> data/demo/SYNTHETIC_demo_31ch.edf

The file carries the generator's SYNTHETIC header mark, so every output is flagged synthetic. It shows that the workflow
runs; the prediction it produces means nothing. Needs the ICMR montage (`python scripts/prepare_icmr.py` + a check), or
pass --montage std32_1010 for the 32-channel protocol model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from qeeg_pipeline.config import load_config
from qeeg_pipeline.data.synthetic import generate_subject, subject_seed, to_raw
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.paths import REPO_ROOT


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--montage", default="ds_icmr_31ch")
    ap.add_argument("--duration", type=float, default=150.0)
    ap.add_argument("--out", default="data/demo/SYNTHETIC_demo_31ch.edf")
    args = ap.parse_args()
    cfg = load_config(profile="synthetic_protocol32")
    m = load_montage(args.montage)
    data, _ = generate_subject(cfg.synthetic, m, cfg.synthetic.archetypes[0], subject_seed(2026, 0, 0), fs=1000.0,
                               duration_s=args.duration)
    out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    to_raw(data, m, 1000.0, cfg.synthetic.meas_date).export(out, fmt="edf", overwrite=True, verbose="ERROR")
    print(f"wrote {out} ({args.duration:g} s, {m.n_channels} channels, SYNTHETIC)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
