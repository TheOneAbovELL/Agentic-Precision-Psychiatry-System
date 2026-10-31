"""Build the cortical-node operator (D-033) for one or more montages and store it under configs/cortical/.

    python scripts/build_cortical_operator.py --montage std32_1010 [--montage std19_1020] [--profile protocol_32ch]

Needs the MNE fsaverage template (``python start.py --setup-anatomy``) and nibabel; takes a few minutes per montage
(the BEM forward model dominates). The result is a small file that is committed, so nothing else needs anatomy.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from qeeg_pipeline.config import load_config
from qeeg_pipeline.cortical import build_operator, fsaverage_dir, operator_file, save_operator
from qeeg_pipeline.montage import load_montage


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--montage", action="append", required=True, help="montage name (repeatable)")
    ap.add_argument("--profile", default="protocol_32ch", help="profile whose features.cortical settings are used")
    ap.add_argument("--download", action="store_true", help="download the fsaverage template if it is missing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(profile=args.profile).features.cortical
    fs = fsaverage_dir(download=args.download)
    if fs is None:
        print("fsaverage template not found; rerun with --download (one-time ~430 MB) or run `python start.py --setup-anatomy`",
              file=sys.stderr)
        return 2
    for name in args.montage:
        m = load_montage(name)
        op = build_operator(m, cfg, fs)
        path = save_operator(op, operator_file(m, cfg))
        print(json.dumps({"montage": name, "file": str(path), **op.describe(), "rank": op.meta["rank"],
                          "seconds": op.meta["built_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
