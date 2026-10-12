"""Preprocess a validated cohort and write QC outputs and plots.

    python scripts/preprocess_cohort.py --cohort synthetic_std19 --montage std19_1020
    python scripts/preprocess_cohort.py --cohort synthetic_std32_small --montage std32_1010 --limit 6

Reads data/metadata/<cohort>/subjects.csv and data/raw/<cohort>/, writes data/processed/<cohort>/ and
reports/preprocessing/SYNTHETIC_*_<montage>.png.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qeeg_pipeline.config import load_config  # noqa: E402
from qeeg_pipeline.montage import load_montage  # noqa: E402
from qeeg_pipeline.preprocessing.pipeline import preprocess_cohort  # noqa: E402
from qeeg_pipeline.utils.diskguard import check_disk_budget  # noqa: E402
from qeeg_pipeline.utils.logging_utils import setup_logging  # noqa: E402


def plots(processed: Path, report_dir: Path, montage_name: str, label: str) -> list[Path]:
    qcs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(processed.glob("*_qc.json"))]
    ok = [q for q in qcs if q["status"] == "ok" and q["psd_before"]]
    report_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if ok:
        f = np.array(ok[0]["psd_before"]["freqs_hz"])
        before = np.array([q["psd_before"]["psd_uv2_hz"] for q in ok])
        after = np.array([q["psd_after"]["psd_uv2_hz"] for q in ok])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.semilogy(f, before.mean(0), label="after filter (before bad-ch/ICA)", lw=1.5)
        ax.semilogy(f, after.mean(0), label="after interpolation + reference + ICA", lw=1.5)
        ax.fill_between(f, np.percentile(after, 10, 0), np.percentile(after, 90, 0), alpha=0.2)
        ax.set_xlabel("Hz"), ax.set_ylabel("mean PSD (µV²/Hz)"), ax.grid(alpha=0.3), ax.legend(fontsize=8)
        ax.set_title(f"{label} – mean PSD over {len(ok)} subjects – {montage_name} – PLUMBING CHECK ONLY", fontsize=9)
        fig.tight_layout()
        p = report_dir / f"{label}_before_after_psd_{montage_name}.png"
        fig.savefig(p, dpi=110), plt.close(fig)
        written.append(p)
    if qcs:
        ids = [q["subject_id"] for q in qcs]
        kept = [q["epochs_kept"] or 0 for q in qcs]
        dropped = [q["epochs_dropped"] or 0 for q in qcs]
        interp = [len(q["channels_interpolated"]) for q in qcs]
        ica = [len(q["ica_removed"]) for q in qcs]
        fig, axes = plt.subplots(3, 1, figsize=(max(7, 0.18 * len(ids)), 7), sharex=True)
        x = np.arange(len(ids))
        axes[0].bar(x, kept, label="kept"), axes[0].bar(x, dropped, bottom=kept, label="dropped")
        axes[0].set_ylabel("epochs"), axes[0].legend(fontsize=8)
        axes[1].bar(x, interp, color="tab:orange"), axes[1].set_ylabel("ch interpolated")
        axes[2].bar(x, ica, color="tab:green"), axes[2].set_ylabel("ICA comps removed")
        axes[2].set_xticks(x), axes[2].set_xticklabels(ids, rotation=90, fontsize=6)
        rejected = [i for i, q in enumerate(qcs) if q["status"] != "ok"]
        for i in rejected:
            for ax in axes:
                ax.axvspan(i - 0.5, i + 0.5, color="red", alpha=0.15)
        fig.suptitle(f"{label} – per-subject QC – {montage_name} ({len(rejected)} rejected, red)", fontsize=9)
        fig.tight_layout()
        p = report_dir / f"{label}_qc_overview_{montage_name}.png"
        fig.savefig(p, dpi=110), plt.close(fig)
        written.append(p)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, help="cohort folder name under data/raw and data/metadata")
    ap.add_argument("--profile", default="synthetic_dev")
    ap.add_argument("--montage", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--label", default="SYNTHETIC", help="prefix for report files")
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args(argv)

    setup_logging("INFO")
    cfg = load_config(profile=args.profile, overrides=args.override)
    montage = load_montage(args.montage or cfg.data.montage)
    subjects = cfg.resolve(cfg.data.metadata_dir) / args.cohort / "subjects.csv"
    raw_dir = cfg.resolve(cfg.data.raw_dir) / args.cohort
    out = cfg.resolve(cfg.data.processed_dir) / args.cohort
    summary = preprocess_cohort(subjects, raw_dir, cfg, montage, out, limit=args.limit)
    totals = json.loads((out / "qc_summary.json").read_text(encoding="utf-8"))
    print(json.dumps({k: v for k, v in totals.items() if k != "rejected"}, indent=1))
    for p in plots(out, cfg.resolve("reports/preprocessing"), montage.name, args.label):
        print("wrote", p)
    size = check_disk_budget()
    logging.info("repository data size now %.1f MB", size)
    return 0 if totals["n_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
