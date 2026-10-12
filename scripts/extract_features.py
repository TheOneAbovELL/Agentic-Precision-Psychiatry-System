"""Extract features for a preprocessed cohort and draw the Gate D sanity plots.

    python scripts/extract_features.py --cohort synthetic_std19 --montage std19_1020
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
import pandas as pd  # noqa: E402

from qeeg_pipeline.config import load_config  # noqa: E402
from qeeg_pipeline.features.assembly import extract_cohort_features, load_subject_features  # noqa: E402
from qeeg_pipeline.montage import load_montage  # noqa: E402
from qeeg_pipeline.utils.diskguard import check_disk_budget  # noqa: E402
from qeeg_pipeline.utils.logging_utils import setup_logging  # noqa: E402


def plots(feat_dir: Path, report_dir: Path, montage, label: str) -> list[Path]:
    index = pd.read_csv(feat_dir / "features_index.csv")
    index = index[index["status"] == "ok"]
    feats = {r["subject_id"]: load_subject_features(feat_dir / r["path"]) for _, r in index.iterrows()}
    groups = dict(zip(index["subject_id"], index["group"].fillna("")))
    archetypes = sorted(set(groups.values()))
    report_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    any_sf = next(iter(feats.values()))
    bands = [n[4:] for n in any_sf.node_names if n.startswith("rel_")]

    # 1) relative band power per region per archetype (bar plot, "topography-style")
    regions = list(montage.regions)
    if bands and regions:
        fig, axes = plt.subplots(1, len(bands), figsize=(3.2 * len(bands), 3.6), sharey=True)
        width = 0.8 / max(len(archetypes), 1)
        for bi, (ax, band) in enumerate(zip(np.atleast_1d(axes), bands)):
            col = any_sf.node_names.index(f"rel_{band}")
            for ai, arch in enumerate(archetypes):
                vals = []
                for region in regions:
                    idx = [montage.index(c) for c in montage.regions[region]]
                    per_subject = [feats[s].node[:, idx, col].mean() for s, g in groups.items() if g == arch]
                    vals.append(np.mean(per_subject))
                ax.bar(np.arange(len(regions)) + ai * width, vals, width, label=arch)
            ax.set_xticks(np.arange(len(regions)) + 0.4 - width / 2), ax.set_xticklabels(regions, rotation=45, fontsize=7)
            ax.set_title(f"rel {band}", fontsize=9), ax.grid(alpha=0.3, axis="y")
        np.atleast_1d(axes)[0].set_ylabel("relative power"), np.atleast_1d(axes)[0].legend(fontsize=6)
        fig.suptitle(f"{label} – mean relative band power by region and archetype – {montage.name} – PLUMBING CHECK ONLY", fontsize=9)
        fig.tight_layout()
        p = report_dir / f"{label}_bandpower_by_archetype_{montage.name}.png"
        fig.savefig(p, dpi=110), plt.close(fig), written.append(p)

    # 2) mean connectivity matrix per archetype (alpha band, or the first band)
    if any_sf.band_names:
        band = "alpha" if "alpha" in any_sf.band_names else any_sf.band_names[0]
        bi = any_sf.band_names.index(band)
        fig, axes = plt.subplots(1, len(archetypes), figsize=(2.6 * len(archetypes), 3.0))
        mats = {a: np.mean([feats[s].conn[:, bi].mean(axis=0) for s, g in groups.items() if g == a], axis=0) for a in archetypes}
        vmax = max(np.percentile(m, 99) for m in mats.values())
        for ax, arch in zip(np.atleast_1d(axes), archetypes):
            im = ax.imshow(mats[arch], vmin=0, vmax=vmax, cmap="viridis")
            ax.set_title(arch, fontsize=8), ax.set_xticks([]), ax.set_yticks([])
        fig.colorbar(im, ax=np.atleast_1d(axes).tolist(), shrink=0.8)
        fig.suptitle(f"{label} – mean {any_sf.connectivity_measure} {band} connectivity per archetype – {montage.name} "
                     f"(channels in montage order) – PLUMBING CHECK ONLY", fontsize=8)
        p = report_dir / f"{label}_connectivity_by_archetype_{montage.name}.png"
        fig.savefig(p, dpi=110), plt.close(fig), written.append(p)

    # 3) nonlinear feature distributions per archetype
    nl = [n for n in ("sample_entropy", "higuchi_fd", "hjorth_complexity", "hjorth_mobility") if n in any_sf.node_names]
    if nl:
        fig, axes = plt.subplots(1, len(nl), figsize=(3.2 * len(nl), 3.4))
        for ax, name in zip(np.atleast_1d(axes), nl):
            col = any_sf.node_names.index(name)
            data = [[feats[s].node[:, :, col].mean() for s, g in groups.items() if g == a] for a in archetypes]
            ax.boxplot(data, tick_labels=[a.replace("archetype_", "a") for a in archetypes])
            ax.set_title(name, fontsize=9), ax.grid(alpha=0.3, axis="y")
        fig.suptitle(f"{label} – nonlinear features (subject means) per archetype – {montage.name} – PLUMBING CHECK ONLY", fontsize=9)
        fig.tight_layout()
        p = report_dir / f"{label}_nonlinear_by_archetype_{montage.name}.png"
        fig.savefig(p, dpi=110), plt.close(fig), written.append(p)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--profile", default="synthetic_dev")
    ap.add_argument("--montage", default=None)
    ap.add_argument("--label", default="SYNTHETIC")
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args(argv)

    setup_logging("INFO")
    cfg = load_config(profile=args.profile, overrides=args.override)
    montage = load_montage(args.montage or cfg.data.montage)
    processed = cfg.resolve(cfg.data.processed_dir) / args.cohort
    out = processed / "features"
    subjects = pd.read_csv(cfg.resolve(cfg.data.metadata_dir) / args.cohort / "subjects.csv")
    groups = dict(zip(subjects["subject_id"].astype(str), subjects["group"].fillna("").astype(str)))
    extract_cohort_features(processed, cfg, montage, out, groups=groups)
    summary = json.loads((out / "features_summary.json").read_text(encoding="utf-8"))
    print(json.dumps({k: v for k, v in summary.items() if k != "node_names"}, indent=1))
    for p in plots(out, cfg.resolve("reports/features"), montage, args.label):
        print("wrote", p)
    logging.info("repository data size now %.1f MB", check_disk_budget())
    return 0 if summary["n_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
