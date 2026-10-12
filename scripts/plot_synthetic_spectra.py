"""Gate B plot: mean Welch PSD per archetype (all channels, and per montage region).

Output file names carry SYNTHETIC because nothing here is a research result.

    python scripts/plot_synthetic_spectra.py --raw-dir data/raw/synthetic_std19 --out reports/synthetic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import welch  # noqa: E402

from qeeg_pipeline.data.loader import load_recording  # noqa: E402
from qeeg_pipeline.montage import load_montage  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out", default="reports/synthetic")
    ap.add_argument("--fmax", type=float, default=45.0)
    args = ap.parse_args(argv)

    root = Path(args.raw_dir)
    meta = pd.read_csv(root / "metadata.csv")
    montage = load_montage(meta["montage"].iloc[0])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    psd_by_arch: dict[str, list[np.ndarray]] = {}
    freqs = None
    for _, row in meta.iterrows():
        raw, _ = load_recording(root / row["path"])
        data = raw.get_data() * 1e6
        f, p = welch(data, fs=raw.info["sfreq"], nperseg=int(2 * raw.info["sfreq"]), axis=-1)
        freqs = f
        psd_by_arch.setdefault(row["archetype"], []).append(p)
    assert freqs is not None
    sel = freqs <= args.fmax
    archetypes = sorted(psd_by_arch)
    regions = list(montage.regions)

    fig, axes = plt.subplots(1, 1 + len(regions), figsize=(4 * (1 + len(regions)), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for arch in archetypes:
        stack = np.stack(psd_by_arch[arch])            # (subjects, channels, freqs)
        axes[0].semilogy(freqs[sel], stack.mean(axis=(0, 1))[sel], label=arch, lw=1.2)
        for ax, region in zip(axes[1:], regions):
            idx = [montage.index(c) for c in montage.regions[region]]
            ax.semilogy(freqs[sel], stack[:, idx, :].mean(axis=(0, 1))[sel], lw=1.0)
    axes[0].set_title(f"all channels (n={len(meta)})")
    for ax, region in zip(axes[1:], regions):
        ax.set_title(region)
    for ax in axes:
        ax.set_xlabel("Hz")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PSD (µV²/Hz)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"SYNTHETIC cohort – mean Welch PSD per placeholder archetype – montage {montage.name} "
                 f"({montage.n_channels} ch) – PLUMBING CHECK ONLY", fontsize=10)
    fig.tight_layout()
    path = out / f"SYNTHETIC_spectra_by_archetype_{montage.name}.png"
    fig.savefig(path, dpi=110)
    print(f"wrote {path} ({path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
