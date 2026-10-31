"""Draw docs/figures/architecture.png - the rendered twin of the Mermaid diagram in docs/PANEL_DEMO_SCRIPT.md.

    python scripts/make_architecture_figure.py

Mermaid needs a browser or Node toolchain to render; this draws the same boxes and arrows with matplotlib so the
figure exists offline. Edit both together.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from qeeg_pipeline.paths import REPO_ROOT  # noqa: E402

BLUE, GREY, AMBER, GREEN = "#dce8f2", "#eceff1", "#fff1cc", "#e3f1e5"


def box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#34495e", lw=1.1))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=9.5, weight="bold", color="#1f2d3a")
    ax.text(x + w / 2, y + h - 0.48, "\n".join(lines), ha="center", va="top", fontsize=7.6, color="#263238", linespacing=1.35)
    return (x, y, w, h)


def arrow(ax, a, b, label=None, side="r"):
    ax_, ay, aw, ah = a
    bx, by, bw, bh = b
    if side == "r":
        p, q = (ax_ + aw, ay + ah / 2), (bx, by + bh / 2)
    elif side == "d":
        p, q = (ax_ + aw / 2, ay), (bx + bw / 2, by + bh)
    else:
        p, q = (ax_ + aw / 2, ay + ah), (bx + bw / 2, by)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#34495e"))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.08, label, ha="center", fontsize=7, color="#455a64")


def main() -> int:
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(-0.7, 7.2)
    ax.axis("off")
    ax.text(0.2, 7.0, "qEEG decision support - architecture (v1)", fontsize=13, weight="bold", va="top", color="#1f2d3a")
    ax.text(0.2, 6.62, "Decision support for clinician review. Treatment text is copied from the knowledge-base record; "
            "the server decides watermark and synthetic flags.", fontsize=8.5, va="top", color="#455a64")

    entry = box(ax, 0.2, 3.9, 2.1, 2.0, "Entry points", ["Web UI upload", "file on the server", "watch folder", "n8n webhook*",
                                                          "scripts / curl"], GREY)
    api = box(ax, 2.7, 3.9, 1.9, 2.0, "FastAPI run API", ["async runs, stages", "cancel, audit trail", "privacy: random", "upload names,", "SHA-256"], BLUE)
    val = box(ax, 5.0, 3.9, 1.8, 2.0, "Validate", ["montage YAML", "(channel count)", "aliases, QC rules"], BLUE)
    pre = box(ax, 7.1, 3.9, 2.0, 2.0, "Preprocess", ["0.5-45 Hz, 50 Hz notch", "bad channels, avg ref", "ICA (EOG, ICLabel)", "2 s epochs, >=40 kept"], BLUE)
    fea = box(ax, 9.4, 3.9, 2.0, 2.0, "Features", ["band power, ratios,", "asymmetry; wPLI", "connectivity; Hjorth,", "entropy, fractal dim."], BLUE)
    mdl = box(ax, 11.7, 3.9, 3.1, 2.0, "Multi-branch model", ["1D-CNN (time series)", "GCN (connectivity graph)", "Transformer (tokens)",
                                                            "-> fusion -> subject prob."], BLUE)
    agent = box(ax, 11.7, 1.0, 3.1, 2.3, "Recommendation step", ["copy biotype record (KB)", "biomarker z vs reference", "rationale: template or LLM,",
                                                              "rejected if it names", "a treatment"], AMBER)
    box(ax, 8.3, 1.0, 3.0, 2.3, "Clinician report (A4)", ["banners: SYNTHETIC, DRAFT,", "QC FAILED, LOW CONFIDENCE", "findings, record + sources,",
                                                               "QC, limitations,", "disclaimer, run id"], AMBER)
    box(ax, 4.9, 1.0, 3.0, 2.3, "UI screens", ["run, result, history,", "pipeline, experiments,", "benchmark, audit,", "about / future plans"], GREEN)
    box(ax, 0.2, 1.0, 2.3, 2.3, "Knowledge base", ["biotypes.yaml (registry)", "subtype_profiles.json", "DRAFT - Tozzi 2024 only"], AMBER)
    box(ax, 2.7, 1.0, 1.9, 2.3, "Results bundle", ["metrics, CIs, controls,", "paired tests, ablations,", "feasibility, manifest"], GREEN)

    arrow(ax, entry, api)
    arrow(ax, api, val)
    arrow(ax, val, pre)
    arrow(ax, pre, fea)
    arrow(ax, fea, mdl)
    arrow(ax, mdl, agent, side="d")
    ax.add_patch(FancyArrowPatch((11.7, 2.15), (11.3, 2.15), arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#34495e"))
    ax.add_patch(FancyArrowPatch((8.3, 2.15), (7.9, 2.15), arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#34495e"))
    ax.add_patch(FancyArrowPatch((1.35, 1.0), (13.25, 1.0), arrowstyle="-|>", mutation_scale=11, lw=0.9, color="#8d6e63",
                                 connectionstyle="arc3,rad=0.06", linestyle="--"))
    ax.text(7.3, 0.25, "biotype record copied from the knowledge base before any language model runs", fontsize=7.5,
            color="#6d4c41", ha="center")
    ax.add_patch(FancyArrowPatch((4.6, 1.7), (4.9, 1.7), arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#34495e"))
    ax.text(0.2, -0.6, "* n8n: the workflow is generated and validated; on the development machine it has not run in n8n "
            "(Node 24 required); the watch-folder runner performs the same chain (D-025).", fontsize=7, color="#455a64")

    out = REPO_ROOT / "docs" / "figures" / "architecture.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"wrote {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
