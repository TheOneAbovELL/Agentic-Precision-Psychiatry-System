"""Draw every plotted figure of the thesis from project outputs (run from the repository root).

Signal figures use a SYNTHETIC recording (generated test data), never a participant's signal, and the first figure is an
illustration of the frequency bands. Result figures use the results bundles and the reconstructed six-group solution.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402

from qeeg_pipeline.api.signals import load_excerpt  # noqa: E402
from qeeg_pipeline.config import load_config  # noqa: E402
from qeeg_pipeline.montage import load_montage  # noqa: E402
from qeeg_pipeline.paths import REPO_ROOT  # noqa: E402
from qeeg_pipeline.recommendation.report import lobe_matrix  # noqa: E402
from qeeg_pipeline.evidence import lobe_of  # noqa: E402

OUT = REPO_ROOT / "thesis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
ICMR = REPO_ROOT / "experiments" / "bundle-ds_icmr-20261124-183206-e55523"
SYN = REPO_ROOT / "experiments" / "bundle-synthetic_protocol32-20261124-202952-a0b2f0"
DEMO_RUN = "85bc6acc87bb"                      # analysis of the SYNTHETIC demonstration recording

C = ["#203a43", "#56877f", "#8fb3ac", "#b98255", "#7d8b90", "#4a6fa5"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
BANDS = [("Delta", 1, 4), ("Theta", 4, 8), ("Alpha", 8, 13), ("Beta", 13, 30), ("Gamma", 30, 45)]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# 1 - illustration of the rhythms (drawn, not recorded)
rng = np.random.default_rng(7)
t = np.linspace(0, 2, 1000)
waves = {n: np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * a for n, f, a in
         [("Delta (1-4 Hz)", 2, 1.0), ("Theta (4-8 Hz)", 6, 0.75), ("Alpha (8-13 Hz)", 10, 0.7), ("Beta (13-30 Hz)", 21, 0.4),
          ("Gamma (30-45 Hz)", 38, 0.25)]}
mix = sum(waves.values()) + rng.normal(0, 0.12, t.size)
fig, axes = plt.subplots(6, 1, figsize=(6.0, 4.6), sharex=True)
for ax, (name, y), col in zip(axes, [("Mixed scalp signal", mix), *waves.items()], ["#203a43", *C[:5]], strict=True):
    ax.plot(t, y, color=col, lw=0.9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.text(-0.02, 0.5, name, transform=ax.transAxes, ha="right", va="center", fontsize=8.5)
axes[-1].set_xlabel("Time (s)")
save(fig, "brainwaves")

# 2 - electrode layout of the study recordings
montage = load_montage("ds_icmr_31ch")
pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
# azimuthal equidistant view (distance on the page follows the angle from the vertex), so the low electrodes stay apart
p3d = np.array([pos[c] for c in montage.channels]) - np.array([0.0, 0.005, 0.035])
angle = np.arccos(p3d[:, 2] / np.linalg.norm(p3d, axis=1))
xy = (angle / np.linalg.norm(p3d[:, :2], axis=1).clip(1e-9))[:, None] * p3d[:, :2] * 0.058
radius = np.abs(xy).max() * 1.12
fig, ax = plt.subplots(figsize=(3.4, 3.5))
ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="#203a43", lw=1.2))
ax.plot([-0.014, 0, 0.014], [radius, radius + 0.016, radius], color="#203a43", lw=1.2)
for side in (-1, 1):
    ax.plot([side * radius, side * (radius + 0.008), side * radius], [0.02, 0, -0.02], color="#203a43", lw=1.2)
ax.scatter(xy[:, 0], xy[:, 1], s=150, c="#e1e9e5", edgecolors="#38605a", zorder=3)
for (x, y), name in zip(xy, montage.channels, strict=True):
    ax.text(x, y, name, ha="center", va="center", fontsize=5.4, zorder=4)
ax.set_xlim(-radius * 1.15, radius * 1.15)
ax.set_ylim(-radius * 1.15, radius * 1.18)
ax.set_aspect("equal")
ax.axis("off")
save(fig, "montage")

# 3, 4, 5, 6 - signal, spectrum, cortical map and connectivity of the SYNTHETIC demonstration run
run = read(REPO_ROOT / "data" / "interim" / "api" / "runs" / f"{DEMO_RUN}.json")
assert run["prediction"]["synthetic"], "signal figures must come from a synthetic recording"
ex = load_excerpt(REPO_ROOT / "data" / "interim" / "api", DEMO_RUN)
names = ["Fp1", "F3", "Fz", "C3", "Pz", "O1"]
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.9), sharey=True)
for ax, key, title in zip(axes, ("raw", "processed"), ("(a) As recorded", "(b) After preprocessing"), strict=True):
    fs = ex["fs"] if key == "raw" else ex["processed_fs"]
    d = ex[key][[ex["channels"].index(c) for c in names], : int(6 * fs)]
    d = d - np.median(d, axis=1, keepdims=True)
    for i, row in enumerate(d):
        ax.plot(np.arange(row.size) / fs, np.clip(row, -75, 75) - 150 * i, color="#2f5f5b", lw=0.45)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Time (s)")
    ax.set_yticks([-150 * i for i in range(len(names))])
    ax.set_yticklabels(names)
axes[1].plot([6.15, 6.15], [-25, 25], color="black", lw=1.4, clip_on=False)
axes[1].text(6.25, 0, r"50 $\mu$V", fontsize=7.5, va="center", clip_on=False)
save(fig, "raw_vs_clean")

qc = run["prediction"]["qc"]
fig, ax = plt.subplots(figsize=(5.8, 2.6))
for i, (name, lo, hi) in enumerate(BANDS):
    ax.axvspan(lo, hi, color="#e1e9e5", alpha=0.35 if i % 2 else 0.75, lw=0)
    ax.text((lo + hi) / 2, 0.03, name, transform=ax.get_xaxis_transform(), ha="center", fontsize=7.5, color="#38605a")
for key, label, style, col in (("psd_before", "before cleaning", "--", "#7d8b90"), ("psd_after", "after cleaning", "-", "#203a43")):
    f, p = np.array(qc[key]["freqs_hz"]), np.array(qc[key]["psd_uv2_hz"])
    keep = (f > 0) & (f <= 48)
    ax.semilogy(f[keep], p[keep], style, color=col, lw=1.1, label=label)
ax.set_xlim(0, 48)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel(r"Power spectral density ($\mu$V$^2$/Hz)")
ax.legend(frameon=False, fontsize=8)
save(fig, "psd")

pred = run["prediction"]
nodes = list(pred["node_positions_mm"])
p3 = np.array([pred["node_positions_mm"][n] for n in nodes])
fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.4))
for ax, band in zip(axes, ("theta", "alpha", "beta"), strict=True):
    v = np.array([pred["node_relative_power"][n][band] for n in nodes]) * 100
    ax.add_patch(matplotlib.patches.Ellipse((0, -18), 150, 190, fill=False, color="#8a979c", lw=0.9))
    sc = ax.scatter(p3[:, 0], p3[:, 1], c=v, s=34, cmap="YlGnBu", edgecolors="#203a43", linewidths=0.3)
    ax.set_title(f"Relative {band} power (%)", fontsize=8.5)
    ax.set_xlim(-82, 82)
    ax.set_ylim(-118, 82)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.02).ax.tick_params(labelsize=7)
save(fig, "cortex")

conn = np.array(pred["connectivity_mean"])
cnodes = pred["connectivity_nodes"]
m, groups = lobe_matrix(conn, cnodes, {n: lobe_of(n) for n in cnodes})
labels = [("L " if g.endswith("-lh") else "R ") + g.rsplit("-", 1)[0] for g in groups]
fig, ax = plt.subplots(figsize=(4.2, 3.5))
im = ax.imshow(m, cmap="YlGnBu")
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
ax.set_yticklabels(labels, fontsize=7)
bar = fig.colorbar(im, ax=ax, shrink=0.85)
bar.set_label("Mean wPLI, alpha band", fontsize=8)
save(fig, "connectivity")

# 7, 8 - six-class model on synthetic data
syn = read(SYN / "bundle.json")
short = ["DC+SC+\nAC+", "AC-", "NSA+\nPA+", "CA+", "NTCC+\nCA-", "No\ndysf."]
cm = np.array(syn["models"]["cnn+gcn+transformer"]["test"]["confusion"])
fig, ax = plt.subplots(figsize=(3.9, 3.4))
# a pale colour scale, so that every count is printed in the same dark ink
ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("pale", ["#f7f9f8", "#8fb3ac"]))
for i in range(6):
    for j in range(6):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="#102027", fontsize=9)
ax.set_xticks(range(6))
ax.set_yticks(range(6))
ax.set_xticklabels(short, fontsize=6.8)
ax.set_yticklabels(short, fontsize=6.8)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True (generated) class")
save(fig, "syn_confusion")

LABEL = {"baseline:logreg": "Logistic regression", "baseline:rf": "Random forest", "baseline:gb": "Gradient boosting",
         "cnn": "1D-CNN", "gcn": "GCN", "transformer": "Transformer", "cnn+gcn+transformer": "Fusion (proposed)"}


def compare(bundle, name, test=True):
    rows = [r for r in bundle["comparison"] if r["model"] in LABEL]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    ax.barh(y - 0.19, [r["cv_macro_f1"] for r in rows], 0.36, xerr=[r.get("cv_macro_f1_sd") or 0 for r in rows],
            color="#8fb3ac", label="Cross-validation", error_kw={"lw": 0.8})
    if test:
        for i, r in enumerate(rows):
            tm = (bundle["models"].get(r["model"]) or {}).get("test")
            if tm:
                ax.barh(i + 0.19, tm["macro_f1"], 0.36, color="#203a43", label="Held-out test" if i == 0 else None,
                        xerr=[[max(tm["macro_f1"] - tm["ci_low"], 0)], [max(tm["ci_high"] - tm["macro_f1"], 0)]], error_kw={"lw": 0.8})
    ax.axvline(bundle["chance"]["macro_f1_guessing"], color="#b98255", ls="--", lw=1)
    ax.text(bundle["chance"]["macro_f1_guessing"] + 0.01, len(rows) - 0.45, "chance", color="#6b4220", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[r["model"]] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Macro-averaged F1 score")
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, name)


compare(syn, "syn_compare")
icmr = read(ICMR / "bundle.json")
compare(icmr, "icmr_compare")

rel = icmr["models"]["cnn+gcn+transformer"]["test"]["reliability"]
fig, ax = plt.subplots(figsize=(3.2, 2.9))
ax.plot([0, 1], [0, 1], "--", color="#b98255", lw=1)
ax.scatter(rel["confidence"], rel["accuracy"], s=[14 * n for n in rel["count"]], color="#2f5f5b", alpha=0.8)
for x_, y_, n in zip(rel["confidence"], rel["accuracy"], rel["count"], strict=True):
    ax.annotate(f"n={n}", (x_, y_), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7)
ax.set_xlim(0, 1.05)
ax.set_ylim(0, 1.12)
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Fraction agreeing with label")
save(fig, "calibration")

# 9 - cluster validity, 10 and 11 - the six groups
disc = read(load_config(profile="ds_icmr").resolve(load_config(profile="ds_icmr").data.processed_dir) / "ds_icmr" / "subtypes" / "discovery.json")
sols = disc["solutions"]
ks = [s["k"] for s in sols]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.4))
a.plot(ks, [s["silhouette"] for s in sols], "o-", color="#203a43", label="Observed")
a.plot(ks, [s["silhouette_null_mean"] for s in sols], "s--", color="#b98255", label="Null mean")
for s in sols:
    a.annotate(f"p={s['p_null']:.3f}", (s["k"], s["silhouette"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6.8)
a.set_ylim(0.09, 0.225)
a.set_xlim(1.5, 6.6)
a.set_xticks(ks)
a.set_xlabel("Number of groups k")
a.set_ylabel("Silhouette")
a.legend(frameon=False, fontsize=7.5)
b.bar(ks, [s["split_half_r"] for s in sols], color="#8fb3ac")
b.axhline(0.5, color="#b98255", ls="--", lw=1)
b.text(6.4, 0.515, "required 0.50", ha="right", color="#6b4220", fontsize=7.5)
b.set_ylim(0, 0.8)
b.set_xticks(ks)
b.set_xlabel("Number of groups k")
b.set_ylabel("Split-half reliability r")
fig.tight_layout()
save(fig, "cluster_validity")

six = read(REPO_ROOT / "thesis" / "data" / "six_groups.json")
pts = six["points"]
fig, ax = plt.subplots(figsize=(5.6, 3.4))
marks = ["o", "s", "^", "D", "v", "P"]
for g in range(6):
    for held, face in ((False, C[g]), (True, "white")):
        sel = [q for q in pts if q[2] == g and q[3] is held]
        if sel:
            ax.scatter([q[0] for q in sel], [q[1] for q in sel], marker=marks[g], s=24, facecolors=face, edgecolors=C[g],
                       linewidths=0.9, label=f"Group {g + 1}" if not held else None)
ax.set_xlabel(f"Principal component 1 ({100 * six['explained'][0]:.1f} % of variance)")
ax.set_ylabel(f"Principal component 2 ({100 * six['explained'][1]:.1f} %)")
ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
save(fig, "six_scatter")

fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.5), gridspec_kw={"width_ratios": [1, 1.9]})
a.bar(range(1, 7), six["dev_sizes"], color="#2f5f5b", label="Development")
a.bar(range(1, 7), six["test_sizes"], bottom=six["dev_sizes"], color="#c5d6d2", label="Held out")
for i, n in enumerate(six["all_sizes"]):
    a.text(i + 1, n + 0.7, str(n), ha="center", fontsize=7.5)
a.set_xlabel("Group")
a.set_ylabel("Participants")
a.legend(frameon=False, fontsize=7)
a.set_ylim(0, 52)
a.set_xticks(range(1, 7))
width = 0.15
for j, band in enumerate(["delta", "theta", "alpha", "beta", "gamma"]):
    b.bar(np.arange(1, 7) + (j - 2) * width, [100 * six["band_means"][str(g)][band] for g in range(6)], width,
          label=band, color=C[j])
b.set_xlabel("Group")
b.set_ylabel("Mean relative power (%)")
b.legend(frameon=False, fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.99))
fig.tight_layout()
save(fig, "six_profiles")

# 12 - synthetic ablations: feature families and connectivity measures
fam = syn["ablations"]["families"]
con = syn["ablations"]["connectivity"]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.5))
a.bar(range(3), [r["cv_macro_f1"] for r in fam], yerr=[r["cv_macro_f1_sd"] for r in fam], color=C[2], error_kw={"lw": 0.8})
a.set_xticks(range(3))
a.set_xticklabels(["Spectral", "+ connectivity", "+ nonlinear"], fontsize=7.5)
a.set_ylabel("Cross-validated macro-F1")
a.set_title("(a) Feature families (logistic regression)", fontsize=8.5)
for k, (model, label) in enumerate((("logreg", "Logistic regression"), ("gcn", "GCN"))):
    sel = [r for r in con if r["model"] == model]
    b.bar(np.arange(3) + (k - 0.5) * 0.36, [r["cv_macro_f1"] for r in sel], 0.36, yerr=[r["cv_macro_f1_sd"] for r in sel],
          color=(C[1], C[3])[k], label=label, error_kw={"lw": 0.8})
b.set_xticks(range(3))
b.set_xticklabels(["wPLI", "Coherence", "PLV"], fontsize=7.5)
b.set_title("(b) Connectivity measure", fontsize=8.5)
b.legend(frameon=False, fontsize=7, loc="upper left")
for ax in (a, b):
    ax.set_ylim(0, 1.0)
fig.tight_layout()
save(fig, "syn_ablation")

# 13 - median processing time of each stage on the study recordings
sec = icmr["feasibility"]["median_stage_seconds"]
order = [("preprocess.load_validate", "Load and validate"), ("preprocess.filter", "Filtering"),
         ("preprocess.bad_channels", "Bad channels"), ("preprocess.reference", "Reference"), ("preprocess.ica", "ICA"),
         ("preprocess.epoching", "Epoching"), ("features.cortical_projection", "Cortical projection"),
         ("features.spectral", "Spectral features"), ("features.connectivity", "Connectivity features"),
         ("features.nonlinear", "Nonlinear features")]
fig, ax = plt.subplots(figsize=(5.6, 2.5))
ax.barh(range(len(order)), [sec[k] for k, _ in order], color=C[1])
for i, (k, _) in enumerate(order):
    ax.text(sec[k] + 0.15, i, f"{sec[k]:.2f} s", va="center", fontsize=7)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([n for _, n in order], fontsize=7.5)
ax.invert_yaxis()
ax.set_xlim(0, 13.5)
ax.set_xlabel("Median time per recording (seconds)")
save(fig, "stage_time")

# the institute logo (figures/bit_logo.png) is kept in the repository; it is not generated here
