"""WU-28: the clinician report - a Jinja2 HTML template (self-contained, deterministic) and optional PDF.

Sections (sprint spec): header with watermark when applicable, subject ID, predicted subtype with model
confidence and the explicit sentence that model confidence is not clinical certainty, supporting qEEG
findings table, a band-power chart and a connectivity heat-map (embedded PNG, fixed figure seeds), the
interpretation, rationale, clinical review considerations, validation status, references, data quality from
the QC record, and the disclaimer. Observations come from qeeg_pipeline.evidence (D-044).
``REQUIRED_SECTIONS`` is checked by ``check_report`` so a missing section
fails loudly.

Watermark rule: the banner is shown unless BOTH the knowledge base is VERIFIED in clinical_review mode
AND the data is not flagged synthetic. It is never removable by the template caller. The knowledge-base part
of the banner is the server's ``KnowledgeBase.watermark_text`` (PLACEHOLDER / DRAFT / development mode).
A prediction of a task-dependent biotype carries the registry's note that resting EEG cannot recover it.
"""
from __future__ import annotations

import base64
import io
import logging
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape

from qeeg_pipeline import __version__
from qeeg_pipeline.recommendation.agent import Recommendation
from qeeg_pipeline.recommendation.knowledge_base import WATERMARK_TEXT

logger = logging.getLogger(__name__)

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
REQUIRED_SECTIONS = ["sec-subject", "sec-quality", "sec-observations", "sec-spectral", "sec-connectivity", "sec-findings",
                     "sec-prediction", "sec-validation", "sec-interpretation", "sec-rationale", "sec-review",
                     "sec-limitations", "sec-references", "sec-disclaimer"]


class ReportError(RuntimeError):
    pass


def _png_b64(fig) -> str:
    import matplotlib
    matplotlib.use("Agg")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, metadata={"Software": None, "Creation Time": None})
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def band_power_chart(band_rel: dict[str, dict[str, float]]) -> str:
    """``band_rel``: region -> band -> relative power. Returns a base64 PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    regions = list(band_rel)
    bands = list(next(iter(band_rel.values()))) if band_rel else []
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    width = 0.8 / max(len(bands), 1)
    shades = ["#203a43", "#3d6b66", "#56877f", "#8fb3ac", "#c9a27c", "#7d8b90"]
    for i, b in enumerate(bands):
        ax.bar(np.arange(len(regions)) + i * width, [band_rel[r][b] for r in regions], width, label=b,
               color=shades[i % len(shades)])
    ax.set_xticks(np.arange(len(regions)) + 0.4 - width / 2)
    ax.set_xticklabels(regions, fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylabel("relative power (share of 1-45 Hz)", fontsize=8)
    ax.set_xlabel("cortical region group", fontsize=8)
    ax.legend(fontsize=7, ncol=len(bands), frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(alpha=0.25, axis="y")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _png_b64(fig)


def spectrum_chart(before: dict[str, list[float]], after: dict[str, list[float]], fmax: float = 60.0) -> str:
    """Mean channel power spectrum before and after cleaning (QC record), logarithmic power axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    for data, label, style, colour in ((before, "before cleaning", "--", "#7d8b90"),
                                       (after, "after cleaning", "-", "#2f5f5b")):
        f, v = np.asarray(data["freqs_hz"], float), np.asarray(data["psd_uv2_hz"], float)
        keep = (f <= fmax) & (v > 0)
        ax.semilogy(f[keep], v[keep], style, color=colour, label=label, linewidth=1.2)
    ax.set_xlabel("frequency (Hz)", fontsize=8)
    ax.set_ylabel("power spectral density (uV^2/Hz)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _png_b64(fig)


def distribution_chart(measures: list[dict[str, Any]]) -> str | None:
    """Small multiples: where this recording sits among the comparison participants."""
    shown = [m for m in measures if m.get("reference")][:6]
    if not shown:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = (len(shown) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(7.0, 1.9 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, m in zip(axes.flat, shown, strict=False):
        ax.axis("on")
        scale = 100.0 if m["unit"] == "share" else 1.0
        h = m["reference"]["histogram"]
        edges = np.asarray(h["edges"], float) * scale
        ax.bar(edges[:-1], h["counts"], np.diff(edges), align="edge", color="#c5d6d2", edgecolor="#8fb3ac", linewidth=0.4)
        ax.axvline(m["value"] * scale, color="#203a43", linewidth=1.8)
        ax.set_title(m["title"], fontsize=8)
        ax.set_xlabel({"share": "% of 1-45 Hz power", "Hz": "Hz"}.get(m["unit"], "index"), fontsize=7)
        ax.set_ylabel("participants", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _png_b64(fig)


def signal_chart(signal: dict[str, Any], seconds: float = 8.0, n_channels: int = 6) -> str | None:
    """Raw (from the start of the recording) and processed (first kept epochs) traces of a few channels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [c for c in ("Fp1", "F3", "Fz", "C3", "Pz", "O1") if c in signal["channels"]]
    names = (names or list(signal["channels"]))[:n_channels]
    fs = float(signal["fs"])
    panels = [(k, t) for k, t in (("raw", "As recorded (offset removed for display)"), ("processed", "After preprocessing (kept epochs joined)"))
              if signal.get(k) is not None]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 0.42 * len(names) + 1.0), squeeze=False, sharey=True)
    step = 150.0
    for ax, (kind, title) in zip(axes[0], panels, strict=True):
        data = signal[kind][[signal["channels"].index(c) for c in names], : int(seconds * fs)]
        data = data - np.median(data, axis=1, keepdims=True)     # centre on the shown seconds: drift must not hide traces
        t = np.arange(data.shape[1]) / fs
        for i, row in enumerate(data):
            ax.plot(t, np.clip(row, -step / 2, step / 2) - i * step, color="#2f5f5b", linewidth=0.5)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("time (s)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.set_yticks([-i * step for i in range(len(names))])
        ax.set_yticklabels(names)
        ax.spines[["top", "right"]].set_visible(False)
    last = axes[0][-1]
    x = float(seconds) * 1.01
    last.plot([x, x], [-25.0, 25.0], color="#1c2b31", linewidth=1.5, clip_on=False)
    last.text(x * 1.01, 0, "50 uV", fontsize=6.5, va="center", clip_on=False)
    fig.tight_layout()
    return _png_b64(fig)


def lobe_matrix(matrix: np.ndarray, nodes: list[str], lobes: dict[str, str | None]) -> tuple[np.ndarray, list[str]]:
    """Mean connectivity between lobe x hemisphere groups (a 68-region matrix is unreadable on an A4 page)."""
    groups: dict[str, list[int]] = {}
    for i, n in enumerate(nodes):
        lobe = lobes.get(n)
        if lobe:
            groups.setdefault(f"{lobe}-{n.rsplit('-', 1)[-1]}", []).append(i)
    names = sorted(groups, key=lambda g: (g.endswith("-rh"), g))
    out = np.zeros((len(names), len(names)))
    for a, ga in enumerate(names):
        for b, gb in enumerate(names):
            block = matrix[np.ix_(groups[ga], groups[gb])]
            if a == b:
                k = len(groups[ga])         # a group of one region has no within-group pair: undefined, not zero
                out[a, b] = (block.sum() - np.trace(block)) / (k * (k - 1)) if k > 1 else np.nan
            else:
                out[a, b] = block.mean()
    return out, names


def connectivity_chart(matrix: np.ndarray, channels: list[str], label: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(channels)
    size = 7.0 if n <= 20 else 7.0 + (n - 20) * 0.02
    fig, ax = plt.subplots(figsize=(size, size * 0.82))
    off = np.asarray(matrix, float).copy()
    np.fill_diagonal(off, np.nan) if n > 16 else None      # a node with itself is not a connection
    low, high = float(np.nanmin(off)), float(np.nanmax(off))
    im = ax.imshow(matrix, vmin=low, vmax=max(high, low + 1e-6), cmap="YlGnBu")
    font = 8.0 if n <= 20 else max(4.0, 8 - (n - 20) * 0.07)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(channels, rotation=60, ha="right", fontsize=font)
    ax.set_yticklabels(channels, fontsize=font)
    if n <= 16:
        for i in range(n):
            for j in range(n):
                v = float(matrix[i][j])
                ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if v > low + 0.6 * (high - low) else "#1c2b31")
    ax.set_title(label, fontsize=9)
    bar = fig.colorbar(im, ax=ax, shrink=0.8)
    bar.set_label("connectivity (scale spans the observed range)", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _png_b64(fig)


def render_report(rec: Recommendation, *, qc: dict[str, Any] | None, band_rel: dict[str, dict[str, float]] | None,
                  conn_matrix: np.ndarray | None, channels: list[str] | None, conn_label: str = "connectivity",
                  montage_name: str = "", data_source_real: bool = False, generated_at: str | None = None,
                  kb_verified: bool | None = None, kb_watermark: str | None = None, run_id: str | None = None,
                  clinical: list[dict[str, Any]] | None = None, nodes: dict[str, Any] | None = None,
                  observations: dict[str, Any] | None = None, validation: dict[str, Any] | None = None,
                  processing: list[tuple[str, str]] | None = None, n_channels: int | None = None,
                  signal: dict[str, Any] | None = None) -> str:
    """Render the self-contained HTML. ``data_source_real`` must be True only for real (non-synthetic) data.
    ``kb_verified`` / ``kb_watermark`` are the SERVER's knowledge of the knowledge base (VERIFIED in clinical_review;
    its banner text); when given they override whatever the recommendation object claims, so a client cannot talk
    the watermark away. Without them the status recorded in the recommendation's provenance decides.
    ``clinical``: rating scales entered for this run ([{title, value, max, date?, rater?}]); ``nodes``: the feature
    node set ({definition, n_labels, atlas_name, method, template, lobes} for cortical nodes, D-033)."""
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=select_autoescape(["html"]))
    template = env.get_template("clinician_report.html")
    verified = (rec.mode == "clinical_review" and rec.provenance.knowledge_base_status == "VERIFIED") \
        if kb_verified is None else bool(kb_verified)
    show_watermark = (not verified) or rec.synthetic or not data_source_real
    kb_text = None if verified else (kb_watermark or WATERMARK_TEXT.get(rec.provenance.knowledge_base_status or "",
                                                                         WATERMARK_TEXT["PLACEHOLDER"]))
    banner = " / ".join(x for x in [kb_text, "SYNTHETIC DATA" if rec.synthetic or not data_source_real else None] if x)
    qc = qc or {}
    before, after = qc.get("psd_before"), qc.get("psd_after")
    conn_png, conn_caption = None, conn_label
    if conn_matrix is not None:
        page_matrix, page_names = _conn_for_page(conn_matrix, channels or [], nodes)
        conn_png = connectivity_chart(page_matrix, page_names, conn_label)
        if len(page_names) != len(channels or []):
            conn_caption = (f"{conn_label}: means between the cortical lobes of each hemisphere (lh left, rh right), "
                            f"summarising the {len(channels or [])} x {len(channels or [])} region matrix. The full matrix "
                            "is shown in the application.")
    by_id = {m["id"]: m for m in (observations or {}).get("measures") or []}
    ids = list((observations or {}).get("key_findings") or []) + ["rel_alpha", "rel_theta", "rel_beta", "peak_freq_alpha",
                                                                 "conn_strength_wpli_alpha", "higuchi_fd"]
    chosen = [by_id[i] for i in dict.fromkeys(ids) if i in by_id]
    html = template.render(
        rec=rec, qc=qc, montage_name=montage_name, show_watermark=show_watermark, banner=banner,
        band_png=band_power_chart(band_rel) if band_rel else None,
        psd_png=spectrum_chart(before, after) if before and after else None,
        dist_png=distribution_chart(chosen), conn_png=conn_png, conn_caption=conn_caption,
        observations=observations, validation=validation, processing=processing, channels_n=n_channels,
        signal_png=signal_chart(signal) if signal else None,
        clinical=clinical or [], nodes=nodes,
        generated_at=generated_at or datetime.now(UTC).isoformat(timespec="seconds"),
        required_sections=REQUIRED_SECTIONS, run_id=run_id, version=__version__,
    )
    if rec.provenance.label_source and "cluster" in rec.provenance.label_source:
        html = cluster_wording(html)
    check_report(html, expect_watermark=show_watermark)
    return html


def _conn_for_page(matrix: np.ndarray, names: list[str], nodes: dict[str, Any] | None) -> tuple[np.ndarray, list[str]]:
    if nodes and nodes.get("lobes") and len(names) > 40:
        return lobe_matrix(np.asarray(matrix, float), names, nodes["lobes"])
    return np.asarray(matrix, float), names


def _cluster_name(match: re.Match[str]) -> str:
    return f"Exploratory cluster {match.group(1)}"


def cluster_wording(text: str) -> str:
    """Display wording for data-derived groups: an unvalidated cluster is never called a subtype (D-044). The knowledge-base
    record and its hash are unchanged; only what the reader sees differs."""
    return re.sub(r"Subtype ([0-9]+)(?: [(]data-derived[)])?", _cluster_name, text)


def check_report(html: str, expect_watermark: bool | None = None) -> None:
    missing = [s for s in REQUIRED_SECTIONS if f'id="{s}"' not in html]
    if missing:
        raise ReportError(f"report is missing required section(s): {missing}")
    if "AI-generated clinical decision support for qualified clinician review" not in html:
        raise ReportError("report lacks the safety disclaimer")
    if "not clinical certainty" not in html:
        raise ReportError("report lacks the model-confidence sentence")
    has_banner = 'class="watermark"' in html
    if expect_watermark is True and not has_banner:
        raise ReportError("watermark expected but absent")
    if expect_watermark is False and has_banner:
        raise ReportError("watermark present but not expected")


def find_print_browser() -> str | None:
    """A locally installed Chromium-family browser that can print HTML to PDF offline (Edge, Chrome, Chromium), or None.
    ``QEEG_PDF_BROWSER`` names one explicitly. Nothing is downloaded and no network is used."""
    import os
    import shutil
    cands = [os.environ.get("QEEG_PDF_BROWSER", "")]
    for var in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        base = os.environ.get(var)
        if base:
            cands += [str(Path(base) / "Microsoft/Edge/Application/msedge.exe"),
                      str(Path(base) / "Google/Chrome/Application/chrome.exe")]
    cands += [shutil.which(n) or "" for n in ("msedge", "chrome", "google-chrome", "chromium", "chromium-browser")]
    return next((c for c in cands if c and Path(c).is_file()), None)


def html_to_pdf_browser(html_path: str | Path, pdf_path: str | Path, timeout_s: float = 60.0) -> Path | None:
    """Print a self-contained report to PDF with a local headless browser (A4 from the report's own @page rules).
    Returns the PDF path, or None if no browser is available or printing failed (the HTML report is unaffected)."""
    import subprocess
    import tempfile
    browser = find_print_browser()
    if browser is None:
        return None
    src, dst = Path(html_path).resolve(), Path(pdf_path).resolve()
    with tempfile.TemporaryDirectory(prefix="qeeg_pdf_", ignore_cleanup_errors=True) as profile:   # throw-away
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-first-run", "--disable-extensions", f"--user-data-dir={profile}",
               "--no-pdf-header-footer", f"--print-to-pdf={dst}", src.as_uri()]
        dst.unlink(missing_ok=True)                       # never hand back a file from an earlier print
        deadline = time.monotonic() + timeout_s
        try:
            subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("browser PDF export failed: %s", exc)
            return None
        done = _wait_for_pdf(dst, deadline)               # inside the profile's lifetime: the printer may still be running
    return dst if done else None


def _wait_for_pdf(path: Path, deadline: float) -> bool:
    """Edge/Chrome's launcher process can exit before the headless child has written the file: wait until the PDF is
    there, ends with its end-of-file marker and has stopped growing."""
    size = -1
    while time.monotonic() < deadline:
        if path.is_file():
            now = path.stat().st_size
            if now == size and now > 1000 and b"%%EOF" in path.read_bytes()[-1024:]:
                return True
            size = now
        time.sleep(0.25)
    return False


def write_report(html: str, path: str | Path, pdf: bool = True) -> dict[str, str | None]:
    """Write HTML and, if a PDF tool is importable, a PDF next to it. Returns the paths written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8")
    out: dict[str, str | None] = {"html": str(p), "pdf": None}
    if pdf:
        pdf_path = p.with_suffix(".pdf")
        try:
            from weasyprint import HTML
            HTML(string=html, base_url=str(p.parent)).write_pdf(str(pdf_path))
            out["pdf"] = str(pdf_path)
        except ImportError:
            try:
                from xhtml2pdf import pisa
                with open(pdf_path, "wb") as fh:
                    status = pisa.CreatePDF(html, dest=fh)
                out["pdf"] = None if status.err else str(pdf_path)
                if status.err:
                    logger.warning("xhtml2pdf reported %d error(s); PDF not written", status.err)
            except ImportError:
                logger.warning("no PDF tool installed (weasyprint or xhtml2pdf); HTML only")
        except Exception as exc:  # noqa: BLE001 - a broken PDF toolchain (e.g. missing GTK) must not fail the report
            logger.warning("PDF export failed (%s); HTML only", exc)
    return out
