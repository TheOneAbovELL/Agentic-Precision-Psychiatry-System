"""WU-28: the clinician report - a Jinja2 HTML template (self-contained, deterministic) and optional PDF.

Sections (sprint spec): header with watermark when applicable, subject ID, predicted subtype with model
confidence and the explicit sentence that model confidence is not clinical certainty, supporting qEEG
findings table, a band-power chart and a connectivity heat-map (embedded PNG, fixed figure seeds), the
recommendation block, rationale, references with verification status, data-quality summary from the
QC record, and the disclaimer. ``REQUIRED_SECTIONS`` is checked by ``check_report`` so a missing section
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
REQUIRED_SECTIONS = ["sec-subject", "sec-prediction", "sec-findings", "sec-charts", "sec-recommendation",
                     "sec-rationale", "sec-references", "sec-quality", "sec-limitations", "sec-disclaimer"]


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
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    width = 0.8 / max(len(bands), 1)
    for i, b in enumerate(bands):
        ax.bar(np.arange(len(regions)) + i * width, [band_rel[r][b] for r in regions], width, label=b)
    ax.set_xticks(np.arange(len(regions)) + 0.4 - width / 2), ax.set_xticklabels(regions, fontsize=8)
    ax.set_ylabel("relative power", fontsize=8)
    ax.legend(fontsize=7, ncol=len(bands))
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("Relative band power by region (subject mean over clean epochs)", fontsize=9)
    fig.tight_layout()
    return _png_b64(fig)


def connectivity_chart(matrix: np.ndarray, channels: list[str], label: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    im = ax.imshow(matrix, vmin=0, vmax=max(float(np.nanmax(matrix)), 1e-6), cmap="viridis")
    ax.set_xticks(range(len(channels))), ax.set_yticks(range(len(channels)))
    ax.set_xticklabels(channels, rotation=90, fontsize=5), ax.set_yticklabels(channels, fontsize=5)
    ax.set_title(label, fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return _png_b64(fig)


def render_report(rec: Recommendation, *, qc: dict[str, Any] | None, band_rel: dict[str, dict[str, float]] | None,
                  conn_matrix: np.ndarray | None, channels: list[str] | None, conn_label: str = "connectivity",
                  montage_name: str = "", data_source_real: bool = False, generated_at: str | None = None,
                  kb_verified: bool | None = None, kb_watermark: str | None = None, run_id: str | None = None) -> str:
    """Render the self-contained HTML. ``data_source_real`` must be True only for real (non-synthetic) data.
    ``kb_verified`` / ``kb_watermark`` are the SERVER's knowledge of the knowledge base (VERIFIED in clinical_review;
    its banner text); when given they override whatever the recommendation object claims, so a client cannot talk
    the watermark away. Without them the status recorded in the recommendation's provenance decides."""
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=select_autoescape(["html"]))
    template = env.get_template("clinician_report.html")
    verified = (rec.mode == "clinical_review" and rec.provenance.knowledge_base_status == "VERIFIED") \
        if kb_verified is None else bool(kb_verified)
    show_watermark = (not verified) or rec.synthetic or not data_source_real
    kb_text = None if verified else (kb_watermark or WATERMARK_TEXT.get(rec.provenance.knowledge_base_status or "",
                                                                         WATERMARK_TEXT["PLACEHOLDER"]))
    banner = " / ".join(x for x in [kb_text, "SYNTHETIC DATA" if rec.synthetic or not data_source_real else None] if x)
    html = template.render(
        rec=rec, qc=qc or {}, montage_name=montage_name, show_watermark=show_watermark, banner=banner,
        band_png=band_power_chart(band_rel) if band_rel else None,
        conn_png=connectivity_chart(conn_matrix, channels or [], conn_label) if conn_matrix is not None else None,
        generated_at=generated_at or datetime.now(UTC).isoformat(timespec="seconds"),
        required_sections=REQUIRED_SECTIONS, run_id=run_id, version=__version__,
    )
    check_report(html, expect_watermark=show_watermark)
    return html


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
