"""Backend Markdown and ReportLab PDF report exporter.

Report generation is a deterministic backend utility (NOT an agent tool),
preserving verified financial figures, risk disclaimers, and source citations.
"""

from __future__ import annotations

import io
import re
from datetime import datetime, timezone
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from tools.financial_calculator import RISK_DISCLAIMER


def _escape_rl(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def build_markdown_report(title: str, report: Dict[str, Any]) -> str:
    """Format a verified FinSight research report as downloadable Markdown."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tickers = ", ".join(report.get("identified_companies", [])) or "N/A"
    ver = report.get("verification_status", {}) or {}
    ver_label = "PASSED" if ver.get("passed") else "PASSED WITH CAVEATS / UNRESOLVED FLAGS"

    lines: List[str] = [
        f"# {title}",
        "",
        f"- **Generated:** {now_str}",
        f"- **Query:** {report.get('user_query', '')}",
        f"- **Companies:** {tickers}",
        f"- **Verification Status:** {ver_label} (Retries: {report.get('retry_count', 0)})",
        "",
        "---",
        "",
        report.get("analysis_markdown", ""),
        "",
    ]

    comp_rows = (report.get("calculated_metrics", {}) or {}).get("comparison_table", [])
    if comp_rows:
        lines.extend(["## Verified Comparison Table", ""])
        cols = [k for k in comp_rows[0].keys() if not k.endswith("_raw")]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for r in comp_rows:
            lines.append("| " + " | ".join(str(r.get(c, "N/A")) for c in cols) + " |")
        lines.append("")

    flags = ver.get("unresolved_flags", [])
    if flags:
        lines.extend(["## Verification Caveats & Data Limitations", ""])
        for fl in flags:
            lines.append(f"- {fl}")
        lines.append("")

    refs = report.get("source_references", [])
    if refs:
        lines.extend(["## Verified Source Citations", ""])
        for idx, ref in enumerate(refs, start=1):
            lines.append(
                f"{idx}. **{ref.get('title', 'Source')}** ({ref.get('type', 'source')}, {ref.get('period', '')}) — {ref.get('source_url', '')}"
            )
        lines.append("")

    lines.extend(["---", f"*{RISK_DISCLAIMER}*"])
    return "\n".join(lines)


def build_pdf_report(title: str, report: Dict[str, Any]) -> bytes:
    """Render a verified FinSight research report to PDF bytes using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("FinTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=8)
    h2_style = ParagraphStyle("FinH2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=4)
    body_style = ParagraphStyle("FinBody", parent=styles["BodyText"], fontSize=9.5, leading=13, textColor=colors.HexColor("#1F2937"), spaceAfter=5)
    small_style = ParagraphStyle("FinSmall", parent=styles["BodyText"], fontSize=8.0, leading=11, textColor=colors.HexColor("#4B5563"))

    story: List[Any] = []
    story.append(Paragraph(_escape_rl(title), title_style))

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tickers = ", ".join(report.get("identified_companies", [])) or "N/A"
    ver = report.get("verification_status", {}) or {}
    ver_label = "PASSED" if ver.get("passed") else "PASSED WITH CAVEATS"
    meta_html = (
        f"<b>Generated:</b> {_escape_rl(now_str)} &nbsp;|&nbsp; "
        f"<b>Companies:</b> {_escape_rl(tickers)} &nbsp;|&nbsp; "
        f"<b>Verification:</b> {_escape_rl(ver_label)}"
    )
    story.append(Paragraph(meta_html, small_style))
    story.append(Paragraph(f"<b>Query:</b> {_escape_rl(report.get('user_query', ''))}", body_style))
    story.append(Spacer(1, 8))

    # Convert analysis markdown into clean ReportLab paragraphs
    md_text = report.get("analysis_markdown", "") or ""
    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 4))
            continue
        if line.startswith("#"):
            clean_h = line.lstrip("#").strip()
            story.append(Paragraph(_escape_rl(clean_h), h2_style))
        else:
            # Convert simple **bold** markdown to <b>bold</b>
            escaped = _escape_rl(line)
            escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
            story.append(Paragraph(escaped, body_style))

    # Comparison table if present
    comp_rows = (report.get("calculated_metrics", {}) or {}).get("comparison_table", [])
    if comp_rows:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Verified Comparison Table", h2_style))
        cols = [k for k in comp_rows[0].keys() if not k.endswith("_raw")]
        table_data = [cols] + [[str(r.get(c, "N/A")) for c in cols] for r in comp_rows]
        tbl = Table(table_data, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(tbl)

    flags = ver.get("unresolved_flags", [])
    if flags:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Verification Caveats & Limitations", h2_style))
        for fl in flags:
            story.append(Paragraph(f"* {_escape_rl(str(fl))}", small_style))

    refs = report.get("source_references", [])
    if refs:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Verified Source Citations", h2_style))
        for idx, ref in enumerate(refs, start=1):
            ref_line = f"{idx}. <b>{_escape_rl(str(ref.get('title', 'Source')))}</b> ({_escape_rl(str(ref.get('period', '')))}) - {_escape_rl(str(ref.get('source_url', '')))}"
            story.append(Paragraph(ref_line, small_style))

    story.append(Spacer(1, 10))
    story.append(Paragraph(f"<i>{_escape_rl(RISK_DISCLAIMER)}</i>", small_style))

    doc.build(story)
    return buffer.getvalue()
