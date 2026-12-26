from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _flatten_sample(sample: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for k, v in sample.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            flat[k] = v
        elif isinstance(v, dict):
            for sk, sv in v.items():
                if isinstance(sv, (int, float, str, bool)):
                    flat[f"{k}.{sk}"] = sv
    return flat


def export_csv(samples: list[dict[str, Any]]) -> bytes:
    if not samples:
        return b"time\n"
    flat_rows = [_flatten_sample(s) for s in samples]
    keys: list[str] = []
    seen: set[str] = set()
    for row in flat_rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=keys)
    writer.writeheader()
    writer.writerows(flat_rows)
    return buf.getvalue().encode("utf-8")


def export_json(payload: dict[str, Any]) -> bytes:
    out = {
        "schema_version": "1.0",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    return json.dumps(out, indent=2, default=str).encode("utf-8")


def _safe_text(val: Any) -> str:
    return str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def export_pdf_report(payload: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title=str(payload.get("title", "PaperPhysics Experiment Report")),
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PPTitle", parent=styles["Heading1"], fontSize=20, textColor=colors.HexColor("#0F172A"), spaceAfter=4
    )
    sub_style = ParagraphStyle(
        "PPSub", parent=styles["Normal"], fontSize=10, textColor=colors.HexColor("#475569"), spaceAfter=14
    )
    h2_style = ParagraphStyle(
        "PPH2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#0D9488"), spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle("PPBody", parent=styles["Normal"], fontSize=9.5, leading=13, textColor=colors.HexColor("#1E293B"))

    story: list[Any] = []
    title = _safe_text(payload.get("title", "PaperPhysics Experiment"))
    sys_type = _safe_text(payload.get("system_type", "unknown")).replace("_", " ").title()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    story.append(Paragraph("PaperPhysics — Scientific Experiment Report", title_style))
    story.append(Paragraph(f"{title} &bull; System: {sys_type} &bull; Generated: {ts}", sub_style))

    # Parameters Table
    story.append(Paragraph("1. Physical Parameters &amp; Provenance", h2_style))
    params = payload.get("parameters", {})
    sources = payload.get("parameter_sources", {})
    p_rows = [["Parameter", "Value", "Source"]]
    for k, v in params.items():
        if isinstance(v, (int, float)):
            v_str = f"{v:.6g}"
        else:
            v_str = _safe_text(v)
        p_rows.append([_safe_text(k), v_str, _safe_text(sources.get(k, "user"))])
    if len(p_rows) == 1:
        p_rows.append(["(none)", "-", "-"])
    p_table = Table(p_rows, colWidths=[2.6 * inch, 2.3 * inch, 1.8 * inch])
    p_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(p_table)

    # Equations
    equations = payload.get("equations", [])
    if equations:
        story.append(Paragraph("2. Governing Equations", h2_style))
        for eq in equations:
            label = _safe_text(eq.get("label", "Equation"))
            plain = _safe_text(eq.get("plain", eq.get("latex", "")))
            story.append(Paragraph(f"<b>{label}:</b> <font face='Courier'>{plain}</font>", body_style))
            story.append(Spacer(1, 3))

    # Summary & Diagnostics
    summary = payload.get("summary", {})
    diagnostics = payload.get("diagnostics", {})
    if summary or diagnostics:
        story.append(Paragraph("3. Numerical Results &amp; Solver Diagnostics", h2_style))
        solver = payload.get("solver", {})
        s_rows = [["Metric", "Value"]]
        if solver:
            s_rows.append(["Solver", f"{_safe_text(solver.get('method', 'rk4'))} (dt={_safe_text(solver.get('time_step', '-'))} s)"])
        for k, v in summary.items():
            if isinstance(v, (int, float)):
                s_rows.append([_safe_text(k), f"{v:.6g}"])
            elif isinstance(v, str):
                s_rows.append([_safe_text(k), _safe_text(v)])
        for k in ("energy_initial", "energy_final", "max_relative_energy_drift", "steps_taken", "compute_time_ms"):
            if k in diagnostics:
                val = diagnostics[k]
                s_rows.append([_safe_text(k), f"{val:.6g}" if isinstance(val, (int, float)) else _safe_text(val)])
        s_table = Table(s_rows, colWidths=[3.2 * inch, 3.5 * inch])
        s_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D9488")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(s_table)

    # Assumptions & Limitations
    assumptions = payload.get("assumptions", [])
    limitations = payload.get("limitations", [])
    if assumptions:
        story.append(Paragraph("4. Physical Assumptions", h2_style))
        for a in assumptions:
            story.append(Paragraph(f"&bull; {_safe_text(a)}", body_style))
    if limitations:
        story.append(Paragraph("5. Limitations &amp; Notes", h2_style))
        for lim in limitations:
            story.append(Paragraph(f"&bull; {_safe_text(lim)}", body_style))
    notes = payload.get("notes", "")
    if notes:
        story.append(Paragraph("6. Researcher Notes", h2_style))
        story.append(Paragraph(_safe_text(notes), body_style))

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "<i>Generated locally by PaperPhysics (Draw it. Scan it. Simulate it.). SI units used throughout internal computation.</i>",
            sub_style,
        )
    )
    doc.build(story)
    return buf.getvalue()
