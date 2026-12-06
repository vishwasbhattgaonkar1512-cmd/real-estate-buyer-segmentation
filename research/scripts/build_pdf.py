"""Build publication-style A4 PDF from research/research_paper.md and research/figures/."""

import re
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[2]
MD_PATH = ROOT / "research" / "research_paper.md"
PDF_PATH = ROOT / "research" / "research_paper.pdf"


def add_header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawString(2 * cm, A4[1] - 1.3 * cm, "Real Estate Buyer Intelligence — Research Paper")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.drawString(2 * cm, 1.2 * cm, "Vishwas Bhattgaonkar | Unified Mentor / Parcl Co. Limited")
    canvas.restoreState()


def clean_md(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"`(.+?)`", r"<font name='Courier' size='9'>\1</font>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    text = text.replace("\\$", "$")
    return text


def build_pdf():
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PaperTitle", parent=styles["Title"], fontSize=20, leading=26,
        alignment=TA_CENTER, textColor=colors.HexColor("#1f4e79"), spaceAfter=14,
    )
    subtitle_style = ParagraphStyle(
        "SubTitle", parent=styles["Normal"], fontSize=11, leading=16,
        alignment=TA_CENTER, textColor=colors.HexColor("#374151"), spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontSize=13, leading=17,
        textColor=colors.HexColor("#1f4e79"), spaceBefore=14, spaceAfter=6,
    )
    h3_style = ParagraphStyle(
        "H3", parent=styles["Heading3"], fontSize=11, leading=14,
        textColor=colors.HexColor("#2e75b6"), spaceBefore=10, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=10, leading=14.5,
        alignment=TA_JUSTIFY, spaceAfter=6, textColor=colors.HexColor("#111827"),
    )
    caption_style = ParagraphStyle(
        "Caption", parent=styles["Normal"], fontSize=8.8, leading=12,
        alignment=TA_CENTER, textColor=colors.HexColor("#4b5563"), spaceAfter=10,
    )
    eq_style = ParagraphStyle(
        "Equation", parent=styles["Normal"], fontName="Courier", fontSize=9.5,
        leading=13, alignment=TA_CENTER, spaceBefore=6, spaceAfter=8,
        backColor=colors.HexColor("#f3f4f6"),
    )

    doc = SimpleDocTemplate(
        str(PDF_PATH), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
        title="Real Estate Buyer Segmentation and Investment Profiling",
        author="Vishwas Bhattgaonkar",
    )

    story = []
    # Title Page
    story.append(Spacer(1, 3.5 * cm))
    story.append(Paragraph("Machine Learning-Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence", title_style))
    story.append(Spacer(1, 0.6 * cm))
    story.append(Paragraph("<b>Author:</b> Vishwas Bhattgaonkar", subtitle_style))
    story.append(Paragraph("<b>Organization Context:</b> Unified Mentor / Parcl Co. Limited", subtitle_style))
    story.append(Paragraph("<b>Project:</b> Real Estate Buyer Intelligence", subtitle_style))
    story.append(Spacer(1, 1.0 * cm))
    story.append(Paragraph("<b>GitHub:</b> https://github.com/vishwasbhattgaonkar1512-cmd/real-estate-buyer-segmentation", subtitle_style))
    story.append(Paragraph("<b>Live App:</b> https://real-estate-buyer-segmentation-kkaxw6dsyzkcugcsghgjfy.streamlit.app/", subtitle_style))
    story.append(PageBreak())

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---" or line.startswith("# ") or line.startswith("**Author:") or line.startswith("**Organization") or line.startswith("**Repository:") or line.startswith("**Live Application:"):
            i += 1
            continue

        if line.startswith("## "):
            story.append(Paragraph(clean_md(line[3:]), h2_style))
            i += 1
            continue

        if line.startswith("### "):
            story.append(Paragraph(clean_md(line[4:]), h3_style))
            i += 1
            continue

        if line.startswith("$$") and line.endswith("$$"):
            story.append(Paragraph(clean_md(line[2:-2].strip()), eq_style))
            i += 1
            continue

        if line.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            if m:
                img_rel = m.group(2)
                img_path = ROOT / "research" / img_rel
                if img_path.exists():
                    with PILImage.open(img_path) as im:
                        w, h = im.size
                    max_w = A4[0] - 4.2 * cm
                    scale = min(max_w / w, (10.5 * cm) / h)
                    story.append(Spacer(1, 0.2 * cm))
                    story.append(Image(str(img_path), width=w * scale, height=h * scale))
            i += 1
            continue

        if line.startswith("*") and line.endswith("*") and not line.startswith("**"):
            story.append(Paragraph(clean_md(line), caption_style))
            i += 1
            continue

        if line.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_str = lines[i].strip()
                if not re.match(r"^\|[\s\-:|]+\|$", row_str):
                    cells = [Paragraph(clean_md(c.strip()), ParagraphStyle("TCell", fontSize=8, leading=10)) for c in row_str.strip("|").split("|")]
                    table_lines.append(cells)
                i += 1
            if table_lines:
                n_cols = len(table_lines[0])
                col_w = (A4[0] - 4.2 * cm) / n_cols
                t = Table(table_lines, colWidths=[col_w] * n_cols, repeatRows=1)
                t.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(Spacer(1, 0.15 * cm))
                story.append(t)
                story.append(Spacer(1, 0.25 * cm))
            continue

        story.append(Paragraph(clean_md(line), body_style))
        i += 1

    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    print(f"Built PDF: {PDF_PATH}")


if __name__ == "__main__":
    build_pdf()
