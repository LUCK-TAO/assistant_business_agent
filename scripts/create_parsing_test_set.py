"""Generate small, redistributable fixtures for every supported parser path."""

import json
from pathlib import Path

from docx import Document as WordDocument
from openpyxl import Workbook
from PIL import Image, ImageDraw
from pptx import Presentation
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests" / "fixtures" / "parsing"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _normal_pdf()
    _scanned_pdf()
    _word_table()
    _slides()
    _workbook()
    manifest = {
        "normal.pdf": {"kind": "text_pdf", "expected": "Travel allowance limit is 600 CNY."},
        "scanned.pdf": {"kind": "scanned_pdf", "expected": "SCANNED INVOICE TOTAL 600 CNY"},
        "policy.docx": {"kind": "word_table", "expected": "Beijing"},
        "roadmap.pptx": {"kind": "slides", "expected": "Project Nebula"},
        "budget.xlsx": {"kind": "multi_sheet_excel", "expected": "Finance"},
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Created {len(manifest)} parsing fixtures in {OUTPUT}")


def _normal_pdf() -> None:
    canvas = Canvas(str(OUTPUT / "normal.pdf"))
    canvas.setTitle("Travel Policy")
    canvas.drawString(72, 780, "Travel Policy")
    canvas.drawString(72, 750, "Travel allowance limit is 600 CNY.")
    canvas.showPage()
    canvas.save()


def _scanned_pdf() -> None:
    image = Image.new("RGB", (1400, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.text((120, 360), "SCANNED INVOICE TOTAL 600 CNY", fill="black", font_size=46)
    image.save(OUTPUT / "scanned.pdf", "PDF", resolution=150.0)


def _word_table() -> None:
    document = WordDocument()
    document.add_heading("Hotel limits", level=1)
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "City"
    table.rows[0].cells[1].text = "Limit"
    row = table.add_row().cells
    row[0].text = "Beijing"
    row[1].text = "600 CNY"
    document.save(OUTPUT / "policy.docx")


def _slides() -> None:
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Project Nebula"
    slide.placeholders[1].text = "Owner: Research team"
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Milestone"
    slide.placeholders[1].text = "Public beta: 2026-10-01"
    presentation.save(OUTPUT / "roadmap.pptx")


def _workbook() -> None:
    workbook = Workbook()
    hr = workbook.active
    hr.title = "HR"
    hr.append(["Policy", "Value"])
    hr.append(["Annual leave", "10 days"])
    finance = workbook.create_sheet("Finance")
    finance.append(["Quarter", "Budget"])
    finance.append(["Q4", 1200000])
    workbook.save(OUTPUT / "budget.xlsx")


if __name__ == "__main__":
    main()
