"""Uploaded Word, PowerPoint and PDF files read as text (aei_reports.extract), and an .xls
workbook previewed as a table."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from app.assistant import documents


def _deck(path: Path) -> Path:
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Coverage is lowest in the north"
    slide.placeholders[1].text_frame.text = "Mandera has 3.1 clinics per 100,000 people"
    slide.notes_slide.notes_text_frame.text = "Open with the two numbers."
    prs.save(path)
    return path


def _pdf(path: Path, line: str) -> Path:
    """A one-page PDF with a text layer, written by hand."""
    stream = f"BT /F1 12 Tf 72 740 Td ({line}) Tj ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font "
            "<< /F1 4 0 R >> >> /Contents 5 0 R >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"]
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)
    return path


def _old_excel(folder: Path) -> Path:
    """An .xls workbook, saved by LibreOffice from an .xlsx."""
    import pandas as pd

    pd.DataFrame({"county": ["Mandera", "Wajir"], "clinics": [3.1, 4.4]}).to_excel(
        folder / "t.xlsx", index=False)
    subprocess.run(["soffice", f"-env:UserInstallation={(folder / 'lo').as_uri()}", "--headless",
                    "--convert-to", "xls", "--outdir", str(folder), str(folder / "t.xlsx")],
                   capture_output=True, timeout=180)
    return folder / "t.xls"


class UploadedDocumentsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_deck_is_read_slide_by_slide(self):
        deck = _deck(self.tmp / "deck.pptx")
        self.assertEqual(documents.kind_of(deck), "document")
        note = documents.context_note("deck.pptx", deck)
        self.assertIn("via read_document", note)
        self.assertIn("## Slide 1: Coverage is lowest in the north\nMandera has 3.1 clinics", note)
        full = documents.full_content(deck)
        self.assertEqual(full["kind"], "document")
        self.assertTrue(full["content"].endswith("Notes: Open with the two numbers."))

    @unittest.skipIf(shutil.which("pdftotext") is None, "no pdftotext")
    def test_a_pdf_is_read_page_by_page(self):
        pdf = _pdf(self.tmp / "brief.pdf", "Real GDP falls 0.21 %")
        self.assertEqual(documents.full_content(pdf),
                         {"kind": "document", "content": "[page 1]\nReal GDP falls 0.21 %"})

    @unittest.skipIf(shutil.which("soffice") is None, "no LibreOffice")
    def test_an_old_excel_workbook_is_previewed_as_a_table(self):
        preview = documents.preview(_old_excel(self.tmp))
        self.assertTrue(preview.startswith("Excel workbook, sheets:"))
        self.assertIn("Mandera", preview)


if __name__ == "__main__":
    unittest.main()
