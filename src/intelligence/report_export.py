"""
src/intelligence/report_export.py - PDF export for the situation report (Screen 5).
Renders the plain-text/markdown report into a simple paginated PDF via fpdf2.
"""
import re
from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _strip_markdown(line: str) -> str:
    line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
    line = re.sub(r"[#>]", "", line)
    line = line.replace("🚨", "").replace("🔴", "[HIGH]").replace("🟡", "[MED]").replace("🟢", "[LOW]")
    line = line.encode("latin-1", "ignore").decode("latin-1")
    return line.strip()


def report_to_pdf_bytes(report_text: str, title: str = "Disaster Intelligence Situation Report") -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, _strip_markdown(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", size=10)
    pdf.ln(2)

    for raw_line in report_text.splitlines():
        line = _strip_markdown(raw_line)
        if not line:
            pdf.ln(3)
            continue
        if line.startswith("|"):
            pdf.set_font("Courier", size=8)
            pdf.multi_cell(0, 5, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_font("Helvetica", size=10)
        else:
            pdf.multi_cell(0, 6, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    return bytes(pdf.output())
