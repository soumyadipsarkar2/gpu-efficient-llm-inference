"""Render the reports in report/ to HTML and PDF.

    python scripts/build_report.py

report/final_report.md      -> report/CSCE685_Final_Report.pdf  (course report)
report/technical_report.md  -> report/technical_report.pdf      (full write-up)

The PDF step uses headless Google Chrome.
"""

import os
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
REPO = "https://github.com/soumyadipsarkar2/gpu-efficient-llm-inference"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: Letter; margin: 0.7in 0.75in; }
body { font-family: 'Times New Roman', Times, serif; font-size: 10.5pt; line-height: 1.33; color: #111;
       max-width: 6.9in; margin: 0 auto; background: #fff; }
p.repo { font-family: Helvetica, Arial, sans-serif; font-size: 9.5pt; margin: 0 0 14pt; }
h1 { font-size: 17pt; line-height: 1.25; text-align: center; margin: 4pt 0 6pt; }
p.sub { text-align: center; margin: 0 0 14pt; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 7pt; text-align: justify; }
li { margin-bottom: 2pt; }
table { border-collapse: collapse; margin: 6pt auto 4pt; font-size: 9.2pt; break-inside: avoid; }
th, td { border-top: 1px solid #999; border-bottom: 1px solid #999; padding: 2.5pt 6pt; text-align: left; vertical-align: top; }
th { border-top: 1.5px solid #111; border-bottom: 1px solid #111; }
img { display: block; margin: 8pt auto 2pt; max-width: 84%; break-inside: avoid; }
p:has(> img) { break-inside: avoid; break-after: avoid; margin: 0; }
p:has(> em:only-child) { font-size: 9.5pt; text-align: left; }
code { font-family: Menlo, Consolas, monospace; font-size: 9pt; }
pre { background: #f5f5f5; padding: 6pt 8pt; font-size: 8.5pt; break-inside: avoid; }
blockquote { margin: 6pt 0; padding: 2pt 10pt; border-left: 2px solid #999; color: #333; }
a { color: #1a4f9c; text-decoration: none; }
h2 + p, h3 + p { margin-top: 0; }
"""


def build(md_path: Path, pdf_path: Path, title: str) -> None:
    md = md_path.read_text()
    html_body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists", "attr_list"])
    # repository-relative links -> GitHub URLs, so they work from a PDF
    html_body = re.sub(r'href="\.\./([^"]+)"', rf'href="{REPO}/tree/main/\1"', html_body)
    html = (f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body>{html_body}</body></html>")
    html_path = pdf_path.with_suffix(".html")
    html_path.write_text(html)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True, stderr=subprocess.DEVNULL)
    if not os.environ.get("KEEP_HTML"):
        html_path.unlink()
    try:  # document properties (optional: needs pypdf)
        from pypdf import PdfReader, PdfWriter

        w = PdfWriter(clone_from=PdfReader(pdf_path))
        w.add_metadata({"/Title": title, "/Author": "Soumyadip Sarkar", "/Subject": "CSCE 685 Directed Studies",
                        "/Creator": "build_report.py", "/Producer": "build_report.py"})
        with open(pdf_path, "wb") as f:
            w.write(f)
    except ImportError:
        pass
    pages = len(re.findall(rb"/Type\s*/Page[^s]", pdf_path.read_bytes()))
    print(f"wrote {pdf_path.relative_to(ROOT)} ({pages} pages)")


if __name__ == "__main__":
    build(REPORT / "final_report.md", REPORT / "CSCE685_Final_Report.pdf", "CSCE 685 Final Report")
    build(REPORT / "technical_report.md", REPORT / "technical_report.pdf", "Technical Report")
