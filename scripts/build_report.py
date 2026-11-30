"""Render README.md (the report) to report/report.html and report/report.pdf.

    python scripts/build_report.py      # needs Google Chrome for the PDF step
"""

import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
md = (ROOT / "README.md").read_text()
md = md.replace("report/figures/", "figures/").replace("(report/report.pdf)", "(report.pdf)")
body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "sane_lists"])
body = re.sub(r'<a href="(results|llmserve|bench|analysis|configs|deploy|scripts|tests)/',
              r'<a href="https://github.com/soumyadipsarkar2/gpu-efficient-llm-inference/tree/main/\1/', body)
css = """
@page { size: Letter; margin: 0.6in 0.65in; }
body { font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; font-size: 9.6pt; line-height: 1.36;
       color: #1a1a1a; max-width: 7in; margin: 0 auto; background: #fff; }
h1 { font-size: 18pt; line-height: 1.2; margin: 0 0 4pt; }
h2 { font-size: 13.5pt; border-bottom: 1px solid #ccc; padding-bottom: 2pt; margin-top: 18pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin-top: 14pt; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
table { border-collapse: collapse; margin: 6pt 0 10pt; font-size: 8.6pt; width: 100%; break-inside: avoid; }
th, td { border: 1px solid #d0d0d0; padding: 2.5pt 5pt; text-align: left; vertical-align: top; }
th { background: #f2f2f0; }
img { max-width: 88%; display: block; margin: 6pt auto 2pt; break-inside: avoid; }
p:has(> img) { break-inside: avoid; break-after: avoid; }
em { color: #444; }
code { font-family: Menlo, monospace; font-size: 8.6pt; background: #f4f4f2; padding: 0 2pt; border-radius: 2px; }
pre { background: #f4f4f2; padding: 6pt 8pt; font-size: 8.2pt; overflow-x: auto; break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { border-left: 3px solid #2a78d6; margin: 8pt 0; padding: 2pt 10pt; background: #f5f8fd; }
a { color: #1a5fb4; text-decoration: none; }
hr { border: none; border-top: 1px solid #ddd; }
"""
html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>GPU-Efficient LLM Inference</title><style>{css}</style></head><body>{body}</body></html>"""
out = ROOT / "report" / "report.html"
out.write_text(html)
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={ROOT / 'report' / 'report.pdf'}", out.as_uri()], check=True,
               stderr=subprocess.DEVNULL)
print("wrote report/report.html and report/report.pdf")
