"""Scan a PDF and list pages with interesting features (tables, keywords).

Run from the project root:
  python experiments/03_pdf_scan_pages.py [pdf_path] [keyword ...]

Page numbers printed here are file indexes, counted from 0. The page number
printed on the page itself can differ (the NIST PDF has 4 front-matter pages).
"""
import sys

import pymupdf

pdf_path = sys.argv[1] if len(sys.argv) > 1 else "sample_docs/NIST.CSWP.29.pdf"
keywords = sys.argv[2:] or ["GV.OC-01"]

doc = pymupdf.open(pdf_path)
print(f"{pdf_path}: {doc.page_count} pages\n")

for i, page in enumerate(doc):
  text = page.get_text()
  flags = []

  # find_tables() looks at the drawn lines/boxes on the page and guesses
  # where tables are. It can miss tables or find false ones.
  n_tables = len(page.find_tables().tables)
  if n_tables:
    flags.append(f"{n_tables} table(s)")

  if "Table " in text:
    flags.append("mentions 'Table '")

  for kw in keywords:
    if kw in text:
      flags.append(f"contains '{kw}'")

  if flags:
    print(f"page index {i}: {', '.join(flags)}")
