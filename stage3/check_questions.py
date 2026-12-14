"""Stage 3, step 4: check that every question's `source` really is in the PDF,
on the page we claim.

PDF text has hard line breaks in the middle of sentences, so before comparing
we collapse all whitespace (newlines, double spaces, trailing spaces) to one space.

Run from the project root:  python stage3/check_questions.py
"""
import json
import re
from pathlib import Path

from extract_pages import extract_pages


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


if __name__ == "__main__":
    questions = json.loads(Path("eval/questions_nist.json").read_text(encoding="utf-8"))
    pages = extract_pages("sample_docs/NIST.CSWP.29.pdf")
    normalized = [(p["page_index"], p["page_label"], normalize(p["text"])) for p in pages]

    for q in questions:
        if q["source"] is None:
            print(f"Q{q['id']}: negative question, nothing to check")
            continue

        source = normalize(q["source"])
        hits = [(index, label) for index, label, text in normalized if source in text]
        expected = (q["page_index"], q["page_label"])

        if not hits:
            status = "NOT FOUND in any page"
        elif hits == [expected]:
            status = "OK (found only on the expected page)"
        elif expected in hits:
            status = f"AMBIGUOUS: also on {[h for h in hits if h != expected]}"
        else:
            status = f"WRONG PAGE: found on {hits}, expected {expected}"
        print(f"Q{q['id']}: {status}")
