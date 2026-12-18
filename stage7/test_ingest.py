"""Tests for stage7/ingest.py. PDFs are built on the fly with PyMuPDF, so no sample files are needed.

Run from the project root:  .venv/bin/python stage7/test_ingest.py
"""
import tempfile
from pathlib import Path

import pymupdf

from contract_rules import page_display
from ingest import SECTION_CHARS, IngestError, document_id, ingest_file, kind_of, split_sections

SENTENCES = ("The program tracks spare parts in a central system. Contractors hold parts at many sites. "
             "Records can show the wrong location. Auditors found gaps in the inventory. ")


def make_pdf(path, page_texts):
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 540, 760), text, fontsize=10)
    doc.save(str(path))
    doc.close()


def expect_error(code, fn):
    try:
        fn()
    except IngestError as error:
        assert error.code == code, f"expected {code}, got {error.code}"
        return error
    raise AssertionError(f"expected IngestError({code})")


def test_document_id_and_kind():
    assert document_id(b"abc") == document_id(b"abc") and document_id(b"abc") != document_id(b"abd")
    assert len(document_id(b"abc")) == 12 and int(document_id(b"abc"), 16) >= 0
    assert [kind_of(n) for n in ("a.PDF", "b.md", "c.txt", "d.docx", "noext")] == ["pdf", "md", "txt", None, None]
    print("ok  the id is a 12-hex content hash; file kinds come from the extension (case-insensitive)")


def test_split_sections():
    assert split_sections("") == [] and split_sections(" \n\n ") == []
    assert split_sections("one short paragraph") == ["one short paragraph"]
    paragraphs = [("p%d " % i) * 150 for i in range(10)]            # about 450 characters each
    sections = split_sections("\n\n".join(paragraphs))
    assert len(sections) > 1 and all(len(s) <= SECTION_CHARS for s in sections)
    assert "\n\n".join(sections).split("\n\n") == [p.strip() for p in paragraphs], "no text lost, cut only at blank lines"
    huge = "word " * 2000                                             # one paragraph, over the limit
    assert split_sections(huge) == [huge.strip()], "a long paragraph stays whole"
    assert split_sections("a\r\n\r\nb") == ["a\n\nb"], "Windows line endings are normalized"
    print("ok  sections: cut at blank lines under 3000 characters, nothing lost, a long paragraph stays whole")


def test_markdown_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "stored-abc123.md"
        path.write_text("# Notes\n\n" + "\n\n".join(SENTENCES * 5 for _ in range(8)), encoding="utf-8")
        stages = []
        pages, chunks = ingest_file(path, "notes.md", "md", on_stage=stages.append)
    assert stages == ["extracting", "chunking"]
    assert pages >= 3 and chunks
    assert {c["file"] for c in chunks} == {"notes.md"}, "the original name, not the stored one"
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    labels = sorted({int(c["page_label"]) for c in chunks})
    assert labels == list(range(1, pages + 1)) and page_display(chunks[0]["page_index"], chunks[0]["page_label"]) == "p. 1"
    print(f"ok  a markdown file becomes {pages} numbered sections and {len(chunks)} chunks that cite as notes.md, p. N")


def test_text_encoding_and_empty():
    with tempfile.TemporaryDirectory() as tmp:
        bom = Path(tmp) / "bom.txt"
        bom.write_bytes("﻿".encode("utf-8") + "Hello there. This is text.".encode("utf-8"))
        assert ingest_file(bom, "bom.txt", "txt")[1][0]["text"].startswith("Hello"), "a BOM is dropped"
        bad = Path(tmp) / "bad.txt"
        bad.write_bytes(b"\xff\xfe\x00\x81 not utf-8")
        expect_error("parse_failed", lambda: ingest_file(bad, "bad.txt", "txt"))
        empty = Path(tmp) / "empty.txt"
        empty.write_text("  \n\n  \n", encoding="utf-8")
        expect_error("no_text", lambda: ingest_file(empty, "empty.txt", "txt"))
    print("ok  a BOM is dropped; text that is not UTF-8 is parse_failed; a blank file is no_text")


def test_pdf_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "9f8e7d.pdf"  # stored under its id, not its name
        make_pdf(path, [SENTENCES * 3, SENTENCES * 4 + "Page two ends here. ", SENTENCES * 2 + "A third page. "])
        pages, chunks = ingest_file(path, "report.pdf", "pdf")
    assert pages == 3 and chunks
    assert {c["file"] for c in chunks} == {"report.pdf"}, "citations must carry the uploaded name"
    assert {c["page_index"] for c in chunks} == {0, 1, 2}
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    print(f"ok  a 3-page PDF gives {len(chunks)} chunks on pages 1 to 3, cited under its own name")


def test_short_pdfs_keep_their_text():
    """The stage 3 cleaner calls a line a running header when it is near the top of at least half the
    pages. On 1 or 2 pages that is almost every line, so a short PDF used to lose its text."""
    def page(p):
        return " ".join(f"Page {p} covers topic {p}{j} in some detail." for j in range(14))
    with tempfile.TemporaryDirectory() as tmp:
        for n_pages in (1, 2, 4):
            path = Path(tmp) / f"short{n_pages}.pdf"
            make_pdf(path, [page(p) for p in range(1, n_pages + 1)])
            pages, chunks = ingest_file(path, "short.pdf", "pdf")
            text = " ".join(c["text"] for c in chunks)
            assert pages == n_pages and f"Page {n_pages} covers topic {n_pages}13" in text, f"{n_pages}-page PDF lost its text"
    print("ok  PDFs of 1, 2 and 4 pages keep all their text (no false running headers)")


def test_pdf_without_text_and_broken_pdf():
    with tempfile.TemporaryDirectory() as tmp:
        blank = Path(tmp) / "scan.pdf"
        make_pdf(blank, ["", ""])
        error = expect_error("no_text", lambda: ingest_file(blank, "scan.pdf", "pdf"))
        assert "scan" in error.message
        broken = Path(tmp) / "broken.pdf"
        broken.write_bytes(b"this is not a pdf at all")
        expect_error("parse_failed", lambda: ingest_file(broken, "broken.pdf", "pdf"))
    print("ok  a PDF with no text is no_text (looks like a scan); a corrupt PDF is parse_failed")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nall tests passed")
