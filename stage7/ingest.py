"""Stage 7, step 7b-1: turn an uploaded file into chunks the index can store.

    PDF       the stage 3 pipeline: extract pages, strip running headers, sentence-aware chunks
              (500 characters, overlap 100, exactly what stages 3 to 6 measured)
    TXT, MD   no pages exist, so the text is cut into consecutive sections of about 3000 characters
              (at paragraph breaks) and numbered 1, 2, 3 ... The numbers play the role of page
              labels, so a citation reads "notes.md, p. 3" and the contract needs no change.

A file the pipeline cannot use raises IngestError with a code the API shows to the user:
    parse_failed   corrupt or unreadable (a broken PDF, a text file that is not UTF-8)
    no_text        readable, but there is no text in it (for example a scanned PDF)

No models and no network here: embedding is the index's job.
"""
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, "stage3")
from clean_pages import clean_pages  # noqa: E402
from extract_pages import extract_pages  # noqa: E402
from sentence_chunks import chunk_pages_by_sentence  # noqa: E402

KINDS = {".pdf": "pdf", ".txt": "txt", ".md": "md"}
MAX_BYTES = 20 * 1024 * 1024
SECTION_CHARS = 3000
CHUNK_SIZE, OVERLAP = 500, 100
MIN_PAGES_FOR_CLEANING = 5  # a judgement call, not a measured value: stage 3 was built on 32 and 36 pages


class IngestError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


def document_id(data):
    """The first 12 hex characters of the content's SHA-256: the same file always gets the same id."""
    return hashlib.sha256(data).hexdigest()[:12]


def kind_of(filename):
    """"pdf", "txt" or "md" from the file name, or None for anything else."""
    return KINDS.get(Path(filename).suffix.lower())


def split_sections(text):
    """Cut text into sections of about SECTION_CHARS at blank lines. A paragraph longer than
    that stays whole (the chunker splits it later)."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")) if p.strip()]
    sections, current = [], ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > SECTION_CHARS:
            sections.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        sections.append(current)
    return sections


def _text_pages(path, name):
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise IngestError("parse_failed", "The file is not valid UTF-8 text.") from None
    return [{"file": name, "page_index": i, "page_label": str(i + 1), "text": section}
            for i, section in enumerate(split_sections(text))]


def _pdf_pages(path, name):
    try:
        pages = extract_pages(path)
    except Exception:
        raise IngestError("parse_failed", "The PDF could not be read. It may be corrupt or encrypted.") from None
    for page in pages:
        page["file"] = name  # extract_pages used the name of the stored file; citations need the real one
    return pages


def ingest_file(path, name, kind, on_stage=None):
    """Read a stored upload and return (number of pages, chunks). `on_stage` is called with
    "extracting" and then "chunking" so a caller can report progress. Raises IngestError."""
    say = on_stage or (lambda stage: None)
    say("extracting")
    pages = _pdf_pages(path, name) if kind == "pdf" else _text_pages(path, name)
    say("chunking")
    # The stage 3 cleaner calls a line a running header if it is near the top of at least half the
    # pages. That only makes sense on a long document: on 1 or 2 pages almost any line qualifies and
    # the text vanishes. So short PDFs are chunked as they are (page numbers stay in the text).
    usable = clean_pages(pages) if kind == "pdf" and len(pages) >= MIN_PAGES_FOR_CLEANING else pages
    chunks = chunk_pages_by_sentence(usable, CHUNK_SIZE, OVERLAP)
    if not chunks:
        raise IngestError("no_text", "No text could be extracted." +
                          (" The PDF looks like a scan." if kind == "pdf" else ""))
    return len(pages), chunks
