"""Stage 7: the small rules of the API contract, in one place.

The fixture builder, the fixture checker and (later) the FastAPI backend all import these, so a
rule is written once. See stage7/api_contract.md for what each one means.
"""
import math
import re

# `abstained` is true when the answer BEGINS with "I don't know" (decision 1 in the contract).
ABSTAIN = re.compile(r"^\W*(?:i\s+)?(?:do\s+not|don['’]t)\s+know\b", re.IGNORECASE)

# `weak_match` is true when the best passage's cross-encoder logit is below this. Chosen in step 7e
# (stage7/calibrate_weak_match.py) by a rule written before the numbers were seen; it is a first
# guard, not a calibrated probability: 3 of 4 retrieval misses caught, 1 of 22 right retrievals
# flagged, pooled over the GAO dev questions and the NIST set. See the README for the caveats.
WEAK_MATCH_BELOW = -5.68

# A citation label written by the model, e.g. [gao-f35.pdf, p. 14] or [gao-f35.pdf, pdf page 2]
# (the same pattern stage6/generate.py uses). Group 1 is the label without the brackets.
CITATION = re.compile(r"\[([^\[\]]+?, (?:p\. [^\[\]]+|pdf page \d+))\]")


# The exact fields of a Chunk in the `sources` event (see the contract).
CHUNK_KEYS = {"rank", "chunk_id", "document_id", "file", "page_index", "page_label", "page_display",
              "label", "text", "score", "relevance"}


def is_abstained(answer):
    return bool(ABSTAIN.search(answer))


def is_weak_match(mode, chunks):
    """True/False for hybrid_rerank, whose `score` is a cross-encoder logit. None ("unknown") for the
    other modes, whose scores are RRF or cosine values on another scale, and when nothing was found."""
    if mode != "hybrid_rerank" or not chunks:
        return None
    return chunks[0]["score"] < WEAK_MATCH_BELOW


def page_display(page_index, page_label):
    """"p. 14" when the page has a printed label, else "pdf page 3" (1-based)."""
    return f"p. {page_label}" if page_label else f"pdf page {page_index + 1}"


def source_label(file, page_index, page_label):
    return f"{file}, {page_display(page_index, page_label)}"


def relevance_from_logit(score):
    """sigmoid(score): only for drawing a bar. NOT a probability."""
    return 1.0 / (1.0 + math.exp(-score))
