"""Stage 7: build the shared API fixtures (stage7/fixtures/*.json) from REAL stage 6 data.

What is real: the question, the five retrieved passages (rebuilt from the GAO PDF with the same
chunking as stage 6, using the chunk ids stored in stage6/generation.json), the answer text, the
token usage. What is made up: the scores and the timings (stage 6 did not store the reranker
scores), and the few synthetic fixtures, which say so in their "note".

A fixture is one recorded answer stream: the request plus the list of server-sent events in the
order the contract defines. The frontend mock and the backend tests read the same files.

Run from the project root:  .venv/bin/python stage7/build_fixtures.py
Then check them:            .venv/bin/python stage7/check_fixtures.py
"""
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "stage3")
from clean_pages import clean_pages  # noqa: E402
from extract_pages import extract_pages  # noqa: E402
from sentence_chunks import chunk_pages_by_sentence  # noqa: E402

from contract_rules import (CITATION, is_abstained, is_weak_match, page_display,  # noqa: E402
                            relevance_from_logit, source_label)

PDF = Path("sample_docs/gao-f35.pdf")
GENERATION = Path("stage6/generation.json")
OUT = Path("stage7/fixtures")
MODEL = "claude-sonnet-5-5"
CONFIG = {"mode": "hybrid_rerank", "top_k": 5, "pool": 30}
REAL_NOTE = ("Question, passages, answer text and token usage are real (GAO F-35 report, stage 6 "
             "generation.json, config rerank). Scores and timings are made up: stage 6 did not store them.")

# Made-up cross-encoder logits, best first (real ones range roughly -11 to +11).
SCORES = {
    "rerank:8": [7.9, 3.1, 1.2, -0.8, -2.4],
    "rerank:27": [-3.2, -4.8, -5.5, -6.1, -6.9],
    "rerank:24": [1.4, 0.6, -0.9, -1.7, -3.0],
}

pages = clean_pages(extract_pages(str(PDF)))
chunks = chunk_pages_by_sentence(pages, 500, 100)
doc_id = hashlib.sha256(PDF.read_bytes()).hexdigest()[:12]
generation = json.loads(GENERATION.read_text(encoding="utf-8"))


def chunk_payload(rank, chunk_index, score):
    c = chunks[chunk_index]
    return {
        "rank": rank,
        "chunk_id": f"{doc_id}:{chunk_index}",
        "document_id": doc_id,
        "file": c["file"],
        "page_index": c["page_index"],
        "page_label": c["page_label"],
        "page_display": page_display(c["page_index"], c["page_label"]),
        "label": source_label(c["file"], c["page_index"], c["page_label"]),
        "text": c["text"],
        "score": score,
        "relevance": round(relevance_from_logit(score), 3),
    }


def answer_events(answer, chunk_list):
    """token and citation events for an answer. A [label] of a chunk in the prompt becomes a
    citation event (ranks = every chunk with that label); any other bracket stays plain text."""
    events, invented = [], []
    parts = CITATION.split(answer)  # text, label, text, label, ..., text
    for i, part in enumerate(parts):
        if i % 2 == 0:
            for piece in re.findall(r"\S+\s*|\s+", part):
                events.append({"event": "token", "data": {"text": piece}})
        else:
            ranks = [c["rank"] for c in chunk_list if c["label"] == part]
            if ranks:
                events.append({"event": "citation", "data": {"label": part, "ranks": ranks}})
            else:
                invented.append(part)
                events.append({"event": "token", "data": {"text": f"[{part}]"}})
    return events, invented


def stream_fixture(key, name, description):
    entry = generation[key]
    qid = int(key.split(":")[1])
    question = entry["question"]
    chunk_list = [chunk_payload(r, ci, s) for r, (ci, s) in enumerate(zip(entry["chunk_ids"], SCORES[key]), 1)]
    body, invented = answer_events(entry["answer"], chunk_list)
    cited = sorted({r for e in body if e["event"] == "citation" for r in e["data"]["ranks"]})
    events = [
        {"event": "status", "data": {"stage": "searching"}},
        {"event": "status", "data": {"stage": "reranking"}},
        {"event": "sources", "data": {"chunks": chunk_list, "timings_ms": {"retrieval": 640}}},
        {"event": "status", "data": {"stage": "generating"}},
        *body,
        {"event": "done", "data": {
            "answer": entry["answer"],
            "cited_ranks": cited,
            "invented_labels": invented,
            "abstained": is_abstained(entry["answer"]),
            "weak_match": is_weak_match(CONFIG["mode"], chunk_list),
            "highlights": None,
            "stop_reason": "end_turn",
            "model": MODEL,
            "config": CONFIG,
            "timings_ms": {"retrieval": 640, "generation": 1480},
            "usage": {"input_tokens": entry["usage"]["input"], "output_tokens": entry["usage"]["output"]},
        }},
    ]
    return {"name": name, "description": description, "note": REAL_NOTE,
            "source": {"eval_question_id": qid, "generation_key": key},
            "request": {"question": question, "document_ids": None, **CONFIG}, "events": events}


def write(fixture_name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{fixture_name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote stage7/fixtures/{fixture_name}.json")


# 1. A normal answer: the answer chunk is rank 1 and cited.
answer = stream_fixture("rerank:8", "answer",
                        "A normal answer. The answer passage is rank 1 and cited (eval Q8).")
write("answer", answer)

# 2. An abstention: the model says it doesn't know. It still cites a passage (a real behaviour), and
#    the rule marks it abstained because the text begins with "I don't know".
write("abstain", stream_fixture("rerank:27", "abstain",
                                "The question has no answer in the report (eval Q27, a negative). The answer begins "
                                "with \"I don't know\" and still cites a passage, so abstained is true."))

# 3. A fluent non-answer: cited, confident opening, hedge at the end. The rule does NOT mark it
#    abstained (the known limit of decision 1), so the UI must rely on the visible evidence.
hedged = stream_fixture("rerank:24", "hedged_non_answer",
                        "A fluent, cited answer to a question whose answer passage was not retrieved (eval Q24). "
                        "abstained is false although the answer is not there: the known limit of the heuristic.")
write("hedged_non_answer", hedged)

# 4. SYNTHETIC: the hedged stream with every score pushed down, so that the top one falls below the
#    weak-match threshold and the server's rule gives weak_match = true (step 7e).
weak = copy.deepcopy(hedged)
weak["name"] = "weak_match_ui"
weak["description"] = ("SYNTHETIC. The hedged answer, but with all scores lowered so that the best passage is below "
                       "the weak-match threshold: weak_match is true. Only to exercise the warning in the UI.")
weak["note"] = "Synthetic: the scores were lowered by hand. " + REAL_NOTE
for event in weak["events"]:
    if event["event"] == "sources":
        for c in event["data"]["chunks"]:
            c["score"] = round(c["score"] - 8, 2)
            c["relevance"] = round(relevance_from_logit(c["score"]), 3)
        weak_chunks = event["data"]["chunks"]
weak["events"][-1]["data"]["weak_match"] = is_weak_match(CONFIG["mode"], weak_chunks)
assert weak["events"][-1]["data"]["weak_match"] is True
write("weak_match_ui", weak)

# 5. SYNTHETIC: the provider fails halfway. Sources and a few tokens arrive, then an error ends the stream.
broken = copy.deepcopy(answer)
broken["name"] = "error_midstream"
broken["description"] = ("SYNTHETIC. The LLM provider fails while the answer is being written: sources and some "
                         "tokens arrive, then an error event ends the stream (no done event).")
broken["note"] = "Synthetic: the stream was cut by hand and an error event appended. " + REAL_NOTE
cut = next(i for i, e in enumerate(broken["events"]) if e["event"] == "token") + 8
broken["events"] = broken["events"][:cut] + [
    {"event": "error", "data": {"code": "upstream_error",
                                "message": "The language model service failed while the answer was being written."}}]
write("error_midstream", broken)

# 6. Documents: a list with one ready, one processing and one failed document.
write("documents", {
    "name": "documents",
    "description": "GET /api/documents with one document in each status.",
    "note": ("The first document is the real GAO PDF (page and chunk counts computed). The other two are synthetic "
             "examples of the processing and failed states."),
    "documents": [
        {"id": doc_id, "name": PDF.name, "type": "pdf", "size_bytes": PDF.stat().st_size, "pages": len(pages),
         "chunks": len(chunks), "status": "ready", "progress": 1.0, "stage": None, "error": None,
         "added_at": "2026-12-18T09:30:00Z"},
        {"id": "0f1e2d3c4b5a", "name": "meeting-notes.md", "type": "md", "size_bytes": 18234, "pages": None,
         "chunks": None, "status": "processing", "progress": 0.55, "stage": "embedding", "error": None,
         "added_at": "2026-12-18T09:41:12Z"},
        {"id": "9a8b7c6d5e4f", "name": "scan.pdf", "type": "pdf", "size_bytes": 2048000, "pages": None,
         "chunks": None, "status": "failed", "progress": 0.1, "stage": None,
         "error": {"code": "no_text", "message": "No text could be extracted. The PDF looks like a scan."},
         "added_at": "2026-12-18T09:44:03Z"},
    ],
})
