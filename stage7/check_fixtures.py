"""Stage 7: check every fixture in stage7/fixtures/ against the rules of stage7/api_contract.md.

It checks the SHAPE and the CONSISTENCY of a stream (event order, rank numbers, that the tokens
and citations rebuild the final answer, that the derived fields agree with the rules), not whether
an answer is right. Plain Python, no dependencies. Exit code 1 if anything is wrong, so it can run
in CI later.

Run from the project root:  .venv/bin/python stage7/check_fixtures.py
"""
import json
import sys
from pathlib import Path

from contract_rules import CITATION, is_abstained

EVENTS = {"status", "sources", "token", "citation", "done", "error"}
STAGES = {"searching", "reranking", "generating"}
CHUNK_KEYS = {"rank", "chunk_id", "document_id", "file", "page_index", "page_label", "page_display",
              "label", "text", "score", "relevance"}
DONE_KEYS = {"answer", "cited_ranks", "invented_labels", "abstained", "weak_match", "highlights",
             "stop_reason", "model", "config", "timings_ms", "usage"}
DOC_KEYS = {"id", "name", "type", "size_bytes", "pages", "chunks", "status", "progress", "stage", "error", "added_at"}
DOC_STAGES = {"extracting", "chunking", "embedding", "storing"}


def check_stream(fx):
    problems = []
    events = fx["events"]
    names = [e["event"] for e in events]
    if not set(names) <= EVENTS:
        problems.append(f"unknown event names: {sorted(set(names) - EVENTS)}")
    if names.count("sources") != 1:
        return problems + [f"expected exactly one sources event, found {names.count('sources')}"]
    at = names.index("sources")
    if any(n in ("token", "citation", "done") for n in names[:at]):
        problems.append("token, citation or done before sources")
    if names[-1] not in ("done", "error"):
        problems.append(f"stream must end with done or error, ends with {names[-1]}")
    if sum(n in ("done", "error") for n in names) != 1:
        problems.append("expected exactly one done or error event")
    for e in events:
        if e["event"] == "status" and e["data"]["stage"] not in STAGES:
            problems.append(f"bad status stage {e['data']['stage']!r}")

    chunks = events[at]["data"]["chunks"]
    if [c["rank"] for c in chunks] != list(range(1, len(chunks) + 1)):
        problems.append("chunk ranks must be 1..n in order")
    for c in chunks:
        if set(c) != CHUNK_KEYS:
            problems.append(f"rank {c.get('rank')}: chunk keys differ: {sorted(set(c) ^ CHUNK_KEYS)}")
        elif not 0 <= c["relevance"] <= 1:
            problems.append(f"rank {c['rank']}: relevance outside 0..1")
        elif c["label"] != f"{c['file']}, {c['page_display']}":
            problems.append(f"rank {c['rank']}: label does not match file and page_display")
    labels = {c["label"] for c in chunks}

    # Rebuild the answer from the stream the way the client does.
    text, cited = "", set()
    for e in events[at + 1:]:
        if e["event"] == "token":
            text += e["data"]["text"]
        elif e["event"] == "citation":
            d = e["data"]
            if d["label"] not in labels:
                problems.append(f"citation to a label not in the prompt: {d['label']!r}")
            wanted = [c["rank"] for c in chunks if c["label"] == d["label"]]
            if d["ranks"] != wanted:
                problems.append(f"citation {d['label']!r}: ranks {d['ranks']} should be {wanted}")
            cited.update(d["ranks"])
            text += f"[{d['label']}]"

    if names[-1] == "done":
        d = events[-1]["data"]
        if set(d) != DONE_KEYS:
            problems.append(f"done keys differ: {sorted(set(d) ^ DONE_KEYS)}")
            return problems
        if text != d["answer"]:
            problems.append("tokens and citations do not rebuild done.answer")
        if d["cited_ranks"] != sorted(cited):
            problems.append(f"cited_ranks {d['cited_ranks']} should be {sorted(cited)}")
        invented = [m for m in CITATION.findall(d["answer"]) if m not in labels]
        if d["invented_labels"] != invented:
            problems.append(f"invented_labels {d['invented_labels']} should be {invented}")
        if d["abstained"] != is_abstained(d["answer"]):
            problems.append("abstained does not follow the rule")
        if d["weak_match"] not in (None, True, False):
            problems.append("weak_match must be null, true or false")
        if d["highlights"] is not None:
            for h in d["highlights"]:
                n = len(chunks[h["rank"] - 1]["text"])
                if not 0 <= h["start"] < h["end"] <= n:
                    problems.append(f"highlight outside its chunk: {h}")
        if len(chunks) > d["config"]["top_k"]:
            problems.append("more chunks than config.top_k")
    return problems


def check_documents(fx):
    problems = []
    for d in fx["documents"]:
        if set(d) != DOC_KEYS:
            problems.append(f"{d.get('name')}: keys differ: {sorted(set(d) ^ DOC_KEYS)}")
            continue
        if d["status"] == "processing":
            if d["pages"] is not None or d["chunks"] is not None:
                problems.append(f"{d['name']}: processing document must have null pages and chunks")
            if d["stage"] not in DOC_STAGES or not 0 <= d["progress"] <= 1:
                problems.append(f"{d['name']}: bad stage or progress")
        elif d["status"] == "failed":
            if not d["error"] or {"code", "message"} - set(d["error"]):
                problems.append(f"{d['name']}: failed document needs error.code and error.message")
        elif d["status"] == "ready":
            if d["progress"] != 1.0 or d["pages"] is None or d["chunks"] is None:
                problems.append(f"{d['name']}: ready document needs progress 1.0, pages and chunks")
        else:
            problems.append(f"{d['name']}: unknown status {d['status']!r}")
    return problems


bad = 0
for path in sorted(Path("stage7/fixtures").glob("*.json")):
    fx = json.loads(path.read_text(encoding="utf-8"))
    problems = check_stream(fx) if "events" in fx else check_documents(fx)
    kind = f"{len(fx['events'])} events" if "events" in fx else f"{len(fx['documents'])} documents"
    print(f"{'OK  ' if not problems else 'FAIL'} {path.name}  ({kind})")
    for p in problems:
        print(f"       - {p}")
    bad += bool(problems)
sys.exit(1 if bad else 0)
