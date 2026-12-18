"""Tests for stage7/api.py (documents part). The app runs in-process through FastAPI's TestClient,
with fake models and Qdrant's in-memory mode. Document records are also held to the contract with
the fixture checker.

Run from the project root:  .venv/bin/python stage7/test_api.py
"""
import json
import logging
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

import api
from answer import ReplayLLM
from api import create_app
from check_fixtures import check_documents, check_stream
from index import Index, connect
from store import DocumentStore
from test_index import FakeEmbedder, FakeReranker
from test_ingest import SENTENCES, make_pdf

logging.disable(logging.CRITICAL)  # failures are provoked on purpose
MARKDOWN = ("# Spare parts\n\n" + "\n\n".join(SENTENCES * 3 for _ in range(3))).encode()


class Env:
    """A fresh app with its own temporary folder, index and registry."""

    def __init__(self, tmp, **options):
        self.tmp = Path(tmp)
        self.index = Index(connect(), FakeEmbedder(), FakeReranker())
        self.store = DocumentStore(self.tmp / "documents.json")
        self.app = create_app(self.index, self.store, self.tmp / "uploads", **options)
        self.client = TestClient(self.app, raise_server_exceptions=False)

    def upload(self, name, data):
        return self.client.post("/api/documents", files={"file": (name, data)})

    def documents(self):
        return self.client.get("/api/documents").json()["documents"]


def error_of(response, status, code):
    assert response.status_code == status, (response.status_code, response.text)
    body = response.json()
    assert set(body) == {"error"} and body["error"]["code"] == code and body["error"]["message"], body
    return body["error"]


def test_health():
    with tempfile.TemporaryDirectory() as tmp:
        assert Env(tmp).client.get("/api/health").json() == {"status": "ok", "ready": True, "qdrant": "ok"}
        starting = Env(tmp, ready=lambda: False)
        assert starting.client.get("/api/health").json()["ready"] is False
        broken = Env(tmp)
        broken.index.client = type("Down", (), {"get_collections": lambda self: 1 / 0})()
        assert broken.client.get("/api/health").json() == {"status": "ok", "ready": False, "qdrant": "unreachable"}
    print("ok  health reports ready, still-loading and Qdrant-unreachable")


def test_upload_processes_a_markdown_file():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(tmp)
        response = env.upload("notes.md", MARKDOWN)
        assert response.status_code == 202
        started = response.json()
        assert started["status"] == "processing" and started["name"] == "notes.md" and started["type"] == "md"
        done = env.client.get(f"/api/documents/{started['id']}").json()
        assert done["status"] == "ready" and done["chunks"] > 0 and done["pages"] >= 1 and done["progress"] == 1.0
        assert env.index.document_ids() == [started["id"]]
        assert not list((env.tmp / "uploads").glob("*")), "the stored upload is removed once it is indexed"
        assert check_documents({"documents": env.documents()}) == []
        found = env.index.search("spare parts", mode="hybrid", top_k=2)
        assert found and found[0]["file"] == "notes.md" and found[0]["label"].startswith("notes.md, p. ")
    print("ok  an upload returns 202 processing, ends up ready and searchable, cited under its own name")


def test_upload_a_pdf():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(tmp)
        make_pdf(Path(tmp) / "src.pdf", [SENTENCES * 3, SENTENCES * 3])  # two identical pages, still kept
        response = env.upload("report.pdf", (Path(tmp) / "src.pdf").read_bytes())
        doc = env.client.get(f"/api/documents/{response.json()['id']}").json()
        assert doc["status"] == "ready" and doc["pages"] == 2 and doc["type"] == "pdf"
    print("ok  a PDF upload becomes a ready document with its page count")


def test_processing_state_is_visible():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(tmp, process=lambda *args: None)          # a worker that never finishes
        doc_id = env.upload("notes.md", MARKDOWN).json()["id"]
        doc = env.client.get(f"/api/documents/{doc_id}").json()
        assert doc["status"] == "processing" and doc["stage"] == "extracting" and doc["chunks"] is None
        assert check_documents({"documents": env.documents()}) == []
    print("ok  while a document is processing it reports stage and progress, with null pages and chunks")


def test_progress_stages_in_order():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(tmp)
        seen = []
        original = env.store.set_stage
        env.store.set_stage = lambda doc_id, stage, progress: (seen.append((stage, progress)), original(doc_id, stage, progress))[1]
        env.upload("notes.md", MARKDOWN)
        assert [s for s, _ in seen] == ["extracting", "chunking", "embedding", "storing"]
        assert [p for _, p in seen] == sorted(p for _, p in seen) and seen[-1][1] < 1.0
    print("ok  the stages arrive in order with rising progress, and 1.0 is only for ready")


def test_same_file_twice_returns_the_existing_document():
    with tempfile.TemporaryDirectory() as tmp:
        calls = []
        env = Env(tmp, process=lambda *args: calls.append(args))
        first = env.upload("notes.md", MARKDOWN)
        second = env.upload("copy-of-notes.md", MARKDOWN)
        assert (first.status_code, second.status_code) == (202, 200)
        assert second.json() == first.json() and len(env.documents()) == 1 and len(calls) == 1
    print("ok  uploading the same bytes again returns 200 with the existing document and does no work")


def test_failed_document_is_retried_by_a_new_upload():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(tmp)
        blank = b"  \n\n  "
        doc_id = env.upload("empty.txt", blank).json()["id"]
        failed = env.client.get(f"/api/documents/{doc_id}").json()
        assert failed["status"] == "failed" and failed["error"]["code"] == "no_text" and failed["stage"] is None
        again = env.upload("empty.txt", blank)
        assert again.status_code == 202, "a failed document is processed again"
        assert check_documents({"documents": env.documents()}) == []
    print("ok  a blank file fails with no_text; uploading it again starts a new attempt (202)")


def test_broken_pdf_and_unexpected_failure():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(tmp)
        doc = env.client.get(f"/api/documents/{env.upload('broken.pdf', b'not a pdf').json()['id']}").json()
        assert doc["status"] == "failed" and doc["error"]["code"] == "parse_failed"
        env.index.add_document = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secret internal detail"))
        doc = env.client.get(f"/api/documents/{env.upload('ok.md', MARKDOWN).json()['id']}").json()
        assert doc["status"] == "failed" and doc["error"]["code"] == "processing_failed"
        assert "secret" not in doc["error"]["message"], "internal details must not reach the client"
    print("ok  a corrupt PDF is parse_failed; an unexpected crash is processing_failed without leaking details")


def test_upload_validation():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(tmp)
        error_of(env.upload("report.docx", b"x"), 415, "unsupported_file_type")
        error_of(env.upload("noextension", b"x"), 415, "unsupported_file_type")
        missing = error_of(env.client.post("/api/documents", data={"other": "x"}), 422, "invalid_request")
        assert missing["details"][0]["field"] == "file"
        original, api.MAX_BYTES = api.MAX_BYTES, 100
        try:
            error_of(env.upload("big.md", b"x" * 101), 413, "file_too_large")
            assert env.upload("ok.md", b"x" * 100).status_code == 202, "exactly the limit is allowed"
        finally:
            api.MAX_BYTES = original
        assert env.documents()[0]["name"] == "ok.md"
        tricky = env.upload("../../etc/evil.md", b"some text. more text.").json()
        assert tricky["name"] == "evil.md", "directories in a file name are dropped"
    print("ok  unsupported type 415, missing file 422 with details, too large 413 (limit is inclusive), paths stripped")


def test_not_found_and_method_errors_use_the_contract_shape():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(tmp)
        error_of(env.client.get("/api/documents/nope"), 404, "document_not_found")
        error_of(env.client.delete("/api/documents/nope"), 404, "document_not_found")
        error_of(env.client.get("/api/nothing-here"), 404, "not_found")
        error_of(env.client.put("/api/documents"), 405, "method_not_allowed")
    print("ok  unknown document, unknown route and wrong method all return {error: {code, message}}")


def test_delete():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(tmp)
        doc_id = env.upload("notes.md", MARKDOWN).json()["id"]
        response = env.client.delete(f"/api/documents/{doc_id}")
        assert response.status_code == 204 and response.content == b""
        assert env.documents() == [] and env.index.document_ids() == [] and env.index.search("spare parts") == []
        error_of(env.client.get(f"/api/documents/{doc_id}"), 404, "document_not_found")
    print("ok  delete removes the document from the registry and the search index")


def test_deleting_while_processing_leaves_nothing_behind():
    with tempfile.TemporaryDirectory() as tmp:
        env = Env(tmp)
        original = env.index.add_document

        def delete_midway_then_add(doc_id, chunks, on_stage=None):
            env.store.delete(doc_id)              # the user clicks delete while the document is being indexed
            env.index.delete_document(doc_id)
            return original(doc_id, chunks, on_stage=on_stage)  # ... and the worker finishes anyway

        env.index.add_document = delete_midway_then_add
        env.upload("notes.md", MARKDOWN)
        assert env.documents() == [] and env.index.document_ids() == [], "a deleted document must not come back"
    print("ok  a delete in the middle of indexing leaves nothing behind (no orphan chunks, no ghost record)")


def test_not_ready_and_unexpected_errors():
    with tempfile.TemporaryDirectory() as tmp:
        error_of(Env(tmp, ready=lambda: False).upload("notes.md", MARKDOWN), 503, "not_ready")
        env = Env(tmp)
        env.store.list = lambda: 1 / 0
        error = error_of(env.client.get("/api/documents"), 500, "internal_error")
        assert "division" not in error["message"]
    print("ok  uploads during startup get 503 not_ready; a bug gives 500 internal_error without details")


def test_startup_reconciles_the_registry():
    with tempfile.TemporaryDirectory() as tmp:
        store = DocumentStore(Path(tmp) / "documents.json")
        store.create("stuck", "a.pdf", "pdf", 1)
        store.create("lost", "b.pdf", "pdf", 1)
        store.set_ready("lost", 1, 1)
        app = create_app(Index(connect(), FakeEmbedder(), FakeReranker()), store, Path(tmp) / "uploads")
        docs = {d["id"]: d for d in TestClient(app).get("/api/documents").json()["documents"]}
        assert docs["stuck"]["status"] == docs["lost"]["status"] == "failed"
        assert docs["stuck"]["error"]["code"] == "processing_failed"
    print("ok  at startup an interrupted document and one missing from the index are shown as failed")


# ---- /api/ask -------------------------------------------------------------------------------

ANSWER = "Contractors hold spare parts at many sites [notes.md, p. 1]. See also [notes.md, p. 99]."


def parse_sse(text):
    """The events in a text/event-stream body, as {"event", "data"} dicts. Also checks the framing."""
    events = []
    for block in text.split("\n\n"):
        if not block:
            continue
        lines = block.split("\n")
        assert len(lines) == 2 and lines[0].startswith("event: ") and lines[1].startswith("data: "), block
        events.append({"event": lines[0][7:], "data": json.loads(lines[1][6:])})
    return events


def ready_environment(tmp, llm=None, **options):
    env = Env(tmp, llm=llm or ReplayLLM(ANSWER, piece_size=6), **options)
    assert env.upload("notes.md", MARKDOWN).status_code == 202
    return env


def ask(env, **body):
    return env.client.post("/api/ask", json={"question": "Who holds spare parts?", **body})


def test_ask_streams_events_the_contract_accepts():
    with tempfile.TemporaryDirectory() as tmp:
        env = ready_environment(tmp)
        response = ask(env)
        assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        events = parse_sse(response.text)
        assert check_stream({"events": events}) == []
        names = [e["event"] for e in events]
        assert names[:3] == ["status", "status", "sources"] and names[-1] == "done"
        done = events[-1]["data"]
        assert done["cited_ranks"] and done["invented_labels"] == ["notes.md, p. 99"]
        assert done["config"] == {"mode": "hybrid_rerank", "top_k": 5, "pool": 30} and done["answer"] == ANSWER
        assert all(c["file"] == "notes.md" for c in next(e for e in events if e["event"] == "sources")["data"]["chunks"])
    print("ok  /api/ask returns text/event-stream that parses, passes the contract checker, ends with done")


def test_ask_options_reach_the_search():
    with tempfile.TemporaryDirectory() as tmp:
        env = ready_environment(tmp)
        events = parse_sse(ask(env, mode="vector", top_k=2).text)
        assert [e["data"]["stage"] for e in events if e["event"] == "status"] == ["searching", "generating"]
        assert len(next(e for e in events if e["event"] == "sources")["data"]["chunks"]) == 2
        assert events[-1]["data"]["config"] == {"mode": "vector", "top_k": 2, "pool": 30}
    print("ok  mode and top_k from the request are used (vector mode has no reranking status)")


def test_ask_validation():
    with tempfile.TemporaryDirectory() as tmp:
        env = ready_environment(tmp)
        for body, field in (({"question": "   "}, "question"), ({"question": "x" * 1001}, "question"),
                            ({"top_k": 0}, "top_k"), ({"top_k": 11}, "top_k"), ({"pool": 9}, "pool"),
                            ({"pool": 101}, "pool"), ({"mode": "magic"}, "mode"), ({"document_ids": "a"}, "document_ids")):
            error = error_of(ask(env, **body), 422, "invalid_request")
            assert error["details"][0]["field"] == field, (body, error["details"])
        error_of(env.client.post("/api/ask", json={}), 422, "invalid_request")
        error_of(env.client.post("/api/ask", content=b"not json"), 422, "invalid_request")
        assert ask(env, question="  padded question  ", top_k=10, pool=10).status_code == 200, "the limits are inclusive"
    print("ok  bad questions, limits, modes and bodies give 422 invalid_request naming the field")


def test_ask_needs_a_finished_document():
    with tempfile.TemporaryDirectory() as tmp:
        error_of(ask(Env(tmp, llm=ReplayLLM("x"))), 409, "no_documents")                  # nothing uploaded
        waiting = Env(tmp, llm=ReplayLLM("x"), process=lambda *args: None)                 # uploaded, never finishes
        doc_id = waiting.upload("notes.md", MARKDOWN).json()["id"]
        error_of(ask(waiting), 409, "no_documents")
        error_of(ask(waiting, document_ids=[doc_id]), 409, "no_documents")
        error_of(ask(ready_environment(tmp + "/b"), document_ids=["nope"]), 404, "document_not_found")
    print("ok  no finished document gives 409 no_documents; an unknown id gives 404 document_not_found")


def test_ask_searches_only_the_chosen_documents():
    with tempfile.TemporaryDirectory() as tmp:
        env = ready_environment(tmp)
        other = env.upload("other.md", ("The zebra crossing is by the school. " * 30).encode()).json()["id"]
        mine = next(d["id"] for d in env.documents() if d["name"] == "notes.md")
        def files_in(response):
            return {c["file"] for c in next(e for e in parse_sse(response.text) if e["event"] == "sources")["data"]["chunks"]}
        assert files_in(ask(env, document_ids=[other])) == {"other.md"}
        assert files_in(ask(env, document_ids=[mine])) == {"notes.md"}
        assert files_in(ask(env)) == {"notes.md", "other.md"}, "null searches every finished document"
    print("ok  document_ids restricts the search; null searches all finished documents")


def test_ask_not_ready_or_no_model():
    with tempfile.TemporaryDirectory() as tmp:
        starting = Env(tmp + "/s", llm=ReplayLLM("x"), ready=lambda: False)
        error_of(ask(starting), 503, "not_ready")
        no_model = Env(tmp + "/n")
        error = error_of(ask(no_model), 503, "not_ready")
        assert "ANTHROPIC_API_KEY" in error["message"]
    print("ok  while the models load, or with no language model configured, ask answers 503 not_ready")


def test_model_failure_ends_the_stream_with_an_error_event():
    with tempfile.TemporaryDirectory() as tmp:
        env = ready_environment(tmp, llm=ReplayLLM(ANSWER, piece_size=4, fail_after=3))
        response = ask(env)
        events = parse_sse(response.text)
        assert response.status_code == 200, "the status was already sent when the failure happened"
        assert events[-1]["event"] == "error" and events[-1]["data"]["code"] == "upstream_error"
        assert "done" not in [e["event"] for e in events]
    print("ok  a model failure mid-stream is an error event at the end (HTTP status stays 200)")


def test_sse_framing():
    event = {"event": "token", "data": {"text": "a\nb “quoted” é"}}
    text = api.to_sse(event)
    assert text == 'event: token\ndata: {"text": "a\\nb “quoted” é"}\n\n', text
    assert parse_sse(text) == [event], "a newline inside the text must not break the framing"
    print("ok  SSE framing: one data line of JSON, newlines escaped, non-ASCII kept readable")


def test_closing_the_response_stops_the_model():
    with tempfile.TemporaryDirectory() as tmp:
        llm = ReplayLLM("word " * 4000, piece_size=2)
        env = ready_environment(tmp, llm=llm)
        # Keep the answer generator alive ourselves. Otherwise Python frees it the moment the response
        # ends, which would stop the model stream by accident and hide a missing explicit close.
        kept, real = [], api.answer_stream
        api.answer_stream = lambda *args, **kwargs: kept.append(real(*args, **kwargs)) or kept[-1]
        try:
            with env.client.stream("POST", "/api/ask", json={"question": "Who holds spare parts?"}) as response:
                for line in response.iter_lines():
                    if line.startswith("event: token"):
                        break
        finally:
            api.answer_stream = real
        assert kept and llm.stopped_early, "the client left, but the model was still being read"
    print("ok  a client that stops reading stops the model stream too")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nall tests passed")
