"""Tests for stage7/store.py. Every record is also held to the contract with the fixture checker.

Run from the project root:  .venv/bin/python stage7/test_store.py
"""
import itertools
import json
import tempfile
import threading
from pathlib import Path

from check_fixtures import check_documents
from store import DocumentStore


def make_store(tmp):
    ticks = itertools.count()
    return DocumentStore(Path(tmp) / "documents.json", clock=lambda: f"2026-12-18T09:00:{next(ticks):02d}Z")


def contract_problems(store):
    return check_documents({"documents": store.list()})


def test_lifecycle_follows_the_contract():
    with tempfile.TemporaryDirectory() as tmp:
        store = make_store(tmp)
        doc = store.create("aaa", "a.pdf", "pdf", 1000)
        assert doc["status"] == "processing" and doc["pages"] is None and doc["stage"] == "extracting"
        assert contract_problems(store) == []
        store.set_stage("aaa", "embedding", 0.55)
        assert store.get("aaa")["stage"] == "embedding" and contract_problems(store) == []
        store.set_ready("aaa", pages=36, chunks=186)
        assert store.get("aaa") == {**store.get("aaa"), "status": "ready", "progress": 1.0, "stage": None, "pages": 36, "chunks": 186}
        assert contract_problems(store) == []
        store.create("bbb", "b.md", "md", 5)
        store.set_failed("bbb", "no_text", "No text could be extracted.")
        failed = store.get("bbb")
        assert failed["status"] == "failed" and failed["error"] == {"code": "no_text", "message": "No text could be extracted."}
        assert contract_problems(store) == []
    print("ok  processing, ready and failed records all pass the contract checker")


def test_survives_a_restart():
    with tempfile.TemporaryDirectory() as tmp:
        store = make_store(tmp)
        store.create("aaa", "a.pdf", "pdf", 1000)
        store.set_ready("aaa", 3, 9)
        again = DocumentStore(Path(tmp) / "documents.json")
        assert again.list() == store.list() and again.get("aaa")["chunks"] == 9
        assert not list(Path(tmp).glob("*.tmp")), "no temporary file left behind"
        assert json.loads((Path(tmp) / "documents.json").read_text())["documents"][0]["id"] == "aaa"
    print("ok  a new DocumentStore on the same file sees the same documents; no .tmp file is left")


def test_bad_stage_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        store = make_store(tmp)
        store.create("aaa", "a.pdf", "pdf", 1)
        for stage, progress in (("done", 0.5), ("embedding", 1.0), ("embedding", -0.1)):
            try:
                store.set_stage("aaa", stage, progress)
                raise AssertionError(f"accepted {stage!r}, {progress}")
            except ValueError:
                pass
    print("ok  an unknown stage, or progress outside 0 to below 1, is refused")


def test_delete_and_late_updates():
    with tempfile.TemporaryDirectory() as tmp:
        store = make_store(tmp)
        store.create("aaa", "a.pdf", "pdf", 1)
        assert store.delete("aaa") is True and store.delete("aaa") is False and store.get("aaa") is None
        assert store.set_ready("aaa", 1, 1) is None and store.list() == [], "a deleted document is not resurrected"
    print("ok  delete reports whether it found the document; a late update cannot bring it back")


def test_uploading_a_failed_document_again_restarts_it():
    with tempfile.TemporaryDirectory() as tmp:
        store = make_store(tmp)
        store.create("aaa", "a.pdf", "pdf", 1)
        store.set_failed("aaa", "parse_failed", "broken")
        store.create("aaa", "a.pdf", "pdf", 1)
        doc = store.get("aaa")
        assert doc["status"] == "processing" and doc["error"] is None and len(store.list()) == 1
    print("ok  creating the same id again replaces the failed record with a fresh processing one")


def test_reconcile_at_startup():
    with tempfile.TemporaryDirectory() as tmp:
        store = make_store(tmp)
        for name in ("interrupted", "lost", "fine"):
            store.create(name, f"{name}.pdf", "pdf", 1)
        store.set_ready("lost", 1, 1)
        store.set_ready("fine", 1, 1)
        changed = store.reconcile(indexed_ids=["fine"])
        assert sorted(changed) == ["interrupted", "lost"]
        assert store.get("interrupted")["error"]["code"] == "processing_failed"
        assert store.get("lost")["status"] == "failed" and store.get("fine")["status"] == "ready"
        assert contract_problems(store) == [] and store.reconcile(indexed_ids=["fine"]) == []
    print("ok  at startup an interrupted document and one missing from the index become failed; others stay")


def test_list_is_ordered_by_time():
    with tempfile.TemporaryDirectory() as tmp:
        store = make_store(tmp)
        for name in ("c", "a", "b"):
            store.create(name, f"{name}.md", "md", 1)
        assert [d["id"] for d in store.list()] == ["c", "a", "b"], "oldest first"
    print("ok  documents are listed oldest first")


def test_threads_do_not_corrupt_the_file():
    with tempfile.TemporaryDirectory() as tmp:
        store = DocumentStore(Path(tmp) / "documents.json")

        def worker(n):
            for i in range(25):
                key = f"{n}-{i}"
                store.create(key, f"{key}.md", "md", 1)
                store.set_stage(key, "chunking", 0.3)
                store.set_ready(key, 1, 2)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(store.list()) == 200 and DocumentStore(Path(tmp) / "documents.json").list() == store.list()
        assert contract_problems(store) == []
    print("ok  8 threads x 25 documents: 200 records, and the file on disk matches memory")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nall tests passed")
