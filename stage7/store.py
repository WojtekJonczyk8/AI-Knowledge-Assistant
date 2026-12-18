"""Stage 7, step 7b-1: the document registry. Remembers every document and where it is in its life.

Qdrant stores chunks, but the API also has to show documents that have no chunks yet
(`processing`) or never will (`failed`). So a small JSON file keeps one record per document, shaped
exactly like the contract's Document:

    {id, name, type, size_bytes, pages, chunks, status, progress, stage, error, added_at}

    processing   pages and chunks are null; stage is extracting | chunking | embedding | storing
    ready        progress 1.0, stage null, pages and chunks known
    failed       error is {code, message}; the record stays so the user can see why and delete it

Writes go to a temporary file first and are swapped in with os.replace, so a crash cannot leave a
half-written registry. A lock makes it safe to use from the request threads and the background
worker at the same time. Single process only: two servers sharing one file would overwrite each
other.
"""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

STAGES = ("extracting", "chunking", "embedding", "storing")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DocumentStore:
    def __init__(self, path, clock=utc_now):
        self.path, self.clock = Path(path), clock
        self._lock = threading.RLock()
        self._docs = {}
        if self.path.exists():
            self._docs = {d["id"]: d for d in json.loads(self.path.read_text(encoding="utf-8"))["documents"]}

    # ---- reading -------------------------------------------------------------------------

    def list(self):
        with self._lock:
            return [dict(d) for d in sorted(self._docs.values(), key=lambda d: (d["added_at"], d["name"]))]

    def get(self, document_id):
        with self._lock:
            doc = self._docs.get(document_id)
            return dict(doc) if doc else None

    # ---- writing -------------------------------------------------------------------------

    def create(self, document_id, name, kind, size_bytes):
        """Register a new document in the processing state (replacing a failed one of the same id)."""
        doc = {"id": document_id, "name": name, "type": kind, "size_bytes": size_bytes, "pages": None,
               "chunks": None, "status": "processing", "progress": 0.0, "stage": "extracting",
               "error": None, "added_at": self.clock()}
        with self._lock:
            self._docs[document_id] = doc
            self._save()
            return dict(doc)

    def set_stage(self, document_id, stage, progress):
        if stage not in STAGES or not 0 <= progress < 1:
            raise ValueError(f"bad stage or progress: {stage!r}, {progress!r}")  # 1.0 is `ready`, not a stage
        return self._change(document_id, status="processing", stage=stage, progress=progress, error=None)

    def set_ready(self, document_id, pages, chunks):
        return self._change(document_id, status="ready", stage=None, progress=1.0, pages=pages,
                            chunks=chunks, error=None)

    def set_failed(self, document_id, code, message):
        return self._change(document_id, status="failed", stage=None, pages=None, chunks=None,
                            error={"code": code, "message": message})

    def delete(self, document_id):
        with self._lock:
            found = self._docs.pop(document_id, None) is not None
            if found:
                self._save()
            return found

    def reconcile(self, indexed_ids):
        """Call once at startup. A document cannot be `processing` when no worker is running, and
        a `ready` one must really be in the search index (an in-memory index starts empty).
        Returns the ids that were changed."""
        indexed, changed = set(indexed_ids), []
        with self._lock:
            for doc in list(self._docs.values()):
                if doc["status"] == "processing":
                    self.set_failed(doc["id"], "processing_failed", "Processing was interrupted by a restart. Upload the file again.")
                    changed.append(doc["id"])
                elif doc["status"] == "ready" and doc["id"] not in indexed:
                    self.set_failed(doc["id"], "processing_failed", "The search index no longer has this document. Upload the file again.")
                    changed.append(doc["id"])
        return changed

    # ---- helpers -------------------------------------------------------------------------

    def _change(self, document_id, **fields):
        with self._lock:
            doc = self._docs.get(document_id)
            if doc is None:  # deleted while it was being processed
                return None
            doc.update(fields)
            self._save()
            return dict(doc)

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps({"documents": list(self._docs.values())}, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
        os.replace(temporary, self.path)
