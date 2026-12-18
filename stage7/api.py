"""Stage 7, steps 7b-2 and 7b-3: the HTTP API (FastAPI).

    GET    /api/health
    GET    /api/documents
    POST   /api/documents          multipart, field "file"; returns at once, processing continues
    GET    /api/documents/{id}     the client polls this until status is not "processing"
    DELETE /api/documents/{id}
    POST   /api/ask                the answer, streamed as server-sent events

`create_app` is a factory: the search index, the document registry, the language model and the
processing function are passed in, so tests run it with fakes and stage7/main.py runs it with the
real models. The app holds no logic of its own beyond the HTTP rules in stage7/api_contract.md:
ingestion is stage7/ingest.py, bookkeeping is stage7/store.py, search is stage7/index.py and the
answer stream is stage7/answer.py.

Every error, including FastAPI's own (validation, unknown route), is returned as
    {"error": {"code": "...", "message": "..."}}
which is the contract's error shape.
"""
import json
import logging
import re
from pathlib import Path
from typing import Annotated, Literal

from fastapi import BackgroundTasks, FastAPI, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from answer import answer_stream
from ingest import MAX_BYTES, IngestError, document_id, ingest_file, kind_of

log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    """The body of POST /api/ask. FastAPI validates it; a bad value becomes a 422 invalid_request.
    (`pool` is at least 10 and `top_k` at most 10, so the contract's "pool >= top_k" always holds.)"""
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    document_ids: list[str] | None = None
    mode: Literal["vector", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(5, ge=1, le=10)
    pool: int = Field(30, ge=10, le=100)


def to_sse(event):
    """One server-sent event: `event: name`, one `data:` line of JSON, then a blank line."""
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"


def close_quietly(stream):
    """Close the answer stream. If a worker thread is in the middle of producing its next event
    the generator refuses (ValueError); it then ends and is closed when it is garbage collected."""
    try:
        stream.close()
    except ValueError:
        pass


async def sse_response_body(events):
    """The response body: the events as text, produced in a worker thread (the models and the
    network calls are blocking). When the client goes away this is cancelled, and the `finally`
    closes the answer stream, which in turn closes the open request to the language model."""
    try:
        async for chunk in iterate_in_threadpool(to_sse(event) for event in events):
            yield chunk
    finally:
        await run_in_threadpool(close_quietly, events)

# How far along a processing document is, by stage (progress is per stage, not per chunk).
PROGRESS = {"extracting": 0.1, "chunking": 0.3, "embedding": 0.5, "storing": 0.9}


class ApiError(Exception):
    def __init__(self, status, code, message, details=None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


def error_body(code, message, details=None):
    body = {"error": {"code": code, "message": message}}
    if details:
        body["error"]["details"] = details
    return body


def process_document(index, store, doc_id, path, name, kind):
    """The background job behind an upload: stored file -> chunks -> index -> `ready` (or `failed`).
    Never raises: every outcome ends up in the registry, where the client polls for it."""
    def stage(name_):
        store.set_stage(doc_id, name_, PROGRESS[name_])

    try:
        pages, chunks = ingest_file(path, name, kind, on_stage=stage)
        index.add_document(doc_id, chunks, on_stage=stage)
        if store.get(doc_id) is None:      # the user deleted it while it was being processed
            index.delete_document(doc_id)
            return
        store.set_ready(doc_id, pages, len(chunks))
    except IngestError as error:
        store.set_failed(doc_id, error.code, error.message)
    except Exception:
        log.exception("processing %s failed", name)
        store.set_failed(doc_id, "processing_failed", "Processing failed unexpectedly. Try the file again.")
    finally:
        Path(path).unlink(missing_ok=True)  # the chunks are in the index now; the upload is not needed


def clean_name(filename):
    """The base name only (no directories), control characters removed, at most 200 characters."""
    name = re.sub(r"[\x00-\x1f\x7f]", "", Path((filename or "").replace("\\", "/")).name).strip()
    if not name:
        raise ApiError(422, "invalid_request", "The upload has no file name.")
    return name[:200]


def create_app(index, store, upload_dir, llm=None, process=process_document, ready=lambda: True):
    """`llm` answers questions (None: /api/ask says it is not configured). `process` and `ready`
    are parameters so tests can observe the `processing` state and the startup phase: `ready()`
    says whether the models have finished loading."""
    upload_dir = Path(upload_dir)
    app = FastAPI(title="Knowledge Assistant API", version="0.1")
    app.state.index, app.state.store = index, store

    changed = store.reconcile(index.document_ids())
    if changed:
        log.warning("marked %d document(s) as failed at startup: %s", len(changed), changed)

    # ---- errors in the contract's shape --------------------------------------------------

    @app.exception_handler(ApiError)
    async def on_api_error(request, error):
        return JSONResponse(error_body(error.code, error.message, error.details), status_code=error.status)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(request, error):
        details = [{"field": ".".join(str(part) for part in e["loc"][1:]) or "body", "message": e["msg"]}
                   for e in error.errors()]
        return JSONResponse(error_body("invalid_request", "The request is not valid.", details), status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(request, error):
        code = {404: "not_found", 405: "method_not_allowed"}.get(error.status_code, "http_error")
        return JSONResponse(error_body(code, str(error.detail)), status_code=error.status_code)

    @app.exception_handler(Exception)
    async def on_unexpected(request, error):
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse(error_body("internal_error", "Something went wrong on our side."), status_code=500)

    def need_ready():
        if not ready():
            raise ApiError(503, "not_ready", "The models are still loading. Try again in a moment.")

    # ---- routes --------------------------------------------------------------------------

    @app.get("/api/health")
    def health():
        try:
            index.client.get_collections()
            qdrant = "ok"
        except Exception:
            qdrant = "unreachable"
        return {"status": "ok", "ready": bool(ready()) and qdrant == "ok", "qdrant": qdrant}

    @app.get("/api/documents")
    def list_documents():
        return {"documents": store.list()}

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: str):
        doc = store.get(doc_id)
        if doc is None:
            raise ApiError(404, "document_not_found", "There is no document with this id.")
        return doc

    @app.post("/api/documents")
    async def upload_document(background: BackgroundTasks, file: UploadFile):
        need_ready()
        name = clean_name(file.filename)
        kind = kind_of(name)
        if kind is None:
            raise ApiError(415, "unsupported_file_type", "Only PDF, TXT and MD files are supported.")
        data = await file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ApiError(413, "file_too_large", f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
        doc_id = document_id(data)
        existing = store.get(doc_id)
        if existing and existing["status"] != "failed":
            return JSONResponse(existing, status_code=200)  # the same file again: nothing to do
        upload_dir.mkdir(parents=True, exist_ok=True)
        path = upload_dir / f"{doc_id}.{kind}"
        path.write_bytes(data)
        doc = store.create(doc_id, name, kind, len(data))
        background.add_task(process, index, store, doc_id, path, name, kind)
        return JSONResponse(doc, status_code=202)

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str):
        if store.get(doc_id) is None:
            raise ApiError(404, "document_not_found", "There is no document with this id.")
        index.delete_document(doc_id)
        store.delete(doc_id)
        for leftover in upload_dir.glob(f"{doc_id}.*"):
            leftover.unlink(missing_ok=True)
        return Response(status_code=204)

    @app.post("/api/ask")
    def ask(request: AskRequest):
        need_ready()
        if llm is None:
            raise ApiError(503, "not_ready", "No language model is configured (is ANTHROPIC_API_KEY set?).")
        unknown = [i for i in request.document_ids or [] if store.get(i) is None]
        if unknown:
            raise ApiError(404, "document_not_found", "There is no document with the id " + ", ".join(unknown) + ".")
        # Only finished documents can be searched; one that is still processing or failed is skipped.
        searchable = {d["id"] for d in store.list() if d["status"] == "ready"}
        scope = sorted(searchable if request.document_ids is None else searchable & set(request.document_ids))
        if not scope:
            raise ApiError(409, "no_documents", "There is no finished document to search in.")
        events = answer_stream(index, llm, request.question, mode=request.mode, top_k=request.top_k,
                               pool=request.pool, document_ids=scope)
        return StreamingResponse(sse_response_body(events), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
