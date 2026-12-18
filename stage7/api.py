"""Stage 7, step 7b-2: the HTTP API (FastAPI). Documents now; /api/ask comes in 7b-3.

    GET    /api/health
    GET    /api/documents
    POST   /api/documents          multipart, field "file"; returns at once, processing continues
    GET    /api/documents/{id}     the client polls this until status is not "processing"
    DELETE /api/documents/{id}

`create_app` is a factory: the search index, the document registry and the processing function are
passed in, so tests run it with fakes and the real server (7b-3) runs it with the real models.
The app holds no logic of its own beyond the HTTP rules in stage7/api_contract.md: ingestion is
stage7/ingest.py, bookkeeping is stage7/store.py, search is stage7/index.py.

Every error, including FastAPI's own (validation, unknown route), is returned as
    {"error": {"code": "...", "message": "..."}}
which is the contract's error shape.
"""
import logging
import re
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from ingest import MAX_BYTES, IngestError, document_id, ingest_file, kind_of

log = logging.getLogger(__name__)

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


def create_app(index, store, upload_dir, process=process_document, ready=lambda: True):
    """`process` and `ready` are parameters so tests can observe the `processing` state and the
    startup phase: `ready()` says whether the models have finished loading."""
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

    return app
