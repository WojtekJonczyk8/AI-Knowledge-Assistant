"""Stage 7, step 7b-3: start the real app.

Run from the project root (uvicorn calls build_app, so importing this file loads nothing):

    .venv/bin/uvicorn main:build_app --factory --app-dir stage7 --port 8000

Settings, as environment variables or in .env:
    ANTHROPIC_API_KEY   needed for answers. Without it uploads work, and /api/ask says no model is configured.
    QDRANT_URL          for example http://localhost:6333 (start it with `docker start qdrant`).
                        Unset: an in-memory store. Nothing survives a restart, and the registry then
                        marks the old documents as failed ("upload again").
    APP_DATA_DIR        where the document registry and the temporary uploads live (default: data,
                        which .gitignore already covers)

The embedding model and the cross-encoder take about half a minute to load. They load in a
background thread, so the server answers at once: /api/health says ready=false, and uploads and
questions get 503 not_ready until the models are in memory.
"""
import logging
import os
import threading
from pathlib import Path

from dotenv import load_dotenv

from answer import AnthropicLLM
from api import create_app
from index import Index, connect, load_models
from store import DocumentStore

log = logging.getLogger("stage7")


class Models:
    """The two models, loaded in a background thread. `ready` flips to True when both are in memory."""

    def __init__(self, loader=load_models):
        self.embedder = self.reranker = self.error = None
        self._loader, self._done = loader, threading.Event()

    def load(self):
        try:
            self.embedder, self.reranker = self._loader()
            self._done.set()
            log.info("models loaded")
        except Exception as error:  # ready stays False; the server keeps running and says so in /api/health
            self.error = error
            log.exception("loading the models failed")

    def start(self):
        threading.Thread(target=self.load, name="load-models", daemon=True).start()
        return self

    @property
    def ready(self):
        return self._done.is_set()


class LazyEmbedder:
    """Stands in for the embedding model while it loads. Only used once `models.ready` is true,
    because uploads and questions are refused before that."""

    def __init__(self, models):
        self.models = models

    def encode(self, *args, **kwargs):
        return self.models.embedder.encode(*args, **kwargs)


class LazyReranker:
    def __init__(self, models):
        self.models = models

    def predict(self, *args, **kwargs):
        return self.models.reranker.predict(*args, **kwargs)


def build_app(env=None, loader=load_models):
    """The real app. `env` and `loader` exist so tests can use their own settings and fake models."""
    if env is None:
        load_dotenv(".env")
        env = os.environ
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    data_dir = Path(env.get("APP_DATA_DIR", "data"))
    qdrant_url = env.get("QDRANT_URL") or None
    models = Models(loader)
    index = Index(connect(qdrant_url), LazyEmbedder(models), LazyReranker(models))
    try:
        index.client.get_collections()
    except Exception as error:
        raise RuntimeError(f"Cannot reach Qdrant at {qdrant_url}. Start it with `docker start qdrant`, "
                           "or unset QDRANT_URL to use the in-memory store.") from error
    if qdrant_url is None:
        log.warning("QDRANT_URL is not set: using an in-memory store. Documents are lost when the server stops.")

    llm = AnthropicLLM() if env.get("ANTHROPIC_API_KEY") else None
    if llm is None:
        log.warning("ANTHROPIC_API_KEY is not set: uploads work, but /api/ask will answer 503.")

    store = DocumentStore(data_dir / "documents.json")
    app = create_app(index, store, data_dir / "uploads", llm=llm, ready=lambda: models.ready)
    app.state.models = models
    models.start()
    return app
