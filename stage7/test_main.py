"""Tests for stage7/main.py: the wiring, with fake models and no network.

Run from the project root:  .venv/bin/python stage7/test_main.py
"""
import logging
import tempfile
import threading
import time

from fastapi.testclient import TestClient

from main import build_app
from test_index import FakeEmbedder, FakeReranker

logging.disable(logging.CRITICAL)
FAKES = lambda: (FakeEmbedder(), FakeReranker())  # noqa: E731


def wait_until_ready(app, seconds=10):
    deadline = time.time() + seconds
    while not app.state.models.ready and time.time() < deadline:
        time.sleep(0.01)
    assert app.state.models.ready, "the models did not finish loading"


def test_models_load_in_the_background():
    gate = threading.Event()

    def slow_loader():
        gate.wait(10)
        return FakeEmbedder(), FakeReranker()

    with tempfile.TemporaryDirectory() as tmp:
        app = build_app({"APP_DATA_DIR": tmp}, loader=slow_loader)
        client = TestClient(app)
        assert client.get("/api/health").json()["ready"] is False, "the server answers while models load"
        refused = client.post("/api/documents", files={"file": ("a.md", b"Some text. More text.")})
        assert refused.status_code == 503 and refused.json()["error"]["code"] == "not_ready"
        gate.set()
        wait_until_ready(app)
        assert client.get("/api/health").json() == {"status": "ok", "ready": True, "qdrant": "ok"}
        assert client.post("/api/documents", files={"file": ("a.md", b"Some text. More text.")}).status_code == 202
    print("ok  the server answers at once; uploads get 503 until the models are loaded, then work")


def test_without_an_api_key_uploads_work_and_ask_says_why():
    with tempfile.TemporaryDirectory() as tmp:
        app = build_app({"APP_DATA_DIR": tmp}, loader=FAKES)
        wait_until_ready(app)
        client = TestClient(app)
        assert client.post("/api/documents", files={"file": ("a.md", b"Some text. More text.")}).status_code == 202
        error = client.post("/api/ask", json={"question": "What?"}).json()["error"]
        assert error["code"] == "not_ready" and "ANTHROPIC_API_KEY" in error["message"]
    print("ok  with no ANTHROPIC_API_KEY the app still starts; /api/ask explains what is missing")


def test_with_an_api_key_a_model_is_configured():
    with tempfile.TemporaryDirectory() as tmp:
        app = build_app({"APP_DATA_DIR": tmp, "ANTHROPIC_API_KEY": "sk-test-not-a-real-key"}, loader=FAKES)
        wait_until_ready(app)
        # nothing is sent to the network: there is no document, so ask stops before reaching the model
        error = TestClient(app).post("/api/ask", json={"question": "What?"}).json()["error"]
        assert error["code"] == "no_documents"
    print("ok  with a key set, ask gets past the model check (and stops at no_documents, no network used)")


def test_unreachable_qdrant_fails_loudly():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            build_app({"APP_DATA_DIR": tmp, "QDRANT_URL": "http://127.0.0.1:1"}, loader=FAKES)
            raise AssertionError("expected a RuntimeError")
        except RuntimeError as error:
            assert "docker start qdrant" in str(error)
    print("ok  an unreachable Qdrant stops the start with a message that says what to do")


def test_registry_survives_a_restart_but_in_memory_chunks_do_not():
    with tempfile.TemporaryDirectory() as tmp:
        first = build_app({"APP_DATA_DIR": tmp}, loader=FAKES)
        wait_until_ready(first)
        TestClient(first).post("/api/documents", files={"file": ("a.md", b"Some text. More text.")})
        second = build_app({"APP_DATA_DIR": tmp}, loader=FAKES)          # a restart with an in-memory index
        doc = TestClient(second).get("/api/documents").json()["documents"][0]
        assert doc["status"] == "failed" and "Upload the file again" in doc["error"]["message"]
    print("ok  after a restart with the in-memory store the old document is shown as failed, not as ready")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nall tests passed")
