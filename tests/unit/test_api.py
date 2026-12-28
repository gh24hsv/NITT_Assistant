"""API surface without models or a database (I10). Lifespan (model loading) is
not run: ``TestClient`` is used without its context manager."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import MAX_QUESTION_CHARS, app, state

client = TestClient(app)


def test_chat_page_is_served_with_the_unofficial_notice() -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "Unofficial" in page.text
    assert client.get("/static/app.js").status_code == 200


def test_questions_are_validated() -> None:
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    too_long = "x" * (MAX_QUESTION_CHARS + 1)
    assert client.post("/api/ask", json={"question": too_long}).status_code == 422


def test_requests_before_models_load_are_refused_not_answered() -> None:
    assert state.deps is None
    assert client.post("/api/ask", json={"question": "hostel rules"}).status_code == 503
    stream = client.post("/api/ask/stream", json={"question": "hostel rules"})
    events = [ln for ln in stream.text.splitlines() if ln.startswith("event: ")]
    assert events == ["event: status", "event: error"]  # nothing unverified is streamed
