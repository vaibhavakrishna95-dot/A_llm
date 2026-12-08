"""Integration tests for the FastAPI endpoints."""

from fastapi.testclient import TestClient

from amity_llm.api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["college_name"] == "Amity University Bengaluru"
    assert body["indexed_chunks"] > 0


def test_sources_endpoint() -> None:
    res = client.get("/api/sources")
    assert res.status_code == 200
    body = res.json()
    assert "01_university_overview.md" in body["files"]


def test_chat_endpoint() -> None:
    res = client.post(
        "/api/chat",
        json={"question": "What Law programs are offered at Amity Bengaluru?", "history": []},
    )
    assert res.status_code == 200
    body = res.json()
    assert "LL.B." in body["answer"]
    assert len(body["citations"]) > 0


def test_ui_homepage_served() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "Amity University Bengaluru" in res.text
