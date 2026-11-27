"""Tests for the web server."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from kgrag.web.server import create_app


class _FakeService:
    def __init__(self):
        self.stopped = False
        self.last_kwargs: dict[str, Any] = {}
        self.cleared = 0

    def ask(self, question: str, **kwargs):
        self.last_kwargs = kwargs
        if not question.strip():
            raise ValueError("question must not be empty")
        return {
            "question": question,
            "answer": "Fake answer",
            "abstained": False,
            "node_ids": ["regulation:dieu-1"],
            "walk_ids": ["bfs:regulation:dieu-1:0"],
            "context_tokens": 123,
        }

    def clear_cache(self):
        self.cleared += 1
        return 3

    def stop(self):
        self.stopped = True


@pytest.fixture
def client():
    service = _FakeService()
    app = create_app(service)
    with TestClient(app) as test_client:
        yield test_client
    assert service.stopped


def test_index(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Noa-Knowledges" in response.content


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask(client):
    response = client.post("/api/ask", json={"question": "Hello?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Fake answer"
    assert data["abstained"] is False
    assert data["node_ids"] == ["regulation:dieu-1"]
    assert data["walk_ids"] == ["bfs:regulation:dieu-1:0"]


def test_ask_empty_question(client):
    response = client.post("/api/ask", json={"question": "   "})
    assert response.status_code == 422
    assert "question" in response.json()["error"].lower()


def test_ask_default_counts(client):
    response = client.post("/api/ask", json={"question": "Hello?"})
    assert response.status_code == 200
    assert client.app.state.service.last_kwargs == {
        "top_k_nodes": None,
        "top_k_walks_per_node": None,
        "max_context_tokens": None,
        "min_node_score": None,
        "use_cache": None,
        "re_cache": False,
    }


def test_ask_override_counts(client):
    response = client.post(
        "/api/ask",
        json={
            "question": "Hello?",
            "top_k_nodes": 2,
            "top_k_walks_per_node": 1,
            "max_context_tokens": 512,
            "min_node_score": 0.25,
            "use_cache": False,
            "re_cache": True,
        },
    )
    assert response.status_code == 200
    assert client.app.state.service.last_kwargs == {
        "top_k_nodes": 2,
        "top_k_walks_per_node": 1,
        "max_context_tokens": 512,
        "min_node_score": 0.25,
        "use_cache": False,
        "re_cache": True,
    }


def test_ask_invalid_count(client):
    response = client.post(
        "/api/ask",
        json={"question": "Hello?", "top_k_nodes": 0},
    )
    assert response.status_code == 422


def test_ask_invalid_context_and_score(client):
    response = client.post(
        "/api/ask",
        json={"question": "Hello?", "max_context_tokens": 128},
    )
    assert response.status_code == 422

    response = client.post(
        "/api/ask",
        json={"question": "Hello?", "min_node_score": 1.5},
    )
    assert response.status_code == 422


def test_clear_cache(client):
    response = client.post("/api/cache/clear")
    assert response.status_code == 200
    assert response.json() == {"ok": True, "cleared": 3}
    assert client.app.state.service.cleared == 1


def test_service_clear_cache(tmp_path):
    from kgrag.answer_cache import AnswerCache
    from kgrag.providers import FakeChat, FakeEmbedder
    from kgrag.web.service import QAService

    cache_path = tmp_path / "answers.jsonl"
    cache = AnswerCache.load(cache_path)
    cache.add({"question": "q", "answer": "a"})

    service = QAService(
        index_dir=tmp_path / "index",
        chat=FakeChat(),
        embedder=FakeEmbedder(),
        cache=cache,
        manager=None,
    )

    assert service.clear_cache() == 1
    assert cache.records == {}
    assert not cache_path.exists()
