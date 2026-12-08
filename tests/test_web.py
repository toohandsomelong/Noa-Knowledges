"""Tests for the web server."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from kgrag.web.server import create_app
from kgrag.web.service import EmptyIndexError


class _FakeService:
    def __init__(self):
        self.stopped = False
        self.last_kwargs: dict[str, Any] = {}
        self.cleared = 0
        self.reindex_count = 0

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
            "trace": {
                "query": question,
                "nodes": [{"node_id": "regulation:dieu-1", "score": 0.75, "text": "text"}],
                "walks": [{"walk_id": "bfs:regulation:dieu-1:0", "start_node": "regulation:dieu-1", "score": 0.6, "text": "walk text", "nodes": ["regulation:dieu-1"], "relations": [], "labels": ["Điều 1"]}],
                "context_tokens": 123,
                "context_chars": 400,
                "max_context_tokens": 4096,
                "truncated": False,
            },
            "graph": {
                "nodes": [{"id": "regulation:dieu-1", "label": "Điều 1", "level": "article", "text": "text", "retrieved": True, "score": 0.75}],
                "edges": [],
                "center_ids": ["regulation:dieu-1"],
            },
        }

    def preflight(self, question, **kwargs):
        if not question.strip():
            raise ValueError("question must not be empty")

    def clear_cache(self):
        self.cleared += 1
        return 3

    def reindex(self, walk_type="bfs", index_mode="verbalized"):
        self.reindex_count += 1
        return {
            "walk_type": walk_type,
            "index_mode": index_mode,
            "nodes": 10,
            "walks": 20,
            "empty": False,
        }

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


def test_ask_trace_and_graph(client):
    response = client.post("/api/ask", json={"question": "Hello?"})
    assert response.status_code == 200
    data = response.json()
    assert "trace" in data
    assert "graph" in data
    assert data["trace"]["query"] == "Hello?"
    assert data["graph"]["center_ids"] == ["regulation:dieu-1"]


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
        "index_mode": "verbalized",
        "walk_type": "bfs",
        "temperature": None,
        "seed": None,
        "max_output_tokens": None,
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
            "index_mode": "raw",
            "walk_type": "random",
            "temperature": 0.7,
            "seed": 123,
            "max_output_tokens": 256,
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
        "index_mode": "raw",
        "walk_type": "random",
        "temperature": 0.7,
        "seed": 123,
        "max_output_tokens": 256,
    }


def test_ask_invalid_count(client):
    response = client.post(
        "/api/ask",
        json={"question": "Hello?", "top_k_nodes": 0},
    )
    assert response.status_code == 422


def test_ask_invalid_generation_params(client):
    response = client.post(
        "/api/ask",
        json={"question": "Hello?", "temperature": 3.0},
    )
    assert response.status_code == 422

    response = client.post(
        "/api/ask",
        json={"question": "Hello?", "seed": -1},
    )
    assert response.status_code == 422

    response = client.post(
        "/api/ask",
        json={"question": "Hello?", "max_output_tokens": 8},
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


def test_ask_empty_index_returns_409():
    class _EmptyRandomRawService(_FakeService):
        def ask(self, question, **kwargs):
            if kwargs.get("index_mode") == "raw" and kwargs.get("walk_type") == "random":
                raise EmptyIndexError("random", "raw")
            return super().ask(question, **kwargs)

    service = _EmptyRandomRawService()
    app = create_app(service)
    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/ask",
            json={"question": "Hello?", "index_mode": "raw", "walk_type": "random"},
        )
    assert response.status_code == 409
    data = response.json()
    assert data["code"] == "empty_index"
    assert data["walk_type"] == "random"
    assert data["index_mode"] == "raw"
    assert service.stopped


def test_clear_cache(client):
    response = client.post("/api/cache/clear")
    assert response.status_code == 200
    assert response.json() == {"ok": True, "cleared": 3}
    assert client.app.state.service.cleared == 1


def test_reindex_endpoint(client):
    response = client.post("/api/reindex", json={})
    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "walk_type": "bfs",
        "index_mode": "verbalized",
        "nodes": 10,
        "walks": 20,
        "empty": False,
    }
    assert client.app.state.service.reindex_count == 1


def test_reindex_endpoint_raw_mode(client):
    response = client.post(
        "/api/reindex", json={"walk_type": "random", "index_mode": "raw"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["walk_type"] == "random"
    assert data["index_mode"] == "raw"


def test_service_reindex(tmp_path):
    import networkx as nx

    from kgrag.kg import save_graph
    from kgrag.providers import FakeChat, FakeEmbedder
    from kgrag.web.service import QAService

    graph = nx.MultiDiGraph()
    graph.add_node("regulation", level="document", parent_id="", title="QC", text="Quy chế")
    graph.add_node(
        "regulation:dieu-1",
        level="article",
        parent_id="regulation",
        title="Điều 1",
        text="Điều 1 text",
    )
    graph.add_edge("regulation", "regulation:dieu-1", relation="contains")

    graph_path = tmp_path / "structural_graph.graphml"
    save_graph(graph, graph_path)

    service = QAService(
        index_dir=tmp_path / "index",
        chat=FakeChat(),
        embedder=FakeEmbedder(),
        cache=None,
        manager=None,
        graph_path=graph_path,
        walks_path=tmp_path / "walks.jsonl",
        verbalizations_path=tmp_path / "verbalizations.jsonl",
    )

    result = service.reindex()

    assert result["walk_type"] == "bfs"
    assert result["index_mode"] == "verbalized"
    assert result["empty"] is False
    assert result["nodes"] == 2
    assert result["walks"] >= 2
    assert "regulation:dieu-1" in service.index.node_ids
    assert ("bfs", "verbalized") in service.indexes
    assert (tmp_path / "walks.jsonl").exists()
    assert (tmp_path / "index" / "nodes.faiss").exists()


def test_service_reindex_raw_mode(tmp_path):
    import networkx as nx

    from kgrag.kg import save_graph
    from kgrag.providers import FakeChat, FakeEmbedder
    from kgrag.retrieval import load_index
    from kgrag.web.service import QAService

    graph = nx.MultiDiGraph()
    graph.add_node("regulation", level="document", parent_id="", title="QC", text="Quy chế")
    graph.add_node(
        "regulation:dieu-1",
        level="article",
        parent_id="regulation",
        title="Điều 1",
        text="Điều 1 text",
    )
    graph.add_edge("regulation", "regulation:dieu-1", relation="contains")

    graph_path = tmp_path / "structural_graph.graphml"
    save_graph(graph, graph_path)

    service = QAService(
        index_dir=tmp_path / "index",
        chat=FakeChat(),
        embedder=FakeEmbedder(),
        cache=None,
        manager=None,
        graph_path=graph_path,
        walks_path=tmp_path / "walks.jsonl",
        raw_index_dir=tmp_path / "index-raw",
    )

    result = service.reindex(index_mode="raw")

    assert result["index_mode"] == "raw"
    assert result["nodes"] == 2
    assert result["walks"] >= 2
    assert result["empty"] is False
    raw_index = load_index(tmp_path / "index-raw")
    walk_texts_by_id = dict(zip(raw_index.walk_ids, raw_index.walk_texts))
    for walk in service.walk_lookup.values():
        assert walk_texts_by_id[walk.walk_id] == walk.template_text
    assert (tmp_path / "index-raw" / "nodes.faiss").exists()


def test_service_reindex_random_mode(tmp_path):
    import networkx as nx

    from kgrag.kg import save_graph
    from kgrag.providers import FakeChat, FakeEmbedder
    from kgrag.web.service import QAService

    graph = nx.MultiDiGraph()
    graph.add_node("regulation", level="document", parent_id="", title="QC", text="Quy chế")
    graph.add_node(
        "regulation:dieu-1",
        level="article",
        parent_id="regulation",
        title="Điều 1",
        text="Điều 1 text",
    )
    graph.add_edge("regulation", "regulation:dieu-1", relation="contains")

    graph_path = tmp_path / "structural_graph.graphml"
    save_graph(graph, graph_path)

    service = QAService(
        index_dir=tmp_path / "index",
        random_index_dir=tmp_path / "index-random",
        random_raw_index_dir=tmp_path / "index-random-raw",
        chat=FakeChat(),
        embedder=FakeEmbedder(),
        cache=None,
        manager=None,
        graph_path=graph_path,
        walks_path=tmp_path / "walks.jsonl",
        random_walks_path=tmp_path / "walks-random.jsonl",
        verbalizations_path=tmp_path / "verbalizations.jsonl",
    )

    result = service.reindex(walk_type="random")

    assert result["walk_type"] == "random"
    assert result["index_mode"] == "verbalized"
    assert result["empty"] is False
    assert ("random", "verbalized") in service.indexes
    random_index = service.indexes[("random", "verbalized")]
    assert all(walk_id.startswith("random:") for walk_id in random_index.walk_ids)
    assert service.walk_lookups["random"]
    assert (tmp_path / "walks-random.jsonl").exists()
    assert (tmp_path / "index-random" / "nodes.faiss").exists()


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


def test_build_graph_payload():
    import networkx as nx

    from kgrag.walks import Walk
    from kgrag.web.service import _build_graph_payload

    graph = nx.MultiDiGraph()
    graph.add_node(
        "a",
        level="article",
        title="Điều 1",
        citation_label="Điều 1",
        text="Điều 1 text",
    )
    graph.add_node(
        "b",
        level="clause",
        title="khoản 1",
        citation_label="khoản 1",
        text="khoản 1 text",
    )
    graph.add_edge("a", "b", relation="contains")
    graph.add_edge("b", "a", relation="references", ref_kind="dieu")

    walk = Walk(
        walk_id="w:a",
        strategy="bfs",
        start_node="a",
        nodes=tuple(["a", "b"]),
        relations=tuple(["contains"]),
        node_labels=tuple(["Điều 1", "khoản 1"]),
        node_texts=tuple(["Điều 1 text", "khoản 1 text"]),
        template_text="x",
        graph_hash="gh",
    )

    payload = _build_graph_payload(
        ["a"],
        ["w:a"],
        graph,
        walk_lookup={"w:a": walk},
        trace=None,
    )

    ids = {node["id"] for node in payload["nodes"]}
    assert ids == {"a", "b"}
    assert any(node["id"] == "a" and node["retrieved"] for node in payload["nodes"])
    relations = {(edge["source"], edge["target"], edge["relation"]) for edge in payload["edges"]}
    assert ("a", "b", "contains") in relations
    assert ("b", "a", "references") in relations
    assert any(edge["on_walk"] for edge in payload["edges"])


def test_ask_stream_emits_tokens_then_done(client):
    service = client.app.state.service

    def fake_ask(question, **kwargs):
        on_token = kwargs.get("on_token")
        if on_token is not None:
            on_token("Hel")
            on_token("lo")
        return {
            "question": question,
            "answer": "Hello",
            "abstained": False,
            "node_ids": [],
            "walk_ids": [],
        }

    service.ask = fake_ask

    with client.stream(
        "POST", "/api/ask/stream", json={"question": "Hello?"}
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    assert "event: token" in body
    assert '"Hel"' in body
    assert '"lo"' in body
    assert "event: done" in body
    assert '"Hello"' in body


def test_ask_stream_empty_index_409(client):
    def fake_preflight(question, **kwargs):
        raise EmptyIndexError("random", "raw")

    client.app.state.service.preflight = fake_preflight
    response = client.post(
        "/api/ask/stream",
        json={"question": "Hello?", "walk_type": "random", "index_mode": "raw"},
    )
    assert response.status_code == 409
    assert response.json()["code"] == "empty_index"
