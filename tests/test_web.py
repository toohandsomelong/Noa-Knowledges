"""Tests for the web server."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from kgrag.web.server import create_app
from kgrag.web.service import EmptyIndexError, PipelineBusyError


class _FakeService:
    def __init__(self):
        self.stopped = False
        self.last_kwargs: dict[str, Any] = {}
        self.cleared = 0
        self.reindex_count = 0
        self.jobs_started: list[str] = []
        self._job: dict[str, Any] | None = None
        self.busy = False
        self.rebuild_kg_options = None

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
                "nodes": [
                    {"node_id": "regulation:dieu-1", "score": 0.75, "text": "text"}
                ],
                "walks": [
                    {
                        "walk_id": "bfs:regulation:dieu-1:0",
                        "start_node": "regulation:dieu-1",
                        "score": 0.6,
                        "text": "walk text",
                        "nodes": ["regulation:dieu-1"],
                        "relations": [],
                        "labels": ["Điều 1"],
                    }
                ],
                "context_tokens": 123,
                "context_chars": 400,
                "max_context_tokens": 4096,
                "truncated": False,
            },
            "graph": {
                "nodes": [
                    {
                        "id": "regulation:dieu-1",
                        "label": "Điều 1",
                        "level": "article",
                        "text": "text",
                        "retrieved": True,
                        "score": 0.75,
                    }
                ],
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
        if self.busy:
            raise PipelineBusyError("busy")
        self.reindex_count += 1
        return {
            "walk_type": walk_type,
            "index_mode": index_mode,
            "nodes": 10,
            "walks": 20,
            "empty": False,
        }

    def start_job(self, kind, fn):
        if self.busy:
            raise PipelineBusyError("busy")
        self.jobs_started.append(kind)
        job_id = f"job-{len(self.jobs_started)}"
        self._job = {
            "job_id": job_id,
            "kind": kind,
            "status": "done",
            "message": "Done",
            "result": {"total_unique": 1, "llm_calls": 1},
            "error": None,
        }
        return {"job_id": job_id, "kind": kind, "status": "running"}

    def job_status(self, job_id):
        if self._job and self._job["job_id"] == job_id:
            return self._job
        return None

    def current_job(self):
        return self._job

    def _rebuild_kg_task(self, report, options):
        self.rebuild_kg_options = options
        return {"ok": True, "steps": []}

    def artifacts_status(self, walk_type="bfs", index_mode="verbalized"):
        return {
            "graph": "READY",
            "walks": "READY",
            "index": "READY",
            "verbal": "READY" if index_mode == "verbalized" else None,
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
            if (
                kwargs.get("index_mode") == "raw"
                and kwargs.get("walk_type") == "random"
            ):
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


def test_export_docs_endpoint(client):
    response = client.post("/api/export-docs")
    assert response.status_code == 202
    data = response.json()
    assert data["kind"] == "export-docs"
    job = client.get(f"/api/jobs/{data['job_id']}")
    assert job.status_code == 200
    assert job.json()["status"] == "done"
    assert "export-docs" in client.app.state.service.jobs_started


def test_rebuild_graph_endpoint(client):
    response = client.post("/api/rebuild-graph", json={"walk_type": "random"})
    assert response.status_code == 202
    assert response.json()["kind"] == "rebuild-graph"


def test_verbalize_endpoint(client):
    response = client.post(
        "/api/verbalize", json={"walk_type": "bfs", "provider": "ollama"}
    )
    assert response.status_code == 202
    assert response.json()["kind"] == "verbalize"


def test_rebuild_kg_endpoint(client):
    response = client.post("/api/rebuild-kg", json={})
    assert response.status_code == 202
    assert response.json()["kind"] == "rebuild-kg"
    assert "rebuild-kg" in client.app.state.service.jobs_started


def test_rebuild_kg_requires_step(client):
    response = client.post(
        "/api/rebuild-kg",
        json={
            "export_docs": False,
            "rebuild_graph": False,
            "verbalize": False,
            "build_index": False,
        },
    )
    assert response.status_code == 422


def test_job_status_not_found(client):
    response = client.get("/api/jobs/nope")
    assert response.status_code == 404


def test_pipeline_busy_returns_409(client):
    client.app.state.service.busy = True
    response = client.post("/api/export-docs")
    assert response.status_code == 409


def test_reindex_busy_returns_409(client):
    client.app.state.service.busy = True
    response = client.post("/api/reindex", json={})
    assert response.status_code == 409


def test_current_job(client):
    client.post("/api/export-docs")
    response = client.get("/api/jobs/current")
    assert response.status_code == 200
    assert response.json()["job"]["status"] == "done"


def test_artifacts_status_endpoint(client):
    response = client.get("/api/artifacts-status?walk_type=bfs&index_mode=raw")
    assert response.status_code == 200
    assert response.json() == {
        "graph": "READY",
        "walks": "READY",
        "index": "READY",
        "verbal": None,
    }


def test_artifacts_status_invalid_params(client):
    response = client.get("/api/artifacts-status?walk_type=nope&index_mode=raw")
    assert response.status_code == 422


def test_service_reindex(tmp_path):
    import networkx as nx

    from kgrag.kg import save_graph
    from kgrag.providers import FakeChat, FakeEmbedder
    from kgrag.web.service import QAService

    graph = nx.MultiDiGraph()
    graph.add_node(
        "regulation", level="document", parent_id="", title="QC", text="Quy chế"
    )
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
    graph.add_node(
        "regulation", level="document", parent_id="", title="QC", text="Quy chế"
    )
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
    graph.add_node(
        "regulation", level="document", parent_id="", title="QC", text="Quy chế"
    )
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
    relations = {
        (edge["source"], edge["target"], edge["relation"]) for edge in payload["edges"]
    }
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


def _make_service(tmp_path):
    from kgrag.providers import FakeChat, FakeEmbedder
    from kgrag.web.service import QAService

    return QAService(
        index_dir=tmp_path / "index",
        chat=FakeChat(),
        embedder=FakeEmbedder(),
        cache=None,
        manager=None,
        graph_path=tmp_path / "structural_graph.graphml",
        walks_path=tmp_path / "walks.jsonl",
        verbalizations_path=tmp_path / "verbalizations.jsonl",
        docs_input=tmp_path / "docs",
        docs_output=tmp_path / "processed",
        docs_manifest=tmp_path / "manifest.jsonl",
    )


def test_pipeline_job_completes(tmp_path):
    import time

    service = _make_service(tmp_path)
    started = service.start_job("test", lambda report: {"ok": True})
    deadline = time.time() + 5
    status = None
    while time.time() < deadline:
        status = service.job_status(started["job_id"])
        if status and status["status"] != "running":
            break
        time.sleep(0.05)
    assert status["status"] == "done"
    assert status["result"] == {"ok": True}


def test_pipeline_job_error(tmp_path):
    import time

    service = _make_service(tmp_path)

    def fail(report):
        raise ValueError("boom")

    started = service.start_job("test", fail)
    deadline = time.time() + 5
    status = None
    while time.time() < deadline:
        status = service.job_status(started["job_id"])
        if status and status["status"] != "running":
            break
        time.sleep(0.05)
    assert status["status"] == "error"
    assert "boom" in status["error"]


def test_pipeline_rejects_second_job(tmp_path):
    import threading

    service = _make_service(tmp_path)
    release = threading.Event()

    def slow(report):
        release.wait(5)
        return {"ok": True}

    service.start_job("test", slow)
    try:
        with pytest.raises(PipelineBusyError):
            service.start_job("test", lambda report: {"ok": True})
    finally:
        release.set()


def test_reindex_rejects_when_job_running(tmp_path):
    import threading

    import networkx as nx

    from kgrag.kg import save_graph

    service = _make_service(tmp_path)
    graph = nx.MultiDiGraph()
    graph.add_node(
        "regulation", level="document", parent_id="", title="QC", text="Quy chế"
    )
    save_graph(graph, service.graph_path)
    release = threading.Event()

    def slow(report):
        release.wait(5)
        return {"ok": True}

    service.start_job("test", slow)
    try:
        with pytest.raises(PipelineBusyError):
            service.reindex()
    finally:
        release.set()


def test_export_docs_subprocess(tmp_path, monkeypatch):
    import json

    from kgrag.web import service as service_module

    service = _make_service(tmp_path)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps({"status": "exported"}),
                json.dumps({"status": "failed"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    captured = {}

    class _Process:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            self.stdout = iter(
                [
                    "exported file.txt -> processed/file.md\n",
                    "error: CUDA out of memory\n",
                ]
            )

        def wait(self):
            return 1

    monkeypatch.setattr(service_module.subprocess, "Popen", _Process)
    messages = []
    result = service._export_docs_task(messages.append)
    assert result["exit_code"] == 1
    assert result["counts"] == {"exported": 1, "failed": 1}
    assert "hint" in result
    assert messages[-1] == "error: CUDA out of memory"
    command = captured["args"][0]
    assert command[command.index("-m") + 1] == "kgrag.export_docs"
    assert captured["kwargs"]["env"]["PYTHONUNBUFFERED"] == "1"


def test_rebuild_graph_task(tmp_path, monkeypatch):
    from pathlib import Path

    from kgrag.web import service as service_module

    service = _make_service(tmp_path)
    source = tmp_path / "source.txt"
    source.write_text("Điều 1. Tiêu đề\n1. Khoản một.\n", encoding="utf-8")
    monkeypatch.setattr(
        service_module,
        "load_source",
        lambda: (source.read_text(encoding="utf-8"), source, "txt", "hash"),
    )
    result = service._rebuild_graph_task(lambda message: None, "bfs")
    assert result["nodes"] >= 2
    assert result["walks"] >= 1
    assert Path(service.graph_path).exists()
    assert (tmp_path / "walks.jsonl").exists()
    assert service.graph is not None
    assert service.walk_lookups["bfs"]


def test_verbalize_task_ollama(tmp_path, monkeypatch):
    from kgrag.walks import Walk
    from kgrag.web import service as service_module

    service = _make_service(tmp_path)
    walk = Walk(
        walk_id="w:1",
        strategy="bfs",
        start_node="a",
        nodes=("a",),
        relations=(),
        node_labels=("A",),
        node_texts=("text",),
        template_text="A. text",
        graph_hash="gh",
    )
    monkeypatch.setattr(service_module, "load_walks", lambda path: [walk])

    class _Cache:
        @classmethod
        def load(cls, path):
            return cls()

        def save(self, backup_dir=None):
            pass

    monkeypatch.setattr(service_module, "VerbalizationCache", _Cache)
    called = {}

    def fake_verbalize_walks(walks, chat, **kwargs):
        called["walks"] = walks
        called["chat"] = chat
        return [], {"total_unique": 1, "cached": 1, "llm_calls": 0}

    monkeypatch.setattr(service_module, "verbalize_walks", fake_verbalize_walks)
    result = service._verbalize_task(lambda message: None, "bfs", "ollama")
    assert result["total_unique"] == 1
    assert called["chat"] is service.chat
    assert (tmp_path / "verbalize_stats.json").exists()


def test_verbalize_task_deepseek_requires_key(tmp_path, monkeypatch):
    from kgrag.web import service as service_module

    service = _make_service(tmp_path)
    monkeypatch.setattr(service_module, "load_walks", lambda path: [])
    monkeypatch.setattr(service_module, "deepseek_api_key", lambda: None)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        service._verbalize_task(lambda message: None, "bfs", "deepseek")


def test_from_env_missing_index(tmp_path):
    from kgrag.web.service import QAService

    service = QAService.from_env(
        index_dir=tmp_path / "missing-index",
        raw_index_dir=tmp_path / "missing-raw",
        random_index_dir=tmp_path / "missing-random",
        random_raw_index_dir=tmp_path / "missing-random-raw",
        cache_path=tmp_path / "cache.jsonl",
        walks_path=tmp_path / "walks.jsonl",
        random_walks_path=tmp_path / "walks-random.jsonl",
        graph_path=tmp_path / "graph.graphml",
        verbalizations_path=tmp_path / "verbalizations.jsonl",
        manage_models=False,
    )
    assert service.index is None
    assert service.indexes == {}


def test_rebuild_kg_task_order(tmp_path, monkeypatch):
    from kgrag.web import service as service_module
    from kgrag.web.service import RebuildKGOptions

    service = _make_service(tmp_path)
    calls: list[str] = []

    def export(report):
        calls.append("export-docs")
        return {"ok": True}

    def graph(report, walk_type):
        calls.append(f"rebuild-graph:{walk_type}")
        return {"nodes": 1}

    def verbalize(report, walk_type, provider):
        calls.append(f"verbalize:{provider}")
        return {"total_unique": 1}

    def build_index(walk_type, index_mode, walks):
        calls.append(f"build-index:{walk_type}:{index_mode}")
        return {"nodes": 1}

    monkeypatch.setattr(service, "_export_docs_task", export)
    monkeypatch.setattr(service, "_rebuild_graph_task", graph)
    monkeypatch.setattr(service, "_verbalize_task", verbalize)
    monkeypatch.setattr(service, "_build_index_from_walks_locked", build_index)
    monkeypatch.setattr(service_module, "load_walks", lambda path: [])

    options = RebuildKGOptions(
        export_docs=True,
        rebuild_graph=True,
        verbalize=True,
        build_index=True,
        walk_type="random",
        index_mode="raw",
        provider="ollama",
    )
    result = service._rebuild_kg_task(lambda message: None, options)
    assert calls == [
        "export-docs",
        "rebuild-graph:random",
        "verbalize:ollama",
        "build-index:random:raw",
    ]
    assert result["ok"] is True
    assert [step["name"] for step in result["steps"]] == [
        "export-docs",
        "rebuild-graph",
        "verbalize",
        "build-index",
    ]


def test_artifacts_status_empty(tmp_path):
    service = _make_service(tmp_path)
    assert service.artifacts_status("bfs", "raw") == {
        "graph": "EMPTY",
        "walks": "EMPTY",
        "index": "EMPTY",
        "verbal": None,
    }
    assert service.artifacts_status("bfs", "verbalized")["verbal"] == "EMPTY"


def test_artifacts_status_ready_and_invalidated(tmp_path):
    import json

    import networkx as nx

    from kgrag.kg import save_graph
    from kgrag.providers import FakeEmbedder
    from kgrag.retrieval import build_index
    from kgrag.verbalize import _walk_signature
    from kgrag.walks import generate_walks, save_walks

    service = _make_service(tmp_path)
    graph = nx.MultiDiGraph()
    graph.add_node(
        "regulation", level="document", parent_id="", title="QC", text="Quy chế"
    )
    graph.add_node(
        "regulation:dieu-1",
        level="article",
        parent_id="regulation",
        title="Điều 1",
        text="Điều 1 text",
    )
    graph.add_edge("regulation", "regulation:dieu-1", relation="contains")
    save_graph(graph, service.graph_path)
    walks = generate_walks(graph, strategy="bfs")
    save_walks(walks, service.walks_path)
    mapping = {walk.walk_id: f"desc {walk.walk_id}" for walk in walks}
    index = build_index(walks, mapping, FakeEmbedder(), service.index_dir)
    service.indexes[("bfs", "verbalized")] = index
    with service.verbalizations_path.open("w", encoding="utf-8") as handle:
        for walk in walks:
            handle.write(
                json.dumps(
                    {
                        "signature": _walk_signature(walk),
                        "text": mapping[walk.walk_id],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    assert service.artifacts_status("bfs", "verbalized") == {
        "graph": "READY",
        "walks": "READY",
        "index": "READY",
        "verbal": "READY",
    }

    index.metadata.pop("hash_version", None)
    assert service.artifacts_status("bfs", "verbalized")["index"] == "INVALIDATED"
    index.metadata["hash_version"] = 1

    graph.nodes["regulation:dieu-1"]["text"] = "Điều 1 changed"
    save_graph(graph, service.graph_path)
    status = service.artifacts_status("bfs", "verbalized")
    assert status["walks"] == "INVALIDATED"
    assert status["index"] == "INVALIDATED"


def test_rebuild_kg_task_stops_on_failure(tmp_path, monkeypatch):
    from kgrag.web.service import RebuildKGOptions

    service = _make_service(tmp_path)
    calls: list[str] = []

    def fail(report, walk_type):
        raise ValueError("boom")

    monkeypatch.setattr(service, "_rebuild_graph_task", fail)
    monkeypatch.setattr(
        service,
        "_verbalize_task",
        lambda report, walk_type, provider: calls.append("verbalize") or {},
    )

    options = RebuildKGOptions(
        export_docs=False,
        rebuild_graph=True,
        verbalize=True,
        build_index=False,
    )
    with pytest.raises(RuntimeError, match="rebuild-graph failed: boom"):
        service._rebuild_kg_task(lambda message: None, options)
    assert calls == []
