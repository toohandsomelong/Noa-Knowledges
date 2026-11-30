"""QA service for the web interface."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

from kgrag.answer_cache import AnswerCache
from kgrag.config import (
    ollama_chat_model,
    ollama_embed_model,
    ollama_embed_url,
    ollama_url,
)
from kgrag.providers import ChatModel, Embedder, OllamaChat, OllamaEmbedder
from kgrag.retrieval import Index, build_index, index_is_empty, load_index
from kgrag.verbalize import (
    DEFAULT_VERBALIZATIONS_PATH,
    VerbalizationCache,
    build_walk_verbalization_map,
)
from kgrag.walk_retrieve import answer_question
from kgrag.walks import Walk, generate_walks, load_walks, save_walks

from kgrag.web.ollama_control import ManagedModel, OllamaModelManager

logger = logging.getLogger("kgrag.web")


class EmptyIndexError(ValueError):
    """Raised when the selected index mode has no walks."""

    def __init__(self, index_mode: str):
        self.index_mode = index_mode
        super().__init__(f"Index for mode '{index_mode}' is empty; rebuild it first.")


DEFAULT_INDEX_DIR = "artifacts/kg/index"
DEFAULT_RAW_INDEX_DIR = "artifacts/kg/index-raw"
DEFAULT_CACHE_PATH = "artifacts/kg/answers_cache.jsonl"
DEFAULT_WALKS_PATH = "artifacts/kg/walks.jsonl"
DEFAULT_GRAPH_PATH = "artifacts/kg/structural_graph.graphml"
DEFAULT_TOP_K_NODES = 5
DEFAULT_TOP_K_WALKS_PER_NODE = 5
DEFAULT_MAX_CONTEXT_TOKENS = 4096
_DEFAULT_NODE_TEXT_PREVIEW = 300
DEFAULT_MIN_NODE_SCORE = 0.0


@dataclass
class QAService:
    index_dir: str | Path
    chat: ChatModel
    embedder: Embedder
    cache: AnswerCache | None
    manager: OllamaModelManager | None
    index: Index | None = None
    raw_index: Index | None = None
    walk_lookup: dict[str, Walk] | None = None
    graph: nx.MultiDiGraph | None = None
    graph_path: str | Path = DEFAULT_GRAPH_PATH
    walks_path: str | Path = DEFAULT_WALKS_PATH
    verbalizations_path: str | Path = DEFAULT_VERBALIZATIONS_PATH
    raw_index_dir: str | Path = DEFAULT_RAW_INDEX_DIR
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_env(
        cls,
        *,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        raw_index_dir: str | Path = DEFAULT_RAW_INDEX_DIR,
        cache_path: str | Path = DEFAULT_CACHE_PATH,
        walks_path: str | Path = DEFAULT_WALKS_PATH,
        graph_path: str | Path = DEFAULT_GRAPH_PATH,
        verbalizations_path: str | Path = DEFAULT_VERBALIZATIONS_PATH,
        manage_models: bool = True,
    ) -> QAService:
        chat_url = ollama_url()
        embed_url = ollama_embed_url()
        chat_model = ollama_chat_model()
        embed_model = ollama_embed_model()

        if manage_models:
            manager = OllamaModelManager(
                models=[
                    ManagedModel(base_url=chat_url, model=chat_model, kind="chat"),
                    ManagedModel(base_url=embed_url, model=embed_model, kind="embed"),
                ]
            )
            manager.start()
        else:
            manager = None

        embedder = OllamaEmbedder(model=embed_model, base_url=embed_url)
        chat = OllamaChat(model=chat_model, base_url=chat_url)

        cache = AnswerCache.load(Path(cache_path)) if cache_path else None

        logger.info("loading index from %s", index_dir)
        index = load_index(index_dir)
        logger.info(
            "index loaded nodes=%d walks=%d",
            len(index.node_ids),
            len(index.walk_ids),
        )

        raw_index_dir = raw_index_dir or DEFAULT_RAW_INDEX_DIR
        raw_index_path = Path(raw_index_dir)
        if raw_index_path.exists():
            try:
                logger.info("loading raw index from %s", raw_index_dir)
                raw_index = load_index(raw_index_path)
                logger.info(
                    "raw index loaded nodes=%d walks=%d",
                    len(raw_index.node_ids),
                    len(raw_index.walk_ids),
                )
            except (FileNotFoundError, RuntimeError) as exc:
                logger.warning("raw index at %s could not be loaded: %s", raw_index_dir, exc)
                raw_index = None
        else:
            logger.warning("raw index not found at %s", raw_index_dir)
            raw_index = None

        walk_lookup = _load_walk_lookup(walks_path)
        graph = _load_graph(graph_path)

        return cls(
            index_dir=index_dir,
            raw_index_dir=raw_index_dir,
            chat=chat,
            embedder=embedder,
            cache=cache,
            manager=manager,
            index=index,
            raw_index=raw_index,
            walk_lookup=walk_lookup,
            graph=graph,
            graph_path=graph_path,
            walks_path=walks_path,
            verbalizations_path=verbalizations_path,
        )

    def ask(
        self,
        question: str,
        *,
        top_k_nodes: int | None = None,
        top_k_walks_per_node: int | None = None,
        max_context_tokens: int | None = None,
        min_node_score: float | None = None,
        use_cache: bool | None = None,
        re_cache: bool = False,
        index_mode: str = "verbalized",
    ) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        k_nodes = DEFAULT_TOP_K_NODES if top_k_nodes is None else top_k_nodes
        k_walks = (
            DEFAULT_TOP_K_WALKS_PER_NODE
            if top_k_walks_per_node is None
            else top_k_walks_per_node
        )
        max_ctx = (
            DEFAULT_MAX_CONTEXT_TOKENS
            if max_context_tokens is None
            else max_context_tokens
        )
        min_score = DEFAULT_MIN_NODE_SCORE if min_node_score is None else min_node_score

        cache = self.cache if use_cache is not False else None
        cached = cache is not None and not re_cache and question in cache.records
        with self.lock:
            index = self.raw_index if index_mode == "raw" else self.index
            walk_lookup = self.walk_lookup
            graph = self.graph
        if index_is_empty(index):
            raise EmptyIndexError(index_mode)
        start = time.perf_counter()
        result = answer_question(
            question,
            self.index_dir,
            self.embedder,
            self.chat,
            top_k_nodes=k_nodes,
            top_k_walks_per_node=k_walks,
            max_context_tokens=max_ctx,
            min_node_score=min_score,
            cache=cache,
            re_cache=re_cache,
            index=index,
            walk_lookup=walk_lookup,
            index_mode=index_mode,
        )
        if "trace" not in result and index is not None:
            result["trace"] = _trace_from_cached(result, index, walk_lookup, max_ctx)
        if graph is not None:
            result["graph"] = _build_graph_payload(
                result.get("node_ids", []),
                result.get("walk_ids", []),
                graph,
                walk_lookup=walk_lookup,
                trace=result.get("trace"),
            )
        elapsed = time.perf_counter() - start
        logger.info(
            "ask q=%r cached=%s k_nodes=%d k_walks=%d max_ctx=%d min_score=%.2f "
            "nodes=%s walks=%s abstained=%s elapsed=%.2fs",
            _truncate(question, 80),
            cached,
            k_nodes,
            k_walks,
            max_ctx,
            min_score,
            result.get("node_ids", []),
            result.get("walk_ids", []),
            result.get("abstained"),
            elapsed,
        )
        return result

    def clear_cache(self) -> int:
        if self.cache is None:
            return 0
        count = len(self.cache.records)
        self.cache.records.clear()
        self.cache.path.unlink(missing_ok=True)
        return count

    def reindex(self, index_mode: str = "verbalized") -> dict[str, Any]:
        graph_path = Path(self.graph_path)
        if not graph_path.exists():
            raise FileNotFoundError(f"structural graph not found at {graph_path}")

        with self.lock:
            graph = _load_graph(graph_path)
            if graph is None:
                raise FileNotFoundError(f"structural graph not found at {graph_path}")
            walks = generate_walks(graph)
            save_walks(walks, self.walks_path)

            if index_mode == "raw":
                verbalization_map: dict[str, str] = {}
                out_dir = self.raw_index_dir
            else:
                verbalization_map = build_walk_verbalization_map(
                    walks, VerbalizationCache.load(Path(self.verbalizations_path))
                )
                out_dir = self.index_dir
            index = build_index(walks, verbalization_map, self.embedder, out_dir)

            self.graph = graph
            self.walk_lookup = {walk.walk_id: walk for walk in walks}
            if index_mode == "raw":
                self.raw_index = index
            else:
                self.index = index

        return {
            "index_mode": index_mode,
            "nodes": len(index.node_ids),
            "walks": len(index.walk_ids),
            "empty": index_is_empty(index),
        }

    def stop(self) -> None:
        if self.manager is not None:
            self.manager.stop()


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _load_walk_lookup(path: str | Path) -> dict[str, Walk]:
    path = Path(path)
    if not path.exists():
        logger.warning("walks file not found at %s; graph view will lack walk paths", path)
        return {}
    walks = load_walks(path)
    logger.info("loaded %d walks for graph view", len(walks))
    return {walk.walk_id: walk for walk in walks}


def _load_graph(path: str | Path) -> nx.MultiDiGraph | None:
    path = Path(path)
    if not path.exists():
        logger.warning("structural graph not found at %s; graph view disabled", path)
        return None
    graph = nx.read_graphml(path)
    if not isinstance(graph, nx.MultiDiGraph):
        graph = nx.MultiDiGraph(graph)
    logger.info("loaded structural graph nodes=%d edges=%d", graph.number_of_nodes(), graph.number_of_edges())
    return graph


def _trace_from_cached(
    result: dict[str, Any],
    index: Index,
    walk_lookup: dict[str, Walk] | None,
    max_context_tokens: int,
) -> dict[str, Any]:
    """Reconstruct a retrieval trace from a cached answer record."""
    walk_lookup = walk_lookup or {}
    node_text_by_id = dict(zip(index.node_ids, index.node_texts))
    walk_text_by_id = dict(zip(index.walk_ids, index.walk_texts))

    nodes = [
        {
            "node_id": node_id,
            "score": 0.0,
            "text": node_text_by_id.get(node_id, "")[:_DEFAULT_NODE_TEXT_PREVIEW],
        }
        for node_id in result.get("node_ids", [])
    ]
    walk_scores = result.get("retrieved_walk_scores", {})
    walks: list[dict[str, Any]] = []
    for walk_id in result.get("walk_ids", []):
        path = walk_lookup.get(walk_id)
        walks.append(
            {
                "walk_id": walk_id,
                "start_node": path.start_node if path else walk_id.split(":")[1] if ":" in walk_id else walk_id,
                "score": walk_scores.get(walk_id, 0.0),
                "text": walk_text_by_id.get(walk_id, ""),
                "nodes": list(path.nodes) if path else [],
                "relations": list(path.relations) if path else [],
                "labels": list(path.node_labels) if path else [],
            }
        )
    return {
        "query": result.get("question", ""),
        "nodes": nodes,
        "walks": walks,
        "context": result.get("context", ""),
        "context_tokens": result.get("context_tokens", 0),
        "context_chars": result.get("context_chars", 0),
        "max_context_tokens": max_context_tokens,
        "truncated": False,
    }


def _build_graph_payload(
    node_ids: list[str],
    walk_ids: list[str],
    graph: nx.MultiDiGraph,
    *,
    walk_lookup: dict[str, Walk] | None,
    trace: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return a JSON-serializable 1-hop neighborhood around retrieved nodes."""
    walk_lookup = walk_lookup or {}
    centers = set(node_ids)
    selected_walk_nodes: set[str] = set()
    walk_edges: set[tuple[str, str]] = set()
    for walk_id in walk_ids:
        path = walk_lookup.get(walk_id)
        if not path:
            continue
        selected_walk_nodes.update(path.nodes)
        for source, target in zip(path.nodes, path.nodes[1:]):
            walk_edges.add((source, target))

    included = set(centers) | selected_walk_nodes
    for node in list(included):
        for neighbor in graph.successors(node):
            included.add(neighbor)
        for neighbor in graph.predecessors(node):
            included.add(neighbor)

    node_scores = {}
    if trace:
        node_scores = {node["node_id"]: node["score"] for node in trace.get("nodes", [])}

    nodes_out: list[dict[str, Any]] = []
    for node_id in sorted(included):
        data = graph.nodes[node_id]
        label = data.get("citation_label") or data.get("title") or node_id
        nodes_out.append(
            {
                "id": node_id,
                "label": label,
                "level": data.get("level", ""),
                "text": data.get("text") or "",
                "retrieved": node_id in centers,
                "score": float(node_scores.get(node_id, 0.0)) if node_id in centers else 0.0,
            }
        )

    edges_out: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for source, target, key, data in graph.edges(included, keys=True, data=True):
        if source not in included or target not in included:
            continue
        relation = data.get("relation", "")
        edge_key = (source, target, relation)
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)
        edges_out.append(
            {
                "source": source,
                "target": target,
                "relation": relation,
                "ref_kind": data.get("ref_kind", ""),
                "on_walk": (source, target) in walk_edges,
            }
        )

    return {
        "nodes": nodes_out,
        "edges": edges_out,
        "center_ids": list(node_ids),
    }
