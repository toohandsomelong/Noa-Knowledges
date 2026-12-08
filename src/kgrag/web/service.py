"""QA service for the web interface."""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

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
from kgrag.walk_retrieve import (
    DEFAULT_INDEX_DIR,
    DEFAULT_RANDOM_INDEX_DIR,
    DEFAULT_RANDOM_RAW_INDEX_DIR,
    DEFAULT_RANDOM_WALKS_PATH,
    DEFAULT_RAW_INDEX_DIR,
    DEFAULT_WALKS_PATH,
    answer_question,
    cache_key_for,
)
from kgrag.walks import Walk, generate_walks, load_walks, save_walks

from kgrag.web.ollama_control import ManagedModel, OllamaModelManager

logger = logging.getLogger("kgrag.web")


class EmptyIndexError(ValueError):
    """Raised when the selected walk type / index mode combo has no walks."""

    def __init__(self, walk_type: str, index_mode: str):
        self.walk_type = walk_type
        self.index_mode = index_mode
        super().__init__(
            f"Index for walk type '{walk_type}' / mode '{index_mode}' is empty; "
            "rebuild it first."
        )


DEFAULT_CACHE_PATH = "artifacts/kg/answers_cache.jsonl"
DEFAULT_GRAPH_PATH = "artifacts/kg/structural_graph.graphml"
DEFAULT_TOP_K_NODES = 5
DEFAULT_TOP_K_WALKS_PER_NODE = 5
DEFAULT_MAX_CONTEXT_TOKENS = 4096
_DEFAULT_NODE_TEXT_PREVIEW = 300
DEFAULT_MIN_NODE_SCORE = 0.0
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_OUTPUT_TOKENS = 512


@dataclass
class QAService:
    index_dir: str | Path
    chat: ChatModel
    embedder: Embedder
    cache: AnswerCache | None
    manager: OllamaModelManager | None
    indexes: dict[tuple[str, str], Index] = field(default_factory=dict)
    walk_lookups: dict[str, dict[str, Walk]] = field(default_factory=dict)
    graph: nx.MultiDiGraph | None = None
    graph_path: str | Path = DEFAULT_GRAPH_PATH
    walks_path: str | Path = DEFAULT_WALKS_PATH
    random_walks_path: str | Path = DEFAULT_RANDOM_WALKS_PATH
    verbalizations_path: str | Path = DEFAULT_VERBALIZATIONS_PATH
    raw_index_dir: str | Path = DEFAULT_RAW_INDEX_DIR
    random_index_dir: str | Path = DEFAULT_RANDOM_INDEX_DIR
    random_raw_index_dir: str | Path = DEFAULT_RANDOM_RAW_INDEX_DIR
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def index(self) -> Index | None:
        return self.indexes.get(("bfs", "verbalized"))

    @property
    def raw_index(self) -> Index | None:
        return self.indexes.get(("bfs", "raw"))

    @property
    def walk_lookup(self) -> dict[str, Walk] | None:
        return self.walk_lookups.get("bfs")

    def _index_dir_for(self, walk_type: str, index_mode: str) -> Path:
        if walk_type == "random":
            return Path(
                self.random_raw_index_dir
                if index_mode == "raw"
                else self.random_index_dir
            )
        return Path(self.raw_index_dir if index_mode == "raw" else self.index_dir)

    def _walks_path_for(self, walk_type: str) -> Path:
        return Path(
            self.random_walks_path if walk_type == "random" else self.walks_path
        )

    @classmethod
    def from_env(
        cls,
        *,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        raw_index_dir: str | Path = DEFAULT_RAW_INDEX_DIR,
        random_index_dir: str | Path = DEFAULT_RANDOM_INDEX_DIR,
        random_raw_index_dir: str | Path = DEFAULT_RANDOM_RAW_INDEX_DIR,
        cache_path: str | Path = DEFAULT_CACHE_PATH,
        walks_path: str | Path = DEFAULT_WALKS_PATH,
        random_walks_path: str | Path = DEFAULT_RANDOM_WALKS_PATH,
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

        indexes: dict[tuple[str, str], Index] = {("bfs", "verbalized"): index}
        other_combos = {
            ("bfs", "raw"): raw_index_dir,
            ("random", "verbalized"): random_index_dir,
            ("random", "raw"): random_raw_index_dir,
        }
        for combo, combo_dir in other_combos.items():
            combo_path = Path(combo_dir)
            if not combo_path.exists():
                logger.info("index for %s not found at %s", combo, combo_path)
                continue
            try:
                loaded = load_index(combo_path)
            except (FileNotFoundError, RuntimeError) as exc:
                logger.warning(
                    "index %s at %s could not be loaded: %s", combo, combo_path, exc
                )
                continue
            indexes[combo] = loaded
            logger.info(
                "index %s loaded nodes=%d walks=%d",
                combo,
                len(loaded.node_ids),
                len(loaded.walk_ids),
            )

        walk_lookups = {"bfs": _load_walk_lookup(walks_path)}
        walk_lookups["random"] = _load_walk_lookup(
            random_walks_path, missing_ok=True
        )
        graph = _load_graph(graph_path)

        return cls(
            index_dir=index_dir,
            raw_index_dir=raw_index_dir,
            random_index_dir=random_index_dir,
            random_raw_index_dir=random_raw_index_dir,
            chat=chat,
            embedder=embedder,
            cache=cache,
            manager=manager,
            indexes=indexes,
            walk_lookups=walk_lookups,
            graph=graph,
            graph_path=graph_path,
            walks_path=walks_path,
            random_walks_path=random_walks_path,
            verbalizations_path=verbalizations_path,
        )

    def preflight(
        self,
        question: str,
        *,
        walk_type: str = "bfs",
        index_mode: str = "verbalized",
    ) -> None:
        if not question.strip():
            raise ValueError("question must not be empty")
        with self.lock:
            index = self.indexes.get((walk_type, index_mode))
        if index_is_empty(index):
            raise EmptyIndexError(walk_type, index_mode)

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
        walk_type: str = "bfs",
        temperature: float | None = None,
        seed: int | None = None,
        max_output_tokens: int | None = None,
        on_token: Callable[[str], None] | None = None,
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
        temp = DEFAULT_TEMPERATURE if temperature is None else temperature
        max_out = (
            DEFAULT_MAX_OUTPUT_TOKENS
            if max_output_tokens is None
            else max_output_tokens
        )
        answer_seed = seed if seed is not None else random.randint(0, 2**31 - 1)

        cache = self.cache if use_cache is not False else None
        cache_key = cache_key_for(walk_type, index_mode, question)
        cached = cache is not None and not re_cache and cache_key in cache.records
        with self.lock:
            index = self.indexes.get((walk_type, index_mode))
            walk_lookup = self.walk_lookups.get(walk_type) or {}
            graph = self.graph
        if index_is_empty(index):
            raise EmptyIndexError(walk_type, index_mode)
        start = time.perf_counter()
        result = answer_question(
            question,
            self._index_dir_for(walk_type, index_mode),
            self.embedder,
            self.chat,
            top_k_nodes=k_nodes,
            top_k_walks_per_node=k_walks,
            max_context_tokens=max_ctx,
            min_node_score=min_score,
            cache=cache,
            re_cache=re_cache,
            cache_key=cache_key,
            index=index,
            walk_lookup=walk_lookup,
            index_mode=index_mode,
            walk_type=walk_type,
            temperature=temp,
            seed=answer_seed,
            num_predict=max_out,
            on_token=on_token,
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
            "temp=%.2f seed=%d max_out=%d nodes=%s walks=%s abstained=%s elapsed=%.2fs",
            _truncate(question, 80),
            cached,
            k_nodes,
            k_walks,
            max_ctx,
            min_score,
            temp,
            answer_seed,
            max_out,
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

    def reindex(
        self, walk_type: str = "bfs", index_mode: str = "verbalized"
    ) -> dict[str, Any]:
        if walk_type not in {"bfs", "random"}:
            raise ValueError(f"unknown walk type: {walk_type!r}")
        if index_mode not in {"verbalized", "raw"}:
            raise ValueError(f"unknown index mode: {index_mode!r}")

        graph_path = Path(self.graph_path)
        if not graph_path.exists():
            raise FileNotFoundError(f"structural graph not found at {graph_path}")

        with self.lock:
            graph = _load_graph(graph_path)
            if graph is None:
                raise FileNotFoundError(f"structural graph not found at {graph_path}")
            walks = generate_walks(graph, strategy=walk_type)
            walks_path = self._walks_path_for(walk_type)
            save_walks(walks, walks_path)

            if index_mode == "raw":
                verbalization_map: dict[str, str] = {}
            else:
                verbalization_map = build_walk_verbalization_map(
                    walks, VerbalizationCache.load(Path(self.verbalizations_path))
                )
            out_dir = self._index_dir_for(walk_type, index_mode)
            index = build_index(walks, verbalization_map, self.embedder, out_dir)

            self.graph = graph
            self.walk_lookups[walk_type] = {walk.walk_id: walk for walk in walks}
            self.indexes[(walk_type, index_mode)] = index

        return {
            "walk_type": walk_type,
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


def _load_walk_lookup(
    path: str | Path, *, missing_ok: bool = False
) -> dict[str, Walk]:
    path = Path(path)
    if not path.exists():
        if missing_ok:
            logger.info("walks file not found at %s", path)
        else:
            logger.warning(
                "walks file not found at %s; graph view will lack walk paths", path
            )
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
