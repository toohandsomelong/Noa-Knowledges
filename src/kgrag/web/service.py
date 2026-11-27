"""QA service for the web interface."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kgrag.answer_cache import AnswerCache
from kgrag.config import (
    ollama_chat_model,
    ollama_embed_model,
    ollama_embed_url,
    ollama_url,
)
from kgrag.providers import ChatModel, Embedder, OllamaChat, OllamaEmbedder
from kgrag.retrieval import Index, load_index
from kgrag.walk_retrieve import answer_question

from kgrag.web.ollama_control import ManagedModel, OllamaModelManager

logger = logging.getLogger("kgrag.web")

DEFAULT_INDEX_DIR = "artifacts/kg/index"
DEFAULT_CACHE_PATH = "artifacts/kg/answers_cache.jsonl"
DEFAULT_TOP_K_NODES = 3
DEFAULT_TOP_K_WALKS_PER_NODE = 3
DEFAULT_MAX_CONTEXT_TOKENS = 4096
DEFAULT_MIN_NODE_SCORE = 0.0


@dataclass
class QAService:
    index_dir: str | Path
    chat: ChatModel
    embedder: Embedder
    cache: AnswerCache | None
    manager: OllamaModelManager | None
    index: Index | None = None

    @classmethod
    def from_env(
        cls,
        *,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        cache_path: str | Path = DEFAULT_CACHE_PATH,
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

        return cls(
            index_dir=index_dir,
            chat=chat,
            embedder=embedder,
            cache=cache,
            manager=manager,
            index=index,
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
            index=self.index,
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

    def stop(self) -> None:
        if self.manager is not None:
            self.manager.stop()


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."
