"""QA service for the web interface."""

from __future__ import annotations

import json
import logging
import os
import random
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import networkx as nx

from kgrag.answer_cache import AnswerCache
from kgrag.config import (
    deepseek_api_key,
    deepseek_base_url,
    deepseek_chat_model,
    load_env,
    ollama_chat_model,
    ollama_embed_model,
    ollama_embed_url,
    ollama_url,
)
from kgrag.ingest import load_source, parse_regulation
from kgrag.kg import build_structural_graph, compute_stats, save_graph, save_stats
from kgrag.providers import (
    ChatModel,
    DeepSeekChat,
    Embedder,
    OllamaChat,
    OllamaEmbedder,
)
from kgrag.retrieval import (
    Index,
    build_index,
    hash_verbalization_map,
    hash_walks,
    index_is_empty,
    load_index,
)
from kgrag.verbalize import (
    DEFAULT_BACKUP_DIR,
    DEFAULT_VERBALIZATIONS_PATH,
    VerbalizationCache,
    build_walk_verbalization_map,
    verbalize_walks,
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
from kgrag.walks import Walk, _graph_hash, generate_walks, load_walks, save_walks

from kgrag.web.ollama_control import ManagedModel, OllamaModelManager

logger = logging.getLogger("kgrag.web")


class PipelineBusyError(RuntimeError):
    """Raised when a pipeline job or reindex is already running."""


@dataclass
class PipelineJob:
    job_id: str
    kind: str
    status: str = "running"
    message: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None


@dataclass(frozen=True)
class RebuildKGOptions:
    """Selected steps and settings for a combined rebuild."""

    export_docs: bool = False
    rebuild_graph: bool = True
    verbalize: bool = False
    build_index: bool = True
    walk_type: str = "bfs"
    index_mode: str = "verbalized"
    provider: str = "deepseek"


def _job_payload(job: PipelineJob) -> dict[str, Any]:
    return {
        "job_id": job.job_id,
        "kind": job.kind,
        "status": job.status,
        "message": job.message,
        "result": job.result,
        "error": job.error,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
    }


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
    docs_input: str | Path = "data/docs"
    docs_output: str | Path = "data/processed/docs"
    docs_manifest: str | Path = "data/processed/docs_manifest.jsonl"
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    job: PipelineJob | None = None
    job_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    reindexing: bool = False
    _artifact_cache: dict[str, tuple[Any, Any]] = field(
        default_factory=dict, repr=False
    )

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
        indexes: dict[tuple[str, str], Index] = {}
        try:
            index = load_index(index_dir)
        except (FileNotFoundError, RuntimeError) as exc:
            logger.warning("default index could not be loaded: %s", exc)
        else:
            logger.info(
                "index loaded nodes=%d walks=%d",
                len(index.node_ids),
                len(index.walk_ids),
            )
            indexes[("bfs", "verbalized")] = index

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
        walk_lookups["random"] = _load_walk_lookup(random_walks_path, missing_ok=True)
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

        with self.job_lock:
            if self.job is not None and self.job.status == "running":
                raise PipelineBusyError("a pipeline job is running")
            self.reindexing = True
        try:
            with self.lock:
                graph = _load_graph(graph_path)
                if graph is None:
                    raise FileNotFoundError(
                        f"structural graph not found at {graph_path}"
                    )
                walks = generate_walks(graph, strategy=walk_type)
                save_walks(walks, self._walks_path_for(walk_type))
                self.graph = graph
                return self._build_index_from_walks_locked(walk_type, index_mode, walks)
        finally:
            with self.job_lock:
                self.reindexing = False

    def _build_index_from_walks_locked(
        self,
        walk_type: str,
        index_mode: str,
        walks: list[Walk],
    ) -> dict[str, Any]:
        if index_mode == "raw":
            verbalization_map: dict[str, str] = {}
        else:
            verbalization_map = build_walk_verbalization_map(
                walks, VerbalizationCache.load(Path(self.verbalizations_path))
            )
        out_dir = self._index_dir_for(walk_type, index_mode)
        index = build_index(walks, verbalization_map, self.embedder, out_dir)
        self.walk_lookups[walk_type] = {walk.walk_id: walk for walk in walks}
        self.indexes[(walk_type, index_mode)] = index
        return {
            "walk_type": walk_type,
            "index_mode": index_mode,
            "nodes": len(index.node_ids),
            "walks": len(index.walk_ids),
            "empty": index_is_empty(index),
        }

    def _rebuild_kg_task(
        self,
        report: Callable[[str], None],
        options: RebuildKGOptions,
    ) -> dict[str, Any]:
        steps: list[dict[str, Any]] = []

        def run_step(name: str, fn: Callable[[], dict[str, Any]]) -> None:
            started = time.time()
            try:
                result = fn()
            except Exception as exc:
                raise RuntimeError(f"{name} failed: {exc}") from exc
            steps.append(
                {
                    "name": name,
                    "status": "done",
                    "result": result,
                    "elapsed": round(time.time() - started, 2),
                }
            )

        if options.export_docs:
            report("Exporting documents...")
            run_step("export-docs", lambda: self._export_docs_task(report))
        if options.rebuild_graph:
            report("Rebuilding graph and walks...")
            run_step(
                "rebuild-graph",
                lambda: self._rebuild_graph_task(report, options.walk_type),
            )
        if options.verbalize:
            report("Verbalizing walks...")
            run_step(
                "verbalize",
                lambda: self._verbalize_task(
                    report, options.walk_type, options.provider
                ),
            )
        if options.build_index:
            report("Building index...")

            def build_index_step() -> dict[str, Any]:
                walks = load_walks(self._walks_path_for(options.walk_type))
                return self._build_index_from_walks_locked(
                    options.walk_type, options.index_mode, walks
                )

            run_step("build-index", build_index_step)
        return {"ok": True, "steps": steps}

    def start_job(
        self,
        kind: str,
        fn: Callable[[Callable[[str], None]], dict[str, Any]],
    ) -> dict[str, Any]:
        with self.job_lock:
            if self.reindexing:
                raise PipelineBusyError("reindex is running")
            if self.job is not None and self.job.status == "running":
                raise PipelineBusyError("a pipeline job is running")
            job = PipelineJob(job_id=uuid.uuid4().hex, kind=kind, message="Starting...")
            self.job = job
        thread = threading.Thread(
            target=self._run_job,
            args=(job, fn),
            daemon=True,
        )
        thread.start()
        return {"job_id": job.job_id, "kind": kind, "status": "running"}

    def _run_job(
        self,
        job: PipelineJob,
        fn: Callable[[Callable[[str], None]], dict[str, Any]],
    ) -> None:
        def report(message: str) -> None:
            with self.job_lock:
                job.message = message

        try:
            with self.lock:
                result = fn(report)
            with self.job_lock:
                job.result = result
                job.status = "done"
                job.message = "Done"
        except Exception as exc:
            logger.exception("pipeline job %s failed", job.kind)
            with self.job_lock:
                job.status = "error"
                job.error = str(exc)
                job.message = str(exc)
        finally:
            with self.job_lock:
                job.finished_at = time.time()

    def job_status(self, job_id: str) -> dict[str, Any] | None:
        with self.job_lock:
            if self.job is None or self.job.job_id != job_id:
                return None
            return _job_payload(self.job)

    def current_job(self) -> dict[str, Any] | None:
        with self.job_lock:
            return _job_payload(self.job) if self.job is not None else None

    def _file_stamp(self, path: Path) -> tuple[int, int] | None:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _cached_graph_hash(self, path: Path) -> str:
        stamp = self._file_stamp(path)
        if stamp is None:
            return ""
        key = f"graph:{path}"
        cached = self._artifact_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        graph = _load_graph(path)
        value = _graph_hash(graph) if graph is not None else ""
        self._artifact_cache[key] = (stamp, value)
        return value

    def _cached_walks(self, path: Path) -> list[Walk]:
        stamp = self._file_stamp(path)
        if stamp is None:
            return []
        key = f"walks:{path}"
        cached = self._artifact_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        walks = load_walks(path)
        self._artifact_cache[key] = (stamp, walks)
        return walks

    def _cached_walks_hash(self, path: Path, walks: list[Walk]) -> str:
        stamp = self._file_stamp(path)
        key = f"walks-hash:{path}"
        cached = self._artifact_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        value = hash_walks(walks)
        self._artifact_cache[key] = (stamp, value)
        return value

    def _cached_verbalization_map(
        self, walks_path: Path, walks: list[Walk]
    ) -> dict[str, str]:
        ver_path = Path(self.verbalizations_path)
        stamp = (self._file_stamp(walks_path), self._file_stamp(ver_path))
        key = f"verbal:{walks_path}:{ver_path}"
        cached = self._artifact_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        cache = VerbalizationCache.load(ver_path)
        mapping = build_walk_verbalization_map(walks, cache)
        self._artifact_cache[key] = (stamp, mapping)
        return mapping

    def _cached_verbalization_hash(self, walks_path: Path, walks: list[Walk]) -> str:
        ver_path = Path(self.verbalizations_path)
        stamp = (self._file_stamp(walks_path), self._file_stamp(ver_path))
        key = f"verbal-hash:{walks_path}:{ver_path}"
        cached = self._artifact_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        value = hash_verbalization_map(
            self._cached_verbalization_map(walks_path, walks)
        )
        self._artifact_cache[key] = (stamp, value)
        return value

    def artifacts_status(
        self, walk_type: str = "bfs", index_mode: str = "verbalized"
    ) -> dict[str, Any]:
        if walk_type not in {"bfs", "random"}:
            raise ValueError(f"unknown walk type: {walk_type!r}")
        if index_mode not in {"verbalized", "raw"}:
            raise ValueError(f"unknown index mode: {index_mode!r}")

        graph_path = Path(self.graph_path)
        walks_path = self._walks_path_for(walk_type)
        index = self.indexes.get((walk_type, index_mode))

        graph_status = "READY" if graph_path.exists() else "EMPTY"
        current_graph_hash = self._cached_graph_hash(graph_path)

        walks: list[Walk] = []
        current_walks_hash = ""
        if walks_path.exists():
            walks = self._cached_walks(walks_path)
            if not walks:
                walks_status = "EMPTY"
            else:
                current_walks_hash = self._cached_walks_hash(walks_path, walks)
                if current_graph_hash and walks[0].graph_hash != current_graph_hash:
                    walks_status = "INVALIDATED"
                else:
                    walks_status = "READY"
        else:
            walks_status = "EMPTY"

        if index is None or index_is_empty(index):
            index_status = "EMPTY"
        else:
            metadata = index.metadata
            if (
                metadata.get("hash_version") != 1
                or not metadata.get("graph_hash")
                or not metadata.get("walks_hash")
            ):
                index_status = "INVALIDATED"
            elif (
                metadata["graph_hash"] != current_graph_hash
                or metadata["walks_hash"] != current_walks_hash
            ):
                index_status = "INVALIDATED"
            elif index_mode == "verbalized":
                if metadata.get(
                    "verbalizations_hash"
                ) != self._cached_verbalization_hash(walks_path, walks):
                    index_status = "INVALIDATED"
                else:
                    index_status = "READY"
            else:
                index_status = "READY"

        verbal_status: str | None = None
        if index_mode != "raw":
            mapping = self._cached_verbalization_map(walks_path, walks) if walks else {}
            if not mapping:
                verbal_status = "EMPTY"
            elif len(mapping) < len(walks):
                verbal_status = "INVALIDATED"
            else:
                verbal_status = "READY"

        return {
            "graph": graph_status,
            "walks": walks_status,
            "index": index_status,
            "verbal": verbal_status,
        }

    def _export_docs_task(self, report: Callable[[str], None]) -> dict[str, Any]:
        repo_root = Path(__file__).resolve().parents[3]
        input_root = Path(self.docs_input).resolve()
        output_root = Path(self.docs_output).resolve()
        manifest_path = Path(self.docs_manifest).resolve()
        command = [
            sys.executable,
            "-u",
            "-m",
            "kgrag.export_docs",
            "--input",
            str(input_root),
            "--output",
            str(output_root),
            "--manifest",
            str(manifest_path),
        ]
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        report("Exporting documents...")
        process = subprocess.Popen(
            command,
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=creationflags,
        )
        tail: list[str] = []
        oom = False
        assert process.stdout is not None
        for line in process.stdout:
            text = line.strip()
            if not text:
                continue
            tail.append(text)
            tail = tail[-20:]
            lowered = text.lower()
            if "out of memory" in lowered or "outofmemoryerror" in lowered:
                oom = True
            report(text)
        exit_code = process.wait()

        counts: Counter[str] = Counter()
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        entry = json.loads(line)
                        counts[entry.get("status", "")] += 1

        if exit_code not in (0, 1):
            raise RuntimeError(
                f"export process exited with code {exit_code}: {'; '.join(tail[-5:])}"
            )

        result: dict[str, Any] = {
            "ok": exit_code == 0,
            "exit_code": exit_code,
            "counts": dict(counts),
            "manifest": manifest_path.as_posix(),
        }
        if oom:
            result["hint"] = (
                "Docling ran out of GPU memory; retry with CPU or stop the web app."
            )
        return result

    def _rebuild_graph_task(
        self,
        report: Callable[[str], None],
        walk_type: str,
    ) -> dict[str, Any]:
        report("Loading source...")
        text, path, source_format, source_hash = load_source()
        report("Parsing regulation...")
        result = parse_regulation(
            text,
            document_id="quyche-2026",
            source_file=path.as_posix(),
            source_format=source_format,
            source_hash=source_hash,
        )
        report("Building graph...")
        graph = build_structural_graph(result.units)
        stats = compute_stats(graph)
        graph_path = Path(self.graph_path)
        save_graph(graph, graph_path)
        save_stats(stats, graph_path.parent / "stats.json")
        report("Generating walks...")
        walks = generate_walks(graph, strategy=walk_type)
        save_walks(walks, self._walks_path_for(walk_type))
        self.graph = graph
        self.walk_lookups[walk_type] = {walk.walk_id: walk for walk in walks}
        return {
            "nodes": stats["node_count"],
            "edges": stats["edge_count"],
            "walks": len(walks),
            "source": path.as_posix(),
            "warnings": len(result.metadata.get("warnings", [])),
        }

    def _verbalize_task(
        self,
        report: Callable[[str], None],
        walk_type: str,
        provider: str,
    ) -> dict[str, Any]:
        report("Loading walks...")
        walks = load_walks(self._walks_path_for(walk_type))
        if provider == "deepseek":
            load_env()
            api_key = deepseek_api_key()
            if not api_key:
                raise ValueError("DEEPSEEK_API_KEY is not set")
            chat = DeepSeekChat(
                model=deepseek_chat_model(),
                api_key=api_key,
                base_url=deepseek_base_url(),
            )
        elif provider == "ollama":
            chat = self.chat
        else:
            raise ValueError(f"unknown provider: {provider!r}")

        cache = VerbalizationCache.load(Path(self.verbalizations_path))
        report(f"Verbalizing {len(walks)} walks...")
        _records, stats = verbalize_walks(
            walks,
            chat,
            cache=cache,
            workers=1,
            batch_size=8,
            progress=False,
        )
        cache.save(backup_dir=DEFAULT_BACKUP_DIR)
        stats_path = Path(self.verbalizations_path).parent / "verbalize_stats.json"
        with stats_path.open("w", encoding="utf-8") as handle:
            json.dump(stats, handle, ensure_ascii=False, indent=2)
        return stats

    def stop(self) -> None:
        if self.manager is not None:
            self.manager.stop()


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _load_walk_lookup(path: str | Path, *, missing_ok: bool = False) -> dict[str, Walk]:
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
    logger.info(
        "loaded structural graph nodes=%d edges=%d",
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )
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
                "start_node": path.start_node
                if path
                else walk_id.split(":")[1]
                if ":" in walk_id
                else walk_id,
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
        node_scores = {
            node["node_id"]: node["score"] for node in trace.get("nodes", [])
        }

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
                "score": float(node_scores.get(node_id, 0.0))
                if node_id in centers
                else 0.0,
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
