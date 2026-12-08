"""Walk&Retrieve CLI: build index and answer questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import networkx as nx

from kgrag.answer_cache import AnswerCache
from kgrag.providers import DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA_URL, ChatModel, Embedder, OllamaChat, OllamaEmbedder
from kgrag.retrieval import Index, build_index, index_is_empty, load_index, retrieve
from kgrag.verbalize import (
    DEFAULT_VERBALIZATIONS_PATH,
    VerbalizationCache,
    build_walk_verbalization_map,
)
from kgrag.walks import Walk, generate_walks, load_walks, save_walks


DEFAULT_WALKS_PATH = Path("artifacts/kg/walks.jsonl")
DEFAULT_RANDOM_WALKS_PATH = Path("artifacts/kg/walks-random.jsonl")
DEFAULT_INDEX_DIR = Path("artifacts/kg/index")
DEFAULT_RAW_INDEX_DIR = Path("artifacts/kg/index-raw")
DEFAULT_RANDOM_INDEX_DIR = Path("artifacts/kg/index-random")
DEFAULT_RANDOM_RAW_INDEX_DIR = Path("artifacts/kg/index-random-raw")
DEFAULT_GRAPH_PATH = Path("artifacts/kg/structural_graph.graphml")

WALK_TYPES = ("bfs", "random")
INDEX_MODES = ("verbalized", "raw")

_NODE_TEXT_PREVIEW_CHARS = 600


def cache_key_for(walk_type: str, index_mode: str, question: str) -> str:
    """Namespace cached answers so combos never return each other's answers."""
    return f"{walk_type}:{index_mode}::{question}"


DEFAULT_ABSTAIN_TEXT = "Tôi không biết câu trả lời"

SYSTEM_PROMPT = """
Bạn là trợ lý hỏi đáp về quy chế đào tạo đại học.

NHIỆM VỤ:
Trả lời câu hỏi dựa trên NGỮ CẢNH được cung cấp.

QUY TẮC:
1. Tìm thông tin liên quan đến câu hỏi trong NGỮ CẢNH.
2. Có thể diễn đạt lại hoặc tổng hợp thông tin từ NGỮ CẢNH.
3. Không yêu cầu câu trả lời phải xuất hiện nguyên văn trong NGỮ CẢNH.
4. Chỉ trả lời nội dung trực tiếp liên quan đến câu hỏi.
5. Không giải thích, bình luận hoặc thêm thông tin không cần thiết.
6. Nếu NGỮ CẢNH thực sự không chứa thông tin để trả lời,
   chỉ xuất ra: {abstain_text}

ĐỊNH DẠNG:
Chỉ xuất câu trả lời, không có lời dẫn hay giải thích.
"""

def _build_prompt(question: str, context: str, abstain_text: str) -> list[dict[str, str]]:
    system = SYSTEM_PROMPT.format(abstain_text=abstain_text)
    user = f"NGỮ CẢNH:\n{context}\n\nCÂU HỎI: {question}\n\nTrả lời:"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _answer(
    question: str,
    context: str,
    chat: ChatModel,
    abstain_text: str,
    index_mode: str = "verbalized",
    walk_type: str = "bfs",
    temperature: float = 0.0,
    seed: int | None = None,
    num_predict: int = 512,
    on_token: Callable[[str], None] | None = None,
) -> str:
    messages = _build_prompt(question, context, abstain_text)
    print(f"walk_type={walk_type} index_mode={index_mode}", messages)
    if on_token is None:
        return chat.chat(
            messages,
            temperature=temperature,
            num_predict=num_predict,
            seed=seed,
        )
    chunks: list[str] = []
    for chunk in chat.chat_stream(
        messages,
        temperature=temperature,
        num_predict=num_predict,
        seed=seed,
    ):
        if not chunk:
            continue
        chunks.append(chunk)
        on_token(chunk)
    return "".join(chunks)


def _build_trace(
    result: dict[str, Any],
    walk_lookup: dict[str, Walk],
    max_context_tokens: int,
) -> dict[str, Any]:
    """Build a serializable trace of the retrieval step."""
    nodes = [
        {
            "node_id": node["node_id"],
            "score": node["score"],
            "text": node["node_text"][:_NODE_TEXT_PREVIEW_CHARS],
        }
        for node in result["nodes"]
    ]
    walks: list[dict[str, Any]] = []
    for walk in result["walks"]:
        path = walk_lookup.get(walk["walk_id"])
        walks.append(
            {
                "walk_id": walk["walk_id"],
                "start_node": walk["start_node"],
                "score": walk["score"],
                "text": walk["text"],
                "nodes": list(path.nodes) if path else [],
                "relations": list(path.relations) if path else [],
                "labels": list(path.node_labels) if path else [],
            }
        )
    return {
        "query": result["query"],
        "nodes": nodes,
        "walks": walks,
        "context": result["context"],
        "context_tokens": result["context_tokens"],
        "context_chars": result["context_chars"],
        "max_context_tokens": max_context_tokens,
        "truncated": result.get("truncated", False),
    }


def answer_question(
    question: str,
    index_dir: str | Path,
    embedder: Embedder,
    chat: ChatModel,
    *,
    top_k_nodes: int = 3,
    top_k_walks_per_node: int = 3,
    max_context_tokens: int = 4096,
    min_node_score: float = 0.0,
    abstain_text: str = DEFAULT_ABSTAIN_TEXT,
    cache: AnswerCache | None = None,
    re_cache: bool = False,
    cache_key: str | None = None,
    index: Index | None = None,
    walk_lookup: dict[str, Walk] | None = None,
    index_mode: str = "verbalized",
    walk_type: str = "bfs",
    temperature: float = 0.0,
    seed: int | None = None,
    num_predict: int = 512,
    on_token: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Answer a single question using Walk&Retrieve."""
    key = cache_key or question
    if cache is not None and not re_cache:
        cached = cache.get(key)
        if cached is not None:
            return cached

    walk_lookup = walk_lookup or {}
    if index is None:
        index = load_index(index_dir)
    result = retrieve(
        question,
        index,
        embedder,
        top_k_nodes=top_k_nodes,
        top_k_walks_per_node=top_k_walks_per_node,
        max_context_tokens=max_context_tokens,
        min_node_score=min_node_score,
    )
    trace = _build_trace(result, walk_lookup, max_context_tokens)

    if not result["walks"]:
        answer_result = {
            "question": question,
            "answer": abstain_text,
            "abstained": True,
            "node_ids": [n["node_id"] for n in result["nodes"]],
            "walk_ids": [],
            "context": "",
            "context_tokens": 0,
            "context_chars": 0,
            "retrieved_walk_scores": {},
            "trace": trace,
        }
    else:
        answer = _answer(
            question,
            result["context"],
            chat,
            abstain_text,
            index_mode,
            walk_type,
            temperature=temperature,
            seed=seed,
            num_predict=num_predict,
            on_token=on_token,
        )
        abstained = answer.strip() == abstain_text.strip()
        answer_result = {
            "question": question,
            "answer": answer.strip(),
            "abstained": abstained,
            "node_ids": [n["node_id"] for n in result["nodes"]],
            "walk_ids": [w["walk_id"] for w in result["walks"]],
            "context": result["context"],
            "context_tokens": result["context_tokens"],
            "context_chars": result["context_chars"],
            "retrieved_walk_scores": {
                w["walk_id"]: round(w["score"], 6) for w in result["walks"]
            },
            "trace": trace,
        }

    if cache is not None:
        cache.add(answer_result, key=key)
    return answer_result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Walk&Retrieve QA CLI")
    parser.add_argument(
        "--build-index",
        action="store_true",
        help="Build the retrieval index from walks + verbalizations",
    )
    parser.add_argument(
        "--question",
        default=None,
        help="Single question to answer",
    )
    parser.add_argument(
        "--questions-file",
        default=None,
        help="JSONL file with questions (one per line, field 'question')",
    )
    parser.add_argument(
        "--out",
        default="artifacts/kg/answers.jsonl",
        help="Output path for batch answers",
    )
    parser.add_argument(
        "--answer-cache",
        default="artifacts/kg/answers_cache.jsonl",
        help="Path to the answer cache (JSONL)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable answer caching",
    )
    parser.add_argument(
        "--re-cache",
        action="store_true",
        help="Recompute answers and append them to the cache",
    )
    parser.add_argument(
        "--walk-type",
        choices=list(WALK_TYPES),
        default="bfs",
        help="Which walk type to generate, build, or query",
    )
    parser.add_argument(
        "--index-dir",
        default=None,
        help="Directory for the verbalized FAISS index (default depends on --walk-type)",
    )
    parser.add_argument(
        "--raw-index-dir",
        default=None,
        help="Directory for the raw FAISS index (default depends on --walk-type)",
    )
    parser.add_argument(
        "--random-index-dir",
        default=str(DEFAULT_RANDOM_INDEX_DIR),
        help="Default verbalized index dir for random walks",
    )
    parser.add_argument(
        "--random-raw-index-dir",
        default=str(DEFAULT_RANDOM_RAW_INDEX_DIR),
        help="Default raw index dir for random walks",
    )
    parser.add_argument(
        "--walks",
        default=None,
        help="Path to walks JSONL (default depends on --walk-type)",
    )
    parser.add_argument(
        "--random-walks-path",
        default=str(DEFAULT_RANDOM_WALKS_PATH),
        help="Default walks JSONL for random walks",
    )
    parser.add_argument(
        "--verbalizations",
        default=str(DEFAULT_VERBALIZATIONS_PATH),
        help="Path to verbalizations cache",
    )
    parser.add_argument(
        "--index-mode",
        choices=list(INDEX_MODES),
        default="verbalized",
        help="Which index mode to build or query",
    )
    parser.add_argument(
        "--build-walks",
        action="store_true",
        help="Generate walks for --walk-type from the graph and save them",
    )
    parser.add_argument(
        "--graph",
        default=str(DEFAULT_GRAPH_PATH),
        help="Structural graph used by --build-walks",
    )
    parser.add_argument(
        "--top-k-nodes",
        type=int,
        default=3,
        help="Top-k nodes to retrieve",
    )
    parser.add_argument(
        "--top-k-walks-per-node",
        type=int,
        default=3,
        help="Top-k walks per retrieved node",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=4096,
        help="Maximum context tokens passed to the answer LLM",
    )
    parser.add_argument(
        "--max-node-desc-chars",
        type=int,
        default=6000,
        help="Maximum characters for node descriptions",
    )
    parser.add_argument(
        "--embed-model",
        default=DEFAULT_EMBED_MODEL,
        help="Ollama embedding model",
    )
    parser.add_argument(
        "--chat-model",
        default=DEFAULT_CHAT_MODEL,
        help="Ollama chat model",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help="Ollama base URL",
    )
    parser.add_argument(
        "--abstain-text",
        default=DEFAULT_ABSTAIN_TEXT,
        help="Exact abstention string",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    walk_type = args.walk_type

    if walk_type == "random":
        walks_path = Path(args.walks) if args.walks else Path(args.random_walks_path)
        index_dir = (
            Path(args.index_dir) if args.index_dir else Path(args.random_index_dir)
        )
        raw_index_dir = (
            Path(args.raw_index_dir)
            if args.raw_index_dir
            else Path(args.random_raw_index_dir)
        )
    else:
        walks_path = Path(args.walks) if args.walks else Path(DEFAULT_WALKS_PATH)
        index_dir = Path(args.index_dir) if args.index_dir else Path(DEFAULT_INDEX_DIR)
        raw_index_dir = (
            Path(args.raw_index_dir) if args.raw_index_dir else Path(DEFAULT_RAW_INDEX_DIR)
        )

    embedder = OllamaEmbedder(
        model=args.embed_model,
        base_url=args.ollama_url,
    )
    chat = OllamaChat(
        model=args.chat_model,
        base_url=args.ollama_url,
    )

    if args.build_walks:
        graph = nx.read_graphml(Path(args.graph))
        if not isinstance(graph, nx.MultiDiGraph):
            graph = nx.MultiDiGraph(graph)
        walks = generate_walks(graph, strategy=walk_type)
        save_walks(walks, walks_path)
        print(
            json.dumps(
                {
                    "walk_type": walk_type,
                    "walks_path": str(walks_path),
                    "walks": len(walks),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        if not args.build_index:
            return

    if args.build_index:
        walks = load_walks(walks_path)
        out_dir = raw_index_dir if args.index_mode == "raw" else index_dir
        if args.index_mode == "verbalized":
            cache = VerbalizationCache.load(Path(args.verbalizations))
            verbalization_map = build_walk_verbalization_map(walks, cache)
        else:
            verbalization_map = {}
        index = build_index(
            walks,
            verbalization_map,
            embedder,
            out_dir,
            max_node_desc_chars=args.max_node_desc_chars,
        )
        print(
            json.dumps(
                {
                    "walk_type": walk_type,
                    "index_mode": args.index_mode,
                    "index_dir": str(out_dir),
                    "nodes": len(index.node_ids),
                    "walks": len(index.walk_ids),
                    "dim": index.metadata["dim"],
                    "empty": index_is_empty(index),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    cache = None
    if not args.no_cache:
        cache = AnswerCache.load(Path(args.answer_cache))

    questions: list[str] = []
    if args.question:
        questions.append(args.question)
    if args.questions_file:
        path = Path(args.questions_file)
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                questions.append(data.get("question", data.get("text", "")))

    if not questions:
        raise SystemExit("Provide --question or --questions-file")

    index_dir = raw_index_dir if args.index_mode == "raw" else index_dir
    try:
        index = load_index(index_dir)
    except FileNotFoundError:
        raise SystemExit(
            f"[note] No index for walk type '{walk_type}' / mode '{args.index_mode}' "
            f"at {index_dir}. Build it first: --build-index --walk-type {walk_type} "
            f"--index-mode {args.index_mode}"
        )
    if index_is_empty(index):
        raise SystemExit(
            f"[note] Index for walk type '{walk_type}' / mode '{args.index_mode}' "
            f"at {index_dir} is empty. Rebuild it: --build-index --walk-type "
            f"{walk_type} --index-mode {args.index_mode}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for question in questions:
            result = answer_question(
                question,
                index_dir,
                embedder,
                chat,
                top_k_nodes=args.top_k_nodes,
                top_k_walks_per_node=args.top_k_walks_per_node,
                max_context_tokens=args.max_context_tokens,
                abstain_text=args.abstain_text,
                cache=cache,
                re_cache=args.re_cache,
                cache_key=cache_key_for(walk_type, args.index_mode, question),
                index=index,
                index_mode=args.index_mode,
                walk_type=walk_type,
            )
            handle.write(json.dumps(result, ensure_ascii=False))
            handle.write("\n")
            print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
