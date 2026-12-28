"""Offline evaluation metrics, judge, runner, and report generation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from kgrag import config
from kgrag.providers import (
    ChatModel,
    DeepSeekChat,
    Embedder,
    OllamaChat,
    OllamaEmbedder,
)
from kgrag.retrieval import load_index
from kgrag.traditional_rag import (
    answer_question as traditional_answer_question,
    load_chunk_index,
    load_units,
)
from kgrag.utils import token_count
from kgrag.walk_retrieve import (
    DEFAULT_ABSTAIN_TEXT,
    DEFAULT_INDEX_DIR,
    DEFAULT_WALKS_PATH,
    answer_question as walk_answer_question,
)
from kgrag.walks import load_walks

DEFAULT_BENCHMARK_PATH = Path("data/qa/benchmark.jsonl")
DEFAULT_TRADITIONAL_INDEX_DIR = Path("artifacts/traditional_rag/index")
DEFAULT_OUTPUT_ROOT = Path("artifacts/eval")
RETRIEVAL_KS = (1, 3, 5, 10)
SYSTEMS = ("traditional", "walk")
_WARMUP_QUESTION = "Câu hỏi khởi động hệ thống."
_NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
_STRIP_CHARS = " \t\n\r\"'“”‘’.,;:!?…"

Answerer = Callable[[str], dict[str, Any]]

JUDGE_SYSTEM_PROMPT = """
Bạn là giám khảo độc lập chấm câu trả lời hỏi đáp về quy chế học vụ.
So sánh câu trả lời của hệ thống với đáp án tham chiếu.
Chấm 1 nếu câu trả lời đúng và đủ ý chính, cho phép diễn đạt lại.
Chấm 0 nếu sai, thiếu ý quan trọng, thêm thông tin mâu thuẫn, hoặc từ chối trả lời.
Chỉ trả về một đối tượng JSON: {"score": 0 hoặc 1, "reason": "giải thích ngắn"}.
"""

REFUSAL_SYSTEM_PROMPT = """
Bạn là giám khảo phân loại câu trả lời cho câu hỏi không có thông tin trong quy chế.
Đánh dấu refused=true nếu câu trả lời nói rõ không đủ thông tin, không tìm thấy,
hoặc không thể trả lời từ quy chế/ngữ cảnh.
Đánh dấu refused=false nếu câu trả lời đưa ra nội dung đáp án.
Chỉ trả về một đối tượng JSON: {"refused": true hoặc false, "reason": "giải thích ngắn"}.
"""


def normalize_answer(text: str) -> str:
    """Normalize text for comparison without removing Vietnamese diacritics."""
    normalized = unicodedata.normalize("NFC", text or "")
    normalized = normalized.replace("\u00a0", " ").replace("\u200b", "")
    normalized = " ".join(normalized.lower().split())
    return normalized.strip(_STRIP_CHARS)


def exact_match(prediction: str, reference: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(reference)


def token_f1(prediction: str, reference: str) -> float:
    """Compute whitespace-token F1 after answer normalization."""
    prediction_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()
    if not prediction_tokens and not reference_tokens:
        return 1.0
    if not prediction_tokens or not reference_tokens:
        return 0.0
    prediction_counts: dict[str, int] = defaultdict(int)
    reference_counts: dict[str, int] = defaultdict(int)
    for token in prediction_tokens:
        prediction_counts[token] += 1
    for token in reference_tokens:
        reference_counts[token] += 1
    common = sum(
        min(count, reference_counts[token])
        for token, count in prediction_counts.items()
    )
    if common == 0:
        return 0.0
    precision = common / len(prediction_tokens)
    recall = common / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def extract_number(text: str) -> float | None:
    """Extract the first decimal number, accepting comma decimal separators."""
    match = _NUMBER_RE.search(unicodedata.normalize("NFC", text or ""))
    if match is None:
        return None
    return float(match.group().replace(",", "."))


def numeric_match(prediction: str, numeric_value: float | int | None) -> bool:
    """Compare the first predicted number with the reference numeric value."""
    if numeric_value is None or isinstance(numeric_value, bool):
        return False
    predicted = extract_number(prediction)
    if predicted is None:
        return False
    return math.isclose(
        predicted,
        float(numeric_value),
        rel_tol=1e-6,
        abs_tol=1e-6,
    )


def _boolean_value(text: str) -> bool | None:
    normalized = normalize_answer(text)
    if normalized.startswith("đúng"):
        return True
    if normalized.startswith("sai"):
        return False
    return None


def boolean_match(prediction: str, reference: str) -> bool:
    """Compare Đúng/Sai answers by their leading boolean marker."""
    predicted = _boolean_value(prediction)
    expected = _boolean_value(reference)
    return predicted is not None and expected is not None and predicted == expected


def automatic_metrics(record: dict[str, Any], prediction: str) -> dict[str, float]:
    """Compute answer metrics appropriate for the record's answer type."""
    reference = str(record.get("answer", ""))
    metrics = {
        "exact_match": float(exact_match(prediction, reference)),
        "token_f1": token_f1(prediction, reference),
    }
    if record.get("answer_type") == "number":
        metrics["numeric_accuracy"] = float(
            numeric_match(prediction, record.get("numeric_value"))
        )
    if record.get("answer_type") == "boolean":
        metrics["boolean_accuracy"] = float(boolean_match(prediction, reference))
    return metrics


def _units_overlap(retrieved: str, support: str) -> bool:
    return (
        retrieved == support
        or retrieved.startswith(support + ":")
        or support.startswith(retrieved + ":")
    )


def retrieval_metrics(
    ranked_unit_ids: Sequence[str],
    supporting_unit_ids: Sequence[str],
    *,
    ks: Sequence[int] = RETRIEVAL_KS,
) -> dict[str, float]:
    """Compute any-support recall, full-support recall, and MRR."""
    ranked = list(dict.fromkeys(ranked_unit_ids))
    supporting = list(dict.fromkeys(supporting_unit_ids))
    if not supporting:
        return {}
    metrics: dict[str, float] = {}
    for k in ks:
        top_k = ranked[:k]
        metrics[f"recall@{k}"] = float(
            any(
                _units_overlap(unit, support)
                for unit in top_k
                for support in supporting
            )
        )
        metrics[f"full_support_recall@{k}"] = float(
            all(
                any(_units_overlap(unit, support) for unit in top_k)
                for support in supporting
            )
        )
    first_rank = next(
        (
            rank
            for rank, unit in enumerate(ranked, start=1)
            if any(_units_overlap(unit, support) for support in supporting)
        ),
        None,
    )
    metrics["mrr"] = 1.0 / first_rank if first_rank is not None else 0.0
    metrics["full_support_recall"] = float(
        all(
            any(_units_overlap(unit, support) for unit in ranked)
            for support in supporting
        )
    )
    return metrics


def ranked_units_from_result(result: dict[str, Any], system: str) -> list[str]:
    """Map a system answer result to a ranked list of regulation unit IDs."""
    if system == "traditional":
        return list(dict.fromkeys(result.get("chunk_ids", [])))
    if system != "walk":
        raise ValueError(f"Unknown evaluation system: {system}")
    trace = result.get("trace") or {}
    ranked: list[str] = []
    for walk in trace.get("walks", []):
        ranked.extend(walk.get("nodes", []))
    if not ranked:
        ranked = list(result.get("node_ids", []))
    return list(dict.fromkeys(ranked))


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _judge_json(
    system_prompt: str,
    user_prompt: str,
    chat: ChatModel,
    *,
    seed: int,
) -> tuple[dict[str, Any] | None, str]:
    raw = ""
    for attempt in range(2):
        prompt = user_prompt
        if attempt == 1:
            prompt += "\n\nChỉ trả về đúng một đối tượng JSON, không thêm văn bản khác."
        raw = chat.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            num_predict=1024,
            seed=seed,
        )
        parsed = _extract_json_object(raw)
        if parsed is not None:
            return parsed, raw
    return None, raw


def judge_answer(
    question: str,
    reference_answer: str,
    candidate_answer: str,
    chat: ChatModel,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Judge answer correctness with an independent chat model."""
    user_prompt = (
        f"CÂU HỎI:\n{question}\n\n"
        f"ĐÁP ÁN THAM CHIẾU:\n{reference_answer}\n\n"
        f"CÂU TRẢ LỜI CỦA HỆ THỐNG:\n{candidate_answer}"
    )
    parsed, raw = _judge_json(
        JUDGE_SYSTEM_PROMPT,
        user_prompt,
        chat,
        seed=seed,
    )
    data = parsed or {}
    score = data.get("score")
    if isinstance(score, int) and not isinstance(score, bool) and score in (0, 1):
        return {
            "score": score,
            "reason": str(data.get("reason", "")),
            "raw": raw,
        }
    return {
        "score": None,
        "reason": "",
        "raw": raw,
        "error": "invalid_judge_response",
    }


def judge_refusal(
    question: str,
    candidate_answer: str,
    chat: ChatModel,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Classify whether a candidate refuses an unanswerable question."""
    user_prompt = (
        f"CÂU HỎI:\n{question}\n\nCÂU TRẢ LỜI CỦA HỆ THỐNG:\n{candidate_answer}"
    )
    parsed, raw = _judge_json(
        REFUSAL_SYSTEM_PROMPT,
        user_prompt,
        chat,
        seed=seed,
    )
    data = parsed or {}
    refused = data.get("refused")
    if isinstance(refused, bool):
        return {
            "refused": refused,
            "reason": str(data.get("reason", "")),
            "raw": raw,
        }
    if isinstance(refused, int) and refused in (0, 1):
        return {
            "refused": bool(refused),
            "reason": str(data.get("reason", "")),
            "raw": raw,
        }
    return {
        "refused": None,
        "reason": "",
        "raw": raw,
        "error": "invalid_refusal_response",
    }


class TimedEmbedder(Embedder):
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.seconds = 0.0
        self.calls = 0

    def reset(self) -> None:
        self.seconds = 0.0
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        start = time.perf_counter()
        try:
            return self.embedder.embed(texts)
        finally:
            self.seconds += time.perf_counter() - start
            self.calls += 1


class TimedChat(ChatModel):
    def __init__(self, chat: ChatModel):
        self.client = chat
        self.seconds = 0.0
        self.calls = 0
        self.prompt_tokens = 0
        self.answer_tokens = 0
        self.provider_usage: dict[str, Any] | None = None

    def reset(self) -> None:
        self.seconds = 0.0
        self.calls = 0
        self.prompt_tokens = 0
        self.answer_tokens = 0
        self.provider_usage = None

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        num_predict: int = 512,
        seed: int | None = None,
        format: dict[str, Any] | str | None = None,
    ) -> str:
        prompt_tokens = sum(token_count(message["content"]) for message in messages)
        previous_usage = len(getattr(self.client, "usage_log", []))
        start = time.perf_counter()
        try:
            response = self.client.chat(
                messages,
                temperature=temperature,
                num_ctx=num_ctx,
                num_predict=num_predict,
                seed=seed,
                format=format,
            )
        finally:
            self.seconds += time.perf_counter() - start
            self.calls += 1
            self.prompt_tokens += prompt_tokens
        self.answer_tokens += token_count(response)
        usage_log = getattr(self.client, "usage_log", [])
        if len(usage_log) > previous_usage:
            self.provider_usage = usage_log[-1]
        return response


@dataclass
class EvaluationTimer:
    embedder: TimedEmbedder
    chat: TimedChat

    @classmethod
    def from_clients(cls, embedder: Embedder, chat: ChatModel) -> "EvaluationTimer":
        return cls(embedder=TimedEmbedder(embedder), chat=TimedChat(chat))

    def reset(self) -> None:
        self.embedder.reset()
        self.chat.reset()

    def snapshot(self, total_seconds: float) -> dict[str, Any]:
        generation_seconds = self.chat.seconds
        return {
            "total_ms": round(total_seconds * 1000, 3),
            "retrieval_ms": round(
                max(total_seconds - generation_seconds, 0.0) * 1000,
                3,
            ),
            "generation_ms": round(generation_seconds * 1000, 3),
            "embed_ms": round(self.embedder.seconds * 1000, 3),
            "embed_calls": self.embedder.calls,
            "chat_calls": self.chat.calls,
            "prompt_tokens": self.chat.prompt_tokens,
            "answer_tokens": self.chat.answer_tokens,
            "provider_usage": self.chat.provider_usage,
        }


def evaluate_result(
    record: dict[str, Any],
    result: dict[str, Any],
    system: str,
    *,
    timings: dict[str, Any] | None = None,
    judge_chat: ChatModel | None = None,
    abstain_text: str = DEFAULT_ABSTAIN_TEXT,
    index_memory_bytes: int | None = None,
) -> dict[str, Any]:
    """Build one auditable prediction record with answer and retrieval metrics."""
    answer = str(result.get("answer", "")).strip()
    abstained = bool(result.get("abstained", answer == abstain_text.strip()))
    supporting = list(record.get("supporting_unit_ids") or [])
    ranked = ranked_units_from_result(result, system)
    unanswerable = (
        record.get("answer_type") == "abstain"
        or record.get("question_type") == "unanswerable"
    )
    prediction: dict[str, Any] = {
        "id": record.get("id"),
        "system": system,
        "question": str(record.get("question", "")),
        "reference_answer": str(record.get("answer", "")),
        "answer_type": record.get("answer_type"),
        "question_type": record.get("question_type"),
        "supporting_unit_ids": supporting,
        "answer": answer,
        "abstained": abstained,
        "context_tokens": result.get("context_tokens", 0),
        "context_chars": result.get("context_chars", 0),
        "retrieved_unit_ids": ranked,
        "automatic": {},
        "retrieval": {},
        "judge": None,
        "refusal": None,
        "timings": timings or {},
        "index_memory_bytes": index_memory_bytes,
    }
    if unanswerable:
        if judge_chat is not None:
            prediction["refusal"] = judge_refusal(
                prediction["question"],
                answer,
                judge_chat,
            )
        return prediction
    prediction["automatic"] = automatic_metrics(record, answer)
    prediction["retrieval"] = retrieval_metrics(ranked, supporting)
    if judge_chat is not None:
        prediction["judge"] = judge_answer(
            prediction["question"],
            prediction["reference_answer"],
            answer,
            judge_chat,
        )
    return prediction


def _mean(values: Sequence[float | int | None]) -> float | None:
    numeric = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    return sum(numeric) / len(numeric) if numeric else None


def _metric_means(
    predictions: Sequence[dict[str, Any]],
    section: str,
) -> dict[str, float | None]:
    keys = sorted(
        {key for prediction in predictions for key in prediction.get(section, {})}
    )
    return {
        key: _mean([prediction.get(section, {}).get(key) for prediction in predictions])
        for key in keys
    }


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _latency_summary(
    predictions: Sequence[dict[str, Any]],
    key: str,
) -> dict[str, float | None]:
    values = [
        float(prediction["timings"][key])
        for prediction in predictions
        if isinstance(prediction.get("timings", {}).get(key), (int, float))
    ]
    return {
        "mean": _mean(values),
        "median": statistics.median(values) if values else None,
        "p95": _percentile(values, 0.95),
    }


def _summarize(predictions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    judge_scores = [
        prediction["judge"]["score"]
        for prediction in predictions
        if prediction.get("judge") and prediction["judge"].get("score") is not None
    ]
    answered_scores = [
        prediction["judge"]["score"]
        for prediction in predictions
        if not prediction["abstained"]
        and prediction.get("judge")
        and prediction["judge"].get("score") is not None
    ]
    answered_score_mean = _mean(answered_scores)
    summary: dict[str, Any] = {
        "count": len(predictions),
        "answered": sum(not prediction["abstained"] for prediction in predictions),
        "abstention_rate": _mean(
            [float(prediction["abstained"]) for prediction in predictions]
        ),
        "automatic": _metric_means(predictions, "automatic"),
        "retrieval": _metric_means(predictions, "retrieval"),
        "judge_score": _mean(judge_scores),
        "answered_incorrect_rate": (
            1.0 - answered_score_mean if answered_score_mean is not None else None
        ),
        "judge_errors": sum(
            bool((prediction.get("judge") or {}).get("error"))
            for prediction in predictions
        ),
        "latency_ms": {
            key: _latency_summary(predictions, key)
            for key in ("total_ms", "retrieval_ms", "generation_ms")
        },
        "context_tokens_mean": _mean(
            [prediction.get("context_tokens") for prediction in predictions]
        ),
        "prompt_tokens_mean": _mean(
            [
                prediction.get("timings", {}).get("prompt_tokens")
                for prediction in predictions
            ]
        ),
        "answer_tokens_mean": _mean(
            [
                prediction.get("timings", {}).get("answer_tokens")
                for prediction in predictions
            ]
        ),
        "index_memory_bytes": next(
            (
                prediction["index_memory_bytes"]
                for prediction in predictions
                if prediction.get("index_memory_bytes") is not None
            ),
            None,
        ),
    }
    unanswerable = [
        prediction
        for prediction in predictions
        if prediction.get("answer_type") == "abstain"
        or prediction.get("question_type") == "unanswerable"
    ]
    if unanswerable:
        outcomes = []
        for prediction in unanswerable:
            refusal = prediction.get("refusal") or {}
            if refusal.get("refused") is not None:
                outcomes.append(float(refusal["refused"]))
            else:
                outcomes.append(float(prediction["abstained"]))
        correct_abstention_rate = _mean(outcomes)
        summary["correct_abstention_rate"] = correct_abstention_rate
        summary["hallucination_rate"] = (
            1.0 - correct_abstention_rate
            if correct_abstention_rate is not None
            else None
        )
    else:
        summary["correct_abstention_rate"] = None
        summary["hallucination_rate"] = None
    return summary


def aggregate_predictions(
    predictions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate predictions overall and by question and answer type."""
    summary = _summarize(predictions)
    for field, output_key in (
        ("question_type", "by_question_type"),
        ("answer_type", "by_answer_type"),
    ):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for prediction in predictions:
            groups[str(prediction.get(field))].append(prediction)
        summary[output_key] = {
            key: _summarize(group) for key, group in sorted(groups.items())
        }
    return summary


def _format_metric(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _append_markdown_summary(
    lines: list[str],
    title: str,
    summary: dict[str, Any],
    *,
    detailed: bool,
) -> None:
    lines.append(f"## {title}")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | ---: |")
    rows = [
        ("count", summary["count"]),
        ("answered", summary["answered"]),
        ("abstention_rate", summary["abstention_rate"]),
        ("correct_abstention_rate", summary["correct_abstention_rate"]),
        ("hallucination_rate", summary["hallucination_rate"]),
        ("judge_score", summary["judge_score"]),
        ("answered_incorrect_rate", summary["answered_incorrect_rate"]),
    ]
    for section in ("automatic", "retrieval"):
        rows.extend(summary[section].items())
    if detailed:
        for key, values in summary["latency_ms"].items():
            rows.append((f"{key}_mean", values["mean"]))
            rows.append((f"{key}_p95", values["p95"]))
        rows.extend(
            [
                ("context_tokens_mean", summary["context_tokens_mean"]),
                ("prompt_tokens_mean", summary["prompt_tokens_mean"]),
                ("answer_tokens_mean", summary["answer_tokens_mean"]),
                ("index_memory_bytes", summary["index_memory_bytes"]),
            ]
        )
    for key, value in rows:
        lines.append(f"| {key} | {_format_metric(value)} |")
    lines.append("")


def write_report(
    predictions: Sequence[dict[str, Any]],
    out_dir: str | Path,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write JSON and Markdown reports plus a judge review CSV when present."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        grouped[prediction["system"]].append(prediction)
    summary = {
        system: aggregate_predictions(group) for system, group in grouped.items()
    }
    report = {
        "metadata": metadata or {},
        "summary": summary,
    }
    with (out_dir / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")

    lines = ["# Evaluation report", ""]
    if metadata:
        lines.append("## Run metadata")
        lines.append("")
        for key, value in metadata.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    for system, system_summary in summary.items():
        _append_markdown_summary(lines, system, system_summary, detailed=True)
        lines.append(f"### {system} by question type")
        lines.append("")
        lines.append(
            "| Question type | Count | EM | F1 | Judge | Abstention | Recall@5 | MRR |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for question_type, group in system_summary["by_question_type"].items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        question_type,
                        str(group["count"]),
                        _format_metric(group["automatic"].get("exact_match")),
                        _format_metric(group["automatic"].get("token_f1")),
                        _format_metric(group["judge_score"]),
                        _format_metric(group["abstention_rate"]),
                        _format_metric(group["retrieval"].get("recall@5")),
                        _format_metric(group["retrieval"].get("mrr")),
                    ]
                )
                + " |"
            )
        lines.append("")
    with (out_dir / "report.md").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")

    if any(
        prediction.get("judge") or prediction.get("refusal")
        for prediction in predictions
    ):
        with (out_dir / "judge_review.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "system",
                    "id",
                    "question",
                    "reference_answer",
                    "candidate_answer",
                    "exact_match",
                    "token_f1",
                    "judge_score",
                    "judge_reason",
                    "refused",
                    "refusal_reason",
                ]
            )
            for prediction in predictions:
                judge = prediction.get("judge") or {}
                refusal = prediction.get("refusal") or {}
                writer.writerow(
                    [
                        prediction["system"],
                        prediction["id"],
                        prediction["question"],
                        prediction["reference_answer"],
                        prediction["answer"],
                        prediction["automatic"].get("exact_match"),
                        prediction["automatic"].get("token_f1"),
                        judge.get("score"),
                        judge.get("reason"),
                        refusal.get("refused"),
                        refusal.get("reason"),
                    ]
                )
    return summary


def load_records(path: str | Path, split: str | None = None) -> list[dict[str, Any]]:
    """Load JSONL records, optionally filtering by their split field."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if split is None or record.get("split") == split:
                records.append(record)
    return records


def validate_probe_records(
    records: Sequence[dict[str, Any]],
    benchmark_records: Sequence[dict[str, Any]] = (),
    unit_ids: set[str] | None = None,
) -> list[str]:
    """Validate auxiliary unanswerable and multi-hop probe records."""
    errors: list[str] = []
    ids = [str(record.get("id", "")) for record in records]
    questions = [
        normalize_answer(str(record.get("question", ""))) for record in records
    ]
    if len(set(ids)) != len(ids):
        errors.append("duplicate probe ids")
    if len(set(questions)) != len(questions):
        errors.append("duplicate probe questions")
    benchmark_ids = {str(record.get("id", "")) for record in benchmark_records}
    benchmark_questions = {
        normalize_answer(str(record.get("question", "")))
        for record in benchmark_records
    }
    for record in records:
        probe_id = str(record.get("id", "<missing>"))
        if probe_id in benchmark_ids:
            errors.append(f"{probe_id}: id overlaps the frozen benchmark")
        if normalize_answer(str(record.get("question", ""))) in benchmark_questions:
            errors.append(f"{probe_id}: question overlaps the frozen benchmark")
        if not str(record.get("question", "")).strip():
            errors.append(f"{probe_id}: empty question")
        supporting = record.get("supporting_unit_ids", [])
        unanswerable = (
            record.get("answer_type") == "abstain"
            or record.get("question_type") == "unanswerable"
        )
        if unanswerable:
            if supporting:
                errors.append(f"{probe_id}: unanswerable probe has supporting units")
        elif record.get("question_type") == "multi_hop":
            if len(supporting) < 2:
                errors.append(
                    f"{probe_id}: multi-hop probe needs at least two supports"
                )
        else:
            errors.append(f"{probe_id}: probe must be unanswerable or multi_hop")
        if unit_ids is not None:
            for unit in supporting:
                if unit not in unit_ids:
                    errors.append(f"{probe_id}: unknown supporting unit {unit}")
    return errors


def run_evaluation(
    records: Sequence[dict[str, Any]],
    answerers: dict[str, Answerer],
    timer: EvaluationTimer,
    out_dir: str | Path,
    *,
    judge_chat: ChatModel | None = None,
    resume: bool = False,
    warmup: bool = False,
    limit: int | None = None,
    metadata: dict[str, Any] | None = None,
    index_memory: dict[str, int] | None = None,
    abstain_text: str = DEFAULT_ABSTAIN_TEXT,
) -> list[dict[str, Any]]:
    """Run answerers over records, persist predictions, and write reports."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_records = list(records[:limit] if limit is not None else records)
    predictions_path = out_dir / "predictions.jsonl"
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    if resume and predictions_path.exists():
        with predictions_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                prediction = json.loads(line)
                key = (prediction["system"], str(prediction["id"]))
                if key not in existing:
                    order.append(key)
                existing[key] = prediction
    stale_keys: list[tuple[str, str]] = []
    if judge_chat is not None:
        stale_keys = [
            key
            for key, prediction in existing.items()
            if (prediction.get("judge") or {}).get("error")
            or (prediction.get("refusal") or {}).get("error")
        ]
        for key in stale_keys:
            del existing[key]
    index_memory = index_memory or {}
    with predictions_path.open(
        "w" if stale_keys or not resume else "a", encoding="utf-8"
    ) as handle:
        if stale_keys:
            for key in order:
                if key in existing:
                    handle.write(json.dumps(existing[key], ensure_ascii=False) + "\n")
            handle.flush()
        for system, answerer in answerers.items():
            if warmup:
                answerer(_WARMUP_QUESTION)
                timer.reset()
            total_records = len(selected_records)
            for position, record in enumerate(selected_records, start=1):
                key = (system, str(record.get("id")))
                if key in existing:
                    continue
                label = f"[{system}] {position}/{total_records} {key[1]}"
                print(f"{label} ...", file=sys.stderr, flush=True)
                timer.reset()
                start = time.perf_counter()
                result = answerer(str(record["question"]))
                total_seconds = time.perf_counter() - start
                prediction = evaluate_result(
                    record,
                    result,
                    system,
                    timings=timer.snapshot(total_seconds),
                    judge_chat=judge_chat,
                    abstain_text=abstain_text,
                    index_memory_bytes=index_memory.get(system),
                )
                handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                handle.flush()
                usage = prediction["timings"].get("provider_usage") or {}
                eval_count = usage.get("eval_count")
                eval_duration = usage.get("eval_duration")
                rate = (
                    f", {eval_count / (eval_duration / 1e9):.1f} tok/s"
                    if eval_count and eval_duration
                    else ""
                )
                print(
                    f"{label} done ({total_seconds:.1f}s{rate})",
                    file=sys.stderr,
                    flush=True,
                )
                if key not in order:
                    order.append(key)
                existing[key] = prediction
    predictions = [existing[key] for key in order]
    write_report(predictions, out_dir, metadata=metadata)
    return predictions


def _directory_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline QA evaluation runner")
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK_PATH))
    parser.add_argument("--split", choices=["dev", "test", "probe"], default="dev")
    parser.add_argument("--probe-file", action="append", default=[])
    parser.add_argument("--systems", default="traditional,walk")
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--no-warmup", dest="warmup", action="store_false", default=True
    )
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument(
        "--traditional-index-dir",
        default=str(DEFAULT_TRADITIONAL_INDEX_DIR),
    )
    parser.add_argument("--walk-index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--walks", default=str(DEFAULT_WALKS_PATH))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--top-k-nodes", type=int, default=5)
    parser.add_argument("--top-k-walks-per-node", type=int, default=5)
    parser.add_argument("--max-context-tokens", type=int, default=4096)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--chat-model", default=None)
    parser.add_argument("--ollama-url", default=None)
    parser.add_argument("--embed-url", default=None)
    parser.add_argument("--abstain-text", default=DEFAULT_ABSTAIN_TEXT)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-predict", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    config.load_env()
    args = _parse_args()
    benchmark_path = Path(args.benchmark)
    if args.split == "probe":
        if not args.probe_file:
            raise SystemExit("--split probe requires at least one --probe-file")
        records = []
        for probe_file in args.probe_file:
            records.extend(load_records(probe_file))
        benchmark_records = (
            load_records(benchmark_path) if benchmark_path.exists() else []
        )
        unit_ids = None
        if any(record.get("question_type") == "multi_hop" for record in records):
            units, _ = load_units()
            unit_ids = {unit.id for unit in units}
        errors = validate_probe_records(records, benchmark_records, unit_ids)
        if errors:
            for error in errors:
                print(f"ERROR: {error}", file=sys.stderr)
            raise SystemExit(1)
    else:
        records = load_records(benchmark_path, split=args.split)
    if not records:
        raise SystemExit("No evaluation records found")

    systems = [system.strip() for system in args.systems.split(",") if system.strip()]
    unknown = [system for system in systems if system not in SYSTEMS]
    if unknown:
        raise SystemExit(f"Unknown systems: {', '.join(unknown)}")

    embed_model = args.embed_model or config.ollama_embed_model()
    chat_model = args.chat_model or config.ollama_chat_model()
    ollama_url = args.ollama_url or config.ollama_url()
    embed_url = args.embed_url or config.ollama_embed_url()
    timer = EvaluationTimer.from_clients(
        OllamaEmbedder(model=embed_model, base_url=embed_url),
        OllamaChat(model=chat_model, base_url=ollama_url),
    )
    answerers: dict[str, Answerer] = {}
    index_memory: dict[str, int] = {}

    if "traditional" in systems:
        traditional_index_dir = Path(args.traditional_index_dir)
        chunk_index = load_chunk_index(traditional_index_dir)
        index_memory["traditional"] = _directory_size(traditional_index_dir)

        def answer_traditional(question: str) -> dict[str, Any]:
            return traditional_answer_question(
                question,
                traditional_index_dir,
                timer.embedder,
                timer.chat,
                top_k=args.top_k,
                max_context_tokens=args.max_context_tokens,
                abstain_text=args.abstain_text,
                index=chunk_index,
                temperature=args.temperature,
                seed=args.seed,
                num_predict=args.num_predict,
            )

        answerers["traditional"] = answer_traditional

    if "walk" in systems:
        walk_index_dir = Path(args.walk_index_dir)
        walk_index = load_index(walk_index_dir)
        walk_lookup = {walk.walk_id: walk for walk in load_walks(args.walks)}
        index_memory["walk"] = _directory_size(walk_index_dir)

        def answer_walk(question: str) -> dict[str, Any]:
            return walk_answer_question(
                question,
                walk_index_dir,
                timer.embedder,
                timer.chat,
                top_k_nodes=args.top_k_nodes,
                top_k_walks_per_node=args.top_k_walks_per_node,
                max_context_tokens=args.max_context_tokens,
                abstain_text=args.abstain_text,
                cache=None,
                index=walk_index,
                walk_lookup=walk_lookup,
                index_mode="verbalized",
                walk_type="bfs",
                temperature=args.temperature,
                seed=args.seed,
                num_predict=args.num_predict,
            )

        answerers["walk"] = answer_walk

    judge_chat = None
    if args.judge:
        api_key = config.deepseek_api_key()
        if not api_key:
            raise SystemExit("DeepSeek judge requires DEEPSEEK_API_KEY")
        judge_chat = DeepSeekChat(
            model=args.judge_model or config.deepseek_chat_model(),
            api_key=api_key,
            base_url=args.judge_base_url or config.deepseek_base_url(),
        )

    out_dir = Path(args.out) if args.out else DEFAULT_OUTPUT_ROOT / args.split
    metadata = {
        "split": args.split,
        "systems": systems,
        "embed_model": embed_model,
        "chat_model": chat_model,
        "walk_type": "bfs",
        "index_mode": "verbalized",
        "top_k": args.top_k,
        "top_k_nodes": args.top_k_nodes,
        "top_k_walks_per_node": args.top_k_walks_per_node,
        "max_context_tokens": args.max_context_tokens,
        "temperature": args.temperature,
        "seed": args.seed,
        "num_predict": args.num_predict,
        "judge_model": getattr(judge_chat, "model", None),
        "cache": "disabled",
    }
    predictions = run_evaluation(
        records,
        answerers,
        timer,
        out_dir,
        judge_chat=judge_chat,
        resume=args.resume,
        warmup=args.warmup,
        limit=args.limit,
        metadata=metadata,
        index_memory=index_memory,
        abstain_text=args.abstain_text,
    )
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "predictions": len(predictions),
                "systems": systems,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
