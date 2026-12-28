"""Tests for offline evaluation metrics, judge, runner, and reports."""

from __future__ import annotations

import json
from typing import Any

import pytest

from kgrag.evaluation import (
    EvaluationTimer,
    aggregate_predictions,
    automatic_metrics,
    boolean_match,
    evaluate_result,
    exact_match,
    judge_answer,
    judge_refusal,
    normalize_answer,
    numeric_match,
    ranked_units_from_result,
    retrieval_metrics,
    run_evaluation,
    token_f1,
    validate_probe_records,
    write_report,
)
from kgrag.providers import ChatModel, FakeEmbedder
from kgrag.walk_retrieve import DEFAULT_ABSTAIN_TEXT


class SequenceChat(ChatModel):
    def __init__(self, responses: list[str]):
        self.responses = responses
        self.calls: list[list[dict[str, str]]] = []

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
        self.calls.append(messages)
        index = min(len(self.calls) - 1, len(self.responses) - 1)
        return self.responses[index]


def _record(
    record_id: str = "q1",
    *,
    question: str = "Sinh viên được học tối đa mấy năm?",
    answer: str = "8,0 năm.",
    answer_type: str = "number",
    question_type: str = "numeric",
    supporting: list[str] | None = None,
    numeric_value: float | None = 8.0,
) -> dict[str, Any]:
    return {
        "id": record_id,
        "question": question,
        "answer": answer,
        "answer_type": answer_type,
        "question_type": question_type,
        "supporting_unit_ids": supporting if supporting is not None else ["u1"],
        "numeric_value": numeric_value,
        "split": "dev",
    }


def _traditional_result(
    answer: str = "8 năm",
    *,
    chunk_ids: list[str] | None = None,
    abstained: bool = False,
) -> dict[str, Any]:
    return {
        "answer": answer,
        "abstained": abstained,
        "chunk_ids": chunk_ids if chunk_ids is not None else ["u1"],
        "context_tokens": 12,
        "context_chars": 60,
    }


def test_normalize_answer_and_exact_match():
    assert normalize_answer("  8,0   NĂM. ") == "8,0 năm"
    assert exact_match("8,0 NĂM.", "8,0 năm") is True
    assert exact_match("8 năm", "8,0 năm") is False


def test_token_f1_uses_normalized_multiset_tokens():
    assert token_f1(
        "Sinh viên phải học lại.", "Sinh viên được học lại"
    ) == pytest.approx(0.8)
    assert token_f1("", "") == 1.0
    assert token_f1("answer", "") == 0.0


def test_numeric_and_boolean_metrics():
    assert numeric_match("Khoảng 8,0 năm.", 8) is True
    assert numeric_match("8 năm", 8.0) is True
    assert numeric_match("9 năm", 8) is False
    assert numeric_match("không có số", 8) is False
    assert boolean_match("Đúng.", "Đúng vì quy định.") is True
    assert boolean_match("Sai.", "Đúng vì quy định.") is False


def test_automatic_metrics_by_answer_type():
    number_metrics = automatic_metrics(_record(), "8 năm")
    assert number_metrics["numeric_accuracy"] == 1.0
    assert number_metrics["exact_match"] == 0.0
    boolean_record = _record(
        answer="Đúng.",
        answer_type="boolean",
        question_type="true_false",
        numeric_value=None,
    )
    boolean_metrics = automatic_metrics(boolean_record, "Đúng vì quy định.")
    assert boolean_metrics["boolean_accuracy"] == 1.0


def test_retrieval_metrics_mrr_and_full_support():
    metrics = retrieval_metrics(["a", "b", "c"], ["b", "c"])
    assert metrics["recall@1"] == 0.0
    assert metrics["recall@3"] == 1.0
    assert metrics["full_support_recall@1"] == 0.0
    assert metrics["full_support_recall@3"] == 1.0
    assert metrics["mrr"] == 0.5
    assert metrics["full_support_recall"] == 1.0
    assert retrieval_metrics(["a"], ["b"])["mrr"] == 0.0
    assert retrieval_metrics(["a"], []) == {}


def test_retrieval_metrics_counts_contained_units():
    support = "regulation:dieu-4:khoan-1"
    descendant = retrieval_metrics(
        ["regulation:dieu-4:khoan-1:diem-e"], [support]
    )
    assert descendant["recall@1"] == 1.0
    assert descendant["mrr"] == 1.0
    ancestor = retrieval_metrics(["regulation:dieu-4"], [support])
    assert ancestor["recall@1"] == 1.0
    sibling = retrieval_metrics(
        ["regulation:dieu-4:khoan-1:diem-e"],
        ["regulation:dieu-4:khoan-1:diem-c"],
    )
    assert sibling["recall@1"] == 0.0
    boundary = retrieval_metrics(["regulation:dieu-4:khoan-10"], [support])
    assert boundary["recall@1"] == 0.0
    ranked = retrieval_metrics(
        ["other", "regulation:dieu-4:khoan-1:diem-e"], [support]
    )
    assert ranked["recall@1"] == 0.0
    assert ranked["recall@3"] == 1.0
    assert ranked["mrr"] == 0.5
    partial = retrieval_metrics(["a:1:x"], ["a:1", "a:2"])
    assert partial["recall@3"] == 1.0
    assert partial["full_support_recall@3"] == 0.0
    assert partial["full_support_recall"] == 0.0


def test_ranked_units_from_system_results():
    walk_result = {
        "node_ids": ["a"],
        "trace": {
            "walks": [
                {"nodes": ["a", "b"]},
                {"nodes": ["b", "c"]},
            ]
        },
    }
    assert ranked_units_from_result(walk_result, "walk") == ["a", "b", "c"]
    traditional_result = {"chunk_ids": ["u2", "u1", "u2"]}
    assert ranked_units_from_result(traditional_result, "traditional") == ["u2", "u1"]
    assert ranked_units_from_result({"node_ids": ["n1"]}, "walk") == ["n1"]


def test_judge_answer_parses_fenced_json():
    chat = SequenceChat(['```json\n{"score": 1, "reason": "đủ ý"}\n```'])
    result = judge_answer("Câu hỏi?", "Đáp án.", "Candidate answer.", chat)
    assert result["score"] == 1
    assert result["reason"] == "đủ ý"
    assert len(chat.calls) == 1
    assert "Đáp án." in chat.calls[0][1]["content"]


def test_judge_answer_retries_then_reports_invalid_response():
    chat = SequenceChat(["không phải json", '{"score": 2}'])
    result = judge_answer("Câu hỏi?", "Đáp án.", "Candidate answer.", chat)
    assert result["score"] is None
    assert result["error"] == "invalid_judge_response"
    assert len(chat.calls) == 2


def test_judge_refusal():
    chat = SequenceChat(['{"refused": true, "reason": "không có thông tin"}'])
    result = judge_refusal("Câu hỏi?", DEFAULT_ABSTAIN_TEXT, chat)
    assert result["refused"] is True


def test_evaluate_result_handles_answerable_and_unanswerable_records():
    answerable = evaluate_result(
        _record(),
        _traditional_result(),
        "traditional",
        judge_chat=SequenceChat(['{"score": 1, "reason": "đúng"}']),
        index_memory_bytes=123,
    )
    assert answerable["automatic"]["numeric_accuracy"] == 1.0
    assert answerable["retrieval"]["recall@1"] == 1.0
    assert answerable["judge"]["score"] == 1
    assert answerable["index_memory_bytes"] == 123

    unanswerable_record = _record(
        record_id="neg1",
        answer="",
        answer_type="abstain",
        question_type="unanswerable",
        supporting=[],
        numeric_value=None,
    )
    unanswerable = evaluate_result(
        unanswerable_record,
        _traditional_result(
            DEFAULT_ABSTAIN_TEXT,
            chunk_ids=[],
            abstained=True,
        ),
        "traditional",
        judge_chat=SequenceChat(['{"refused": true, "reason": "từ chối"}']),
    )
    assert unanswerable["automatic"] == {}
    assert unanswerable["retrieval"] == {}
    assert unanswerable["judge"] is None
    assert unanswerable["refusal"]["refused"] is True


def test_aggregate_predictions_includes_abstention_outcomes():
    answerable = evaluate_result(_record(), _traditional_result(), "traditional")
    negative_record = _record(
        record_id="neg1",
        answer="",
        answer_type="abstain",
        question_type="unanswerable",
        supporting=[],
        numeric_value=None,
    )
    negative = evaluate_result(
        negative_record,
        _traditional_result(
            DEFAULT_ABSTAIN_TEXT,
            chunk_ids=[],
            abstained=True,
        ),
        "traditional",
    )
    summary = aggregate_predictions([answerable, negative])
    assert summary["count"] == 2
    assert summary["correct_abstention_rate"] == 1.0
    assert summary["hallucination_rate"] == 0.0
    assert summary["by_question_type"]["numeric"]["count"] == 1
    assert summary["by_question_type"]["unanswerable"]["count"] == 1


def test_write_report_creates_json_markdown_and_judge_review(tmp_path):
    prediction = evaluate_result(
        _record(),
        _traditional_result(),
        "traditional",
        judge_chat=SequenceChat(['{"score": 1, "reason": "đúng"}']),
        timings={"total_ms": 10.0, "retrieval_ms": 4.0, "generation_ms": 6.0},
    )
    summary = write_report([prediction], tmp_path, metadata={"split": "dev"})
    assert summary["traditional"]["count"] == 1
    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "judge_review.csv").exists()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["metadata"]["split"] == "dev"
    assert report["summary"]["traditional"]["automatic"]["token_f1"] >= 0.0


def test_run_evaluation_persists_predictions_and_resumes(tmp_path):
    timer = EvaluationTimer.from_clients(FakeEmbedder(dim=4), SequenceChat(["8 năm"]))
    calls = {"count": 0}

    def answerer(question: str) -> dict[str, Any]:
        calls["count"] += 1
        timer.embedder.embed([question])
        answer = timer.chat.chat([{"role": "user", "content": question}])
        return _traditional_result(answer)

    records = [_record("q1"), _record("q2")]
    predictions = run_evaluation(
        records,
        {"traditional": answerer},
        timer,
        tmp_path,
        metadata={"split": "dev"},
        index_memory={"traditional": 42},
    )
    assert len(predictions) == 2
    assert calls["count"] == 2
    assert predictions[0]["timings"]["prompt_tokens"] > 0
    assert predictions[0]["timings"]["answer_tokens"] > 0
    lines = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    resumed = run_evaluation(
        records,
        {"traditional": answerer},
        timer,
        tmp_path,
        resume=True,
    )
    assert len(resumed) == 2
    assert calls["count"] == 2
    lines = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


def test_run_evaluation_resume_rejudges_failed_judges(tmp_path):
    timer = EvaluationTimer.from_clients(FakeEmbedder(dim=4), SequenceChat(["8 năm"]))
    calls = {"count": 0}

    def answerer(question: str) -> dict[str, Any]:
        calls["count"] += 1
        answer = timer.chat.chat([{"role": "user", "content": question}])
        return _traditional_result(answer)

    records = [_record("q1")]
    first = run_evaluation(
        records,
        {"traditional": answerer},
        timer,
        tmp_path,
        judge_chat=SequenceChat(["not json"]),
    )
    assert first[0]["judge"]["error"] == "invalid_judge_response"
    resumed = run_evaluation(
        records,
        {"traditional": answerer},
        timer,
        tmp_path,
        judge_chat=SequenceChat(['{"score": 1, "reason": "đúng"}']),
        resume=True,
    )
    assert resumed[0]["judge"]["score"] == 1
    assert calls["count"] == 2
    lines = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_validate_probe_records():
    benchmark = [_record("qc-1")]
    valid = [
        _record(
            "neg1",
            question="Câu hỏi không có trong quy chế?",
            answer="",
            answer_type="abstain",
            question_type="unanswerable",
            supporting=[],
            numeric_value=None,
        ),
        _record(
            "mh1",
            question="Câu hỏi nhiều bước?",
            question_type="multi_hop",
            supporting=["u1", "u2"],
        ),
    ]
    assert validate_probe_records(valid, benchmark, {"u1", "u2"}) == []

    invalid = [
        _record(
            "qc-1",
            question="Câu hỏi trùng id?",
            answer="",
            answer_type="abstain",
            question_type="unanswerable",
            supporting=["u1"],
            numeric_value=None,
        ),
        _record(
            "mh2",
            question="Câu hỏi thiếu nguồn?",
            question_type="multi_hop",
            supporting=["missing"],
        ),
    ]
    errors = validate_probe_records(invalid, benchmark, {"u1"})
    assert any("overlaps" in error for error in errors)
    assert any("unanswerable probe has supporting units" in error for error in errors)
    assert any("at least two supports" in error for error in errors)
    assert any("unknown supporting unit" in error for error in errors)
