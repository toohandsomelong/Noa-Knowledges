"""Tests for the frozen Quy chế QA benchmark."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from kgrag.ingest import load_source_text, parse_regulation

QA_DIR = Path("data/qa")
BENCHMARK = QA_DIR / "benchmark.jsonl"
CSV_PATH = QA_DIR / "benchmark.csv"
DEV_PATH = QA_DIR / "questions_dev.jsonl"
TEST_PATH = QA_DIR / "questions_test.jsonl"

REQUIRED_FIELDS = {
    "id",
    "question",
    "answer",
    "answer_type",
    "question_type",
    "document",
    "supporting_unit_ids",
    "split",
    "source",
    "notes",
    "numeric_value",
}
ANSWER_TYPES = {"text", "number", "boolean"}
QUESTION_TYPES = {
    "factual",
    "definition",
    "numeric",
    "condition",
    "procedure",
    "true_false",
    "multi_hop",
}


def _load(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


@pytest.fixture(scope="module")
def records() -> list[dict]:
    return _load(BENCHMARK)


@pytest.fixture(scope="module")
def unit_ids() -> set[str]:
    try:
        text = load_source_text()
    except FileNotFoundError:
        pytest.skip("regulation source unavailable")
    return {unit.id for unit in parse_regulation(text).units}


def test_benchmark_has_100_unique_records(records):
    assert len(records) == 100
    ids = [record["id"] for record in records]
    assert len(ids) == len(set(ids))
    questions = [_normalize(record["question"]) for record in records]
    assert len(questions) == len(set(questions))


def test_required_fields_and_enums(records):
    for record in records:
        assert REQUIRED_FIELDS <= record.keys()
        assert record["question"].strip()
        assert record["answer"].strip()
        assert record["answer_type"] in ANSWER_TYPES
        assert record["question_type"] in QUESTION_TYPES
        assert record["document"] == "quyche-2026"
        assert record["split"] in {"dev", "test"}
        assert record["source"].strip()


def test_split_counts(records):
    splits = [record["split"] for record in records]
    assert splits.count("dev") == 30
    assert splits.count("test") == 70


def test_supporting_units_resolve(records, unit_ids):
    for record in records:
        units = record["supporting_unit_ids"]
        assert isinstance(units, list) and units
        for unit in units:
            assert unit in unit_ids


def test_number_answers_have_numeric_value(records):
    for record in records:
        if record["answer_type"] == "number":
            value = record["numeric_value"]
            assert isinstance(value, (int, float))
            assert not isinstance(value, bool)


def test_boolean_answers_are_dung_or_sai(records):
    for record in records:
        if record["answer_type"] == "boolean":
            assert record["answer"].strip().lower().startswith(("đúng", "sai"))


def test_csv_export_matches(records):
    with CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 100
    assert [row["id"] for row in rows] == [record["id"] for record in records]
    assert [row["split"] for row in rows] == [record["split"] for record in records]


def test_split_views_match(records):
    dev = _load(DEV_PATH)
    test = _load(TEST_PATH)
    assert [record["id"] for record in dev] == [
        record["id"] for record in records if record["split"] == "dev"
    ]
    assert [record["id"] for record in test] == [
        record["id"] for record in records if record["split"] == "test"
    ]
    assert len(dev) == 30
    assert len(test) == 70
