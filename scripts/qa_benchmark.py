"""Assign splits, export views, and validate the Quy chế QA benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BENCHMARK = Path("data/qa/benchmark.jsonl")
DEV_PATH = Path("data/qa/questions_dev.jsonl")
TEST_PATH = Path("data/qa/questions_test.jsonl")
CSV_PATH = Path("data/qa/benchmark.csv")

REQUIRED_FIELDS = (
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
)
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
CSV_FIELDS: list[str] = list(REQUIRED_FIELDS)


def load_records(path: Path = BENCHMARK) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def _normalize_question(text: str) -> str:
    return " ".join(text.lower().split())


def assign_split(
    records: list[dict[str, Any]], seed: int = 42, dev_total: int = 30
) -> None:
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["question_type"]].append(record)
    for items in groups.values():
        rng.shuffle(items)

    total = len(records)
    raw = {kind: len(items) * dev_total / total for kind, items in groups.items()}
    quotas = {kind: int(value) for kind, value in raw.items()}
    for kind, items in groups.items():
        if len(items) >= 2 and quotas[kind] == 0:
            quotas[kind] = 1

    while sum(quotas.values()) > dev_total:
        reduced = False
        for kind in sorted(groups, key=lambda k: (-quotas[k], k)):
            if quotas[kind] > 1 and sum(quotas.values()) > dev_total:
                quotas[kind] -= 1
                reduced = True
        if not reduced:
            break

    remaining = dev_total - sum(quotas.values())
    order = sorted(
        (kind for kind in groups if quotas[kind] == int(raw[kind])),
        key=lambda kind: (-(raw[kind] - int(raw[kind])), kind),
    )
    while remaining > 0 and order:
        progressed = False
        for kind in order:
            if remaining == 0:
                break
            if quotas[kind] < len(groups[kind]):
                quotas[kind] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    dev_ids: set[str] = set()
    for kind, items in groups.items():
        for record in items[: quotas[kind]]:
            dev_ids.add(record["id"])
    for record in records:
        record["split"] = "dev" if record["id"] in dev_ids else "test"


def export(records: list[dict[str, Any]]) -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["supporting_unit_ids"] = "|".join(record["supporting_unit_ids"])
            writer.writerow(row)

    write_jsonl([r for r in records if r["split"] == "dev"], DEV_PATH)
    write_jsonl([r for r in records if r["split"] == "test"], TEST_PATH)


def _source_unit_ids() -> set[str] | None:
    try:
        from kgrag.ingest import load_source, parse_regulation
    except Exception:
        return None
    try:
        text, path, source_format, source_hash = load_source(None)
    except Exception:
        return None
    result = parse_regulation(
        text,
        document_id="quyche-2026",
        source_file=path.as_posix(),
        source_format=source_format,
        source_hash=source_hash,
    )
    return {unit.id for unit in result.units}


def validate(
    records: list[dict[str, Any]], unit_ids: set[str] | None
) -> tuple[list[str], Counter]:
    errors: list[str] = []
    if len(records) != 100:
        errors.append(f"expected 100 records, got {len(records)}")

    ids = [record.get("id") for record in records]
    if len(set(ids)) != len(ids):
        errors.append("duplicate ids found")

    questions = [_normalize_question(record.get("question", "")) for record in records]
    if len(set(questions)) != len(questions):
        errors.append("duplicate normalized questions found")

    for record in records:
        qid = record.get("id", "<missing>")
        for field in REQUIRED_FIELDS:
            if field not in record:
                errors.append(f"{qid}: missing field {field}")
        if not str(record.get("question", "")).strip():
            errors.append(f"{qid}: empty question")
        if not str(record.get("answer", "")).strip():
            errors.append(f"{qid}: empty answer")
        if record.get("answer_type") not in ANSWER_TYPES:
            errors.append(f"{qid}: invalid answer_type {record.get('answer_type')!r}")
        if record.get("question_type") not in QUESTION_TYPES:
            errors.append(f"{qid}: invalid question_type {record.get('question_type')!r}")
        if record.get("split") not in {"dev", "test"}:
            errors.append(f"{qid}: invalid split {record.get('split')!r}")
        if record.get("document") != "quyche-2026":
            errors.append(f"{qid}: unexpected document {record.get('document')!r}")
        if not str(record.get("source", "")).strip():
            errors.append(f"{qid}: empty source")

        units = record.get("supporting_unit_ids")
        if not isinstance(units, list) or not units:
            errors.append(f"{qid}: supporting_unit_ids must be a non-empty list")
        elif not all(isinstance(unit, str) and unit for unit in units):
            errors.append(f"{qid}: supporting_unit_ids must contain non-empty strings")
        elif unit_ids is not None:
            for unit in units:
                if unit not in unit_ids:
                    errors.append(f"{qid}: unknown supporting unit id {unit!r}")

        if record.get("answer_type") == "number":
            value = record.get("numeric_value")
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                errors.append(f"{qid}: number answer needs numeric_value")
        if record.get("answer_type") == "boolean":
            answer = str(record.get("answer", "")).strip().lower()
            if not answer.startswith(("đúng", "sai")):
                errors.append(f"{qid}: boolean answer must start with Đúng or Sai")

    counts = Counter(record.get("split") for record in records)
    if counts.get("dev") != 30:
        errors.append(f"expected 30 dev records, got {counts.get('dev', 0)}")
    if counts.get("test") != 70:
        errors.append(f"expected 70 test records, got {counts.get('test', 0)}")

    return errors, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Quy chế QA benchmark tool")
    parser.add_argument("--assign-split", action="store_true", help="Assign dev/test splits")
    parser.add_argument("--export", action="store_true", help="Write CSV and split view files")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev", type=int, default=30)
    args = parser.parse_args()

    records = load_records()
    if args.assign_split:
        assign_split(records, seed=args.seed, dev_total=args.dev)
        write_jsonl(records, BENCHMARK)
    if args.export:
        export(records)

    unit_ids = _source_unit_ids()
    errors, counts = validate(records, unit_ids)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)

    unit_status = "checked" if unit_ids is not None else "skipped (source unavailable)"
    print(
        f"OK: {len(records)} records "
        f"(dev={counts['dev']}, test={counts['test']}); unit ids {unit_status}"
    )


if __name__ == "__main__":
    main()
