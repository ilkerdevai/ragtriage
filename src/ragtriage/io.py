"""Loading traces and corpora from files, and coercing framework objects.

Field names follow the common conventions, so RAGAS datasets, LangChain
documents and LlamaIndex nodes work without conversion.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .models import Case, Chunk

QUESTION_KEYS = ("question", "query", "user_input", "input")
ANSWER_KEYS = ("answer", "response", "output", "generated_answer", "prediction")
EXPECTED_KEYS = ("expected_answer", "ground_truth", "reference", "expected_output", "expected", "gold_answer")
CONTEXT_KEYS = ("retrieved", "retrieved_contexts", "contexts", "context", "documents", "sources")
TEXT_KEYS = ("text", "page_content", "content", "chunk", "body")


class InputError(ValueError):
    """Raised when a trace or corpus file cannot be understood."""


def _first(record: Mapping[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return None


def to_chunk(item: Any) -> Chunk:
    """Turn a string, dict, LangChain Document or LlamaIndex node into a Chunk."""
    if isinstance(item, Chunk):
        return item
    if isinstance(item, str):
        return Chunk(text=item)
    if isinstance(item, Mapping):
        meta = item.get("metadata") or {}
        text = _first(item, TEXT_KEYS)
        if text is None:
            raise InputError(f"chunk has no text field (tried {', '.join(TEXT_KEYS)}): {dict(item)!r:.120}")
        return Chunk(
            text=str(text),
            id=_str(_first(item, ("id", "chunk_id")) or meta.get("id") or meta.get("chunk_id")),
            doc_id=_str(_first(item, ("doc_id", "document_id", "source")) or meta.get("doc_id") or meta.get("source")),
            position=_int(_first(item, ("position", "chunk_index", "index")) or meta.get("chunk_index")),
            score=_float(item.get("score")),
        )
    node = getattr(item, "node", None)
    if node is not None and hasattr(node, "get_content"):  # LlamaIndex NodeWithScore
        meta = getattr(node, "metadata", {}) or {}
        return Chunk(
            text=node.get_content(),
            id=_str(getattr(node, "node_id", None)),
            doc_id=_str(getattr(node, "ref_doc_id", None) or meta.get("file_name")),
            score=_float(getattr(item, "score", None)),
        )
    if hasattr(item, "page_content"):  # LangChain Document
        meta = getattr(item, "metadata", {}) or {}
        return Chunk(
            text=item.page_content,
            id=_str(getattr(item, "id", None) or meta.get("id")),
            doc_id=_str(meta.get("source") or meta.get("doc_id")),
            position=_int(meta.get("chunk_index")),
            score=_float(meta.get("score")),
        )
    if hasattr(item, "text"):
        return Chunk(text=str(item.text))
    raise InputError(f"cannot read a chunk from {type(item).__name__}")


def to_case(record: Mapping[str, Any], index: int = 0) -> Case:
    question = _first(record, QUESTION_KEYS)
    answer = _first(record, ANSWER_KEYS)
    if question is None:
        raise InputError(f"case {index + 1}: missing question (tried {', '.join(QUESTION_KEYS)})")
    if answer is None:
        raise InputError(f"case {index + 1}: missing answer (tried {', '.join(ANSWER_KEYS)})")
    expected = _first(record, EXPECTED_KEYS)
    if expected is None and record.get("ground_truths"):
        expected = record["ground_truths"][0]
    correct = record.get("correct")
    if expected is None and correct is None:
        raise InputError(
            f"case {index + 1}: needs an expected answer (tried {', '.join(EXPECTED_KEYS)}) or a 'correct' label"
        )
    contexts = _first(record, CONTEXT_KEYS) or []
    if isinstance(contexts, (str, Mapping)):
        contexts = [contexts]
    return Case(
        id=_str(record.get("id")) or f"q{index + 1:02d}",
        question=str(question),
        answer=str(answer),
        expected_answer=None if expected is None else str(expected),
        evidence=_str(record.get("evidence")),
        correct=None if correct is None else bool(correct),
        retrieved=[to_chunk(c) for c in contexts],
    )


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read a .jsonl file, or a .json file holding a list (or {"cases"|"chunks"|"data": [...]})."""
    path = Path(path)
    if not path.exists():
        raise InputError(f"file not found: {path}")
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl" or (path.suffix != ".json" and raw.lstrip()[:1] == "{" and "\n{" in raw):
        records = []
        for n, line in enumerate(raw.splitlines(), 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise InputError(f"{path}:{n}: invalid JSON ({exc.msg})") from None
        return records
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InputError(f"{path}: invalid JSON ({exc.msg})") from None
    if isinstance(data, Mapping):
        data = _first(data, ("cases", "chunks", "data", "samples", "examples"))
    if not isinstance(data, list):
        raise InputError(f"{path}: expected a list of records")
    return data


def load_cases(path: str | Path) -> list[Case]:
    return [to_case(r, i) for i, r in enumerate(read_records(path))]


def load_chunks(path: str | Path) -> list[Chunk]:
    return [to_chunk(r) for r in read_records(path)]


def _str(value: Any) -> str | None:
    return None if value is None else str(value)


def _int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None
