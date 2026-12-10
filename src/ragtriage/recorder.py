"""Capture traces from a running pipeline, ready for ``ragtriage run``."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .io import to_chunk


class TraceRecorder:
    """Append one JSON line per answered question.

    >>> rec = TraceRecorder("traces.jsonl")
    >>> rec.record(question=q, answer=answer, retrieved=docs, expected_answer=gold)

    ``retrieved`` accepts strings, dicts, LangChain Documents or LlamaIndex nodes.
    """

    def __init__(self, path: str | Path, append: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not append:
            self.path.write_text("", encoding="utf-8")
        self._count = 0

    def record(
        self,
        question: str,
        answer: str,
        retrieved: Iterable[Any],
        expected_answer: str | None = None,
        evidence: str | None = None,
        id: str | None = None,
        **extra: Any,
    ) -> None:
        self._count += 1
        chunks = [{k: v for k, v in asdict(to_chunk(c)).items() if v is not None} for c in retrieved]
        row = {
            "id": id,
            "question": question,
            "answer": answer,
            "expected_answer": expected_answer,
            "evidence": evidence,
            "retrieved": chunks,
            **extra,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in row.items() if v is not None}, ensure_ascii=False) + "\n")


def export_corpus(chunks: Iterable[Any], path: str | Path) -> int:
    """Write every chunk of your index to JSONL, for ``ragtriage run --corpus``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for item in chunks:
            chunk = {k: v for k, v in asdict(to_chunk(item)).items() if v is not None and k != "score"}
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            n += 1
    return n
