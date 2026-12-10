"""Core data types."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .causes import Cause

Verdict = Literal["pass", "fail"]
Confidence = Literal["high", "medium", "low"]


@dataclass
class Chunk:
    """A piece of text as your retriever sees it."""

    text: str
    id: str | None = None
    doc_id: str | None = None
    position: int | None = None
    score: float | None = None


@dataclass
class Case:
    """One question your RAG pipeline answered."""

    question: str
    answer: str
    retrieved: list[Chunk] = field(default_factory=list)
    expected_answer: str | None = None
    evidence: str | None = None
    correct: bool | None = None
    id: str | None = None


@dataclass
class Signals:
    """The measurements a diagnosis is based on."""

    correct: bool
    correctness_source: str
    evidence_informative: bool
    evidence_rank: int | None = None
    retrieved_count: int = 0
    grounding: float | None = None
    unsupported_numbers: list[str] = field(default_factory=list)
    refusal: bool = False
    in_corpus: bool | None = None
    corpus_chunk: str | None = None
    split_across: list[str] | None = None
    lexical_rank: int | None = None


@dataclass
class Diagnosis:
    case: Case
    verdict: Verdict
    cause: Cause | None
    confidence: Confidence
    explanation: str
    signals: Signals
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case.id,
            "question": self.case.question,
            "answer": self.case.answer,
            "expected_answer": self.case.expected_answer,
            "verdict": self.verdict,
            "cause": self.cause.code if self.cause else None,
            "stage": self.cause.stage if self.cause else None,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "notes": self.notes,
            "signals": asdict(self.signals),
        }
