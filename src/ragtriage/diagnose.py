"""Turning one question-answer trace into a root cause."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import causes as C
from .causes import STAGES, Cause
from .corpus import Corpus
from .io import to_case, to_chunk
from .judge import Judge, JudgeError
from .models import Case, Chunk, Diagnosis, Signals
from .text import (
    STOPWORDS,
    coverage,
    is_informative,
    is_number,
    is_refusal,
    numbers,
    polarity,
    tokens,
    unsupported_numbers,
)


@dataclass
class Config:
    """Thresholds. The defaults suit short, factual expected answers."""

    evidence_threshold: float = 0.8
    """Share of the evidence's words a chunk must contain to count as holding it."""
    answer_threshold: float = 0.8
    """Share of the expected answer's words the answer must contain to count as correct."""
    grounding_threshold: float = 0.5
    """Below this share of answer words found in context, an answer counts as unsupported."""
    buried_rank: int = 4
    """Evidence at this rank or deeper (1-based) counts as buried..."""
    buried_min_context: int = 5
    """...when at least this many chunks were sent to the model."""
    lexical_top: int = 5
    """BM25 rank at or above which a missed chunk counts as an exact-match miss."""


def is_correct(case: Case, cfg: Config) -> bool:
    """Token-overlap correctness, used when no label or judge is available."""
    expected = case.expected_answer or ""
    answer = case.answer
    if is_refusal(answer) and not is_refusal(expected):
        return False
    want = polarity(expected)
    if want:
        got = polarity(answer)
        if got and got != want:
            return False
        if not is_informative(expected):
            return got == want
    if numbers(expected):
        # Numbers carry the answer: all must match, with their units ("14 days" is not "14 weeks").
        if not numbers(expected) <= numbers(answer) or not _units_match(expected, answer):
            return False
        return coverage(expected, answer) >= min(cfg.answer_threshold, 0.5)
    return coverage(expected, answer) >= cfg.answer_threshold


def _units_match(expected: str, answer: str) -> bool:
    want = tokens(expected)
    have = set(tokens(answer))
    for i, tok in enumerate(want[:-1]):
        unit = want[i + 1]
        if is_number(tok) and not is_number(unit) and unit not in STOPWORDS and unit not in have:
            return False
    return True


def locate_in_context(needle: str, retrieved: Sequence[Chunk], threshold: float) -> int | None:
    """1-based rank of the first retrieved chunk holding ``needle``."""
    partial = []
    for rank, chunk in enumerate(retrieved, 1):
        cov = coverage(needle, chunk.text)
        if cov >= threshold:
            return rank
        partial.append(cov)
    # Evidence spread over two retrieved chunks still reaches the model.
    for i in range(len(retrieved)):
        for j in range(i + 1, len(retrieved)):
            joined = retrieved[i].text + " " + retrieved[j].text
            if partial[i] >= 0.3 and partial[j] >= 0.3 and coverage(needle, joined) >= threshold:
                return j + 1
    return None


def diagnose_case(
    case: Case,
    corpus: Corpus | None = None,
    judge: Judge | None = None,
    config: Config | None = None,
) -> Diagnosis:
    cfg = config or Config()
    context = "\n\n".join(c.text for c in case.retrieved)
    notes: list[str] = []

    verdict = None
    if judge is not None and case.correct is None:
        try:
            verdict = judge.judge(case.question, case.answer, case.expected_answer, context)
        except JudgeError as exc:
            notes.append(f"LLM judge unavailable, used heuristics instead ({exc}).")

    if case.correct is not None:
        correct, source = case.correct, "label"
    elif verdict is not None and verdict.correct is not None:
        correct, source = verdict.correct, "llm"
    else:
        correct, source = is_correct(case, cfg), "heuristic"

    needle = case.evidence or case.expected_answer or ""
    informative = is_informative(needle)
    explicit_evidence = bool(case.evidence)

    refusal = is_refusal(case.answer)
    grounding = coverage(case.answer, context) if case.answer.strip() and not refusal else None
    unsupported = unsupported_numbers(case.answer, context) if not refusal else []
    ungrounded = bool(unsupported) or (grounding is not None and grounding < cfg.grounding_threshold)
    if verdict is not None and verdict.grounded is not None:
        ungrounded = not verdict.grounded

    signals = Signals(
        correct=correct,
        correctness_source=source,
        evidence_informative=informative,
        retrieved_count=len(case.retrieved),
        grounding=None if grounding is None else round(grounding, 2),
        unsupported_numbers=unsupported,
        refusal=refusal,
    )
    rank = locate_in_context(needle, case.retrieved, cfg.evidence_threshold) if informative else None
    signals.evidence_rank = rank

    def done(cause: Cause | None, confidence: str, explanation: str) -> Diagnosis:
        return Diagnosis(
            case=case,
            verdict="pass" if cause is None else "fail",
            cause=cause,
            confidence=confidence,  # type: ignore[arg-type]
            explanation=explanation,
            signals=signals,
            notes=notes,
        )

    evidence_conf = "high" if explicit_evidence else "medium"

    if correct:
        if informative and rank is None and case.retrieved:
            notes.append("Correct, but the evidence was not retrieved: the model likely answered from memory.")
        return done(None, "high", "Answer matches the expected answer.")

    # --- The evidence reached the model: the problem is downstream. ---
    if rank is not None:
        n = len(case.retrieved)
        where = f"rank {rank} of {n}"
        if refusal:
            return done(
                C.FALSE_REFUSAL,
                evidence_conf,
                f"The evidence was retrieved ({where}), yet the model said it could not answer.",
            )
        if rank >= cfg.buried_rank and n >= cfg.buried_min_context:
            return done(
                C.BURIED_EVIDENCE,
                "medium",
                f"The evidence was retrieved at {where}, below {rank - 1} other chunks, and the model missed it.",
            )
        if ungrounded:
            detail = (
                f"it states {', '.join(unsupported)}, which appears nowhere in the context"
                if unsupported
                else "most of its claims are not in the context"
            )
            return done(
                C.HALLUCINATION,
                "high" if unsupported else "medium",
                f"The evidence was retrieved ({where}), but the answer is unsupported: {detail}.",
            )
        return done(
            C.GENERATION_ERROR,
            evidence_conf,
            f"The evidence was retrieved ({where}) and the answer draws on the context, but gets the fact wrong.",
        )

    # --- Wrong, and we cannot tell where the evidence is. ---
    if not informative:
        if ungrounded and unsupported:
            return done(
                C.HALLUCINATION,
                "medium",
                f"The answer states {', '.join(unsupported)}, which appears nowhere in the context.",
            )
        return done(
            C.INCONCLUSIVE,
            "low",
            "The expected answer is too short to search for. Add an 'evidence' quote to diagnose this case.",
        )

    # --- The evidence never reached the model: the problem is upstream. ---
    if not refusal:
        notes.append("The model answered without supporting evidence instead of declining.")

    if corpus is None:
        return done(
            C.RETRIEVAL_MISS, evidence_conf, f"None of the {len(case.retrieved)} retrieved chunks contain the evidence."
        )

    found = corpus.locate(needle, cfg.evidence_threshold)
    if found is not None:
        chunk_id = str(corpus.chunks[found.index].id)
        lexical = corpus.lexical_rank(case.question, found.index)
        signals.in_corpus = True
        signals.corpus_chunk = chunk_id
        signals.lexical_rank = lexical
        if lexical <= max(cfg.lexical_top, len(case.retrieved)):
            return done(
                C.RETRIEVAL_MISS_LEXICAL,
                evidence_conf,
                f"The evidence is in chunk '{chunk_id}' and keyword search ranks it #{lexical} "
                f"for this question, but your retriever did not return it.",
            )
        return done(
            C.RETRIEVAL_MISS_SEMANTIC,
            evidence_conf,
            f"The evidence is in chunk '{chunk_id}', but even keyword search ranks it only #{lexical}: "
            f"the question and the document use different words.",
        )

    split = corpus.find_split(needle, cfg.evidence_threshold)
    if split is not None:
        ids = corpus.ids(split)
        signals.in_corpus = True
        signals.split_across = ids
        return done(
            C.CHUNK_BOUNDARY,
            evidence_conf,
            f"The evidence starts in chunk '{ids[0]}' and ends in '{ids[1]}'; neither holds it alone.",
        )

    signals.in_corpus = False
    return done(
        C.MISSING_FROM_CORPUS, evidence_conf, f"None of the {len(corpus)} chunks in the corpus contain the evidence."
    )


@dataclass
class FixItem:
    cause: Cause
    case_ids: list[str]

    @property
    def count(self) -> int:
        return len(self.case_ids)


@dataclass
class Report:
    diagnoses: list[Diagnosis]
    corpus_size: int | None = None
    judge: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.diagnoses)

    @property
    def passed(self) -> int:
        return sum(d.passed for d in self.diagnoses)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def accuracy(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def failures(self) -> list[Diagnosis]:
        return [d for d in self.diagnoses if not d.passed]

    def by_stage(self) -> dict[str, int]:
        counts = Counter(d.cause.stage for d in self.failures if d.cause)
        return {s: counts[s] for s in STAGES if counts[s]}

    def by_cause(self) -> dict[str, int]:
        return dict(Counter(d.cause.code for d in self.failures if d.cause).most_common())

    def fix_plan(self) -> list[FixItem]:
        """Causes ordered by impact; ties go upstream first, since upstream fixes cascade."""
        groups: dict[str, FixItem] = {}
        for d in self.failures:
            assert d.cause is not None
            item = groups.setdefault(d.cause.code, FixItem(d.cause, []))
            item.case_ids.append(str(d.case.id))
        return sorted(groups.values(), key=lambda i: (-i.count, STAGES.index(i.cause.stage)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": {
                "total": self.total,
                "passed": self.passed,
                "failed": self.failed,
                "accuracy": round(self.accuracy, 4),
                "by_stage": self.by_stage(),
                "by_cause": self.by_cause(),
                "corpus_size": self.corpus_size,
                "judge": self.judge,
            },
            "fix_plan": [
                {
                    "cause": i.cause.code,
                    "title": i.cause.title,
                    "stage": i.cause.stage,
                    "count": i.count,
                    "cases": i.case_ids,
                    "fixes": list(i.cause.fixes),
                }
                for i in self.fix_plan()
            ],
            "cases": [d.to_dict() for d in self.diagnoses],
        }


def triage(
    cases: Iterable[Case | dict[str, Any]],
    corpus: Corpus | Iterable[Any] | None = None,
    judge: Judge | None = None,
    config: Config | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Report:
    """Diagnose every case and return a :class:`Report`.

    ``cases`` may be :class:`Case` objects or plain dicts (RAGAS-style field
    names work). ``corpus`` may be a :class:`Corpus` or any iterable of chunks.
    """
    items = [c if isinstance(c, Case) else to_case(c, i) for i, c in enumerate(cases)]
    for i, case in enumerate(items):
        case.id = case.id or f"q{i + 1:02d}"
        case.retrieved = [to_chunk(c) for c in case.retrieved]
    if corpus is not None and not isinstance(corpus, Corpus):
        corpus = Corpus(corpus)
    diagnoses = []
    for i, case in enumerate(items):
        diagnoses.append(diagnose_case(case, corpus, judge, config))
        if on_progress:
            on_progress(i + 1, len(items))
    return Report(
        diagnoses=diagnoses,
        corpus_size=len(corpus) if corpus is not None else None,
        judge=getattr(judge, "model", None) if judge else None,
    )
