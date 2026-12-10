"""The failure taxonomy: every wrong answer is traced back to one of these."""

from __future__ import annotations

from dataclasses import dataclass

STAGES = ("Ingestion", "Chunking", "Retrieval", "Ranking", "Generation", "Unknown")


@dataclass(frozen=True)
class Cause:
    code: str
    title: str
    stage: str
    summary: str
    fixes: tuple[str, ...]


MISSING_FROM_CORPUS = Cause(
    code="missing_from_corpus",
    title="Evidence missing from corpus",
    stage="Ingestion",
    summary="The fact needed to answer is not in any indexed chunk.",
    fixes=(
        "Confirm the source document was actually ingested.",
        "Inspect parser output: tables, scanned pages and PDF columns are common losses.",
        "Teach the model to say 'not covered' instead of guessing.",
    ),
)

CHUNK_BOUNDARY = Cause(
    code="chunk_boundary",
    title="Evidence split across chunks",
    stage="Chunking",
    summary="The fact exists, but a chunk boundary cuts it in half, so no single chunk holds it.",
    fixes=(
        "Add 10-20% overlap between consecutive chunks.",
        "Split on structure (headings, list items, table rows) instead of fixed sizes.",
        "Expand retrieved chunks with their neighbours (window or parent-document retrieval).",
    ),
)

RETRIEVAL_MISS_LEXICAL = Cause(
    code="retrieval_miss_lexical",
    title="Retriever missed an exact-match chunk",
    stage="Retrieval",
    summary="Keyword search ranks the evidence near the top, but your retriever did not return it.",
    fixes=(
        "Add BM25 and fuse it with vector search (hybrid retrieval).",
        "Check how your embedding model handles IDs, codes, names and numbers.",
        "Retrieve a larger top-k and rerank it down.",
    ),
)

RETRIEVAL_MISS_SEMANTIC = Cause(
    code="retrieval_miss_semantic",
    title="Vocabulary mismatch",
    stage="Retrieval",
    summary="The evidence exists, but the question and the document use different words.",
    fixes=(
        "Rewrite or expand queries before retrieval (multi-query, HyDE).",
        "Enrich chunks with titles, headings and short summaries.",
        "Evaluate a stronger or domain-tuned embedding model.",
    ),
)

RETRIEVAL_MISS = Cause(
    code="retrieval_miss",
    title="Evidence not retrieved",
    stage="Retrieval",
    summary="The evidence is not in the retrieved context.",
    fixes=(
        "Run again with --corpus to tell coverage, chunking and retrieval problems apart.",
        "Increase top-k and add a reranker.",
        "Try hybrid (BM25 + vector) retrieval.",
    ),
)

BURIED_EVIDENCE = Cause(
    code="buried_evidence",
    title="Evidence buried in context",
    stage="Ranking",
    summary="The evidence was retrieved, but ranked low among many chunks, and the model missed it.",
    fixes=(
        "Add a cross-encoder reranker.",
        "Send fewer, better chunks to the model.",
        "Order context so the strongest chunks sit at the start or end (lost in the middle).",
    ),
)

FALSE_REFUSAL = Cause(
    code="false_refusal",
    title="Refused despite evidence",
    stage="Generation",
    summary="The evidence was in context, but the model said it could not answer.",
    fixes=(
        "Soften over-strict 'answer only from context' instructions.",
        "Check the evidence survives prompt truncation.",
        "Label chunks with their source titles so relevance is obvious.",
    ),
)

HALLUCINATION = Cause(
    code="hallucination",
    title="Unsupported answer",
    stage="Generation",
    summary="The answer states things the retrieved context does not support.",
    fixes=(
        "Require citations to chunk ids and reject answers without them.",
        "Lower the temperature for factual questions.",
        "Add a grounding check before the answer is returned.",
    ),
)

GENERATION_ERROR = Cause(
    code="generation_error",
    title="Misread evidence",
    stage="Generation",
    summary="The right evidence was retrieved and ranked well, but the answer is still wrong.",
    fixes=(
        "Review the prompt template and how context is formatted.",
        "Try a stronger model for multi-step or comparison questions.",
        "Add few-shot examples for this question type.",
    ),
)

INCONCLUSIVE = Cause(
    code="inconclusive",
    title="Not enough to diagnose",
    stage="Unknown",
    summary="The answer is wrong, but the expected answer is too short to locate its evidence.",
    fixes=("Add an 'evidence' field: a short quote from the source that proves the answer.",),
)

ALL_CAUSES: tuple[Cause, ...] = (
    MISSING_FROM_CORPUS,
    CHUNK_BOUNDARY,
    RETRIEVAL_MISS_LEXICAL,
    RETRIEVAL_MISS_SEMANTIC,
    RETRIEVAL_MISS,
    BURIED_EVIDENCE,
    FALSE_REFUSAL,
    HALLUCINATION,
    GENERATION_ERROR,
    INCONCLUSIVE,
)

BY_CODE = {c.code: c for c in ALL_CAUSES}
