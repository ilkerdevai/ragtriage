"""HTTP API. Install with ``pip install "ragtriage[server]"`` and run ``ragtriage serve``.

Interactive docs are served at ``/docs``.
"""

from __future__ import annotations

import os
from typing import Any, Literal

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, PlainTextResponse
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError('The HTTP API needs extra packages: pip install "ragtriage[server]"') from exc

from . import __version__
from .causes import ALL_CAUSES
from .corpus import Corpus
from .diagnose import Config, triage
from .io import InputError
from .judge import LLMJudge
from .render import render_html, render_markdown


class ConfigIn(BaseModel):
    evidence_threshold: float = Field(Config.evidence_threshold, ge=0, le=1)
    answer_threshold: float = Field(Config.answer_threshold, ge=0, le=1)
    grounding_threshold: float = Field(Config.grounding_threshold, ge=0, le=1)
    buried_rank: int = Field(Config.buried_rank, ge=1)
    buried_min_context: int = Field(Config.buried_min_context, ge=1)
    lexical_top: int = Field(Config.lexical_top, ge=1)


class JudgeIn(BaseModel):
    model: str = Field(description="Model name on the server's configured OpenAI-compatible endpoint.")


class TriageRequest(BaseModel):
    cases: list[dict[str, Any]] = Field(
        min_length=1,
        description="Traces with question, answer, retrieved and expected_answer (RAGAS field names work too).",
        json_schema_extra={
            "examples": [
                [
                    {
                        "id": "q1",
                        "question": "How long is the free trial?",
                        "answer": "The trial lasts 30 days.",
                        "expected_answer": "14 days",
                        "retrieved": ["Every new workspace starts with a 14-day free trial."],
                    }
                ]
            ]
        },
    )
    corpus: list[Any] | None = Field(
        None, description="Every indexed chunk, as strings or {id, doc_id, position, text}."
    )
    config: ConfigIn = Field(default_factory=lambda: ConfigIn())
    judge: JudgeIn | None = Field(None, description="Grade answers with an LLM instead of token overlap.")


def create_app(max_cases: int | None = None) -> FastAPI:
    limit = max_cases or int(os.environ.get("RAGTRIAGE_MAX_CASES", "5000"))
    app = FastAPI(
        title="ragtriage",
        version=__version__,
        description="Find out why your RAG pipeline answered wrong: ingestion, chunking, retrieval, ranking or generation.",
    )

    def run(req: TriageRequest):
        if len(req.cases) > limit:
            raise HTTPException(413, f"at most {limit} cases per request")
        judge = LLMJudge(req.judge.model) if req.judge else None
        try:
            corpus = Corpus(req.corpus) if req.corpus else None
            return triage(req.cases, corpus, judge, Config(**req.config.model_dump()))
        except InputError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/health", tags=["meta"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/causes", tags=["meta"])
    def causes() -> list[dict[str, Any]]:
        return [
            {"code": c.code, "title": c.title, "stage": c.stage, "summary": c.summary, "fixes": list(c.fixes)}
            for c in ALL_CAUSES
        ]

    @app.post("/v1/triage", tags=["triage"])
    def triage_json(req: TriageRequest) -> dict[str, Any]:
        """Diagnose every case and return the full report as JSON."""
        return run(req).to_dict()

    @app.post("/v1/triage/markdown", tags=["triage"], response_class=PlainTextResponse)
    def triage_markdown(req: TriageRequest, show: Literal["failed", "all", "none"] = "failed") -> str:
        """The same report as Markdown, ready for a PR comment."""
        return render_markdown(run(req), show=show)

    @app.post("/v1/triage/html", tags=["triage"], response_class=HTMLResponse)
    def triage_html(req: TriageRequest, show: Literal["failed", "all", "none"] = "all") -> str:
        """The same report as a self-contained HTML page."""
        return render_html(run(req), show=show)

    return app


app = create_app()
