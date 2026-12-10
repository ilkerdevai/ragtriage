"""MCP server, so Claude, Cursor and other MCP clients can triage RAG failures.

Install with ``pip install "ragtriage[mcp]"`` and register ``ragtriage mcp``
as a stdio server in your client.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # pragma: no cover - mcp 1.x
    try:
        from mcp.server.fastmcp import FastMCP as _Server  # type: ignore[no-redef,attr-defined,unused-ignore]
    except ImportError as exc:
        raise ImportError('The MCP server needs extra packages: pip install "ragtriage[mcp]"') from exc

try:
    from mcp.types import ToolAnnotations

    READ_ONLY: Any = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
except ImportError:  # pragma: no cover
    READ_ONLY = None

from .causes import ALL_CAUSES
from .corpus import Corpus
from .diagnose import Config, Report, triage
from .io import InputError, load_cases, load_chunks
from .render import render_json, render_markdown

TRACE_FORMAT = """\
ragtriage reads one record per answered question (JSONL, or a JSON list):

  {"id": "q1",                                   # optional
   "question": "How long is the free trial?",    # also: query, user_input
   "answer": "The trial lasts 30 days.",         # also: response, output
   "expected_answer": "14 days",                 # also: ground_truth, reference
   "evidence": "starts with a 14-day free trial",# optional quote proving the answer; sharpens diagnosis
   "retrieved": ["chunk text", {"id": "billing-1", "text": "...", "score": 0.82}]}
                                                 # also: contexts, retrieved_contexts

Instead of expected_answer you may give "correct": true/false.

The optional corpus is every chunk in the index, in reading order:

  {"id": "billing-1", "doc_id": "billing.md", "position": 1, "text": "..."}

With a corpus, ragtriage can tell missing documents, chunk-boundary splits and
retrieval misses apart. Without one, those all show up as "Evidence not retrieved".
"""

INSTRUCTIONS = (
    "ragtriage diagnoses why a retrieval-augmented generation (RAG) pipeline answered questions wrongly. "
    "Each wrong answer is traced to one stage: ingestion, chunking, retrieval, ranking or generation, "
    "with concrete fixes. Use triage_file for traces saved on disk, triage_cases for traces you build "
    "in the conversation, and trace_format to learn the input format."
)

server = _Server(name="ragtriage", instructions=INSTRUCTIONS)


def _output(report: Report, fmt: str, show: str) -> str:
    return render_json(report) if fmt == "json" else render_markdown(report, show=show)


@server.tool(annotations=READ_ONLY)
def triage_file(
    traces_path: str,
    corpus_path: str | None = None,
    format: Literal["markdown", "json"] = "markdown",
    show: Literal["failed", "all", "none"] = "failed",
) -> str:
    """Diagnose a JSONL/JSON file of RAG traces and return a report with root causes and fixes.

    Args:
        traces_path: Absolute path to the traces file (question, answer, retrieved, expected_answer).
        corpus_path: Optional absolute path to a JSONL file of every indexed chunk. Strongly recommended:
            it separates missing documents, chunk-boundary splits and retrieval misses.
        format: "markdown" for a readable report, "json" for every signal per case.
        show: Which cases to list in the markdown report.
    """
    try:
        cases = load_cases(Path(traces_path).expanduser())
        corpus = Corpus(load_chunks(Path(corpus_path).expanduser())) if corpus_path else None
    except InputError as exc:
        return f"Error: {exc}\n\n{TRACE_FORMAT}"
    return _output(triage(cases, corpus, config=Config()), format, show)


@server.tool(annotations=READ_ONLY)
def triage_cases(
    cases: list[dict[str, Any]],
    corpus: list[Any] | None = None,
    format: Literal["markdown", "json"] = "markdown",
    show: Literal["failed", "all", "none"] = "failed",
) -> str:
    """Diagnose RAG traces passed inline and return a report with root causes and fixes.

    Args:
        cases: Records with question, answer, retrieved (list of chunk texts or {id, text}) and
            expected_answer (or a boolean "correct"). Call trace_format for the full schema.
        corpus: Optional list of every indexed chunk, as strings or {id, doc_id, position, text}.
        format: "markdown" for a readable report, "json" for every signal per case.
        show: Which cases to list in the markdown report.
    """
    try:
        report = triage(cases, Corpus(corpus) if corpus else None, config=Config())
    except InputError as exc:
        return f"Error: {exc}\n\n{TRACE_FORMAT}"
    return _output(report, format, show)


@server.tool(annotations=READ_ONLY)
def trace_format() -> str:
    """Explain the input format ragtriage expects for traces and the optional corpus."""
    return TRACE_FORMAT


@server.tool(annotations=READ_ONLY)
def list_root_causes() -> str:
    """List every root cause ragtriage can report, with its pipeline stage and recommended fixes."""
    lines = []
    for c in ALL_CAUSES:
        lines.append(f"## {c.title} ({c.stage}, `{c.code}`)\n{c.summary}")
        lines.extend(f"- {fix}" for fix in c.fixes)
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()
