"""Command-line interface: ``ragtriage run``, ``ragtriage demo``, ``ragtriage causes``."""

from __future__ import annotations

import argparse
import contextlib
import sys
from importlib import resources
from pathlib import Path

from rich.console import Console

from . import __version__
from .causes import ALL_CAUSES
from .corpus import Corpus
from .diagnose import Config, Report, triage
from .io import InputError, load_cases, load_chunks
from .judge import LLMJudge
from .render import STAGE_COLORS, render_html, render_json, render_markdown, render_terminal


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragtriage",
        description="Find out why your RAG pipeline answered wrong: ingestion, chunking, retrieval, ranking or generation.",
    )
    parser.add_argument("--version", action="version", version=f"ragtriage {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    run = sub.add_parser("run", help="diagnose a file of traces")
    run.add_argument("traces", type=Path, help="JSONL or JSON file of question / answer / retrieved / expected_answer")
    _add_common(run)

    demo = sub.add_parser("demo", help="run on a built-in example with one failure of every kind")
    _add_common(demo, corpus=False)

    sub.add_parser("causes", help="list every root cause and its fixes")

    serve = sub.add_parser("serve", help='start the HTTP API (needs: pip install "ragtriage[server]")')
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    sub.add_parser("mcp", help='run the MCP server over stdio (needs: pip install "ragtriage[mcp]")')
    return parser


def _add_common(p: argparse.ArgumentParser, corpus: bool = True) -> None:
    if corpus:
        p.add_argument(
            "-c",
            "--corpus",
            type=Path,
            help="JSONL of every indexed chunk; unlocks ingestion, chunking and retrieval diagnosis",
        )
    p.add_argument("-f", "--format", choices=("terminal", "markdown", "json", "html"), default="terminal")
    p.add_argument("-o", "--output", type=Path, help="write the report to a file instead of stdout")
    p.add_argument("--show", choices=("failed", "all", "none"), default="failed", help="which cases to list")
    p.add_argument("--save-json", type=Path, metavar="PATH", help="also write the JSON report here")
    p.add_argument("--save-markdown", type=Path, metavar="PATH", help="also write the Markdown report here")
    p.add_argument("--save-html", type=Path, metavar="PATH", help="also write the HTML report here")
    p.add_argument(
        "--fail-under", type=float, metavar="ACC", help="exit with status 1 when accuracy is below ACC (0-1), for CI"
    )
    p.add_argument(
        "--judge",
        metavar="MODEL",
        help="grade answers with an LLM via any OpenAI-compatible API (e.g. gpt-4.1-mini, llama3.1)",
    )
    p.add_argument(
        "--judge-base-url", metavar="URL", help="API base URL for the judge (default: $RAGTRIAGE_BASE_URL or OpenAI)"
    )
    p.add_argument(
        "--evidence-threshold",
        type=float,
        default=Config.evidence_threshold,
        metavar="X",
        help="share of evidence words a chunk must hold (default: %(default)s)",
    )
    p.add_argument(
        "--buried-rank",
        type=int,
        default=Config.buried_rank,
        metavar="N",
        help="rank at which retrieved evidence counts as buried (default: %(default)s)",
    )


def _demo_paths() -> tuple[Path, Path]:
    base = resources.files("ragtriage") / "demo"
    return Path(str(base / "traces.jsonl")), Path(str(base / "corpus.jsonl"))


def _emit(report: Report, args: argparse.Namespace) -> None:
    if args.format == "json":
        text = render_json(report)
    elif args.format == "html":
        text = render_html(report, show="all" if args.show == "failed" else args.show)
    elif args.format == "markdown":
        text = render_markdown(report, show=args.show)
    else:
        if args.output:
            with args.output.open("w", encoding="utf-8") as f:
                render_terminal(report, Console(file=f, width=120, force_terminal=False), show=args.show)
            return
        render_terminal(report, Console(), show=args.show)
        return
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _run(args: argparse.Namespace, traces: Path, corpus_path: Path | None) -> int:
    err = Console(stderr=True)
    cases = load_cases(traces)
    corpus = Corpus(load_chunks(corpus_path)) if corpus_path else None
    judge = LLMJudge(args.judge, base_url=args.judge_base_url) if args.judge else None
    config = Config(evidence_threshold=args.evidence_threshold, buried_rank=args.buried_rank)

    if judge and args.format == "terminal" and not args.output:
        with err.status(f"Judging {len(cases)} answers with {args.judge}…"):
            report = triage(cases, corpus, judge, config)
    else:
        report = triage(cases, corpus, judge, config)

    _emit(report, args)
    if args.output:
        err.print(f"[green]✓[/] Report written to {args.output}")
    extra = (
        (args.save_json, lambda: render_json(report)),
        (args.save_markdown, lambda: render_markdown(report, show=args.show)),
        (args.save_html, lambda: render_html(report)),
    )
    for path, make in extra:
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(make(), encoding="utf-8")
            err.print(f"[green]✓[/] Saved {path}")
    if args.fail_under is not None and report.accuracy < args.fail_under:
        err.print(f"[red]✗[/] Accuracy {report.accuracy:.0%} is below --fail-under {args.fail_under:.0%}")
        return 1
    return 0


def _causes() -> int:
    console = Console()
    for cause in ALL_CAUSES:
        color = STAGE_COLORS.get(cause.stage, "white")
        console.print(f"[bold]{cause.title}[/]  [{color}]{cause.stage}[/]  [dim]{cause.code}[/]")
        console.print(f"  {cause.summary}")
        for fix in cause.fixes:
            console.print(f"  [{color}]→[/] {fix}")
        console.print()
    return 0


def _serve(host: str, port: int) -> int:
    try:
        import uvicorn

        from .server import app
    except ImportError:
        Console(stderr=True).print('[red]error:[/] the HTTP API needs extra packages: pip install "ragtriage[server]"')
        return 2
    uvicorn.run(app, host=host, port=port)
    return 0


def _mcp() -> int:
    try:
        from .mcp_server import main as run_mcp
    except ImportError:
        Console(stderr=True).print('[red]error:[/] the MCP server needs extra packages: pip install "ragtriage[mcp]"')
        return 2
    run_mcp()
    return 0


def _utf8_streams() -> None:
    """Windows consoles and pipes default to legacy code pages; reports use Unicode."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            with contextlib.suppress(ValueError, OSError):
                stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _utf8_streams()
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args, args.traces, args.corpus)
        if args.command == "demo":
            traces, corpus = _demo_paths()
            return _run(args, traces, corpus)
        if args.command == "causes":
            return _causes()
        if args.command == "serve":
            return _serve(args.host, args.port)
        if args.command == "mcp":
            return _mcp()
    except InputError as exc:
        Console(stderr=True).print(f"[red]error:[/] {exc}")
        return 2
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
