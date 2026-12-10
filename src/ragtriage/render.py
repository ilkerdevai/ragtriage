"""Report output: terminal, Markdown and JSON."""

from __future__ import annotations

import json

from rich import box
from rich.console import Console, Group
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .diagnose import Report
from .models import Diagnosis

STAGE_COLORS = {
    "Ingestion": "magenta",
    "Chunking": "bright_magenta",
    "Retrieval": "dark_orange",
    "Ranking": "yellow",
    "Generation": "red",
    "Unknown": "grey50",
}
BAR_WIDTH = 28


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _shorten(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


def render_case(d: Diagnosis, console: Console) -> None:
    """Print one diagnosed case: question, verdict, explanation and notes."""
    if d.cause:
        color = STAGE_COLORS.get(d.cause.stage, "white")
        tag = Text.assemble(("✗ ", "red"), (d.cause.title, f"bold {color}"))
    else:
        tag = Text.assemble(("✓ ", "green"), ("pass", "green"))
    console.print(Padding(Text.assemble((f"{d.case.id}  ", "dim"), (d.case.question, "bold")), (0, 0, 0, 2)))
    console.print(Padding(tag, (0, 0, 0, 2 + len(str(d.case.id)) + 2)))
    if d.cause:
        indent = 2 + len(str(d.case.id)) + 4
        console.print(Padding(Text(d.explanation), (0, 0, 0, indent)))
        for note in d.notes:
            console.print(Padding(Text(note, style="dim italic"), (0, 0, 0, indent)))
    console.print()


def render_terminal(report: Report, console: Console | None = None, show: str = "failed", max_fixes: int = 2) -> None:
    console = console or Console()
    accuracy_style = "green" if report.accuracy >= 0.8 else "yellow" if report.accuracy >= 0.5 else "red"

    head = Text.assemble(
        (f"{report.total}", "bold"),
        " cases   ",
        (f"{report.passed}", "bold green"),
        " passed   ",
        (f"{report.failed}", "bold red"),
        " failed   ",
        "accuracy ",
        (_pct(report.accuracy), f"bold {accuracy_style}"),
    )
    sub = []
    if report.corpus_size is not None:
        sub.append(f"corpus: {report.corpus_size} chunks")
    sub.append(f"judge: {report.judge}" if report.judge else "judge: heuristic")
    console.print(
        Panel(
            Group(head, Text("   ".join(sub), style="dim")),
            title="[bold]ragtriage[/]",
            title_align="left",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )

    if not report.failed:
        console.print(Padding("[bold green]Every answer is correct.[/] Nothing to triage.", (1, 2)))
        return

    # Where answers break, by pipeline stage.
    console.print(Padding("[bold]Where answers break[/]", (1, 0, 0, 1)))
    stages = report.by_stage()
    peak = max(stages.values())
    bars = Table.grid(padding=(0, 2))
    bars.add_column(width=11)
    bars.add_column()
    bars.add_column(justify="right")
    for stage, count in stages.items():
        width = max(1, round(BAR_WIDTH * count / peak))
        color = STAGE_COLORS.get(stage, "white")
        bars.add_row(
            Text(stage, style=color),
            Text("█" * width, style=color),
            Text(f"{count}  {_pct(count / report.failed)}", style="bold"),
        )
    console.print(Padding(bars, (0, 0, 0, 3)))

    # What to fix first.
    console.print(Padding("[bold]Fix first[/]", (1, 0, 0, 1)))
    for n, item in enumerate(report.fix_plan(), 1):
        color = STAGE_COLORS.get(item.cause.stage, "white")
        plural = "case" if item.count == 1 else "cases"
        line = Text.assemble(
            (f" {n}. ", "bold"),
            (item.cause.title, "bold"),
            "  ",
            (item.cause.stage, color),
            (f" · {item.count} {plural} ", "dim"),
            (f"({', '.join(item.case_ids[:6])}{', …' if item.count > 6 else ''})", "dim"),
        )
        console.print(Padding(line, (0, 0, 0, 2)))
        for fix in item.cause.fixes[:max_fixes]:
            console.print(Padding(Text.assemble(("→ ", color), fix), (0, 0, 0, 7)))

    if show == "none":
        return
    rows = report.diagnoses if show == "all" else report.failures
    console.print(Padding("[bold]Cases[/]", (1, 0, 0, 1)))
    for d in rows:
        render_case(d, console)


def render_markdown(report: Report, show: str = "failed") -> str:
    out = ["# RAG triage report", ""]
    out.append(
        f"**{report.total} cases · {report.passed} passed · {report.failed} failed · accuracy {_pct(report.accuracy)}**"
    )
    meta = []
    if report.corpus_size is not None:
        meta.append(f"corpus: {report.corpus_size} chunks")
    meta.append(f"judge: {report.judge or 'heuristic'}")
    out += ["", " · ".join(meta), ""]
    if not report.failed:
        out.append("Every answer is correct. Nothing to triage.")
        return "\n".join(out) + "\n"

    out += ["## Where answers break", "", "| Stage | Failures | Share |", "|---|---:|---:|"]
    for stage, count in report.by_stage().items():
        out.append(f"| {stage} | {count} | {_pct(count / report.failed)} |")

    out += ["", "## Fix first", ""]
    for n, item in enumerate(report.fix_plan(), 1):
        out.append(
            f"{n}. **{item.cause.title}** ({item.cause.stage}) · {item.count} "
            f"{'case' if item.count == 1 else 'cases'}: {', '.join(item.case_ids)}  "
        )
        out.append(f"   {item.cause.summary}")
        for fix in item.cause.fixes:
            out.append(f"   - {fix}")
    rows = [] if show == "none" else report.diagnoses if show == "all" else report.failures
    if rows:
        out += ["", "## Cases", "", "| id | question | root cause | why |", "|---|---|---|---|"]
        for d in rows:
            cause = d.cause.title if d.cause else "pass"
            cells = [str(d.case.id), _shorten(d.case.question, 80), cause, d.explanation]
            out.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return "\n".join(out) + "\n"


def render_json(report: Report) -> str:
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"


_HTML_STAGE = {
    "Ingestion": "#a855f7",
    "Chunking": "#d946ef",
    "Retrieval": "#f97316",
    "Ranking": "#eab308",
    "Generation": "#ef4444",
    "Unknown": "#9ca3af",
}

_HTML_CSS = """
:root{--bg:#fbfbfa;--fg:#1c1c1a;--muted:#6b6b66;--line:#e7e6e1;--card:#fff;--ok:#16a34a;--bad:#dc2626}
@media (prefers-color-scheme:dark){:root{--bg:#111110;--fg:#ececea;--muted:#9a9a94;--line:#2a2a27;--card:#181817}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:920px;margin:0 auto;padding:48px 24px 80px}
h1{font-size:15px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:0 0 6px}
h2{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:44px 0 14px;font-weight:600}
.big{font-size:40px;font-weight:700;letter-spacing:-.02em;margin:0}.big small{font-size:18px;color:var(--muted);font-weight:500}
.meta{color:var(--muted);margin-top:6px}
.stats{display:flex;gap:28px;margin-top:22px;flex-wrap:wrap}.stat b{display:block;font-size:22px}.stat span{color:var(--muted);font-size:13px}
.bar{display:flex;height:12px;border-radius:6px;overflow:hidden;background:var(--line);margin:4px 0 12px}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:var(--muted)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;vertical-align:1px}
.fix{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:10px;border-left:4px solid}
.fix h3{margin:0;font-size:16px}.fix p{margin:4px 0 8px;color:var(--muted)}
.fix ul{margin:0;padding-left:18px}.fix li{margin:2px 0}
.tag{font-size:12px;font-weight:600;padding:2px 8px;border-radius:99px;margin-left:8px;vertical-align:2px;color:#fff}
.count{float:right;color:var(--muted);font-size:13px}
details{background:var(--card);border:1px solid var(--line);border-radius:12px;margin-bottom:8px}
summary{cursor:pointer;padding:12px 16px;list-style:none;display:flex;gap:12px;align-items:baseline}
summary::-webkit-details-marker{display:none}
.id{color:var(--muted);font:12px ui-monospace,SFMono-Regular,Menlo,monospace;min-width:34px}
.q{flex:1}.res{font-size:13px;font-weight:600;white-space:nowrap}
.body{padding:0 16px 16px 62px}.body p{margin:6px 0}.lbl{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.05em}
.why{border-left:3px solid var(--line);padding-left:12px;margin:10px 0}
.chunk{font-size:13px;border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin:6px 0;color:var(--muted)}
.chunk.hit{border-color:var(--ok);color:var(--fg)}.chunk code{font-size:11px}
footer{margin-top:56px;color:var(--muted);font-size:13px}a{color:inherit}
"""


def render_html(report: Report, show: str = "all") -> str:
    from html import escape as e

    stages = report.by_stage()
    acc_color = "var(--ok)" if report.accuracy >= 0.8 else "#d97706" if report.accuracy >= 0.5 else "var(--bad)"
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>RAG triage report · {_pct(report.accuracy)}</title><style>{_HTML_CSS}</style></head><body><main>",
        "<h1>ragtriage report</h1>",
        f"<p class='big' style='color:{acc_color}'>{_pct(report.accuracy)} <small>answered correctly</small></p>",
        "<div class='stats'>",
        f"<div class='stat'><b>{report.total}</b><span>cases</span></div>",
        f"<div class='stat'><b>{report.passed}</b><span>passed</span></div>",
        f"<div class='stat'><b>{report.failed}</b><span>failed</span></div>",
    ]
    if report.corpus_size is not None:
        parts.append(f"<div class='stat'><b>{report.corpus_size}</b><span>corpus chunks</span></div>")
    parts.append(f"<div class='stat'><b>{e(report.judge or 'heuristic')}</b><span>judge</span></div></div>")

    if report.failed:
        parts.append("<h2>Where answers break</h2><div class='bar'>")
        for stage, count in stages.items():
            parts.append(
                f"<div title='{stage}: {count}' style='width:{100 * count / report.failed:.2f}%;"
                f"background:{_HTML_STAGE[stage]}'></div>"
            )
        parts.append("</div><div class='legend'>")
        for stage, count in stages.items():
            parts.append(
                f"<span><i class='dot' style='background:{_HTML_STAGE[stage]}'></i>"
                f"{stage} · {count} ({_pct(count / report.failed)})</span>"
            )
        parts.append("</div><h2>Fix first</h2>")
        for item in report.fix_plan():
            color = _HTML_STAGE[item.cause.stage]
            fixes = "".join(f"<li>{e(f)}</li>" for f in item.cause.fixes)
            parts.append(
                f"<div class='fix' style='border-left-color:{color}'>"
                f"<span class='count'>{item.count} {'case' if item.count == 1 else 'cases'} · "
                f"{e(', '.join(item.case_ids))}</span>"
                f"<h3>{e(item.cause.title)}<span class='tag' style='background:{color}'>{item.cause.stage}</span></h3>"
                f"<p>{e(item.cause.summary)}</p><ul>{fixes}</ul></div>"
            )

    rows = [] if show == "none" else report.diagnoses if show == "all" else report.failures
    if rows:
        parts.append("<h2>Cases</h2>")
    for d in rows:
        if d.cause:
            color = _HTML_STAGE[d.cause.stage]
            res = f"<span class='res' style='color:{color}'>{e(d.cause.title)}</span>"
        else:
            res = "<span class='res' style='color:var(--ok)'>pass</span>"
        body = [
            f"<p><span class='lbl'>Expected</span><br>{e(d.case.expected_answer or '—')}</p>",
            f"<p><span class='lbl'>Answer</span><br>{e(d.case.answer or '—')}</p>",
            f"<div class='why'>{e(d.explanation)}" + "".join(f"<br><i>{e(n)}</i>" for n in d.notes) + "</div>",
        ]
        if d.case.retrieved:
            body.append(f"<p class='lbl'>Retrieved ({len(d.case.retrieved)})</p>")
            for rank, ch in enumerate(d.case.retrieved, 1):
                hit = " hit" if d.signals.evidence_rank == rank else ""
                label = f"#{rank}" + (f" · {e(ch.id)}" if ch.id else "")
                body.append(f"<div class='chunk{hit}'><code>{label}</code> {e(_shorten(ch.text, 400))}</div>")
        open_attr = " open" if d.cause and len(rows) <= 3 else ""
        parts.append(
            f"<details{open_attr}><summary><span class='id'>{e(str(d.case.id))}</span>"
            f"<span class='q'>{e(d.case.question)}</span>{res}</summary>"
            f"<div class='body'>{''.join(body)}</div></details>"
        )
    parts.append("<footer>Generated by <a href='https://github.com/ilkerdevai/ragtriage'>ragtriage</a></footer>")
    parts.append("</main></body></html>\n")
    return "".join(parts)
