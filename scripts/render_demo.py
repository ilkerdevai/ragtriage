"""Render the README hero image: `python scripts/render_demo.py`."""

from pathlib import Path

from rich.console import Console
from rich.terminal_theme import MONOKAI

from ragtriage import Corpus, load_cases, load_chunks, triage
from ragtriage.render import render_case, render_terminal

DEMO = Path(__file__).resolve().parents[1] / "src" / "ragtriage" / "demo"
OUT = Path(__file__).resolve().parents[1] / "docs" / "demo.svg"

report = triage(load_cases(DEMO / "traces.jsonl"), Corpus(load_chunks(DEMO / "corpus.jsonl")))
console = Console(record=True, width=92, force_terminal=True, color_system="truecolor")
console.print("[bold green]$[/] ragtriage run traces.jsonl --corpus corpus.jsonl\n")
render_terminal(report, console, show="none", max_fixes=1)
console.print("\n [bold]Cases[/]  [dim](3 of 8 shown)[/]")
for d in report.diagnoses:
    if d.case.id in {"q05", "q06", "q08"}:
        render_case(d, console)
OUT.parent.mkdir(exist_ok=True)
console.save_svg(str(OUT), title="ragtriage", theme=MONOKAI)
print(f"wrote {OUT}")
