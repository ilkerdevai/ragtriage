"""Run ragtriage from Python on the built-in demo data: `python examples/python_api.py`."""

from importlib import resources

from ragtriage import Corpus, load_cases, load_chunks, triage

demo = resources.files("ragtriage") / "demo"
report = triage(load_cases(str(demo / "traces.jsonl")), Corpus(load_chunks(str(demo / "corpus.jsonl"))))

print(f"{report.passed}/{report.total} correct ({report.accuracy:.0%})")
print("Failures by stage:", report.by_stage())
print()
for item in report.fix_plan():
    print(f"[{item.cause.stage}] {item.cause.title}: {', '.join(item.case_ids)}")
    print(f"    fix: {item.cause.fixes[0]}")
print()
for d in report.failures:
    print(f"{d.case.id}: {d.explanation}")
