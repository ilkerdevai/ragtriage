import json

from ragtriage.cli import main


def test_demo_runs(capsys):
    assert main(["demo", "--show", "all"]) == 0
    out = capsys.readouterr().out
    assert "accuracy 33%" in out
    assert "Evidence split across chunks" in out


def test_run_formats(tmp_path, demo_traces, demo_corpus, capsys):
    assert main(["run", str(demo_traces), "-c", str(demo_corpus), "-f", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["failed"] == 8

    md = tmp_path / "r.md"
    assert main(["run", str(demo_traces), "-c", str(demo_corpus), "-f", "markdown", "-o", str(md)]) == 0
    assert md.read_text(encoding="utf-8").startswith("# RAG triage report")


def test_save_all_formats_in_one_run(tmp_path, demo_traces):
    paths = {ext: tmp_path / f"r.{ext}" for ext in ("json", "md", "html")}
    code = main(
        [
            "run",
            str(demo_traces),
            "--show",
            "none",
            "--save-json",
            str(paths["json"]),
            "--save-markdown",
            str(paths["md"]),
            "--save-html",
            str(paths["html"]),
        ]
    )
    assert code == 0
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["summary"]["total"] == 12
    assert "<!DOCTYPE html>" in paths["html"].read_text(encoding="utf-8")


def test_fail_under_sets_exit_code(demo_traces):
    assert main(["run", str(demo_traces), "--show", "none", "--fail-under", "0.9"]) == 1
    assert main(["run", str(demo_traces), "--show", "none", "--fail-under", "0.2"]) == 0


def test_bad_input_exits_2(tmp_path, capsys):
    assert main(["run", str(tmp_path / "nope.jsonl")]) == 2
    assert "not found" in capsys.readouterr().err


def test_causes_and_help(capsys):
    assert main(["causes"]) == 0
    assert "Vocabulary mismatch" in capsys.readouterr().out
    assert main([]) == 0


def test_python_api_example_runs(capsys):
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "python_api.py"), run_name="__main__")
    assert "4/12 correct" in capsys.readouterr().out


def test_skill_frontmatter_is_valid_for_claude_ai():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "skills"
    for skill in root.iterdir():
        text = (skill / "SKILL.md").read_text(encoding="utf-8")
        _, front, _ = text.split("---", 2)
        meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
        assert set(meta) <= {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
        assert meta["name"] == skill.name and len(meta["name"]) <= 64
        assert len(meta["description"]) <= 200


def test_legacy_code_page_output_does_not_crash(monkeypatch):
    """Windows pipes default to cp1252, which cannot encode the report's bar characters."""
    import io
    import sys

    raw = io.BytesIO()
    legacy = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", legacy)
    assert main(["demo", "--show", "none"]) == 0
    legacy.flush()
    assert "█".encode() in raw.getvalue()


def test_action_metadata_meets_marketplace_rules():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "action.yml").read_text(encoding="utf-8")
    description = next(line for line in text.splitlines() if line.startswith("description:"))
    assert len(description.removeprefix("description:").strip()) < 125
    assert "branding:" in text and "icon:" in text and "color:" in text
