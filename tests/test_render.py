from ragtriage import Case, triage
from ragtriage.render import render_html, render_markdown


def test_all_passing_report():
    report = triage([Case(question="Q", answer="14 days", expected_answer="14 days")])
    assert "Every answer is correct" in render_markdown(report)
    assert "100%" in render_html(report)


def test_html_escapes_user_content():
    case = Case(question="<script>alert(1)</script>", answer="<b>x</b>", expected_answer="y")
    html = render_html(triage([case]))
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_markdown_escapes_pipes():
    case = Case(question="a | b", answer="no", expected_answer="Frankfurt")
    assert "a \\| b" in render_markdown(triage([case]))
