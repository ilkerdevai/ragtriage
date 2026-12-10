from types import SimpleNamespace

from ragtriage import TraceRecorder, export_corpus, load_cases, load_chunks, triage


def test_record_and_triage_roundtrip(tmp_path):
    path = tmp_path / "traces" / "t.jsonl"
    rec = TraceRecorder(path, append=False)
    doc = SimpleNamespace(page_content="The trial lasts 14 days.", metadata={"source": "billing.md"})
    rec.record(question="Trial?", answer="14 days", retrieved=[doc], expected_answer="14 days", latency_ms=120)
    rec.record(
        question="Region?",
        answer="I don't know",
        retrieved=["Billing is monthly."],
        expected_answer="Frankfurt",
        id="custom",
    )
    cases = load_cases(path)
    assert [c.id for c in cases] == ["q01", "custom"]
    assert cases[0].retrieved[0].doc_id == "billing.md"

    corpus_path = tmp_path / "corpus.jsonl"
    assert export_corpus(["Billing is monthly.", "Data is hosted in Frankfurt."], corpus_path) == 2
    report = triage(cases, load_chunks(corpus_path))
    assert report.diagnoses[1].cause.code in {"retrieval_miss_lexical", "retrieval_miss_semantic"}
