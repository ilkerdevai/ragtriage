import json
from types import SimpleNamespace

import pytest

from ragtriage.io import InputError, load_cases, load_chunks, read_records, to_case, to_chunk


def test_ragas_field_names():
    case = to_case({"user_input": "Q?", "response": "A", "reference": "A", "retrieved_contexts": ["ctx"]})
    assert (case.question, case.answer, case.expected_answer) == ("Q?", "A", "A")
    assert case.retrieved[0].text == "ctx"
    legacy = to_case({"question": "Q?", "answer": "A", "ground_truths": ["A"], "contexts": "one context"})
    assert legacy.expected_answer == "A" and len(legacy.retrieved) == 1


def test_case_ids_are_generated():
    assert to_case({"question": "Q", "answer": "A", "correct": True}, index=4).id == "q05"


def test_missing_fields_raise_helpful_errors():
    with pytest.raises(InputError, match="missing question"):
        to_case({"answer": "A", "expected_answer": "A"})
    with pytest.raises(InputError, match="missing answer"):
        to_case({"question": "Q", "expected_answer": "A"})
    with pytest.raises(InputError, match="expected answer"):
        to_case({"question": "Q", "answer": "A"})


def test_langchain_document():
    doc = SimpleNamespace(page_content="text", metadata={"source": "a.pdf", "chunk_index": 3}, id="c1")
    chunk = to_chunk(doc)
    assert (chunk.text, chunk.doc_id, chunk.position, chunk.id) == ("text", "a.pdf", 3, "c1")


def test_llamaindex_node():
    node = SimpleNamespace(get_content=lambda: "node text", node_id="n1", ref_doc_id="doc", metadata={})
    chunk = to_chunk(SimpleNamespace(node=node, score=0.7))
    assert (chunk.text, chunk.id, chunk.doc_id, chunk.score) == ("node text", "n1", "doc", 0.7)


def test_dict_chunk_with_metadata():
    chunk = to_chunk({"page_content": "t", "metadata": {"source": "s", "id": "x"}, "score": "0.5"})
    assert (chunk.doc_id, chunk.id, chunk.score) == ("s", "x", 0.5)
    with pytest.raises(InputError):
        to_chunk({"nothing": 1})
    with pytest.raises(InputError):
        to_chunk(42)


def test_read_jsonl_and_json(tmp_path):
    rows = [{"question": "Q", "answer": "A", "expected_answer": "A"}]
    jl = tmp_path / "t.jsonl"
    jl.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    js = tmp_path / "t.json"
    js.write_text(json.dumps({"cases": rows}))
    assert len(load_cases(jl)) == len(load_cases(js)) == 1
    chunks = tmp_path / "c.json"
    chunks.write_text(json.dumps(["a", {"text": "b", "id": "2"}]))
    assert [c.text for c in load_chunks(chunks)] == ["a", "b"]


def test_read_errors(tmp_path):
    with pytest.raises(InputError, match="not found"):
        read_records(tmp_path / "missing.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"ok": 1}\n{oops\n')
    with pytest.raises(InputError, match=":2:"):
        read_records(bad)
    scalar = tmp_path / "s.json"
    scalar.write_text("3")
    with pytest.raises(InputError, match="list"):
        read_records(scalar)
