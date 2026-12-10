"""Record traces from a LangChain RAG pipeline, then triage them.

Replace `build_pipeline()` with your own retriever and chain. Each eval item needs
a question and the expected answer; an `evidence` quote is optional but sharpens
the diagnosis.
"""

from ragtriage import TraceRecorder, export_corpus, load_cases, load_chunks, triage

EVAL_SET = [
    {"question": "How long is the free trial?", "answer": "14 days"},
    {"question": "What does error ACM-4291 mean?", "answer": "The workspace reached its storage quota."},
]


def build_pipeline():
    """Return (all_chunks, retriever, answer_fn) for your app."""
    raise NotImplementedError("plug in your LangChain retriever and chain here")


def main() -> None:
    chunks, retriever, answer = build_pipeline()
    export_corpus(chunks, "corpus.jsonl")  # every chunk in the index, in document order

    rec = TraceRecorder("traces.jsonl", append=False)
    for item in EVAL_SET:
        docs = retriever.invoke(item["question"])  # list[Document], in rank order
        rec.record(
            question=item["question"],
            answer=answer(item["question"], docs),
            retrieved=docs,
            expected_answer=item["answer"],
            evidence=item.get("evidence"),
        )

    report = triage(load_cases("traces.jsonl"), load_chunks("corpus.jsonl"))
    for item in report.fix_plan():
        print(item.cause.title, item.count, item.cause.fixes[0])


if __name__ == "__main__":
    main()
