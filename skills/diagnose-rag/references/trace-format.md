# Trace format

One JSON object per answered question, as JSONL (one per line) or a JSON list.

```json
{"id": "q1",
 "question": "How long is the free trial?",
 "answer": "The trial lasts 30 days.",
 "expected_answer": "14 days",
 "evidence": "Every new workspace starts with a 14-day free trial",
 "retrieved": [
   {"id": "billing-1", "text": "Every new workspace starts with a 14-day free trial...", "score": 0.82},
   "plain strings work too"
 ]}
```

| Field | Required | Aliases |
|---|---|---|
| `question` | yes | `query`, `user_input`, `input` |
| `answer` | yes | `response`, `output`, `generated_answer`, `prediction` |
| `expected_answer` | yes, unless `correct` is given | `ground_truth`, `reference`, `expected_output`, `expected`, `gold_answer`, `ground_truths[0]` |
| `retrieved` | recommended | `retrieved_contexts`, `contexts`, `context`, `documents`, `sources` |
| `evidence` | optional | short quote from the source that proves the answer |
| `correct` | optional | `true`/`false`, overrides automatic grading |
| `id` | optional | defaults to `q01`, `q02`, ... |

Retrieved items may be strings, dicts (`text`, `page_content` or `content`, plus optional
`id`, `doc_id`/`source`, `position`/`chunk_index`, `score`), LangChain `Document`s or
LlamaIndex `NodeWithScore`s. Keep them in rank order.

## Corpus

Every chunk in the index, in reading order:

```json
{"id": "billing-1", "doc_id": "billing.md", "position": 1, "text": "..."}
```

Chunks with the same `doc_id` are ordered by `position`; consecutive chunks are treated as
neighbours when checking for evidence split across a chunk boundary.

## Recording from Python

```python
from ragtriage import TraceRecorder, export_corpus

rec = TraceRecorder("traces.jsonl", append=False)
for item in eval_set:
    docs = retriever.invoke(item["question"])
    answer = chain.invoke(item["question"])
    rec.record(
        question=item["question"],
        answer=answer,
        retrieved=docs,
        expected_answer=item["answer"],
        evidence=item.get("evidence"),
    )

export_corpus(all_chunks, "corpus.jsonl")
```
