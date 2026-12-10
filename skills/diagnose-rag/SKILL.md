---
name: diagnose-rag
description: Diagnose why a RAG pipeline answers wrong. Traces each bad answer to ingestion, chunking, retrieval, ranking or generation with ragtriage, then fixes the pipeline.
---

# Diagnose a RAG pipeline with ragtriage

Use this when someone's retrieval-augmented generation system gives wrong, missing or
made-up answers, or when they want to know which part of a RAG pipeline to improve.

ragtriage reads question/answer traces (plus, ideally, every chunk in the index) and
assigns each wrong answer one root cause:

| Stage | Root causes |
|---|---|
| Ingestion | evidence missing from corpus |
| Chunking | evidence split across chunks |
| Retrieval | exact-match miss, vocabulary mismatch |
| Ranking | evidence buried in context |
| Generation | unsupported answer, refusal despite evidence, misread evidence |

## 1. Make sure ragtriage is available

```bash
ragtriage --version || pip install ragtriage
```

If the `triage_file` / `triage_cases` MCP tools from the ragtriage server are connected,
you may call them instead of the CLI. They take the same inputs.

## 2. Collect traces

You need, per question: the question, the system's answer, the retrieved chunks (in rank
order) and the expected answer. Read [references/trace-format.md](references/trace-format.md)
for the exact format and field aliases.

Pick the cheapest route that fits what the user already has:

- **An eval dataset exists** (RAGAS, a CSV of question/answer/contexts, logged runs): map
  its fields to the trace format. RAGAS field names work unchanged.
- **Only the pipeline code exists**: write a short script that runs a list of test
  questions through the pipeline and records each run with `ragtriage.TraceRecorder`.
  Ask the user for 10-50 representative questions with known answers if none exist.
- **Add an `evidence` field** (a short quote from the source document that proves the
  answer) whenever the expected answer is short, such as "Yes" or a single number. It
  makes the diagnosis much sharper.

Also export the **corpus**: every chunk in the index, in document order, with `id`,
`doc_id` and `position`. Use `ragtriage.export_corpus(chunks, "corpus.jsonl")`, or dump
the vector store. Without a corpus, ragtriage cannot tell a missing document from a
chunking or retrieval problem.

## 3. Run the triage

```bash
ragtriage run traces.jsonl --corpus corpus.jsonl --show all -f markdown
```

Add `-f json` when you need per-case signals (evidence rank, BM25 rank, grounding,
unsupported numbers). If expected answers are long or paraphrased, add an LLM judge:
`--judge <model>` with `RAGTRIAGE_API_KEY` (and `RAGTRIAGE_BASE_URL` for non-OpenAI
endpoints) set. Ask the user before using a paid API.

## 4. Explain and fix

1. Lead with the accuracy and the "Fix first" list. Fix upstream stages first:
   ingestion and chunking problems cascade into every later stage.
2. Before recommending a change, open two or three failing cases and read the cited
   chunks to confirm the diagnosis. Heuristic verdicts can be wrong; say so when a
   case looks misclassified.
3. Map each root cause to a concrete change in the user's code using
   [references/fix-playbook.md](references/fix-playbook.md). Prefer one targeted change
   per cause over a rewrite.
4. Re-run the same traces after each change and report the accuracy delta, so the user
   sees which fix actually helped.

## 5. Keep it from regressing

Suggest gating CI on accuracy:

```bash
ragtriage run traces.jsonl --corpus corpus.jsonl --fail-under 0.8 --save-html report.html
```

or the GitHub Action `ilkerdevai/ragtriage@v0` with `traces`, `corpus` and `fail-under` inputs.
