<h1 align="center">ragtriage</h1>

<p align="center">
  <b>Find out <i>why</i> your RAG pipeline answered wrong.</b><br/>
  Every bad answer, traced to the stage that broke it: ingestion, chunking, retrieval, ranking or generation, with the fix.
</p>

<p align="center">
  <a href="https://github.com/ilkerdevai/ragtriage/actions/workflows/ci.yml"><img src="https://github.com/ilkerdevai/ragtriage/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/ragtriage/"><img src="https://img.shields.io/pypi/v/ragtriage?color=f97316" alt="PyPI"></a>
  <a href="https://github.com/marketplace/actions/ragtriage"><img src="https://img.shields.io/badge/GitHub%20Marketplace-ragtriage-2088FF?logo=githubactions&logoColor=white" alt="GitHub Marketplace"></a>
  <img src="https://img.shields.io/pypi/pyversions/ragtriage" alt="Python versions">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/runs-offline-555" alt="Runs offline">
</p>

<p align="center">
  <img src="docs/demo.svg" alt="ragtriage report: failures by pipeline stage, a prioritised fix list and per-case explanations" width="860">
</p>

---

Your RAG eval says **62%**. Now what? Re-chunk? Swap the embedding model? Add a reranker? Rewrite the prompt?

Scores tell you *that* answers are wrong. **ragtriage tells you where they break.** It looks at the question, the answer, what was retrieved and, crucially, **everything in your index**, then assigns each wrong answer one root cause:

> *"The evidence is in chunk `errors-2` and keyword search ranks it #1 for this question, but your retriever did not return it."* → add hybrid search
>
> *"The evidence starts in chunk `billing-3` and ends in `billing-4`; neither holds it alone."* → add chunk overlap

- **Root causes, not scores.** Ten failure types across five pipeline stages, each with concrete fixes.
- **Corpus-aware.** Separates *"never indexed"* from *"split by a chunk boundary"* from *"indexed but not retrieved"*. Tools that only see the retrieved context can't.
- **Offline and deterministic by default.** No API key, no LLM calls, no cost. Add an LLM judge only if you want one.
- **Fits your stack.** Reads RAGAS datasets, LangChain documents and LlamaIndex nodes as they are.
- **Use it anywhere.** CLI, Python API, HTTP API, Docker, GitHub Action, MCP server, and a Claude skill.

## Try it in 10 seconds

```bash
pip install ragtriage
ragtriage demo
```

The demo runs a small help-center RAG with one failure of every kind. Add `--show all` to see every case, or `-f html -o report.html` for a shareable report ([example](docs/example-report.html)).

## What it finds

| Stage | Root cause | What it means |
|---|---|---|
| **Ingestion** | Evidence missing from corpus | The fact is not in any indexed chunk. The parser dropped it or the document was never ingested. |
| **Chunking** | Evidence split across chunks | A chunk boundary cuts the fact in half, so no single chunk can be retrieved with it. |
| **Retrieval** | Retriever missed an exact-match chunk | Keyword search finds the chunk easily, but your (vector) retriever did not return it. Classic for IDs, codes and names. |
| **Retrieval** | Vocabulary mismatch | The chunk exists, but the question and the document use different words. |
| **Ranking** | Evidence buried in context | The chunk was retrieved, but deep in a long context, and the model missed it. |
| **Generation** | Unsupported answer | The answer states facts (often numbers) the context does not contain. |
| **Generation** | Refused despite evidence | The evidence was in context, but the model said it could not answer. |
| **Generation** | Misread evidence | Good context, well ranked, still the wrong answer. |

Run `ragtriage causes` for the full list with fixes.

## How it works

```mermaid
flowchart TD
    A([Wrong answer]) --> B{Evidence in the<br/>retrieved context?}
    B -- yes --> C{Model refused?}
    C -- yes --> R[Refused despite evidence]
    C -- no --> D{Ranked deep in a<br/>long context?}
    D -- yes --> BU[Evidence buried]
    D -- no --> E{Answer supported<br/>by the context?}
    E -- no --> H[Unsupported answer]
    E -- yes --> G[Misread evidence]
    B -- no --> F{Evidence in one<br/>corpus chunk?}
    F -- yes --> L{Keyword search ranks<br/>it in the top k?}
    L -- yes --> LX[Exact-match miss]
    L -- no --> V[Vocabulary mismatch]
    F -- no --> S{Split across two<br/>neighbouring chunks?}
    S -- yes --> CB[Chunk boundary]
    S -- no --> M[Missing from corpus]
```

Evidence is located with normalised token matching that is strict about numbers (`60` is not `600`, `14 days` is not `14 weeks`). An independent BM25 index over your corpus acts as a second opinion on retrieval. The fix list is ordered by impact, and ties go upstream first, because a chunking fix also repairs the retrieval and generation failures it causes.

## Quickstart with your own pipeline

**1. Record traces** while running your test questions through the pipeline:

```python
from ragtriage import TraceRecorder

rec = TraceRecorder("traces.jsonl", append=False)
for item in eval_set:
    docs = retriever.invoke(item["question"])  # LangChain, LlamaIndex, dicts or strings
    answer = chain.invoke(item["question"])
    rec.record(
        question=item["question"],
        answer=answer,
        retrieved=docs,
        expected_answer=item["answer"],
        evidence=item.get("evidence"),  # optional quote that proves the answer
    )
```

**2. Export the corpus**, every chunk in your index, so ragtriage can see what *could* have been retrieved:

```python
from ragtriage import export_corpus

export_corpus(all_chunks, "corpus.jsonl")
```

**3. Triage:**

```bash
ragtriage run traces.jsonl --corpus corpus.jsonl
```

Already have a RAGAS dataset or eval logs? Skip step 1: `question/answer/contexts/ground_truth` and `user_input/response/retrieved_contexts/reference` are read as-is.

## Ways to use it

### CLI

```bash
ragtriage run traces.jsonl --corpus corpus.jsonl            # terminal report
ragtriage run traces.jsonl -c corpus.jsonl -f markdown       # markdown (PR comments, issues)
ragtriage run traces.jsonl -c corpus.jsonl -f json -o r.json # every signal, per case
ragtriage run traces.jsonl -c corpus.jsonl --fail-under 0.8  # exit 1 below 80%: CI gate
ragtriage run traces.jsonl -c corpus.jsonl --save-html report.html --save-json report.json
```

### Python API

```python
from ragtriage import triage, load_cases, load_chunks

report = triage(load_cases("traces.jsonl"), corpus=load_chunks("corpus.jsonl"))

print(f"{report.accuracy:.0%} correct")
print(report.by_stage())  # {'Retrieval': 12, 'Generation': 7, ...}
for item in report.fix_plan():
    print(item.cause.title, item.count, item.cause.fixes[0])
for d in report.failures:
    print(d.case.id, d.cause.code, d.explanation)
```

`triage()` also accepts plain dicts, so you can call it straight from a notebook or an eval harness.

### HTTP API and Docker

```bash
pip install "ragtriage[server]"
ragtriage serve --port 8000          # interactive docs at http://localhost:8000/docs
```

```bash
docker build -t ragtriage . && docker run -p 8000:8000 ragtriage
```

```bash
curl -s localhost:8000/v1/triage -H 'content-type: application/json' -d '{
  "cases": [{"question": "How long is the free trial?", "answer": "30 days",
             "expected_answer": "14 days", "retrieved": ["The free trial lasts 14 days."]}]
}'
```

Endpoints: `POST /v1/triage` (JSON), `POST /v1/triage/markdown`, `POST /v1/triage/html`, `GET /v1/causes`, `GET /health`.

### GitHub Action

Fail the build when RAG quality drops, with the report in the job summary:

```yaml
- uses: ilkerdevai/ragtriage@v0
  with:
    traces: eval/traces.jsonl
    corpus: eval/corpus.jsonl
    fail-under: "0.8"
- uses: actions/upload-artifact@v4
  if: always()
  with:
    name: ragtriage-report
    path: ragtriage-report.html
```

Outputs: `accuracy`, `failed`, `json-report`. Listed on the [GitHub Marketplace](https://github.com/marketplace/actions/ragtriage). `@v0` follows the latest 0.x release; pin `@v0.1.2` for a fixed version.

### MCP server: Claude, Cursor and other agents

```bash
pip install "ragtriage[mcp]"
claude mcp add --transport stdio ragtriage -- ragtriage mcp     # Claude Code
```

For Claude Desktop, Cursor and other MCP clients, add it to the client's `mcpServers` config:

```json
{ "mcpServers": { "ragtriage": { "command": "ragtriage", "args": ["mcp"] } } }
```

Tools: `triage_file`, `triage_cases`, `trace_format`, `list_root_causes`. Ask your agent *"why is my RAG answering wrong?"* and point it at your traces.

### Claude skill and Claude Code plugin

The [`diagnose-rag`](skills/diagnose-rag/SKILL.md) skill teaches Claude the full workflow: collect traces, export the corpus, run the triage, confirm the diagnosis on real cases and map each root cause to a concrete code change.

```bash
# Claude Code: skill + MCP server in one plugin
/plugin marketplace add ilkerdevai/ragtriage
/plugin install ragtriage@ragtriage
```

For Claude.ai, download `diagnose-rag-skill.zip` from the [latest release](https://github.com/ilkerdevai/ragtriage/releases) and upload it under *Customize → Skills*. To use the skill alone in Claude Code, copy `skills/diagnose-rag` to `~/.claude/skills/`.

## Input format

One JSON object per question, as JSONL or a JSON list:

```json
{"id": "q1",
 "question": "How long is the free trial?",
 "answer": "The trial lasts 30 days.",
 "expected_answer": "14 days",
 "evidence": "Every new workspace starts with a 14-day free trial",
 "retrieved": [{"id": "billing-1", "text": "Every new workspace starts with a 14-day free trial..."}]}
```

The corpus is one chunk per line, in reading order: `{"id": "billing-1", "doc_id": "billing.md", "position": 1, "text": "..."}`.

<details>
<summary>All fields and aliases</summary>

| Field | Required | Also accepted as |
|---|---|---|
| `question` | yes | `query`, `user_input`, `input` |
| `answer` | yes | `response`, `output`, `generated_answer`, `prediction` |
| `expected_answer` | yes, unless `correct` is set | `ground_truth`, `reference`, `expected_output`, `expected`, `gold_answer`, `ground_truths[0]` |
| `retrieved` | recommended | `retrieved_contexts`, `contexts`, `context`, `documents`, `sources` |
| `evidence` | optional | a short quote from the source that proves the answer |
| `correct` | optional | `true`/`false`, overrides automatic grading |
| `id` | optional | defaults to `q01`, `q02`, … |

Retrieved items and corpus chunks may be strings, dicts (`text`/`page_content`/`content`, plus `id`, `doc_id`/`source`, `position`/`chunk_index`, `score`), LangChain `Document`s or LlamaIndex `NodeWithScore`s. Keep retrieved items in rank order.

</details>

**Tip:** when the expected answer is short ("Yes", "25"), add an `evidence` quote. It is what ragtriage searches for, and it turns *inconclusive* cases into precise diagnoses.

## LLM judge (optional)

Token matching works well for short, factual expected answers. For long or paraphrased answers, let a model grade correctness and grounding, through any OpenAI-compatible API:

```bash
export RAGTRIAGE_API_KEY=...                                   # OpenAI by default
ragtriage run traces.jsonl -c corpus.jsonl --judge gpt-4.1-mini

ragtriage run traces.jsonl -c corpus.jsonl --judge llama3.1 \
  --judge-base-url http://localhost:11434/v1                    # local Ollama, vLLM, LM Studio...
```

The judge only grades answers. Root-cause analysis stays deterministic. If the judge is unreachable, ragtriage falls back to heuristics and says so in the report.

## Configuration

| Option | Default | Meaning |
|---|---|---|
| `--evidence-threshold` | `0.8` | Share of the evidence's words a chunk must contain to count as holding it |
| `--buried-rank` | `4` | Retrieved evidence at this rank or deeper counts as buried (with 5+ chunks in context) |
| `Config(answer_threshold=…)` | `0.8` | Share of the expected answer's words a correct answer must contain |
| `Config(grounding_threshold=…)` | `0.5` | Below this share of answer words found in context, the answer counts as unsupported |
| `Config(lexical_top=…)` | `5` | BM25 rank at or above which a missed chunk counts as an exact-match miss |

## How it compares

ragtriage complements metric frameworks rather than replacing them. RAGAS, DeepEval and TruLens tell you **how good** your pipeline is with aggregate scores like faithfulness and context recall. ragtriage tells you **what to change**: one root cause per failing question, grounded in your actual index, with fixes ordered by impact. Run your metrics to track quality; run ragtriage when the numbers drop and you need to know why.

## Limitations

- Evidence matching is lexical. It is precise for facts, names, codes and numbers, and weaker when the source paraphrases heavily. An `evidence` quote fixes most of this.
- Tokenisation targets languages written in Latin script (accents and Turkish characters are normalised). Other scripts are on the roadmap.
- ragtriage needs expected answers (or `correct` labels). It does not generate test sets.

## Roadmap

- [ ] Reference-free mode (diagnose without expected answers)
- [ ] Embedding-based evidence matching as an optional extra
- [ ] Native callbacks for LangChain and LlamaIndex
- [ ] Diff two runs: which failures a change fixed and which it introduced
- [ ] Non-Latin script tokenisation

## Contributing

Issues and pull requests are welcome, especially new failure patterns with a minimal example trace. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE) © İlker Çelebi
