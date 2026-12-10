# Fix playbook

Concrete changes per root cause. Confirm the diagnosis on real cases first, change one
thing at a time and re-run the triage after each change.

## Evidence missing from corpus (Ingestion)
- Check the source file was ingested at all: search the raw document store and loader logs.
- Inspect parser output for the document. Tables, multi-column PDFs, scanned pages,
  headers/footers and slide decks are the usual losses. Switch to a layout-aware parser
  or OCR for those files.
- If the knowledge truly does not exist, make the model say so instead of guessing.

## Evidence split across chunks (Chunking)
- Add overlap: 10-20% of the chunk size (e.g. `chunk_overlap` on LangChain's
  `RecursiveCharacterTextSplitter` or LlamaIndex's `SentenceSplitter`).
- Split on structure: headings, list items, table rows, sentences, not raw character counts.
- Retrieve neighbours: expand each hit with the previous/next chunk, or use
  small-to-big / parent-document retrieval.

## Retriever missed an exact-match chunk (Retrieval)
- Add a keyword retriever (BM25) and fuse it with vector search, e.g. reciprocal rank fusion.
  Typical for IDs, error codes, product names, SKUs and numbers.
- Increase top-k for the first stage and rerank down to the final context size.

## Vocabulary mismatch (Retrieval)
- Rewrite the query before retrieval: multi-query expansion, HyDE, or an LLM rewrite
  that adds domain terms.
- Enrich chunks at index time with the document title, section heading and a one-line
  summary, so they match the way users ask.
- Evaluate a stronger or domain-tuned embedding model on the failing questions.

## Evidence buried in context (Ranking)
- Add a cross-encoder reranker after retrieval.
- Send fewer chunks: 3-5 strong chunks usually beat 10 mixed ones.
- Put the strongest chunks first (and/or last); models attend least to the middle.

## Unsupported answer (Generation)
- Require the model to cite chunk ids and reject or retry answers without citations.
- Lower the temperature for factual QA.
- Add a post-generation grounding check (another ragtriage run, or an LLM verifier).

## Refused despite evidence (Generation)
- Soften instructions like "only answer if the context explicitly states...".
- Check the context is not truncated before reaching the model (token limits).
- Format each chunk with its source title so relevance is obvious.

## Misread evidence (Generation)
- Review the prompt template and the way chunks are concatenated (separators, ordering).
- For comparisons, lists and multi-step questions, try a stronger model or add few-shot examples.
