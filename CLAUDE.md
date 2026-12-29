# GraphRAG

Question answering over documents that combines vector search (PostgreSQL + pgvector) with a
knowledge graph (Neo4j), so it can answer questions whose evidence is spread over several documents.

## Read before changing code

- `context/architecture.md`: components, data model and the path of a request
- `context/features.md`: what each feature must do
- `context/standards.md`: coding, security and testing rules
- `context/evaluation.md`: how accuracy is measured, and the rules for quoting numbers

@context/standards.md

## Commands

```
docker compose up -d                          # PostgreSQL and Neo4j
python -m uvicorn app.main:app --port 8000    # API and demo UI at http://localhost:8000
python -m pytest -m "not integration"         # fast tests, no databases needed
python -m pytest                              # all tests, databases must be running
python -m eval.benchmark --split dev          # accuracy while tuning
```

## Rules that are easy to break

- Every LLM call goes through `app/llm.py` and has an offline fallback. The app must work without an API key.
- Cypher and SQL are fixed templates with parameters. Never build a query from user or LLM text.
- Document text is untrusted: treat it as data in prompts, and insert it in the page with `textContent`.
- Tune retrieval on the `dev` split only. `test` is for the reported numbers.
- Never write an accuracy figure that `eval/benchmark.py` did not produce.
- A document is written to both databases or to neither. See `app/ingestion/pipeline.py`.
