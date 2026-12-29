# Architecture

## Components

| Part | Location | Role |
|---|---|---|
| API and UI | `app/main.py`, `app/static` | FastAPI endpoints and one page of plain JavaScript |
| Ingestion | `app/ingestion` | Chunking, spaCy entities, co-reference, relations |
| Retrieval | `app/retrieval` | Planner, hybrid search, answer writing |
| Vector store | `app/stores/vector.py` | PostgreSQL with pgvector, cosine distance, HNSW index |
| Graph store | `app/stores/graph.py` | Neo4j, fixed Cypher templates |
| LLM | `app/llm.py` | The only place that calls Claude; returns typed objects or None |
| Local models | `app/ml.py` | bge-small embeddings and a MiniLM cross-encoder, on CPU through ONNX |
| Benchmark | `eval` | GraphRAG against standard RAG on HotpotQA |

## Data model

PostgreSQL

- `documents(id, corpus, title, source, created_at)`
- `chunks(id, doc_id, ordinal, text, embedding vector(384))`

Neo4j

- `(:Chunk {id, doc_id, corpus, title})-[:MENTIONS]->(:Entity {id, key, name, type, corpus})`
- `(:Entity)-[:RELATES {type, chunk_id}]->(:Entity)`

`Chunk.id` is the same number in both databases. `corpus` keeps the demo, the tests and the benchmark
apart. An entity id is `corpus|normalised name`, so the same name in two documents is one node. That
shared node is what connects the documents.

## Ingestion

1. Split the text into chunks at sentence boundaries.
2. Resolve pronouns over the whole document. Claude gets numbered pronouns and returns number and name
   pairs; the code substitutes them and rejects names that are not in the document. Offline, rules pick
   the most recent matching subject.
3. Run spaCy on the resolved text and join surnames to full names.
4. Extract relations with Claude, or offline from the dependency tree.
5. Embed the original chunk text with its title.
6. Write to PostgreSQL, then to Neo4j. If the second write fails, delete the first.

## Answering

1. **Plan.** Claude, or rules, splits the question into searches. Names in the question are matched to graph entities.
2. **Fan out.** One pgvector search per sub-question, one Cypher query per entity, and shortest fact
   paths between pairs of entities, all in a thread pool.
3. **Merge and re-rank.** The cross-encoder scores every distinct chunk against the question.
4. **Expand.** The top 3 chunks are followed one hop through shared entities, up to 4 chunks each. Rare
   entities weigh more, and entities mentioned by more than 40 chunks are ignored.
5. **Score paths.** Each pair of linked chunks is scored as one text. Scored alone, the second chunk of
   a multi-hop answer usually looks irrelevant.
6. **Select.** The best 2 vector hits keep their place, as does the best hit for each side of a
   comparison. Pairs and single chunks compete for the rest.
7. **Answer.** Claude answers from the numbered chunks and facts, with citations. Offline, the closest sentences are quoted.

## Decisions

- **Threads, not async.** The database drivers and models are blocking. FastAPI runs plain functions in
  worker threads, which keeps the code simple.
- **ONNX, not PyTorch.** The same kind of models in a much smaller install, and it runs on an 8 GB laptop.
- **Local re-ranker.** No extra API cost, and results are repeatable.
- **Offline fallbacks.** The project runs from a clone with no account, and tests cost nothing.

## Known limits

- One expansion hop follows two linked documents. Longer chains depend on the planner's sub-questions.
- Entities match on their normalised name only, so "IBM" and "International Business Machines" stay separate.
- The two writes are not one transaction. A crash between them can leave a document in PostgreSQL only.
