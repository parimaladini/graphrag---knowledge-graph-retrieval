# GraphRAG

Question answering over your documents that combines **vector search** (PostgreSQL + pgvector) with a
**knowledge graph** (Neo4j). It is built for questions whose answer is spread over several documents,
where standard RAG often retrieves only half of the evidence.

![GraphRAG and standard RAG answering the same question side by side](docs/demo.jpg)

> **Who supervised the founder of Halden Robotics?**
> One document names the founder. Another names her supervisor and never mentions the company.
> With three sources each, standard RAG misses the second one. GraphRAG reaches it through the founder's name.

## Results

300 questions from [HotpotQA](https://hotpotqa.github.io/) over a pool of 2,960 Wikipedia paragraphs.
Each question needs two specific paragraphs. The table shows how often **both** were among the 5 retrieved.

| System | Both found | Bridge questions | Comparison questions | Median retrieval time |
|---|---|---|---|---|
| Standard RAG (vector) | 74.7% | 69.5% | 93.8% | 15 ms |
| Vector + re-ranker | 76.3% | 71.2% | 95.3% | 400 ms |
| **GraphRAG** | **90.7%** | **88.6%** | **98.4%** | 1,126 ms |

GraphRAG gains 16.0 percentage points over standard RAG (95% interval: 10.7 to 21.0).

- This measures **retrieval**, not the correctness of written answers.
- Settings were tuned on 100 separate questions. These 300 were run once, afterwards.
- GraphRAG is slower. Times are from a laptop CPU, mostly spent in the cross-encoder.
- Everything ran in offline mode, without an LLM.

Method and rules: [context/evaluation.md](context/evaluation.md). Raw output: [eval/results.json](eval/results.json).

## How it works

```mermaid
flowchart LR
  subgraph Ingestion
    D[Document] --> C[Chunks] --> R[Co-reference<br>LLM or rules] --> N[Entities<br>spaCy] --> F[Relations<br>LLM or rules]
  end
  C -- embeddings --> P[(PostgreSQL<br>pgvector)]
  F --> G[(Neo4j)]
  Q[Question] --> L[Query planner]
  L -- vector searches --> P
  L -- Cypher queries --> G
  P --> M[Merge and re-rank<br>cross-encoder]
  G --> M
  M -- one hop through<br>shared entities --> G
  M --> A[Answer with citations]
```

1. **Ingestion** replaces pronouns with the names they stand for, finds entities with spaCy, extracts
   facts between them, and stores text in PostgreSQL and the graph in Neo4j.
2. **The planner** splits a question into simpler searches and matches its names to graph entities.
3. **Retrieval** runs vector and graph queries in parallel, re-ranks the results, then follows the best
   ones to linked documents. Linked chunks are scored **as a pair**, because the second half of a
   multi-hop answer looks irrelevant on its own.
4. **The answer** cites its sources. The UI shows each step and the facts behind it.

More detail and the reasons behind the design: [context/architecture.md](context/architecture.md).

## Run it

You need Docker with about 2 GB of memory available.

```bash
docker compose --profile full up --build
```

Open <http://localhost:8000>, choose **Load sample documents**, and pick an example question. The first
start downloads about 150 MB of models. The sample companies and people are fictional.

### Using Claude

The project runs without an API key. Rules then handle planning and extraction, and answers quote the
closest sentences. With Claude it resolves references, extracts richer facts, breaks questions down and
writes the answers. Copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY`, and restart. API usage is billed
to your account, and document text is sent to the API.

### Development

Python 3.13, with the databases in Docker:

```bash
docker compose up -d --wait
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m uvicorn app.main:app --port 8000
```

Without Docker for the app, you can sign in instead of using a key. Set `LLM_MODE=claude` in `.env`, then:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Tests and benchmark:

```bash
python -m pytest                              # add -m "not integration" to skip the databases
python -m eval.benchmark --split test         # about 15 minutes on a laptop, no API key needed
python -m eval.benchmark --split test --answers 50   # also grades Claude's answers, paid API calls
```

## Project layout

```
app/ingestion   chunking, co-reference, entities, relations
app/retrieval   planner, hybrid search, answers
app/stores      PostgreSQL and Neo4j access
app/static      demo UI, plain HTML, CSS and JavaScript
eval            benchmark
context         feature specs, architecture, coding standards, evaluation rules
CLAUDE.md, .claude   instructions, agents and skills for working on this code with Claude Code
```

## Limits

- No login. Run it locally, or put authentication in front of it.
- Retrieval follows one link between documents. Longer chains depend on the planner's sub-questions.
- Different spellings of a name are not merged across documents.
- Tested on short English text.

## Credits

Benchmark data: HotpotQA (Yang et al., 2018), CC BY-SA 4.0, downloaded when the benchmark runs.
Models: `BAAI/bge-small-en-v1.5` and `ms-marco-MiniLM-L-6-v2`, run locally with ONNX.
