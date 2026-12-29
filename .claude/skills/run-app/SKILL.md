---
name: run-app
description: Start the GraphRAG databases, API and demo UI locally and check that they work. Use when asked to run, start, demo or try the app.
---
1. Docker must be running: `docker info`. If not, ask the user to start Docker Desktop.
2. `docker compose up -d --wait`
3. `python -m uvicorn app.main:app --port 8000`, in the background. The first start downloads about 150 MB of models.
4. Wait for `http://localhost:8000/api/status` to answer. It reports whether an LLM is in use.
5. If there are no documents, `POST /api/documents/sample` loads the samples.
6. Ask one multi-document question in the UI and check that the sources include a chunk marked
   as reached from another one.

If it fails, look at `docker compose ps` and `docker compose logs --tail 50` first. Ports used: 5433, 7474, 7687, 8000.
Do not run `docker compose down -v` unless the user asks: it deletes every ingested document.
