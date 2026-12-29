"""HTTP API and the demo page."""
import io
import json
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import ml
from app.config import get_settings
from app.ingestion import pipeline
from app.llm import llm
from app.models import Hit
from app.retrieval.answer import write_answer
from app.retrieval.search import Result, hybrid, vector_only
from app.stores.graph import graph_store
from app.stores.vector import vector_store

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
CORPUS = "demo"


@asynccontextmanager
async def lifespan(_: FastAPI):
    vector_store.create_schema()
    graph_store.create_schema()
    ml.warm_up()
    yield
    vector_store.pool.close()
    graph_store.driver.close()


app = FastAPI(title="GraphRAG", version="1.0.0", lifespan=lifespan)

# Endpoints are plain functions, so FastAPI runs each in a worker thread and the
# blocking database and model calls never hold up the event loop.


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=500_000)


class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: Literal["graph", "vector"] = "graph"
    k: int = Field(default=5, ge=1, le=10)


def _hit(hit: Hit, number: int) -> dict:
    return {
        "number": number, "chunk_id": hit.chunk_id, "title": hit.title, "text": hit.text,
        "score": round(hit.score, 3), "sources": sorted(hit.sources), "via": hit.via,
        "linked_from": hit.linked_from,
    }


@app.get("/api/status")
def status() -> dict:
    s = get_settings()
    documents = vector_store.documents(CORPUS)
    return {
        "llm": llm.enabled, "model": s.llm_model if llm.enabled else None, "llm_error": llm.last_error,
        "documents": len(documents), "chunks": sum(d["chunks"] for d in documents),
        **graph_store.stats(CORPUS),
    }


@app.get("/api/documents")
def list_documents() -> list[dict]:
    return vector_store.documents(CORPUS)


def _ingest(title: str, text: str, source: str) -> dict:
    # PostgreSQL text columns cannot hold NUL characters.
    try:
        return asdict(pipeline.ingest(title.strip(), text.replace("\x00", ""), CORPUS, source))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/api/documents", status_code=201)
def add_document(body: DocumentIn) -> dict:
    return _ingest(body.title, body.text, "pasted")


@app.post("/api/documents/upload", status_code=201)
def upload_document(file: UploadFile) -> dict:
    limit = get_settings().max_upload_bytes
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The file is larger than {limit // 1_000_000} MB.")
    name = Path(file.filename or "document").name
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
        try:
            text = "\n\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
        except (PyPdfError, ValueError, KeyError) as e:
            raise HTTPException(422, "This PDF could not be read.") from e
    elif suffix in {".txt", ".md"}:
        text = data.decode("utf-8-sig", errors="replace")
    else:
        raise HTTPException(415, "Upload a .txt, .md or .pdf file.")
    return _ingest(Path(name).stem[:200] or "document", text, name)


@app.post("/api/documents/sample", status_code=201)
def load_sample() -> dict:
    """Loads the sample documents, skipping any that are already there."""
    present = {d["title"] for d in vector_store.documents(CORPUS)}
    added = 0
    for path in sorted((ROOT / "data" / "sample").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = re.match(r"# (.+)", text)
        title = title.group(1).strip() if title else path.stem
        if title not in present:
            _ingest(title, text, path.name)
            added += 1
    return {"added": added}


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str) -> None:
    if not any(d["id"] == doc_id for d in vector_store.documents(CORPUS)):
        raise HTTPException(404, "No such document.")
    pipeline.delete(doc_id)


@app.post("/api/query")
def query(body: QueryIn) -> dict:
    question = body.question.strip()
    if body.mode == "vector":
        result: Result = vector_only(CORPUS, question, body.k)
        facts, graph = [], {"nodes": [], "edges": []}
    else:
        result = hybrid(CORPUS, question, body.k)
        ids = [h.chunk_id for h in result.hits]
        facts, graph = graph_store.facts(ids), graph_store.subgraph(ids)
    answer = write_answer(question, result.hits, facts)
    plan = result.plan
    return {
        "question": question, "mode": body.mode, "answer": asdict(answer),
        "hits": [_hit(h, i) for i, h in enumerate(result.hits, 1)],
        "plan": plan and {"kind": plan.kind, "planner": plan.planner, "searches": plan.searches,
                          "entities": [e["name"] for e in plan.entities]},
        "steps": result.steps, "graph": graph, "retrieval_ms": result.ms, "llm_error": llm.last_error,
    }


@app.get("/api/benchmark")
def benchmark() -> dict | None:
    """The saved result of `python -m eval.benchmark`, or null before it has been run."""
    path = ROOT / "eval" / "results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
