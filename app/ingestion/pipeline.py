"""Document -> chunks -> resolved text -> entities and relations -> both stores."""
import logging
import uuid
from dataclasses import dataclass

from app import ml
from app.config import get_settings
from app.ingestion import coref, relations
from app.ingestion.chunker import chunk_text
from app.ingestion.entities import entity_from_span, extract_spans, merge_aliases, normalise
from app.llm import llm
from app.models import Chunk, Entity
from app.stores.graph import graph_store
from app.stores.vector import vector_store

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    doc_id: str
    title: str
    chunks: int
    entities: int
    relations: int
    coref: str


def analyse(title: str, texts: list[str]) -> tuple[list[Chunk], str]:
    """Runs all language processing for one document. Touches no database."""
    chunks = [Chunk(ordinal=i, text=t) for i, t in enumerate(texts)]
    # Resolve pronouns over the whole document, so a name in an earlier chunk
    # can be found, then cut it back into the same chunks.
    separator = "\n\n"
    resolved, method = coref.resolve(separator.join(texts), title)
    parts = resolved.split(separator)
    if len(parts) != len(chunks):
        parts = texts
    found: dict[str, Entity] = {}
    parsed = []
    for chunk, part in zip(chunks, parts):
        chunk.resolved_text = part
        doc = ml.nlp()(part)
        spans = []
        for start, end, label in extract_spans(doc):
            entity = entity_from_span(doc, start, end, label)
            if entity:
                spans.append((start, end, entity))
                # Prefer a real NER label over the generic NAME
                if entity.key not in found or found[entity.key].type == "NAME":
                    found[entity.key] = entity
        parsed.append((doc, spans))

    subject = Entity(normalise(title), title, "TITLE")
    if subject.key:
        found.setdefault(subject.key, subject)
    aliases = merge_aliases(found)

    for chunk, (doc, spans) in zip(chunks, parsed):
        keyed = [(s, e, aliases.get(ent.key, ent.key)) for s, e, ent in spans]
        keys = dict.fromkeys(key for *_, key in keyed)
        if subject.key:
            keys.setdefault(subject.key)
        chunk.entities = [found[k] for k in keys]
        extracted = None
        if llm.enabled and len(chunk.entities) > 1:
            extracted = relations.with_llm(chunk.resolved_text, chunk.entities)
        chunk.relations = extracted if extracted is not None else relations.with_rules(doc, keyed)
    return chunks, method


def ingest(title: str, text: str, corpus: str = "demo", source: str = "") -> IngestResult:
    texts = chunk_text(text, get_settings().chunk_words)
    if not texts:
        raise ValueError("The document has no readable text.")
    chunks, method = analyse(title, texts)
    vectors = ml.embed_passages([f"{title}. {c.text}" for c in chunks])
    doc_id = str(uuid.uuid4())
    vector_store.add_document(doc_id, corpus, title, source, chunks, vectors)
    try:
        graph_store.add_document(doc_id, corpus, title, chunks)
    except Exception:
        # Two databases, no shared transaction: undo the first write.
        log.exception("Graph write failed, removing %s from PostgreSQL", doc_id)
        vector_store.delete_document(doc_id)
        raise
    return IngestResult(
        doc_id=doc_id, title=title, chunks=len(chunks),
        entities=len({e.key for c in chunks for e in c.entities}),
        relations=sum(len(c.relations) for c in chunks), coref=method,
    )


def delete(doc_id: str) -> bool:
    graph_store.delete_document(doc_id)
    return vector_store.delete_document(doc_id)
