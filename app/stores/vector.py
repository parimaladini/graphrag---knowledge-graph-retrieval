"""PostgreSQL + pgvector: documents, chunk text and embeddings."""
from functools import cached_property

import numpy as np
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings
from app.models import Chunk, Hit


class VectorStore:
    @cached_property
    def pool(self) -> ConnectionPool:
        import psycopg
        dsn = get_settings().postgres_dsn
        # The extension must exist before the vector type can be registered.
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        return ConnectionPool(
            dsn, min_size=1, max_size=8, open=True,
            configure=register_vector, kwargs={"row_factory": dict_row},
        )

    def create_schema(self) -> None:
        dim = int(get_settings().embedding_dim)
        with self.pool.connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id uuid PRIMARY KEY,
                    corpus text NOT NULL,
                    title text NOT NULL,
                    source text NOT NULL DEFAULT '',
                    created_at timestamptz NOT NULL DEFAULT now()
                )""")
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id bigserial PRIMARY KEY,
                    doc_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    ordinal int NOT NULL,
                    text text NOT NULL,
                    embedding vector({dim}) NOT NULL
                )""")
            conn.execute("CREATE INDEX IF NOT EXISTS documents_corpus ON documents (corpus)")
            conn.execute("CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (doc_id)")
            conn.execute("""
                CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks
                USING hnsw (embedding vector_cosine_ops)""")

    def add_document(self, doc_id: str, corpus: str, title: str, source: str,
                     chunks: list[Chunk], vectors: list[np.ndarray]) -> None:
        """Stores the document and sets the id of each chunk."""
        with self.pool.connection() as conn:
            conn.execute(
                "INSERT INTO documents (id, corpus, title, source) VALUES (%s, %s, %s, %s)",
                (doc_id, corpus, title, source),
            )
            for chunk, vector in zip(chunks, vectors, strict=True):
                row = conn.execute(
                    "INSERT INTO chunks (doc_id, ordinal, text, embedding) VALUES (%s, %s, %s, %s) RETURNING id",
                    (doc_id, chunk.ordinal, chunk.text, vector),
                ).fetchone()
                chunk.id = row["id"]

    def delete_document(self, doc_id: str) -> bool:
        with self.pool.connection() as conn:
            return conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,)).rowcount > 0

    def clear(self, corpus: str) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM documents WHERE corpus = %s", (corpus,))

    def documents(self, corpus: str) -> list[dict]:
        with self.pool.connection() as conn:
            return conn.execute("""
                SELECT d.id::text, d.title, d.source, count(c.id) AS chunks
                FROM documents d LEFT JOIN chunks c ON c.doc_id = d.id
                WHERE d.corpus = %s GROUP BY d.id ORDER BY d.title""", (corpus,)).fetchall()

    def search(self, corpus: str, vector: np.ndarray, k: int) -> list[Hit]:
        """Nearest chunks by cosine similarity."""
        with self.pool.connection() as conn:
            # Without this, an HNSW search filtered by corpus can return too few rows.
            conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            rows = conn.execute("""
                SELECT c.id, c.doc_id::text, d.title, c.text, 1 - (c.embedding <=> %(v)s) AS score
                FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE d.corpus = %(corpus)s
                ORDER BY c.embedding <=> %(v)s
                LIMIT %(k)s""", {"v": vector, "corpus": corpus, "k": k}).fetchall()
        return [Hit(r["id"], r["doc_id"], r["title"], r["text"], r["score"], {"vector"}) for r in rows]

    def get_chunks(self, ids: list[int]) -> dict[int, Hit]:
        if not ids:
            return {}
        with self.pool.connection() as conn:
            rows = conn.execute("""
                SELECT c.id, c.doc_id::text, d.title, c.text
                FROM chunks c JOIN documents d ON d.id = c.doc_id
                WHERE c.id = ANY(%s)""", (ids,)).fetchall()
        return {r["id"]: Hit(r["id"], r["doc_id"], r["title"], r["text"]) for r in rows}


vector_store = VectorStore()
