"""Neo4j: the knowledge graph.

(:Chunk)-[:MENTIONS]->(:Entity)          which chunk talks about what
(:Entity)-[:RELATES {type, chunk_id}]->(:Entity)   facts, with their source chunk

Every query is a fixed, parameterised Cypher template. Neither users nor the LLM
planner can supply Cypher text."""
from functools import cached_property

from neo4j import GraphDatabase

from app.config import get_settings
from app.models import Chunk


class GraphStore:
    @cached_property
    def driver(self):
        s = get_settings()
        return GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))

    def _run(self, query: str, **params) -> list[dict]:
        records, _, _ = self.driver.execute_query(query, parameters_=params)
        return [r.data() for r in records]

    def create_schema(self) -> None:
        self._run("CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE")
        self._run("CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE")
        self._run("CREATE INDEX entity_corpus IF NOT EXISTS FOR (e:Entity) ON (e.corpus)")
        self._run("CREATE INDEX chunk_corpus IF NOT EXISTS FOR (c:Chunk) ON (c.corpus)")
        self._run("CREATE INDEX chunk_doc IF NOT EXISTS FOR (c:Chunk) ON (c.doc_id)")

    def add_document(self, doc_id: str, corpus: str, title: str, chunks: list[Chunk]) -> None:
        def entity_id(key: str) -> str:
            return f"{corpus}|{key}"

        mentions = [
            {"chunk": c.id, "id": entity_id(e.key), "key": e.key, "name": e.name, "type": e.type}
            for c in chunks for e in c.entities
        ]
        relations = [
            {"chunk": c.id, "source": entity_id(r.source), "target": entity_id(r.target), "type": r.type}
            for c in chunks for r in c.relations
        ]

        def work(tx):
            tx.run("""
                UNWIND $ids AS id
                CREATE (:Chunk {id: id, doc_id: $doc_id, corpus: $corpus, title: $title})
                """, ids=[c.id for c in chunks], doc_id=doc_id, corpus=corpus, title=title).consume()
            tx.run("""
                UNWIND $rows AS row
                MERGE (e:Entity {id: row.id})
                  ON CREATE SET e.key = row.key, e.name = row.name, e.type = row.type, e.corpus = $corpus
                WITH e, row
                MATCH (c:Chunk {id: row.chunk})
                MERGE (c)-[:MENTIONS]->(e)
                """, rows=mentions, corpus=corpus).consume()
            tx.run("""
                UNWIND $rows AS row
                MATCH (a:Entity {id: row.source}), (b:Entity {id: row.target})
                MERGE (a)-[:RELATES {type: row.type, chunk_id: row.chunk}]->(b)
                """, rows=relations).consume()

        with self.driver.session() as session:
            session.execute_write(work)

    def delete_document(self, doc_id: str) -> None:
        def work(tx):
            ids = [r["id"] for r in tx.run("MATCH (c:Chunk {doc_id: $d}) RETURN c.id AS id", d=doc_id)]
            tx.run("""
                MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE c.id IN $ids
                WITH collect(DISTINCT e) AS entities
                UNWIND entities AS e
                OPTIONAL MATCH (e)-[r:RELATES]-() WHERE r.chunk_id IN $ids
                DELETE r
                WITH DISTINCT e
                WHERE NOT EXISTS { MATCH (e)<-[:MENTIONS]-(o:Chunk) WHERE NOT o.id IN $ids }
                DETACH DELETE e
                """, ids=ids).consume()
            tx.run("MATCH (c:Chunk {doc_id: $d}) DETACH DELETE c", d=doc_id).consume()

        with self.driver.session() as session:
            session.execute_write(work)

    def clear(self, corpus: str) -> None:
        for label in ("Chunk", "Entity"):
            while self._run(f"""
                MATCH (n:{label} {{corpus: $c}}) WITH n LIMIT 2000
                DETACH DELETE n RETURN count(*) AS n""", c=corpus)[0]["n"]:
                pass

    def find_entities(self, corpus: str, keys: list[str]) -> list[dict]:
        """Which of these candidate names exist in the graph."""
        return self._run("""
            UNWIND $ids AS id
            MATCH (e:Entity {id: id})
            RETURN DISTINCT e.key AS key, e.name AS name, e.type AS type,
                   COUNT { (e)<-[:MENTIONS]-() } AS degree
            """, ids=[f"{corpus}|{k}" for k in keys])

    def chunks_about(self, corpus: str, keys: list[str], limit: int) -> list[dict]:
        """Chunks that mention these entities. Rare entities count for more."""
        return self._run("""
            UNWIND $ids AS id
            MATCH (e:Entity {id: id})<-[:MENTIONS]-(c:Chunk)
            WITH c, e, COUNT { (e)<-[:MENTIONS]-() } AS degree
            RETURN c.id AS chunk_id, sum(1.0 / log(2 + degree)) AS score, collect(e.name)[0] AS via
            ORDER BY score DESC, chunk_id LIMIT $limit
            """, ids=[f"{corpus}|{k}" for k in keys], limit=limit)

    def neighbours(self, chunk_ids: list[int], max_degree: int, per_chunk: int) -> list[dict]:
        """One hop through a shared entity: (chunk)->(entity)<-(another chunk).

        A fact linking the entity in either chunk adds weight. Very common
        entities are skipped because they connect everything to everything."""
        return self._run("""
            UNWIND $ids AS id
            MATCH (a:Chunk {id: id})-[:MENTIONS]->(e:Entity)
            WITH a, e, COUNT { (e)<-[:MENTIONS]-() } AS degree
            WHERE degree > 1 AND degree <= $max_degree
            MATCH (e)<-[:MENTIONS]-(b:Chunk)
            WHERE b <> a
            WITH a, b, e, degree,
                 CASE WHEN toLower(b.title) = toLower(e.name) THEN 1.0 ELSE 0.0 END AS about,
                 CASE WHEN EXISTS { MATCH (e)-[r:RELATES]-() WHERE r.chunk_id IN [a.id, b.id] }
                      THEN 0.3 ELSE 0.0 END AS fact
            WITH a, b, e, (1.0 + about + fact) / log(2 + degree) AS weight
            ORDER BY weight DESC
            WITH a, b, sum(weight) AS score, collect(e.name)[0] AS via
            ORDER BY score DESC, b.id
            WITH a, collect({chunk_id: b.id, score: score, via: via})[..$per_chunk] AS found
            UNWIND found AS f
            RETURN a.id AS from_id, f.chunk_id AS chunk_id, f.score AS score, f.via AS via
            """, ids=chunk_ids, max_degree=max_degree, per_chunk=per_chunk)

    def path_between(self, corpus: str, source: str, target: str) -> list[dict]:
        """Shortest chain of facts between two entities, up to three steps."""
        return self._run("""
            MATCH (a:Entity {id: $a}), (b:Entity {id: $b})
            MATCH p = shortestPath((a)-[:RELATES*..3]-(b))
            UNWIND relationships(p) AS r
            RETURN startNode(r).name AS source, r.type AS type, endNode(r).name AS target, r.chunk_id AS chunk_id
            """, a=f"{corpus}|{source}", b=f"{corpus}|{target}")

    def facts(self, chunk_ids: list[int]) -> list[dict]:
        return self._run("""
            MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE r.chunk_id IN $ids
            RETURN a.name AS source, r.type AS type, b.name AS target, r.chunk_id AS chunk_id
            ORDER BY chunk_id, source, type LIMIT 60
            """, ids=chunk_ids)

    def subgraph(self, chunk_ids: list[int]) -> dict:
        """Entities in these chunks and the facts between them, for drawing."""
        nodes = self._run("""
            MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE c.id IN $ids
            RETURN e.key AS key, e.name AS name, e.type AS type, collect(c.id) AS chunk_ids
            """, ids=chunk_ids)
        edges = self._run("""
            MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE r.chunk_id IN $ids
            RETURN DISTINCT a.key AS source, b.key AS target, r.type AS type, r.chunk_id AS chunk_id
            """, ids=chunk_ids)
        return {"nodes": nodes, "edges": edges}

    def stats(self, corpus: str) -> dict:
        return self._run("""
            RETURN COUNT { MATCH (e:Entity {corpus: $c}) } AS entities,
                   COUNT { MATCH (:Entity {corpus: $c})-[:RELATES]->() } AS relations
            """, c=corpus)[0]


graph_store = GraphStore()
