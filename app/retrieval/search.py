"""Hybrid retrieval.

1. Vector searches and entity look-ups run in parallel.
2. The cross-encoder ranks everything found so far.
3. The best few chunks are expanded one hop through the graph.
4. The cross-encoder scores each two-chunk path *as a pair*. A second-hop chunk
   often shares no words with the question, so scored alone it would be dropped.
5. A few places are reserved (see `reserved_chunks`), then paths and single chunks
   compete for the rest."""
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations

from app import ml
from app.config import get_settings
from app.models import Hit
from app.retrieval.planner import Plan, make_plan
from app.stores.graph import graph_store
from app.stores.vector import vector_store

_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="search")


@dataclass
class Result:
    hits: list[Hit]
    plan: Plan | None = None
    steps: list[dict] = field(default_factory=list)
    fact_paths: list[dict] = field(default_factory=list)
    ms: int = 0


def passage(hit: Hit) -> str:
    return f"{hit.title}. {hit.text}"


def vector_only(corpus: str, question: str, k: int, rerank: bool = False) -> Result:
    """Standard RAG, for comparison. Optionally with the same re-ranker."""
    start = time.perf_counter()
    s = get_settings()
    hits = vector_store.search(corpus, ml.embed_query(question), s.vector_k if rerank else k)
    if rerank:
        for hit, score in zip(hits, ml.rerank_scores(question, [passage(h) for h in hits])):
            hit.score = score
        hits.sort(key=lambda h: -h.score)
    return Result(hits[:k], ms=_ms(start))


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _timed(kind: str, label: str, run) -> tuple[dict, list]:
    start = time.perf_counter()
    rows = run()
    return {"kind": kind, "label": label, "found": len(rows), "ms": _ms(start)}, rows


def hybrid(corpus: str, question: str, k: int | None = None) -> Result:
    start = time.perf_counter()
    s = get_settings()
    k = k or s.final_k
    plan = make_plan(corpus, question)
    result = Result([], plan)

    # 1. Fan out
    vector_jobs = [
        _pool.submit(_timed, "vector", q,
                     lambda q=q: vector_store.search(corpus, ml.embed_query(q), s.vector_k))
        for q in plan.searches
    ]
    graph_jobs = [
        _pool.submit(_timed, "graph", f"mentions of {e['name']}",
                     lambda e=e: graph_store.chunks_about(corpus, [e["key"]], s.graph_k))
        for e in plan.entities if e["degree"] <= s.max_entity_degree
    ]
    path_jobs = [
        _pool.submit(_timed, "graph", f"facts linking {a['name']} and {b['name']}",
                     lambda a=a, b=b: graph_store.path_between(corpus, a["key"], b["key"]))
        for a, b in list(combinations(plan.entities, 2))[:3]
    ]

    # 2. Merge and rank
    found: dict[int, Hit] = {}
    rankings: list[list[int]] = []  # chunk ids per vector search, best first
    for job in vector_jobs:
        step, hits = job.result()
        result.steps.append(step)
        rankings.append([h.chunk_id for h in hits])
        for hit in hits:
            found.setdefault(hit.chunk_id, hit)
    graph_ids: dict[int, str | None] = {}
    for job in graph_jobs:
        step, rows = job.result()
        result.steps.append(step)
        for row in rows:
            graph_ids.setdefault(row["chunk_id"], row["via"])
    for job in path_jobs:
        step, rows = job.result()
        if rows:
            result.steps.append(step)
            result.fact_paths.extend(rows)
            for row in rows:
                graph_ids.setdefault(row["chunk_id"], None)
    _add_from_graph(found, graph_ids)
    if not found:
        result.ms = _ms(start)
        return result
    singles = list(found.values())
    for hit, score in zip(singles, ml.rerank_scores(question, [passage(h) for h in singles])):
        hit.score = score
    singles.sort(key=lambda h: -h.score)

    # 3. Expand the best chunks through shared entities
    beam = singles[:s.beam_width]
    step, rows = _timed("graph", f"one hop from the top {len(beam)} chunks",
                        lambda: graph_store.neighbours([h.chunk_id for h in beam],
                                                       s.max_entity_degree, s.paths_per_beam))
    result.steps.append(step)
    _add_from_graph(found, {r["chunk_id"]: r["via"] for r in rows})

    # 4. Score paths as pairs
    pairs = [(found[r["from_id"]], found[r["chunk_id"]], r["via"]) for r in rows if r["chunk_id"] in found]
    pair_start = time.perf_counter()
    scores = ml.rerank_scores(question, [f"{passage(a)} {passage(b)}" for a, b, _ in pairs])
    result.steps.append({"kind": "rerank", "label": "cross-encoder on chunks and paths",
                         "found": len(singles) + len(pairs), "ms": _ms(pair_start)})

    # 5. Fill the final places
    reserved = [found[i] for i in reserved_chunks(plan.kind, rankings, s.vector_reserved)]
    result.hits = select(reserved, singles, list(zip(scores, pairs)), k)
    result.ms = _ms(start)
    return result


def _add_from_graph(found: dict[int, Hit], via: dict[int, str | None]) -> None:
    missing = vector_store.get_chunks([i for i in via if i not in found])
    found.update(missing)
    for chunk_id, name in via.items():
        if chunk_id in found:
            found[chunk_id].sources.add("graph")
            found[chunk_id].via = found[chunk_id].via or name


def reserved_chunks(kind: str, rankings: list[list[int]], top: int) -> list[int]:
    """Chunks that keep a place whatever the cross-encoder says.

    It prefers two chunks about the same thing, so on its own it can fill every
    place with one side of a comparison. Each extra search of a comparison covers
    one side, so its best hit is kept, along with the best hits for the question."""
    ids = [r[0] for r in rankings[1:] if r] if kind == "comparison" else []
    ids += rankings[0][:top] if rankings else []
    return list(dict.fromkeys(ids))


def select(reserved: list[Hit], singles: list[Hit],
           paths: list[tuple[float, tuple[Hit, Hit, str]]], k: int) -> list[Hit]:
    """Reserved chunks first, then paths and single chunks by score, up to k chunks."""
    chosen = {h.chunk_id: h for h in reserved[:k]}
    items = [(h.score, 1, (h,), None) for h in singles] + [(sc, 0, (a, b), v) for sc, (a, b, v) in paths]
    for _, _, hits, via in sorted(items, key=lambda i: (-i[0], i[1])):
        new = [h for h in hits if h.chunk_id not in chosen]
        if not new or len(chosen) + len(new) > k:
            continue
        for hit in new:
            chosen[hit.chunk_id] = hit
        if via and hits[1] in new:
            hits[1].via, hits[1].linked_from = via, hits[0].chunk_id
    return list(chosen.values())
