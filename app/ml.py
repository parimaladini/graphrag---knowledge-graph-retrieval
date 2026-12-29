"""Local models, loaded once on first use. ONNX runtime, so no PyTorch needed."""
from functools import lru_cache

import numpy as np

from app.config import get_settings


@lru_cache
def _embedder():
    from fastembed import TextEmbedding
    s = get_settings()
    return TextEmbedding(s.embedding_model, cache_dir=s.model_cache_dir or None)


@lru_cache
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    s = get_settings()
    return TextCrossEncoder(s.reranker_model, cache_dir=s.model_cache_dir or None)


@lru_cache
def nlp():
    import spacy
    return spacy.load(get_settings().spacy_model)


def embed_passages(texts: list[str]) -> list[np.ndarray]:
    return list(_embedder().embed(texts, batch_size=16))


def embed_query(text: str) -> np.ndarray:
    return next(iter(_embedder().query_embed(text)))


def rerank_scores(query: str, passages: list[str]) -> list[float]:
    """Cross-encoder relevance of each passage to the query (higher is better)."""
    if not passages:
        return []
    return [float(s) for s in _reranker().rerank(query, passages, batch_size=16)]


def warm_up() -> None:
    nlp()("warm up")
    embed_query("warm up")
    rerank_scores("warm up", ["warm up"])
