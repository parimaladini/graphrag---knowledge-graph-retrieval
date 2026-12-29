"""Settings, read from environment variables or a local .env file."""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_dsn: str = "postgresql://graphrag:graphrag-local@localhost:5433/graphrag"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "graphrag-local"

    # auto: use Claude when an API key is set, otherwise the offline fallbacks.
    # claude: always use Claude (also picks up an `ant auth login` profile).
    # offline: never call an LLM.
    llm_mode: Literal["auto", "claude", "offline"] = "auto"
    llm_model: str = "claude-opus-5-6"
    anthropic_api_key: str = ""

    spacy_model: str = "en_core_web_sm"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: str = ""

    chunk_words: int = 110
    max_upload_bytes: int = 2_000_000

    # Retrieval
    vector_k: int = 12          # candidates from pgvector per query
    graph_k: int = 8            # candidates from Neo4j per query
    beam_width: int = 3         # first-hop chunks expanded through the graph
    paths_per_beam: int = 4     # second-hop chunks kept per first-hop chunk
    vector_reserved: int = 2    # places always given to the best vector hits
    max_entity_degree: int = 40 # ignore hub entities such as "United States"
    final_k: int = 5            # chunks handed to the answer step


@lru_cache
def get_settings() -> Settings:
    return Settings()
