"""Small data types shared across the pipeline."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entity:
    key: str    # normalised form, used for matching
    name: str   # form shown to people
    type: str


@dataclass(frozen=True)
class Relation:
    source: str  # entity key
    type: str
    target: str  # entity key


@dataclass
class Chunk:
    ordinal: int
    text: str
    resolved_text: str = ""
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    id: int | None = None


@dataclass
class Hit:
    """A retrieved chunk plus how it was found."""
    chunk_id: int
    doc_id: str
    title: str
    text: str
    score: float = 0.0
    sources: set[str] = field(default_factory=set)
    via: str | None = None           # entity that linked it to another chunk
    linked_from: int | None = None   # first-hop chunk on that path
