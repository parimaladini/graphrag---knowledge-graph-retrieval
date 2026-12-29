"""Entity extraction with spaCy NER, topped up with runs of proper nouns.

The small spaCy model often misses product and project names, so consecutive
proper nouns that NER did not label are kept as type NAME."""
import re

from app import ml
from app.models import Entity

IGNORED_TYPES = {"DATE", "TIME", "CARDINAL", "ORDINAL", "PERCENT", "MONEY", "QUANTITY", "LANGUAGE"}


def normalise(name: str) -> str:
    key = re.sub(r"['’]s?$", "", name.strip().lower())
    key = re.sub(r"[^\w\s]", " ", key)
    key = re.sub(r"\s+", " ", key).strip()
    return re.sub(r"^(the|a|an) ", "", key)


def _clean(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip(" \t\n\"'“”‘’.,;:()[]")
    name = re.sub(r"['’]s$", "", name)
    return re.sub(r"^(The|the|A|a|An|an) ", "", name)


def extract_spans(doc) -> list[tuple[int, int, str]]:
    """(start token, end token, type) for each mention, without overlaps."""
    spans = [(e.start, e.end, e.label_) for e in doc.ents if e.label_ not in IGNORED_TYPES]
    taken = {i for e in doc.ents for i in range(e.start, e.end)}
    i = 0
    while i < len(doc):
        j = i
        while j < len(doc) and doc[j].pos_ == "PROPN" and j not in taken:
            j += 1
        if j > i:
            if any(t.text[:1].isupper() for t in doc[i:j]):
                spans.append((i, j, "NAME"))
            i = j
        else:
            i += 1
    return sorted(spans)


def merge_aliases(entities: dict[str, Entity]) -> dict[str, str]:
    """Maps short person names to the full name seen in the same document
    ("Rao" -> "Meera Rao"). Skipped when two people share the surname."""
    people = [e.key for e in entities.values() if e.type == "PERSON" and " " in e.key]
    aliases = {}
    for entity in entities.values():
        if " " in entity.key or entity.type not in {"PERSON", "NAME", "ORG", "GPE"}:
            continue
        matches = [p for p in people if entity.key in (p.split()[0], p.split()[-1])]
        if len(matches) == 1:
            aliases[entity.key] = matches[0]
    return aliases


def entity_from_span(doc, start: int, end: int, label: str) -> Entity | None:
    name = _clean(doc[start:end].text)
    key = normalise(name)
    if len(key) < 2 or key.isdigit():
        return None
    return Entity(key=key, name=name, type=label)
