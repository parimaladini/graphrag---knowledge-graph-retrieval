import pytest

from app.ingestion import coref, pipeline, relations
from app.ingestion.chunker import chunk_text
from app.ingestion.coref import Resolution, Resolutions
from app.ingestion.entities import merge_aliases, normalise
from app.ingestion.relations import ExtractedRelation, ExtractedRelations
from app.llm import llm
from app.models import Entity


def facts(title: str, *texts: str) -> set[tuple[str, str, str]]:
    chunks, _ = pipeline.analyse(title, list(texts))
    return {(r.source, r.type, r.target) for c in chunks for r in c.relations}


def test_chunks_keep_whole_sentences_and_all_text():
    text = "# Heading\n\n" + " ".join(f"Sentence number {i} is right here." for i in range(40))
    chunks = chunk_text(text, max_words=30)
    assert len(chunks) > 1
    assert all(c.endswith(".") and len(c.split()) <= 30 for c in chunks)
    assert " ".join(chunks).count("Sentence number") == 40
    assert "Heading" not in " ".join(chunks)


def test_empty_document_is_refused():
    with pytest.raises(ValueError):
        pipeline.ingest("Empty", "   \n\n ")


@pytest.mark.parametrize("name", ["The Bexley Group", "Bexley Group's", "  bexley   group "])
def test_name_variants_share_a_key(name):
    assert normalise(name) == "bexley group"


def test_surname_joins_full_name_unless_ambiguous():
    def people(*names):
        return {normalise(n): Entity(normalise(n), n, "PERSON") for n in names}
    assert merge_aliases(people("Meera Rao", "Rao")) == {"rao": "meera rao"}
    assert merge_aliases(people("Meera Rao", "Arjun Rao", "Rao")) == {}


def test_pronoun_is_replaced_before_fact_extraction():
    found = facts("Ingrid Solvang", "Ingrid Solvang is an engineer. She founded Halden Robotics in 2014.")
    assert ("ingrid solvang", "FOUND", "halden robotics") in found


def test_passive_sentence_keeps_the_right_direction():
    found = facts("Halden Robotics", "Halden Robotics was founded by Ingrid Solvang.")
    assert ("ingrid solvang", "FOUND", "halden robotics") in found
    assert ("halden robotics", "FOUND", "ingrid solvang") not in found


def test_possessive_subject_gives_a_meaningful_relation():
    found = facts("Ingrid Solvang", "Ingrid Solvang is an engineer. Her supervisor was Tobias Renner.")
    assert ("ingrid solvang", "HAS_SUPERVISOR", "tobias renner") in found


def test_generic_subject_means_the_documents_organisation():
    found = facts("Quillon Laboratory", "Quillon Laboratory studies optics. The laboratory is funded by the Verrin Foundation.")
    assert ("verrin foundation", "FUND", "quillon laboratory") in found


def test_llm_coref_only_accepts_names_from_the_document(monkeypatch):
    monkeypatch.setattr(type(llm), "enabled", property(lambda self: True))
    monkeypatch.setattr(llm, "parse", lambda **_: Resolutions(resolutions=[
        Resolution(marker=1, name="Ingrid Solvang"),
        Resolution(marker=2, name="Someone Invented"),
        Resolution(marker=99, name="Ingrid Solvang"),
    ]))
    text, method = coref.resolve("Ingrid Solvang skis. She won. He lost.", "Skiing")
    assert method == "llm"
    assert text == "Ingrid Solvang skis. Ingrid Solvang won. He lost."


def test_llm_relations_only_join_known_entities(monkeypatch):
    monkeypatch.setattr(llm, "parse", lambda **_: ExtractedRelations(relations=[
        ExtractedRelation(source="Ingrid", relation="works at", target="Halden"),
        ExtractedRelation(source="Ingrid", relation="owns", target="The Moon"),
    ]))
    entities = [Entity("ingrid", "Ingrid", "PERSON"), Entity("halden", "Halden", "ORG")]
    assert [(r.source, r.type, r.target) for r in relations.with_llm("text", entities)] == [("ingrid", "WORKS_AT", "halden")]


def test_failed_llm_call_falls_back_to_rules(monkeypatch):
    monkeypatch.setattr(type(llm), "enabled", property(lambda self: True))
    monkeypatch.setattr(llm, "parse", lambda **_: None)
    assert ("ingrid solvang", "FOUND", "halden robotics") in facts(
        "Halden Robotics", "Ingrid Solvang founded Halden Robotics.")
