"""End to end through the HTTP API, against real databases."""
import pytest
from fastapi.testclient import TestClient

from app import main
from app.stores.graph import graph_store
from app.stores.vector import vector_store

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def client():
    corpus, main.CORPUS = main.CORPUS, "pytest"
    with TestClient(main.app) as client:
        vector_store.clear("pytest")
        graph_store.clear("pytest")
        assert client.post("/api/documents/sample").json()["added"] == 12
        yield client
        vector_store.clear("pytest")
        graph_store.clear("pytest")
    main.CORPUS = corpus


def ask(client, question, mode="graph", k=5):
    response = client.post("/api/query", json={"question": question, "mode": mode, "k": k})
    assert response.status_code == 200, response.text
    return response.json()


def test_loading_samples_twice_adds_nothing(client):
    assert client.post("/api/documents/sample").json() == {"added": 0}


def test_answer_spread_over_two_documents(client):
    result = ask(client, "In which city is the warehouse with the largest Heron installation?", k=3)
    assert {"Heron", "Lindqvist"} <= {h["title"] for h in result["hits"]}
    assert "Malmö" in result["answer"]["text"]
    assert {s["kind"] for s in result["steps"]} == {"vector", "graph", "rerank"}
    assert result["graph"]["edges"]


def test_comparison_covers_both_sides(client):
    result = ask(client, "Which was founded first, Halden Robotics or Verrin Foundation?", k=3)
    assert result["plan"]["kind"] == "comparison"
    assert {"Halden Robotics", "Verrin Foundation"} <= {h["title"] for h in result["hits"]}


def test_vector_mode_uses_no_graph(client):
    result = ask(client, "Who directs the Quillon Laboratory?", mode="vector")
    assert result["plan"] is None and all(h["sources"] == ["vector"] for h in result["hits"])


def test_delete_removes_graph_data_but_keeps_shared_entities(client):
    added = client.post("/api/documents", json={
        "title": "Zephyrine Works", "text": "Zephyrine Works was bought by the Bexley Group."}).json()
    names = ["zephyrine works", "bexley group"]
    assert len(graph_store.find_entities("pytest", names)) == 2
    before = graph_store.stats("pytest")["relations"]
    assert client.delete(f"/api/documents/{added['doc_id']}").status_code == 204
    assert [e["key"] for e in graph_store.find_entities("pytest", names)] == ["bexley group"]
    assert graph_store.stats("pytest")["relations"] < before
    assert client.delete(f"/api/documents/{added['doc_id']}").status_code == 404


def test_failed_graph_write_leaves_nothing_behind(client, monkeypatch):
    def fail(*_):
        raise RuntimeError("neo4j is down")
    monkeypatch.setattr(graph_store, "add_document", fail)
    with pytest.raises(RuntimeError):
        client.post("/api/documents", json={"title": "Half Written", "text": "Some text here."})
    assert "Half Written" not in {d["title"] for d in client.get("/api/documents").json()}


@pytest.mark.parametrize("name, data, status", [
    ("notes.exe", b"hello", 415),
    ("broken.pdf", b"not a pdf", 422),
    ("empty.txt", b"  ", 422),
    ("big.txt", b"a" * 2_000_001, 413),
])
def test_bad_uploads_are_refused(client, name, data, status):
    response = client.post("/api/documents/upload", files={"file": (name, data)})
    assert response.status_code == status
    assert isinstance(response.json()["detail"], str)


def test_query_text_cannot_change_the_queries(client):
    before = client.get("/api/status").json()
    ask(client, "'}) DETACH DELETE n; DROP TABLE chunks; -- Halden Robotics")
    assert client.get("/api/status").json() == before
