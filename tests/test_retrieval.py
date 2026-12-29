import pytest

from app.models import Hit
from app.retrieval import answer, planner, search
from app.retrieval.answer import LLMAnswer
from app.retrieval.planner import LLMPlan
from app.llm import llm


def hit(i: int, score: float = 0.0, text: str = "Some text.") -> Hit:
    return Hit(i, "doc", f"Title {i}", text, score)


def test_path_brings_in_a_second_chunk_that_scores_badly_alone():
    first, second, other = hit(1, 5), hit(2, -9), hit(3, 1)
    chosen = search.select([], [first, other, second], [(6.0, (first, second, "Tobias Renner"))], k=2)
    assert [h.chunk_id for h in chosen] == [1, 2]
    assert (second.via, second.linked_from) == ("Tobias Renner", 1)


def test_a_path_never_overfills_the_result():
    first, second, single = hit(1), hit(2), hit(3, 1)
    chosen = search.select([hit(4)], [single], [(9.0, (first, second, "x"))], k=2)
    assert [h.chunk_id for h in chosen] == [4, 3]


def test_comparison_reserves_a_place_for_each_side():
    rankings = [[1, 2, 3], [8, 1], [9, 2]]
    assert search.reserved_chunks("comparison", rankings, top=2) == [8, 9, 1, 2]
    assert search.reserved_chunks("multi_hop", rankings, top=2) == [1, 2]


@pytest.fixture
def graph_with(monkeypatch):
    def install(*names):
        known = {n.lower(): {"key": n.lower(), "name": n, "type": "ORG", "degree": 1} for n in names}
        monkeypatch.setattr(planner.graph_store, "find_entities",
                            lambda corpus, keys: [known[k] for k in keys if k in known])
    return install


def test_rule_planner_splits_a_comparison(graph_with):
    graph_with("Halden Robotics", "Castellan Freight")
    plan = planner.make_plan("demo", "Is Halden Robotics older than Castellan Freight?")
    assert plan.kind == "comparison"
    assert set(plan.searches[1:]) == {"Halden Robotics", "Castellan Freight"}


def test_longer_names_win_over_their_parts(graph_with):
    graph_with("New York City", "York")
    found = planner.link_entities("demo", "What is in New York City?")
    assert [e["name"] for e in found] == ["New York City"]


def test_llm_plan_always_keeps_the_original_question(graph_with, monkeypatch):
    graph_with()
    monkeypatch.setattr(llm, "parse", lambda **_: LLMPlan(kind="nonsense", searches=["a", " ", "b"], entities=[]))
    plan = planner.make_plan("demo", "Original question?")
    assert plan.searches == ["Original question?", "a", "b"] and plan.kind == "multi_hop"


def test_citations_to_missing_passages_are_dropped(monkeypatch):
    monkeypatch.setattr(type(llm), "enabled", property(lambda self: True))
    monkeypatch.setattr(llm, "parse", lambda **_: LLMAnswer(found=True, answer="Yes [1]", citations=[1, 7, 0]))
    assert answer.write_answer("Q?", [hit(1)], []).citations == [1]


def test_no_results_is_said_plainly():
    result = answer.write_answer("Q?", [], [])
    assert not result.found and "Nothing relevant" in result.text


def test_offline_answer_quotes_and_cites_the_source():
    hits = [hit(1, text="Bananas are yellow. The laboratory is in Coimbra.")]
    result = answer.write_answer("Where is the laboratory?", hits, [])
    assert "The laboratory is in Coimbra. [1]" in result.text and result.mode == "extractive"
