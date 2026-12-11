import asyncio

from app.agents import relevance
from app.agents.relevance import apply_relevance, entities_found, filter_evidence, named_entities

ZORVEX = "What was the churn rate at Zorvex Telecom's Pune branch in March 2026?"


def item(id_, type_, content, title="t"):
    return {"id": id_, "type": type_, "title": title, "ref": "r", "content": content, "task_id": "t1"}


def test_named_entities_skip_sentence_start_months_and_generic_words():
    assert named_entities(ZORVEX) == [["zorvex", "telecom"], ["pune"]]
    assert named_entities("What changed in the EU AI Act on 2 December 2026?") == []
    assert named_entities("Explain how transformers work") == []
    assert named_entities("Compare Full-FT, LoRA and QLoRA") == [["full-ft"], ["lora"], ["qlora"]]


def test_entity_must_appear_somewhere():
    churn = [item("D1", "document", "ChurnGuard telecom churn project, Jan-Mar 2026"),
             item("F1", "data", "mean recall per model")]
    assert not entities_found(ZORVEX, churn)
    assert entities_found(ZORVEX, churn + [item("W1", "web", "Zorvex Telecom opened a branch")])
    # Every word of a name must be in the same item: "Telecom" alone is not "Zorvex Telecom".
    assert not entities_found("Revenue of Zorvex Telecom in 2025?", [item("W1", "web", "a telecom report")])


def test_questions_without_names_are_not_blocked():
    assert entities_found("which model has the best recall?", [item("F1", "data", "x")])


def test_model_never_removes_data_results():
    ev = [item("D1", "document", "a"), item("D2", "document", "b"), item("F1", "data", "c"), item("W1", "web", "d")]
    assert [e["id"] for e in apply_relevance(ev, {"D2"})] == ["D2", "F1"]
    assert apply_relevance(ev, None) == ev  # relevance call failed: keep everything


def test_zorvex_gives_no_evidence_without_calling_the_model(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("model must not be called")

    monkeypatch.setattr(relevance, "relevant_ids", boom)
    ev = [item("D1", "document", "ChurnGuard churn project"), item("F1", "data", "mean recall per model")]
    kept, why = asyncio.run(filter_evidence(ZORVEX, ev))
    assert kept == [] and "Zorvex Telecom" in why


def test_only_text_items_are_sent_to_the_model(monkeypatch):
    seen = {}

    async def fake(query, items):
        seen["ids"] = [e["id"] for e in items]
        return set()

    monkeypatch.setattr(relevance, "relevant_ids", fake)
    ev = [item("D1", "document", "a"), item("F1", "data", "b")]
    kept, _ = asyncio.run(filter_evidence("which model is best?", ev))
    assert seen["ids"] == ["D1"]
    assert [e["id"] for e in kept] == ["F1"]


def test_table_mentions_finds_single_row_names():
    import pandas as pd
    from app.agents.relevance import table_mentions

    df = pd.DataFrame({"run_id": ["RUN-007", "RUN-008"], "base_model": ["Llama-3-8B", "Phi-3-mini"], "acc": [0.8, 0.4]})
    q = "What was the accuracy of RUN-008 on Phi-3-mini?"
    names = table_mentions(df, q)
    assert set(names) == {"run-008", "phi-3-mini"}
    item = {"id": "F1", "type": "data", "title": "mean acc", "ref": "t.csv", "content": "aggregates only", "names": names}
    assert entities_found(q, [item])
    assert table_mentions(df, "Churn at Zorvex Telecom's Pune branch?") == []
