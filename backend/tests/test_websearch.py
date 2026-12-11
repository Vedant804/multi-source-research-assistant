import asyncio

import pytest

from app.services import websearch
from app.services.websearch import is_official, normalize_url, official_tiers, search_query

EU_QUESTION = "What changed in the EU AI Act on 2 December 2026?"


def test_eu_legal_question_gets_eur_lex_and_commission_first():
    tiers = official_tiers(EU_QUESTION)
    assert "eur-lex.europa.eu" in tiers[0] and "commission.europa.eu" in tiers[0]
    assert "europarl.europa.eu" in tiers[1]


@pytest.mark.parametrize(
    "question",
    ["Best laptop for students in 2026", "Can you help us compare churn models?", "What is the capital of France?"],
)
def test_non_legal_questions_get_no_official_search(question):
    assert official_tiers(question) == []


def test_pronoun_us_is_not_the_united_states():
    assert official_tiers("Tell us what the new law on drones says") == []
    assert official_tiers("US federal executive order on AI")[0][0] == "federalregister.gov"


def test_is_official_matches_subdomains_only():
    assert is_official("https://eur-lex.europa.eu/eli/reg/2024/1689/oj")
    assert is_official("https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai")
    assert not is_official("https://euaiact.com/blog")
    assert not is_official("https://fake-europa.eu/page")


def test_normalize_url_drops_cache_busting_and_tracking():
    url = "https://digital-strategy.ec.europa.eu/en/policies/ai?_cb=abc&utm_source=x&lang=en#top"
    assert normalize_url(url) == "https://digital-strategy.ec.europa.eu/en/policies/ai?lang=en"


def test_search_query_drops_planner_instructions():
    q = "What takes effect in the EU AI Act on December 2, 2026? Please check official EU sources and legal explainers."
    assert search_query(q) == "What takes effect in the EU AI Act on December 2, 2026?"
    assert search_query("Use the report.") == "Use the report."  # never empty


def test_web_search_puts_official_results_first_and_dedupes(monkeypatch):
    calls = []

    async def fake_search(query, max_results, domains=None):
        calls.append((query, tuple(domains or ())))
        if domains and "eur-lex.europa.eu" in domains:
            return [{"title": "AI Act page", "url": "https://digital-strategy.ec.europa.eu/en/ai?_cb=1", "content": "x"}]
        if domains:
            return [{"title": "EP press", "url": "https://www.europarl.europa.eu/news/x", "content": "y"}]
        return [
            {"title": "Blog", "url": "https://blog.example.com/ai-act", "content": "z"},
            {"title": "AI Act page", "url": "https://digital-strategy.ec.europa.eu/en/ai", "content": "x"},
        ]

    monkeypatch.setattr(websearch, "_search", fake_search)
    out = asyncio.run(websearch.web_search("AI Act changes? Please use official sources.", context=EU_QUESTION))

    assert [o["url"] for o in out] == [
        "https://digital-strategy.ec.europa.eu/en/ai",  # official, deduplicated
        "https://www.europarl.europa.eu/news/x",  # second tier, because the first found fewer than 2
        "https://blog.example.com/ai-act",
    ]
    assert [o["official"] for o in out] == [True, True, False]
    # The official search used the user's own question; the general one dropped the instruction.
    assert calls[0][0] == EU_QUESTION
    assert ("AI Act changes?", ()) in calls


def test_web_search_without_legal_topic_runs_one_search(monkeypatch):
    calls = []

    async def fake_search(query, max_results, domains=None):
        calls.append(domains)
        return []

    monkeypatch.setattr(websearch, "_search", fake_search)
    asyncio.run(websearch.web_search("best laptops 2026"))
    assert calls == [None]
