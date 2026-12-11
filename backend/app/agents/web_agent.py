import asyncio
import logging

from app.agents.common import summarize_task
from app.agents.events import emit, safe_agent
from app.agents.state import ResearchState
from app.services.websearch import web_search

logger = logging.getLogger(__name__)
NAME = "web_agent"


async def _search(question: str, context: str) -> list[dict]:
    """One failed search must not discard the results of the other queries."""
    try:
        return await web_search(question, context=context)
    except Exception:
        logger.exception("Web search failed for %r", question)
        return []


@safe_agent(NAME, {"web_evidence": [], "web_findings": []})
async def web_agent_node(state: ResearchState):
    tasks = [t for t in state["plan"]["tasks"] if t["agent"] == "web"]
    if not tasks:
        emit(agent=NAME, status="skipped", message="No web tasks planned")
        return {"web_evidence": [], "web_findings": []}

    emit(agent=NAME, status="running", message=f"Searching the web ({len(tasks)} queries)…")
    results = await asyncio.gather(*(_search(t["question"], state["query"]) for t in tasks))

    evidence, seen, n = [], set(), 1
    for t, items in zip(tasks, results):
        for it in items:
            if not it.get("url") or it["url"] in seen:
                continue
            seen.add(it["url"])
            evidence.append(
                {"id": f"W{n}", "type": "web", "title": it.get("title", ""), "ref": it["url"],
                 "content": it.get("content", ""), "task_id": t["id"], "official": bool(it.get("official"))}
            )
            n += 1

    n_official = sum(1 for e in evidence if e["official"])
    emit(
        agent=NAME,
        status="running",
        message=f"Reading {len(evidence)} sources" + (f" ({n_official} official)…" if n_official else "…"),
    )
    summaries = await asyncio.gather(
        *(summarize_task(t["question"], [e for e in evidence if e["task_id"] == t["id"]]) for t in tasks)
    )
    findings = [
        {"task_id": t["id"], "question": t["question"], "summary": s} for t, s in zip(tasks, summaries)
    ]

    emit(
        agent=NAME,
        status="done",
        message=f"Collected {len(evidence)} web sources",
        data={"sources": [{"id": e["id"], "title": e["title"], "ref": e["ref"]} for e in evidence]},
    )
    return {"web_evidence": evidence, "web_findings": findings}