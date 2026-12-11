import asyncio
import logging

from app.agents.common import summarize_task
from app.agents.events import emit, safe_agent
from app.agents.state import ResearchState
from app.config import settings
from app.llm import get_embeddings
from app.services.vectorstore import search_chunks

logger = logging.getLogger(__name__)
NAME = "rag_agent"
TOP_K = 5


async def _retrieve(session_id: str, question: str) -> list[dict]:
    """Embed one query and fetch its chunks; a failure only loses this task's passages."""
    try:
        # aembed_query uses the retrieval-QUERY task type (aembed_documents is for the stored chunks).
        vector = await get_embeddings().aembed_query(question)
        return await search_chunks(session_id, vector, k=TOP_K, min_score=settings.rag_min_score)
    except Exception:
        logger.exception("Retrieval failed for %r", question)
        return []


@safe_agent(NAME, {"rag_evidence": [], "rag_findings": []})
async def rag_agent_node(state: ResearchState):
    tasks = [t for t in state["plan"]["tasks"] if t["agent"] == "rag"]
    if not tasks:
        emit(agent=NAME, status="skipped", message="No document tasks planned")
        return {"rag_evidence": [], "rag_findings": []}

    emit(agent=NAME, status="running", message=f"Searching uploaded documents ({len(tasks)} queries)…")
    hits_per_task = await asyncio.gather(*(_retrieve(state["session_id"], t["question"]) for t in tasks))

    evidence, seen, n = [], set(), 1
    for t, hits in zip(tasks, hits_per_task):
        for h in hits:
            if h["id"] in seen:
                continue
            seen.add(h["id"])
            evidence.append(
                {"id": f"D{n}", "type": "document", "title": h["filename"],
                 "ref": f"{h['filename']} · chunk {h['chunk_index']}", "content": h["content"],
                 "score": round(float(h["score"]), 3), "task_id": t["id"]}
            )
            n += 1

    summaries = await asyncio.gather(
        *(summarize_task(t["question"], [e for e in evidence if e["task_id"] == t["id"]]) for t in tasks)
    )
    findings = [
        {"task_id": t["id"], "question": t["question"], "summary": s} for t, s in zip(tasks, summaries)
    ]

    message = (
        f"Retrieved {len(evidence)} passages"
        if evidence
        else "No passages were relevant enough to the question"
    )
    emit(
        agent=NAME,
        status="done",
        message=message,
        data={"sources": [{"id": e["id"], "title": e["title"], "ref": e["ref"]} for e in evidence]},
    )
    return {"rag_evidence": evidence, "rag_findings": findings}