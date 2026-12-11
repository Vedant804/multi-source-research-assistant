import logging
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import UNTRUSTED_NOTE, all_evidence, content_to_text, evidence_text, source_kind
from app.agents.events import emit
from app.agents.relevance import filter_evidence
from app.agents.state import ResearchState
from app.llm import get_llm

logger = logging.getLogger(__name__)

SYSTEM = f"""You are the Research Agent. Synthesize the workers' findings into a coherent, well-organized draft answer.
Rules:
- Use ONLY the provided findings and evidence. Never invent facts, numbers, or evidence IDs.
- Cite every factual claim inline with evidence IDs in square brackets. Put ONE ID per bracket,
  like [W1][D2][F3], never [W1, D2].
- When an uploaded document [D#] makes a numeric claim and data analysis [F#] covers the same metric,
  compare them explicitly. If they disagree, say so clearly and trust the data analysis.
- For rankings (highest, lowest, best, fastest, slowest), compare EVERY model/group in the data. Never say
  one beats "all" or "the alternatives" unless that is true for every one.
- For laws and regulations, take dates, deadlines and obligations from sources marked OFFICIAL (for example
  EUR-Lex or European Commission pages) and cite them. Use other web sources only for context; if one
  disagrees with an official source, say so and follow the official source.
- Explicitly point out conflicts between sources and gaps where evidence is missing.
- Write in markdown. Be thorough but not padded.
- {UNTRUSTED_NOTE}"""

OTHER_CHARS = 600  # data results are never cut (see evidence_text)


def _findings(title: str, findings: list[dict]) -> str:
    if not findings:
        return ""
    body = "\n".join(f"- Task: {f['question']}\n  Finding: {f['summary']}" for f in findings)
    return f"### {title}\n{body}\n"


EVIDENCE_KEYS = {"web_evidence": "web_findings", "rag_evidence": "rag_findings", "data_evidence": "data_findings"}


def _keep_relevant(state: ResearchState, kept_ids: set[str]) -> dict:
    """Filtered evidence and findings for every worker. A worker's finding is dropped when none of the
    evidence it was based on is relevant (data summaries are shared by all data tasks: task_id '*')."""
    out = {}
    for ev_key, f_key in EVIDENCE_KEYS.items():
        kept = [e for e in state.get(ev_key, []) if e["id"] in kept_ids]
        tasks = {e["task_id"] for e in kept}
        out[ev_key] = kept
        out[f_key] = [f for f in state.get(f_key, []) if f["task_id"] in tasks or ("*" in tasks)]
    return out


async def research_agent_node(state: ResearchState):
    emit(agent="research_agent", status="running", message="Checking which evidence is relevant…")

    collected = {
        "web": len(state.get("web_evidence", [])),
        "document": len(state.get("rag_evidence", [])),
        "data": len(state.get("data_evidence", [])),
    }
    relevant, why = await filter_evidence(state["query"], all_evidence(state))
    update = _keep_relevant(state, {e["id"] for e in relevant})
    update["relevance"] = {"collected": collected, "kept": len(relevant), "note": why}
    if not relevant:
        emit(agent="research_agent", status="done", message=f"No relevant evidence ({why}); nothing to draft")
        return {**update, "draft": ""}
    state = {**state, **update}
    emit(agent="research_agent", status="running", message=f"Relevance: {why}. Synthesizing findings…")

    evidence = all_evidence(state)
    index = "\n".join(
        f"[{e['id']}] ({source_kind(e)}) {e['title']}: {evidence_text(e, OTHER_CHARS)}"
        for e in evidence
    ) or "(no evidence)"
    findings = (
        _findings("Web findings", state.get("web_findings", []))
        + _findings("Document findings", state.get("rag_findings", []))
        + _findings("Data-analysis findings", state.get("data_findings", []))
    ) or "(no findings)"

    msgs = [
        SystemMessage(content=SYSTEM),
        HumanMessage(
            content=(
                f"Today's date: {date.today().isoformat()}. Use it only to tell whether laws, deadlines or "
                "announced events are past or upcoming. Do not comment on other dates.\n"
                f"User query: {state['query']}\n"
                f"Objective: {state['plan']['objective']}\n\n"
                f"## Worker findings\n{findings}\n\n## Evidence index\n{index}"
            )
        ),
    ]

    message = f"Draft synthesized from {len(evidence)} evidence items"
    try:
        resp = await get_llm(0.2).ainvoke(msgs)
        draft = content_to_text(resp.content)
        if not draft.strip():
            raise ValueError("empty synthesis")
    except Exception:
        # Don't lose the run: hand the raw worker findings on to the fact-checker / report writer.
        logger.exception("Research synthesis failed; falling back to raw worker findings")
        draft = (
            "## Findings (not synthesized)\n\n" + findings
            if findings != "(no findings)"
            else "No findings were available for this query."
        )
        message = "Synthesis failed (LLM unavailable); passing the raw worker findings on"

    emit(agent="research_agent", status="done", message=message)
    return {**update, "draft": draft}