from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import evidence_block
from app.agents.events import emit, safe_agent
from app.agents.state import ResearchState
from app.llm import structured
from app.schemas import FactCheckResult

SYSTEM = """You are the Fact Checker. Verify the draft against the evidence.
1. Extract the 5-15 most important factual claims (numbers, dates, causal or comparative statements).
2. For each, decide: "supported" (evidence clearly states it), "partial" (evidence is weaker/narrower than claimed),
   or "unsupported" (no evidence, or contradicted). List the evidence IDs you checked.
3. Produce corrected_draft: the same draft with unsupported claims removed, partial claims qualified with
   appropriate hedging, and all valid [ID] citations preserved (one ID per bracket, like [W1][D2]). Do not add new facts.
4. confidence: 0-1 overall reliability of the corrected draft.
Extra rules:
- A claim that comes only from an uploaded document [D#] and concerns numbers that data evidence [F#] could confirm
  is "partial" unless the data evidence confirms it. If the data evidence contradicts it, mark it "unsupported",
  remove it from corrected_draft, and state the discrepancy explicitly in the draft.
- If no evidence at all covers a claim, mark it "unsupported". Never mark a claim "supported" just because the draft cites it."""

MAX_EVIDENCE = 60


def _prioritized(state: ResearchState) -> list[dict]:
    """Data and document evidence first, so web results can never push them out of the context window."""
    items = (
        state.get("data_evidence", [])
        + state.get("rag_evidence", [])
        + state.get("web_evidence", [])
    )
    return items[:MAX_EVIDENCE]


@safe_agent("fact_checker", {"fact_check": {"claims": [], "confidence": 0.0}})
async def fact_checker_node(state: ResearchState):
    emit(agent="fact_checker", status="running", message="Verifying claims against the evidence…")

    evidence = _prioritized(state)
    draft = state["draft"]

    if not evidence:
        emit(
            agent="fact_checker",
            status="done",
            message="No evidence to verify against; draft passed through with caveat",
            data={"claims": [], "confidence": 0.0},
        )
        return {
            "verified_draft": draft,
            "fact_check": {"claims": [], "confidence": 0.0},
        }

    result: FactCheckResult = await structured(FactCheckResult).ainvoke(
        [
            SystemMessage(content=SYSTEM),
            HumanMessage(content=f"## Draft\n{draft}\n\n## Evidence\n{evidence_block(evidence, 1500)}"),
        ]
    )
    claims = [c.model_dump() for c in result.claims]
    supported = sum(1 for c in claims if c["verdict"] == "supported")

    emit(
        agent="fact_checker",
        status="done",
        message=f"{supported}/{len(claims)} claims fully supported · confidence {result.confidence:.0%}",
        data={"claims": claims, "confidence": result.confidence},
    )
    return {
        "verified_draft": result.corrected_draft,
        "fact_check": {"claims": claims, "confidence": result.confidence},
    }

# If this agent fails, safe_agent returns a fallback without "verified_draft";
# report.py then falls back to the unverified "draft" via state.get.