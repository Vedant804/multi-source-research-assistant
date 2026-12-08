from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import all_evidence, evidence_block, to_text
from app.agents.events import emit, safe_agent
from app.agents.state import ResearchState
from app.llm import structured
from app.schemas import FactCheckResult

SYSTEM = """You are the Fact Checker. Verify the draft against the evidence.
1. Extract the 5-15 most important factual claims (numbers, dates, causal or comparative statements).
2. For each, decide: "supported" (evidence clearly states it), "partial" (evidence is weaker/narrower than claimed),
   or "unsupported" (no evidence, or contradicted). List the evidence IDs you checked.
   Comparative claims (stricter, more generous, typical, above or below average) are supported only if the
   evidence contains a benchmark for BOTH sides of the comparison. A claim about industry norms that cites only
   an uploaded document is "unsupported".
3. Produce corrected_draft: the COMPLETE draft rewritten in full (never a summary, never empty), with unsupported
   claims removed, partial claims qualified with appropriate hedging, and all valid [ID] citations preserved.
   Do not add new facts.
4. confidence: 0-1 overall reliability of the corrected draft."""


def _usable(corrected: str, original: str) -> bool:
    """A corrected draft is usable only if it is non-trivial relative to the original."""
    if not corrected:
        return False
    return len(corrected) >= max(200, int(0.4 * len(original)))


@safe_agent("fact_checker", {"fact_check": {"claims": [], "confidence": 0.0}})
async def fact_checker_node(state: ResearchState):
    emit(agent="fact_checker", status="running", message="Verifying claims against the evidence…")

    evidence = all_evidence(state)
    draft = to_text(state.get("draft", ""))

    if not evidence:
        emit(agent="fact_checker", status="done", message="No evidence to verify against; draft passed through with caveat",
             data={"claims": [], "confidence": 0.0})
        return {
            "verified_draft": draft,
            "fact_check": {"claims": [], "confidence": 0.0},
        }

    result: FactCheckResult = await structured(FactCheckResult).ainvoke(
        [
            SystemMessage(content=SYSTEM),
            HumanMessage(content=f"## Draft\n{draft}\n\n## Evidence\n{evidence_block(evidence[:40], 1500)}"),
        ]
    )
    claims = [c.model_dump() for c in result.claims]
    supported = sum(1 for c in claims if c["verdict"] == "supported")

    corrected = to_text(result.corrected_draft).strip()
    print("FACTCHECK: original draft len =", len(draft), "| corrected len =", len(corrected))
    if not _usable(corrected, draft):
        print("FACTCHECK: corrected_draft unusable, falling back to original draft")
        corrected = draft

    emit(
        agent="fact_checker",
        status="done",
        message=f"{supported}/{len(claims)} claims fully supported · confidence {result.confidence:.0%}",
        data={"claims": claims, "confidence": result.confidence},
    )
    return {
        "verified_draft": corrected,
        "fact_check": {"claims": claims, "confidence": result.confidence},
    }