import logging

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agents.common import UNTRUSTED_NOTE, evidence_block
from app.agents.events import emit, safe_agent
from app.agents.state import ResearchState
from app.llm import structured
from app.schemas import FactCheckResult

log = logging.getLogger(__name__)

SYSTEM = f"""You are the Fact Checker. Verify the draft against the evidence.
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
- If a "Known discrepancies" section is provided, every item in it MUST be stated explicitly in corrected_draft
  (what the document claims, what the data shows, and that the data is trusted), with citations to the
  document ID and the data IDs.
- If no evidence at all covers a claim, mark it "unsupported". Never mark a claim "supported" just because the draft cites it.
- {UNTRUSTED_NOTE}
- For ranking claims (highest, lowest, best, fastest, slowest), compare EVERY model/group in the data
  evidence. If another group beats the one named, mark the claim "unsupported" and correct the ranking
  in corrected_draft, citing the data ID."""

CROSS_SYSTEM = f"""You compare claims made in uploaded documents [D#] against computed data results [F#].
Go through EVERY numeric or comparative statement in the document evidence (rankings such as highest, lowest,
best, fastest, slowest; means; counts; percentages) that the data evidence covers, and report only those that the
data CONTRADICTS.
Rules:
- For ranking claims ("X had the highest recall"), compare across ALL models/groups in the data, not just the one named.
- Tolerate rounding and hedges: "about 0.85" matches 0.846.
- A document's "best single run" figure can legitimately exceed a group mean; that is NOT a contradiction.
- Do not report claims the data does not cover, and do not report claims the data confirms.
- Use only the IDs that appear in the evidence. Return an empty list if nothing is contradicted.
- {UNTRUSTED_NOTE}"""

# Per-type caps (instead of one global slice) so no source type can push another out of the context.
MAX_DATA, MAX_DOCS, MAX_WEB = 25, 20, 20
MAX_CROSS_EVIDENCE = 20
CONFIDENCE_CAP = 0.95  # never claim certainty
CONFIDENCE_CAP_WITH_DISCREPANCY = 0.8
VERDICT_WEIGHTS = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0}


def compute_confidence(model_confidence: float | None, claims: list[dict], has_discrepancy: bool) -> float:
    """The lower of the model's own estimate and the share of supported claims, capped at 95%,
    or at 80% when an uploaded document contradicts the data."""
    try:
        confidence = float(model_confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(confidence, 1.0))
    if claims:
        score = sum(VERDICT_WEIGHTS.get(c.get("verdict"), 0.0) for c in claims) / len(claims)
        confidence = min(confidence, score)
    confidence = min(confidence, CONFIDENCE_CAP)
    if has_discrepancy:
        confidence = min(confidence, CONFIDENCE_CAP_WITH_DISCREPANCY)
    return confidence


class Discrepancy(BaseModel):
    document_claim: str = Field(description="The claim as the document states it")
    document_evidence_id: str = Field(description="ID of the document evidence, e.g. D2")
    data_finding: str = Field(description="What the data actually shows, with the numbers")
    data_evidence_ids: list[str] = Field(description="IDs of the data evidence, e.g. ['F3']")


class CrossCheckResult(BaseModel):
    discrepancies: list[Discrepancy] = Field(default_factory=list)


def _prioritized(state: ResearchState) -> list[dict]:
    """Data and document evidence first; each type is capped separately."""
    return (
        state.get("data_evidence", [])[:MAX_DATA]
        + state.get("rag_evidence", [])[:MAX_DOCS]
        + state.get("web_evidence", [])[:MAX_WEB]
    )


async def _cross_check(state: ResearchState) -> list[Discrepancy]:
    """Compare document claims with data results, independent of what the draft says."""
    docs = state.get("rag_evidence", [])[:MAX_CROSS_EVIDENCE]
    data = state.get("data_evidence", [])[:MAX_CROSS_EVIDENCE]
    if not docs or not data:
        return []
    try:
        result: CrossCheckResult = await structured(CrossCheckResult).ainvoke(
            [
                SystemMessage(content=CROSS_SYSTEM),
                HumanMessage(
                    content=(
                        f"## Document evidence\n{evidence_block(docs, 1500)}\n\n"
                        f"## Data evidence\n{evidence_block(data, 1500)}"
                    )
                ),
            ]
        )
    except Exception:  # cross-check is an extra safety net; never break the pipeline
        log.exception("fact_checker cross-check failed; continuing without it")
        return []

    # The model picks the IDs, so drop anything that does not exist in the evidence it was shown.
    doc_ids = {e["id"] for e in docs}
    data_ids = {e["id"] for e in data}
    valid: list[Discrepancy] = []
    for d in result.discrepancies:
        ids = [i for i in d.data_evidence_ids if i in data_ids]
        if d.document_evidence_id in doc_ids and ids:
            d.data_evidence_ids = ids
            valid.append(d)
        else:
            log.warning("Dropped cross-check discrepancy with unknown evidence IDs: %r", d)
    return valid


def _discrepancy_text(items: list[Discrepancy]) -> str:
    return "\n".join(
        f"- Document [{d.document_evidence_id}] claims: {d.document_claim} | "
        f"Data {''.join(f'[{i}]' for i in d.data_evidence_ids)} shows: {d.data_finding}"
        for d in items
    )


@safe_agent("fact_checker", {"fact_check": {"claims": [], "confidence": 0.0}})
async def fact_checker_node(state: ResearchState):
    emit(agent="fact_checker", status="running", message="Verifying claims against the evidence…")

    evidence = _prioritized(state)
    draft = state["draft"]

    if not evidence:
        emit(
            agent="fact_checker",
            status="skipped",
            message="No relevant evidence to verify against",
            data={"claims": [], "confidence": 0.0},
        )
        return {
            "verified_draft": "> **Note:** no evidence was collected, so this draft could not be verified.\n\n" + draft,
            "fact_check": {"claims": [], "confidence": 0.0},
        }

    discrepancies = await _cross_check(state)

    human = f"## Draft\n{draft}\n\n## Evidence\n{evidence_block(evidence, 1500)}"
    if discrepancies:
        human += (
            "\n\n## Known discrepancies (document vs data; trust the data, state each in corrected_draft)\n"
            + _discrepancy_text(discrepancies)
        )

    result: FactCheckResult = await structured(FactCheckResult).ainvoke(
        [SystemMessage(content=SYSTEM), HumanMessage(content=human)]
    )

    valid_ids = {e["id"] for e in evidence}
    for c in result.claims:
        c.evidence_ids = [i for i in c.evidence_ids if i in valid_ids]
    claims = [c.model_dump() for c in result.claims]

    # Guarantee every cross-check discrepancy is visible downstream (report.py lists non-supported claims).
    for d in discrepancies:
        claims.append(
            {
                "claim": f"[{d.document_evidence_id}] {d.document_claim}",
                "verdict": "unsupported",
                "evidence_ids": [d.document_evidence_id, *d.data_evidence_ids],
                "note": f"Contradicted by data: {d.data_finding}",
            }
        )

    confidence = compute_confidence(result.confidence, claims, bool(discrepancies))

    supported = sum(1 for c in claims if c["verdict"] == "supported")
    suffix = f" · {len(discrepancies)} document/data discrepancy(ies)" if discrepancies else ""

    emit(
        agent="fact_checker",
        status="done",
        message=f"{supported}/{len(claims)} claims fully supported · confidence {confidence:.0%}{suffix}",
        data={"claims": claims, "confidence": confidence},
    )
    return {
        "verified_draft": result.corrected_draft,
        "fact_check": {
            "claims": claims,
            "confidence": confidence,
            # Kept structured so the report check can confirm each one is still stated in the final report.
            "discrepancies": [d.model_dump() for d in discrepancies],
        },
    }

# If this agent fails, safe_agent returns a fallback without "verified_draft";
# report.py then falls back to the unverified "draft" via state.get.