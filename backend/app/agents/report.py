import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import all_evidence, render_sources, to_text
from app.agents.events import emit
from app.agents.state import ResearchState
from app.llm import get_llm

SYSTEM = """You are the Report Generator. Turn the verified draft into a polished markdown research report.
Structure:
# <Descriptive title>
## Executive Summary  (3-5 sentences)
## Key Findings       (bullets, each with citations)
## Detailed Analysis  (sections with ### subheadings; include tables where useful, esp. for numeric data)
## Caveats & Limitations
Rules: keep the [W#]/[D#]/[F#] citations exactly as given; never invent citations, numbers, or sources;
do NOT write a Sources/References section (it is appended automatically).
Use "###" only once per subheading (write "### Title", never "### ### Title").
Caveats & Limitations: write for the end reader in plain language. Mention real evidence gaps (topics the
sources did not cover, e.g. missing recent developments) and any claims that could only be partly confirmed.
Do not mention "the draft", "the fact-check", or internal corrections, and do not describe removed claims."""


def _clean_headings(text: str) -> str:
    """Collapse doubled heading markers like '### ### Title' into '### Title'."""
    return re.sub(r"^(#{1,6})\s+#{1,6}\s+", r"\1 ", text, flags=re.MULTILINE)


async def report_generator_node(state: ResearchState):
    emit(agent="report_generator", status="running", message="Writing the final report…")

    evidence = all_evidence(state)
    fc = state.get("fact_check", {}) or {}
    weak = [c for c in fc.get("claims", []) if c["verdict"] != "supported"]
    weak_txt = "\n".join(f"- ({c['verdict']}) {c['claim']} — {c.get('note','')}" for c in weak) or "None"

    verified = to_text(state.get("verified_draft") or "")
    original = to_text(state.get("draft") or "")
    draft = verified if len(verified) >= 0.4 * len(original) else original
    print("REPORT: verified len =", len(verified), "| original len =", len(original))

    msgs = [
        SystemMessage(content=SYSTEM),
        HumanMessage(
            content=(
                f"User query: {state['query']}\n\n"
                f"## Verified draft\n{draft}\n\n"
                f"## Fact-check flags (partial/unsupported)\n{weak_txt}\n"
                f"Overall confidence: {fc.get('confidence', 'n/a')}"
            )
        ),
    ]

    text = ""
    async for chunk in get_llm(0.3, streaming=True).astream(msgs):
        piece = to_text(chunk.content)
        if piece:
            text += piece
            emit(type="token", text=piece)

    text = _clean_headings(text)

    sources = render_sources(text, evidence)
    if sources:
        text += sources
        emit(type="token", text=sources)

    emit(type="final", report=text)
    emit(agent="report_generator", status="done", message="Report complete")
    return {"report": text}