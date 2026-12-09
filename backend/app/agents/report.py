import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import all_evidence, content_to_text, render_sources
from app.agents.events import emit
from app.agents.state import ResearchState
from app.llm import get_llm

SYSTEM = """You are the Report Generator. Turn the verified draft into a polished markdown research report.
Structure:
# <Descriptive title>
## Executive Summary  (3-5 sentences)
## Key Findings       (bullets, each with citations)
## Detailed Analysis  (organize into subsections; include tables where useful, esp. for numeric data)
## Caveats & Limitations (use the fact-check notes: mention partially supported or removed claims, any
   discrepancies between an uploaded document and the data, and evidence gaps)
Formatting: write each subsection title in Detailed Analysis as a single level-3 markdown heading,
for example "### Model comparison". Write the heading marker once only; never write "### ###".
Rules: keep the citations exactly as given, ONE ID per bracket like [W1][D2][F3], never [W1, D2];
never invent citations, numbers, or sources;
do NOT write a Sources/References section (it is appended automatically)."""

logger = logging.getLogger(__name__)

_DOUBLE_HEADING =re.compile(r"(?m)^(#{1,6})[ \t]+#{1,6}[ \t]+")


def fix_headings(text: str) -> str:
    """Collapse accidental doubled heading markers such as '### ### Title' into '### Title'."""
    return _DOUBLE_HEADING.sub(r"\1 ", text)


async def report_generator_node(state: ResearchState):
    emit(agent="report_generator", status="running", message="Writing the final report…")

    evidence = all_evidence(state)
    fc = state.get("fact_check", {}) or {}
    weak = [c for c in fc.get("claims", []) if c["verdict"] != "supported"]
    weak_txt = "\n".join(f"- ({c['verdict']}) {c['claim']} — {c.get('note','')}" for c in weak) or "None"
    draft = fix_headings(state.get("verified_draft") or state.get("draft", ""))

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
    try:
        async for chunk in get_llm(0.3, streaming=True).astream(msgs):
            piece = content_to_text(chunk.content)
            if piece:
                text += piece
                emit(type="token", text=piece)
    except Exception as exc:
        # Don't lose the whole run when the LLM fails (429/503) at the last step:
        # fall back to the already fact-checked draft. The "final" event replaces any partial text.
        logger.exception("Report generation failed; falling back to verified draft")
        emit(agent="report_generator", status="error",
             message=f"Report LLM failed, showing verified draft instead: {str(exc)[:200]}")
        text = (
            "> **Note:** the final formatting step failed (LLM unavailable), "
            "so this is the fact-checked draft.\n\n" + draft
        )

    text = fix_headings(text)  # the "final" event below carries the cleaned version

    sources = render_sources(text, evidence)
    if sources:
        text += sources
        emit(type="token", text=sources)

    emit(type="final", report=text)
    emit(agent="report_generator", status="done", message="Report complete")
    return {"report": text}