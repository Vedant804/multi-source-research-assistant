import logging
import re
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import all_evidence, content_to_text, evidence_block, render_sources, strip_unknown_citations
from app.agents.events import emit
from app.agents.report_check import (
    MAX_ISSUES_BEFORE_FALLBACK, append_check_notes, check_report, counts_toward_fallback,
)
from app.agents.state import ResearchState
from app.llm import get_llm

SYSTEM = """You are the Report Generator. Turn the draft into a polished markdown research report.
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
Do not add rankings or superlatives that are not in the draft.
When comparing models, name which ones you mean. Never say "all" or "alternative models" unless it is
true for every one.
Keep every citation to an official source (EUR-Lex, European Commission or other government pages).
Never write placeholder citations such as [D# / F# not available]; if something is missing, say so in plain words.
Never mention the verification process, the "verified draft", or confidence scores. In Caveats, state only
the real limits of the evidence and any claims that were contradicted or only partly supported, in plain language.
Use the Data results section to fill table cells and check comparisons, citing its [F#] IDs. Include every
model that appears there. Never say a value is missing if it is in Data results.
Never describe a past experiment or run date as "in effect"; just give the date.
do NOT write a Sources/References section (it is appended automatically)."""

def no_evidence_report(state: ResearchState) -> str:
    """Written by code, so it can never contain citations or invented facts."""
    rel = state.get("relevance") or {}
    collected = rel.get("collected") or {}
    planned = {t["agent"] for t in (state.get("plan") or {}).get("tasks", [])}
    rows = []
    for agent, key, label in (("web", "web", "Web search"), ("rag", "document", "Uploaded documents"),
                              ("data", "data", "Uploaded data")):
        n = collected.get(key, 0)
        if agent not in planned:
            rows.append(f"- **{label}:** not searched for this question")
        elif n:
            rows.append(f"- **{label}:** {n} item(s) found, none about this question")
        else:
            rows.append(f"- **{label}:** nothing found")
    return (
        "# No relevant information found\n\n"
        f"I could not find information that answers: *{state.get('query', '').strip()}*\n\n"
        "## What was searched\n\n" + "\n".join(rows) + "\n\n"
        "No sources are cited because none of them supports an answer. If you have a document or "
        "dataset that covers this, upload it and ask again."
    )

logger = logging.getLogger(__name__)

_DOUBLE_HEADING = re.compile(r"(?m)^(#{1,6})[ \t]+#{1,6}[ \t]+")


def fix_headings(text: str) -> str:
    """Collapse accidental doubled heading markers such as '### ### Title' into '### Title'."""
    return _DOUBLE_HEADING.sub(r"\1 ", text)


async def report_generator_node(state: ResearchState):
    emit(agent="report_generator", status="running", message="Writing the final report…")

    evidence = all_evidence(state)
    if not evidence:
        # Skip the LLM: with nothing to cite it tends to invent placeholder citations.
        report = no_evidence_report(state)
        emit(type="final", report=report)
        emit(agent="report_generator", status="done", message="Report complete (no relevant evidence)")
        return {"report": report}

    fc = state.get("fact_check", {}) or {}
    weak = [c for c in fc.get("claims", []) if c["verdict"] != "supported"]
    weak_txt = "\n".join(f"- ({c['verdict']}) {c['claim']} — {c.get('note','')}" for c in weak) or "None"
    draft = fix_headings(state.get("verified_draft") or state.get("draft", ""))

    msgs = [
        SystemMessage(content=SYSTEM),
        HumanMessage(
            content=(
                f"Today's date: {date.today().isoformat()}. Use it only to tell whether laws, deadlines or "
                "announced events are past or upcoming. Do not comment on other dates.\n"
                f"User query: {state['query']}\n\n"
                f"## Draft\n{draft}\n\n"
                f"## Data results\n{evidence_block(state.get('data_evidence', []), 1500)}\n\n"
                f"## Fact-check flags (partial/unsupported)\n{weak_txt}\n"
            )
        ),
    ]

    text = ""
    failed = False
    try:
        async for chunk in get_llm(0.3, streaming=True).astream(msgs):
            piece = content_to_text(chunk.content)
            if piece:
                text += piece
                emit(type="token", text=piece)
        if not text.strip():
            raise ValueError("empty report")
    except Exception as exc:
        # Don't lose the whole run when the LLM fails (429/503) at the last step:
        # fall back to the already fact-checked draft. The "final" event replaces any partial text.
        failed = True
        logger.exception("Report generation failed; falling back to verified draft")
        emit(agent="report_generator", status="error",
             message=f"Report LLM failed ({type(exc).__name__}), showing the verified draft instead")
        text = (
            "> **Note:** the final formatting step failed (LLM unavailable), "
            "so this is the unformatted draft.\n\n" + draft
        )

    # Remove citations the model invented, then clean headings. The "final" event carries this version.
    text = strip_unknown_citations(fix_headings(text), evidence)

    # The writer rewrote the fact-checked draft, so check its numbers and rankings again, in code.
    data_evidence = state.get("data_evidence", [])
    discrepancies = fc.get("discrepancies", [])
    try:
        checked, issues = check_report(text, data_evidence, discrepancies)
        n_bad = counts_toward_fallback(issues)
        for i in issues:
            logger.info("Report data check (%s, %s): %s", i.kind, "fixed" if i.fixed else "flagged", i.detail)
        if not failed and n_bad > MAX_ISSUES_BEFORE_FALLBACK:
            logger.warning("Report disagreed with the data in %d places; using the draft", n_bad)
            checked, issues = check_report(strip_unknown_citations(draft, evidence), data_evidence, discrepancies)
            checked = (
                f"> **Note:** the formatted report disagreed with the computed data in {n_bad} places, "
                "so the fact-checked draft is shown instead.\n\n" + checked
            )
            failed = True
        text = append_check_notes(checked, issues)
    except Exception:  # the check is a safety net; never lose the report because of it
        logger.exception("Report data check failed; report shown unchecked")
        issues = []
    n_fixed = sum(1 for i in issues if i.fixed and i.kind != "discrepancy")
    n_flagged = sum(1 for i in issues if not i.fixed)
    check_msg = f" · data check: {n_fixed} corrected, {n_flagged} flagged" if (n_fixed or n_flagged) else ""

    if not state.get("verified_draft"):
        text = "> **Note:** automated fact-checking did not complete for this report.\n\n" + text

    sources = render_sources(text, evidence)
    if sources:
        text += sources

    emit(type="final", report=text)
    emit(
        agent="report_generator",
        status="done",
        message=("Report complete (verified draft shown)" if failed else "Report complete") + check_msg,
    )
    return {"report": text}