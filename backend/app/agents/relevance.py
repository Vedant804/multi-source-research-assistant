"""Decide which collected evidence is actually about the question, before anything is written.

Workers return whatever their search found. For a question about something that is not in any
source ("churn at Zorvex Telecom's Pune branch"), that is still a pile of loosely related passages,
tables and pages, and the writer would happily build a report out of them. Two checks run here:

1. Code: the question's named entities (e.g. "Zorvex Telecom") must appear in at least one evidence
   item. If none does, nothing is relevant, whatever a model thinks.
2. LLM: a single structured call keeps only web pages and document passages that help answer the
   question for the specific entities, places and periods it names. Computed data results are never
   removed by the model (in testing it dropped every data result of a question about that very data);
   they are removed only by check 1.
"""
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agents.common import UNTRUSTED_NOTE
from app.llm import structured

logger = logging.getLogger(__name__)

_MONTHS_DAYS = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
    "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov",
    "dec", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}
# Capitalised words that do not name a specific entity on their own.
_GENERIC = _MONTHS_DAYS | {
    "i", "a", "an", "the", "what", "which", "who", "when", "where", "why", "how", "is", "are", "was", "were",
    "do", "does", "did", "can", "could", "should", "would", "will", "please", "compare", "give", "list", "tell",
    "show", "find", "use", "using", "my", "our", "and", "or", "of", "in", "on", "for", "to", "with", "vs",
    "ai", "ml", "eu", "us", "uk", "usa", "un", "act", "law", "report", "model", "models", "data", "csv",
    "company", "inc", "ltd", "corp", "group", "branch", "q1", "q2", "q3", "q4", "faq", "api",
}
_PHRASE = re.compile(r"\b[A-Z][\w.\-&]*(?:\s+[A-Z][\w.\-&]*)*")


def named_entities(query: str) -> list[list[str]]:
    """Capitalised phrases in the question, as lists of distinctive lowercase tokens.
    'What was churn at Zorvex Telecom's Pune branch in March 2026?' -> [['zorvex', 'telecom'], ['pune']]."""
    phrases = []
    text = re.sub(r"['’]s\b", " ,", query)  # a possessive ends a name: "Zorvex Telecom's Pune"
    for m in _PHRASE.finditer(text):
        tokens = [t.lower().strip(".-&") for t in m.group().split()]
        if re.fullmatch(r"\s*", text[: m.start()]) or re.search(r"[.?!:]\s*$", text[: m.start()]):
            tokens = tokens[1:]  # first word of a sentence is capitalised anyway ("Explain", "Summarise")
        tokens = [t for t in tokens if len(t) >= 3 and t not in _GENERIC and not t.isdigit()]
        if tokens:
            phrases.append(tokens)
    return phrases


def _norm(text: str) -> str:
    return re.sub(r"[\s\-_]+", "", text.lower())


def entities_found(query: str, evidence: list[dict]) -> bool:
    """False only when the question names entities and NO evidence item mentions any of them
    (all tokens of a phrase must appear in the same item: 'Telecom' alone is not 'Zorvex Telecom')."""
    phrases = named_entities(query)
    if not phrases:
        return True
    texts = [
        _norm(f"{e.get('title', '')} {e.get('ref', '')} {e.get('content', '')} {' | '.join(e.get('names', []))}")
        for e in evidence
    ]
    return any(all(_norm(t) in text for t in phrase) for phrase in phrases for text in texts)


def table_mentions(df, query: str) -> list[str]:
    """Names from the question that occur in the uploaded table: in a column name, or with all their
    tokens in one row. Data results only show aggregates, so a single-row name such as "RUN-008" or a
    model name would otherwise look absent and the question would be wrongly treated as unanswerable."""
    phrases = named_entities(query)
    if not phrases or df is None:
        return []
    header = _norm(" ".join(map(str, df.columns)))
    text_cols = list(df.select_dtypes(exclude="number").columns)
    rows = df[text_cols].astype(str).agg(" ".join, axis=1).map(_norm) if text_cols else None
    found = []
    for phrase in phrases:
        tokens = [_norm(t) for t in phrase]
        in_header = all(t in header for t in tokens)
        in_row = rows is not None and bool(rows.map(lambda r: all(t in r for t in tokens)).any())
        if in_header or in_row:
            found.append(" ".join(phrase))
    return found


class Relevance(BaseModel):
    relevant_ids: list[str] = Field(default_factory=list, description="IDs of evidence items that help answer")
    reason: str = Field(default="", description="One short sentence")


SYSTEM = f"""You decide which evidence items can help answer a research question.
Questions often have several parts, each answered by a different kind of source (for example one
part about the user's uploaded data and another about what the web says). Mark an item relevant if
it helps answer ANY part of the question. The user's uploaded data is analysed separately and is NOT
shown to you, so never reject an item because the data is missing here.
Mark an item relevant only if it contains information that helps answer the question for the
specific entities, places and time periods the question names. An item about a different company,
product, place or period is NOT relevant, even if the topic is similar (for example churn at another
company, or a dataset that does not contain the entity asked about).
Return the IDs of the relevant items only. Return an empty list if none is relevant.
{UNTRUSTED_NOTE}"""


def _brief(e: dict, chars: int = 300) -> str:
    return f"[{e['id']}] ({e['type']}) {e.get('title', '')} — {e.get('ref', '')}\n{e.get('content', '')[:chars]}"


async def relevant_ids(query: str, evidence: list[dict]) -> set[str] | None:
    """IDs the model judges relevant; None if the call failed (then nothing is filtered by the model)."""
    try:
        result: Relevance = await structured(Relevance).ainvoke(
            [
                SystemMessage(content=SYSTEM),
                HumanMessage(content=f"Question: {query}\n\nEvidence:\n" + "\n\n".join(_brief(e) for e in evidence)),
            ]
        )
    except Exception:
        logger.exception("Relevance check failed; keeping all evidence")
        return None
    known = {e["id"] for e in evidence}
    return {i for i in result.relevant_ids if i in known}


def apply_relevance(evidence: list[dict], keep: set[str] | None) -> list[dict]:
    """Keep the web and document items the model chose, and every data result."""
    if keep is None:
        return evidence
    return [e for e in evidence if e["type"] == "data" or e["id"] in keep]


async def filter_evidence(query: str, evidence: list[dict]) -> tuple[list[dict], str]:
    """Returns (relevant evidence, short explanation for the timeline)."""
    if not evidence:
        return [], "no evidence was collected"
    if not entities_found(query, evidence):
        names = ", ".join(" ".join(p).title() for p in named_entities(query))
        return [], f"none of the {len(evidence)} items mentions {names}"
    text_items = [e for e in evidence if e["type"] != "data"]
    keep = await relevant_ids(query, text_items) if text_items else set()
    kept = apply_relevance(evidence, keep)
    return kept, f"{len(kept)} of {len(evidence)} items are relevant"
