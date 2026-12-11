import asyncio
import hashlib
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import summarize_task
from app.agents.events import emit, safe_agent
from app.agents.relevance import named_entities, table_mentions
from app.agents.state import ResearchState
from app.llm import structured
from app.schemas import DataPlan
from app.services.data_ops import (
    execute_op, group_summary, matching_rows, op_facts, op_label, pick_group_column, preferred_groups, read_table, sanitize_op,
    summary_metrics,
)
from app.services.documents import get_data_files

logger = logging.getLogger(__name__)
NAME = "data_agent"

MAX_OPS_PER_TASK = 8
MAX_JOBS = 30

SYSTEM = """You are the Data Agent. Given table schemas and a question, choose up to 8 analysis operations.
You cannot write code. Use ONLY these operations: describe, value_counts, groupby_agg, top_n, correlation, time_trend.
Use exact table and column names from the schema. Use sum/mean only on numeric columns.
The mean, min and max of every numeric column per main category (e.g. per model) are ALREADY computed
automatically for every group; do not plan those. Plan only what else the question needs.
If the question or a document refers to specific runs, experiment IDs, records, or "best single" values, add a top_n
operation (n=3) for each such metric, so individual rows (including any ID column) can be checked."""

# Marks evidence that every data task should see (the per-group summary).
SHARED = "*"


def _match_table(name: str, table_index: dict) -> str | None:
    if name in table_index:
        return name
    if len(table_index) == 1:  # only one table, so there is nothing to confuse it with
        return next(iter(table_index))

    def stem(s: str) -> str:
        return s.lower().removesuffix(".csv").strip()

    return next((k for k in table_index if stem(k) == stem(name)), None)


def _schema_text(tables: list[dict]) -> str:
    out = []
    for t in tables:
        cols = ", ".join(f"{c['name']} ({c['dtype']})" for c in t["columns"])
        out.append(f"TABLE {t['name']} — {t['rows']} rows\n  columns: {cols}\n  sample: {t['sample'][:2]}")
    return "\n\n".join(out)


def _op_key(op) -> tuple:
    """Fields that change the result. A group result always lists every group in a fixed order,
    so n and ascending do not matter there (otherwise the same table would appear twice)."""
    if op.op == "groupby_agg":
        return (op.op, op.table, op.column, op.group_by, op.agg)
    return (op.op, op.table, op.column, op.group_by, op.date_column, op.agg, op.freq, op.n, op.ascending)


def _covered_by_summary(op, covered: set[tuple]) -> bool:
    """mean/min/max per main group is already in the summary; don't compute it twice."""
    return op.op == "groupby_agg" and op.agg in {"mean", "min", "max"} and (op.table, op.group_by, op.column) in covered


@safe_agent(NAME, {"data_evidence": [], "data_findings": []})
async def data_agent_node(state: ResearchState):
    tasks = [t for t in state["plan"]["tasks"] if t["agent"] == "data"]
    if not tasks:
        emit(agent=NAME, status="skipped", message="No data-analysis tasks planned")
        return {"data_evidence": [], "data_findings": []}

    files = await get_data_files(state["session_id"])
    table_index = {t["name"]: (f["path"], t) for f in files for t in f["tables"]}
    if not table_index:
        emit(agent=NAME, status="skipped", message="No data files uploaded")
        return {"data_evidence": [], "data_findings": []}

    emit(agent=NAME, status="running", message=f"Planning analysis for {len(tasks)} task(s)…")
    schema = _schema_text([t for _, t in table_index.values()])
    planner = structured(DataPlan)
    results = await asyncio.gather(
        *(
            planner.ainvoke(
                [SystemMessage(content=SYSTEM), HumanMessage(content=f"{schema}\n\nQuestion: {t['question']}")]
            )
            for t in tasks
        ),
        return_exceptions=True,
    )

    # Resolve table names and drop duplicates across ALL tasks.
    jobs, seen = [], set()
    for t, plan in zip(tasks, results):
        if isinstance(plan, BaseException):
            logger.warning("Data planning failed for task %s: %r", t["id"], plan)
            continue
        for op in plan.operations[:MAX_OPS_PER_TASK]:
            table = _match_table(op.table, table_index)
            if table is None:
                logger.warning("Unknown table %r; skipping %s", op.table, op.op)
                continue
            op.table = table
            sanitize_op(op)
            if _op_key(op) not in seen:
                seen.add(_op_key(op))
                jobs.append((t, op))

    cache: dict = {}

    async def load(table: str):
        if table not in cache:
            cache[table] = await asyncio.to_thread(read_table, table_index[table][0], table)
        return cache[table]

    evidence, n, digests = [], 1, set()

    def add(title: str, ref: str, content: str, task_id: str, facts: list[dict]) -> None:
        nonlocal n
        digest = hashlib.sha1(f"{ref}\n{content}".encode()).hexdigest()
        if digest in digests:  # identical result already present
            return
        digests.add(digest)
        # "facts" holds the exact numbers behind the text, so the report can be checked in code.
        evidence.append(
            {"id": f"F{n}", "type": "data", "title": title, "ref": ref, "content": content,
             "task_id": task_id, "facts": facts}
        )
        n += 1

    # 1. Deterministic per-group summary (mean/min/max for every group + ranking), computed in code.
    #    For the tables the planned operations use, or for every table if planning produced nothing.
    summary_tables = list(dict.fromkeys(op.table for _, op in jobs)) or list(table_index)
    covered: set[tuple] = set()
    question_text = " ".join([state.get("query", "")] + [t["question"] for t in tasks])
    for table in summary_tables:
        try:
            df = await load(table)
            prefer = preferred_groups(df, question_text, [op.group_by for _, op in jobs if op.table == table])
            summary = await asyncio.to_thread(group_summary, df, prefer)
        except Exception:
            logger.exception("Group summary failed for %s", table)
            continue
        group = pick_group_column(df, prefer)
        covered |= {(table, group, m) for m in summary_metrics(df, group)} if group else set()
        for title, content, facts in summary:
            add(f"{title} · {table}", table, content, SHARED, facts)
    if covered:
        emit(agent=NAME, status="running", message="Computed per-group mean/min/max and rankings for every metric")

    # 2. The operations the model planned (minus anything the summary already covers).
    jobs = [(t, op) for t, op in jobs if not _covered_by_summary(op, covered)][:MAX_JOBS]
    for t, op in jobs:
        try:
            df = await load(op.table)
            result = await asyncio.to_thread(execute_op, df, op)
            facts = op_facts(df, op)
        except Exception as exc:
            logger.warning("Data op failed (%s): %s", op.op, exc)
            continue
        add(f"{op_label(op)} · {op.table}", op.table, result, t["id"], facts)

    # 3. Full rows for names the question mentions (e.g. "RUN-008"): the results above are aggregates.
    phrases = named_entities(state.get("query", ""))
    for table in list(cache):
        try:
            rows = await asyncio.to_thread(matching_rows, cache[table], phrases)
        except Exception:
            logger.exception("Row lookup failed for %s", table)
            continue
        if rows:
            title, content, facts = rows
            add(f"{title} · {table}", table, content, SHARED, facts)

    # Names from the question found in each table's rows, for the relevance check (see relevance.py).
    mentions = {table: table_mentions(df, state.get("query", "")) for table, df in cache.items()}
    for e in evidence:
        e["names"] = mentions.get(e["ref"], [])

    emit(agent=NAME, status="running", message=f"Interpreting {len(evidence)} result tables…")
    summaries = await asyncio.gather(
        *(
            summarize_task(t["question"], [e for e in evidence if e["task_id"] in (t["id"], SHARED)])
            for t in tasks
        )
    )
    findings = [
        {"task_id": t["id"], "question": t["question"], "summary": s} for t, s in zip(tasks, summaries)
    ]

    emit(
        agent=NAME,
        status="done",
        message=f"Ran {len(evidence)} analyses",
        data={"sources": [{"id": e["id"], "title": e["title"], "ref": e["ref"]} for e in evidence]},
    )
    return {"data_evidence": evidence, "data_findings": findings}
