"""Whitelisted pandas operations. The LLM only chooses parameters; it never writes code.

Every result starts with an "Operation:" line that names the aggregation (mean/min/max/top rows...),
so downstream agents can never mistake a minimum or a single run for an average. Group results always
include every group, and rankings are computed here, in code, not by the language model.
"""
import json
import re

import pandas as pd

from app.schemas import DataOp

MAX_GROUPS = 50
MAX_RESULT_CHARS = 4000  # results are built compact; anything longer is cut with an explicit marker
MAX_SUMMARY_METRICS = 8
MAX_ROW_VALUES = 500  # per group: individual values kept so single-run figures can be checked

# Columns whose values are rates, shares or scores: adding them up is meaningless.
_RATE_COLUMN = re.compile(
    r"(pct|percent|rate|ratio|share|uptime|accuracy|precision|recall|f1|auc|score|latency|_ms$|avg|mean)", re.I
)


def sanitize_op(op: DataOp) -> DataOp:
    """Replace a meaningless sum of a rate/percentage column (e.g. uptime_pct) with its mean."""
    if op.agg == "sum" and op.column and _RATE_COLUMN.search(op.column):
        op.agg = "mean"
    return op


_FREQ_NAME = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year"}
_NOT_A_GROUP = re.compile(r"(date|time|day|^id$|_id$|\bid\b)", re.IGNORECASE)


def read_table(path: str, table: str) -> pd.DataFrame:
    if path.lower().endswith(".csv"):
        try:
            df = pd.read_csv(path)
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1")
    else:
        sheet = table.split("::", 1)[1] if "::" in table else 0
        df = pd.read_excel(path, sheet_name=sheet)
    df.columns = [str(c) for c in df.columns]
    return df


def inspect_tables(path: str, filename: str, ext: str) -> list[dict]:
    if ext == ".csv":
        frames = {filename: read_table(path, filename)}
    else:
        sheets = pd.ExcelFile(path).sheet_names
        frames = {f"{filename}::{s}": read_table(path, f"{filename}::{s}") for s in sheets}

    tables = []
    for name, df in frames.items():
        # to_json converts NaN/NaT to null, so the sample is always valid JSON for Postgres
        sample = json.loads(df.head(3).to_json(orient="records", date_format="iso", default_handler=str))
        tables.append(
            {
                "name": name,
                "rows": int(len(df)),
                "columns": [{"name": str(c), "dtype": str(t)} for c, t in df.dtypes.items()],
                "sample": sample,
            }
        )
    return tables


def _col(df: pd.DataFrame, name: str | None) -> str:
    if not name or name not in df.columns:
        raise ValueError(f"Unknown column {name!r}. Available: {list(df.columns)}")
    return name


def fmt_num(v) -> str:
    """Compact, unambiguous number: up to 4 decimals (0.7925, 36.65, 3.8167, 99.9707), 1 from 1000 up."""
    v = float(v)
    out = f"{v:.1f}" if abs(v) >= 1000 else f"{v:.4f}"
    return out.rstrip("0").rstrip(".") if "." in out else out


def ranking_line(values: pd.Series, what: str) -> str:
    """Ranking of every group, computed in code. Empty if fewer than two groups have a value."""
    s = values.dropna().sort_values(ascending=False, kind="stable")
    if len(s) < 2:
        return ""
    order = " > ".join(f"{k} ({fmt_num(v)})" for k, v in s.items())
    return (
        f"Ranking by {what}, highest to lowest: {order}. "
        f"Highest: {s.index[0]}; lowest: {s.index[-1]}."
    )


def _cap(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + "\n…[result truncated]"


def _n(op: DataOp) -> int:
    return max(1, min(op.n, 50))


def op_label(op: DataOp) -> str:
    """Human-readable description that always names the aggregation."""
    if op.op == "groupby_agg":
        what = "row count" if op.agg == "count" and not op.column else f"{op.agg} of {op.column}"
        return f"{what} per {op.group_by} (all groups)"
    if op.op == "top_n":
        order = "lowest" if op.ascending else "highest"
        return f"top {_n(op)} individual rows by {op.column} ({order} first)"
    if op.op == "value_counts":
        return f"value counts of {op.column} (most common {_n(op)})"
    if op.op == "describe":
        return f"descriptive statistics of {op.column or 'all columns'}"
    if op.op == "correlation":
        return "correlation matrix of numeric columns"
    if op.op == "time_trend":
        return f"{op.agg} of {op.column} per {_FREQ_NAME.get(op.freq, op.freq)} (dates from {op.date_column})"
    return op.op


def execute_op(df: pd.DataFrame, op: DataOp) -> str:
    n = _n(op)
    head = f"Operation: {op_label(op)}."

    if op.op == "describe":
        sub = df[[_col(df, op.column)]] if op.column else df
        desc = sub.describe(include="all").T.round(4).head(40)
        return _cap(f"{head}\nRows: {len(df)}, Columns: {len(df.columns)}\n\n{desc.to_markdown()}")

    if op.op == "value_counts":
        c = _col(df, op.column)
        out = df[c].value_counts(dropna=False).head(n).rename_axis(c).reset_index(name="count")
        return _cap(f"{head}\n{out.to_markdown(index=False)}")

    if op.op == "groupby_agg":
        g = _col(df, op.group_by)
        if op.agg == "count" and not op.column:
            res, name = df.groupby(g).size(), "row_count"
        else:
            c = _col(df, op.column)
            res, name = df.groupby(g)[c].agg(op.agg), f"{op.agg}_{c}"
        res = res.round(4).sort_values(ascending=False, kind="stable")
        rows = df.groupby(g).size()
        shown = res.head(MAX_GROUPS)
        table = pd.DataFrame({g: shown.index, name: shown.values, "rows": rows[shown.index].values})
        coverage = f"all {len(res)} groups shown" if len(res) <= MAX_GROUPS else f"first {MAX_GROUPS} of {len(res)} groups"
        parts = [f"{head} {coverage}; 'rows' = rows in each group.", table.to_markdown(index=False)]
        rank = ranking_line(res, name.replace("_", " ", 1))
        if rank:
            parts.append(rank)
        return _cap("\n".join(parts))

    if op.op == "top_n":
        c = _col(df, op.column)
        # Only the target column and identifying (non-numeric) columns, so the table stays compact.
        ids = [x for x in df.columns if x != c and not pd.api.types.is_numeric_dtype(df[x])][:6]
        out = df.dropna(subset=[c]).sort_values(c, ascending=op.ascending, kind="stable").head(n)[ids + [c]]
        note = "These are single rows, not group averages."
        return _cap(f"{head} {note}\n{out.to_markdown(index=False)}")

    if op.op == "correlation":
        num = df.select_dtypes("number")
        if num.shape[1] < 2:
            raise ValueError("Need at least two numeric columns for correlation")
        return _cap(f"{head}\n{num.iloc[:, :12].corr().round(3).to_markdown()}")

    if op.op == "time_trend":
        d, c = _col(df, op.date_column), _col(df, op.column)
        dates = pd.to_datetime(df[d], errors="coerce")
        tmp = pd.DataFrame({"period": dates.dt.to_period(op.freq), "value": df[c]}).dropna(subset=["period"])
        res = tmp.groupby("period")["value"].agg(op.agg).tail(36).round(4).reset_index()
        res["period"] = res["period"].astype(str)
        res = res.rename(columns={"value": f"{op.agg}_{c}"})
        return _cap(f"{head}\n{res.to_markdown(index=False)}")

    raise ValueError(f"Unsupported operation {op.op}")


# ---------------- structured facts (used by the report check) ----------------
def _fact(metric: str, group_by: str, agg: str, values: pd.Series) -> dict:
    """Exact (unrounded) per-group values, JSON-safe."""
    return {
        "metric": metric,
        "group_by": group_by,
        "agg": agg,
        "values": {str(k): float(v) for k, v in values.items() if pd.notna(v)},
    }


def op_facts(df: pd.DataFrame, op: DataOp) -> list[dict]:
    """Machine-readable values behind a groupby_agg result; other operations have none."""
    if op.op != "groupby_agg" or not op.column or op.agg not in {"mean", "min", "max", "median", "sum"}:
        return []
    g, c = _col(df, op.group_by), _col(df, op.column)
    return [_fact(c, g, op.agg, df.groupby(g)[c].agg(op.agg))]


# ---------------- deterministic per-group summary ----------------
def group_candidates(df: pd.DataFrame) -> list[str]:
    """Categorical columns with 2-20 distinct values, ignoring dates and IDs."""
    numeric = set(df.select_dtypes("number").columns)
    return [
        c for c in df.columns
        if c not in numeric and not _NOT_A_GROUP.search(c) and 2 <= df[c].nunique() <= 20 and not _date_like(df[c])
    ]


_ISO_DATE = re.compile(r"^\d{4}-\d{2}(-\d{2})?([ T].*)?$")


def _date_like(s: pd.Series) -> bool:
    """Values such as 2026-04 or 2026-04-15: a time axis (time_trend), not a category to rank."""
    vals = s.dropna().astype(str)
    return len(vals) > 0 and vals.map(lambda v: bool(_ISO_DATE.match(v))).all()


def pick_group_column(df: pd.DataFrame, prefer: list[str] | tuple = ()) -> str | None:
    """The first preferred column that is a valid grouping (e.g. the one the question is about),
    otherwise the categorical column with the fewest distinct values."""
    cands = group_candidates(df)
    for p in prefer:
        if p in cands:
            return p
    return min(cands, key=lambda c: df[c].nunique()) if cands else None


def preferred_groups(df: pd.DataFrame, text: str, planned: list[str]) -> list[str]:
    """Grouping columns in order of preference: named in the question (by column name or by one of its
    values, e.g. "provider" or "AWS"), then used by the planned operations."""
    low = text.lower()
    named = []
    for c in group_candidates(df):
        words = [c.lower(), c.lower().replace("_", " ")]
        values = [str(v).lower() for v in df[c].dropna().unique()]
        if any(re.search(rf"\b{re.escape(w)}s?\b", low) for w in words + values):
            named.append(c)
    planned = [p for p in planned if p]
    both = [c for c in named if c in planned]  # named in the question AND used by the planned analysis
    return list(dict.fromkeys(both + named + planned))


def summary_metrics(df: pd.DataFrame, group: str) -> list[str]:
    """Numeric columns with a value in every group (a ranking across groups only makes sense then)."""
    out = []
    for c in df.select_dtypes("number").columns:
        if df.groupby(group)[c].count().min() > 0:
            out.append(c)
    return out[:MAX_SUMMARY_METRICS]


def group_summary(df: pd.DataFrame, prefer: list[str] | tuple = ()) -> list[tuple[str, str, list[dict]]]:
    """One (title, content, facts) result per metric: mean, min and max for EVERY group, plus the ranking by mean."""
    group = pick_group_column(df, prefer)
    if group is None:
        return []
    results = []
    stats = df.groupby(group)
    for m in summary_metrics(df, group):
        raw = stats[m].agg(["count", "mean", "min", "max"])
        facts = [_fact(m, group, agg, raw[agg]) for agg in ("count", "mean", "min", "max")]
        # Individual values for EVERY grouping column, so "Azure ... 99.52" (one row) is recognised
        # even when the summary itself is grouped by something else.
        for g in group_candidates(df):
            rows = {
                str(k): sorted({float(v) for v in s.dropna()})
                for k, s in df.groupby(g)[m]
                if s.notna().sum() <= MAX_ROW_VALUES
            }
            facts.append({"metric": m, "group_by": g, "agg": "row", "values": rows})
        t = raw.round(4)
        t = t.sort_values("mean", ascending=False, kind="stable")
        t = t.rename(columns={"count": "rows", "mean": f"mean_{m}", "min": f"min_{m}", "max": f"max_{m}"})
        t["rows"] = t["rows"].astype(int)
        content = "\n".join(
            [
                f"Operation: per-{group} summary of {m} over all rows (all {len(t)} groups). "
                f"mean = average over the group's rows; min/max = single-row extremes, not averages.",
                t.reset_index().to_markdown(index=False),
                ranking_line(t[f"mean_{m}"], f"mean {m}"),
            ]
        )
        results.append((f"mean/min/max of {m} per {group} (all groups)", _cap(content), facts))
    return results


# ---------------- rows named in the question ----------------
MAX_MATCH_ROWS = 20


def _norm_text(text: str) -> str:
    return re.sub(r"[\s\-_]+", "", str(text).lower())


def matching_rows(df: pd.DataFrame, phrases: list[list[str]]) -> tuple[str, str, list[dict]] | None:
    """The full rows that a name from the question occurs in (e.g. "RUN-008" or "Phi-3-mini"), so
    single-run questions can be answered: the other results only show aggregates. None if no row matches."""
    text_cols = list(df.select_dtypes(exclude="number").columns)
    if not phrases or not text_cols:
        return None
    joined = df[text_cols].astype(str).agg(" ".join, axis=1).map(_norm_text)
    mask = pd.Series(False, index=df.index)
    names = []
    for phrase in phrases:
        tokens = [_norm_text(t) for t in phrase]
        hit = joined.map(lambda r: all(t in r for t in tokens))
        # A name in many rows is a group (e.g. "LoRA"), already covered by the per-group summaries.
        if 0 < hit.sum() <= MAX_MATCH_ROWS:
            mask |= hit
            names.append(" ".join(phrase))
    rows = df[mask]
    if rows.empty:
        return None
    shown = rows.head(MAX_MATCH_ROWS)
    coverage = f"all {len(rows)} matching rows" if len(rows) <= MAX_MATCH_ROWS else f"first {MAX_MATCH_ROWS} of {len(rows)} matching rows"
    content = "\n".join(
        [
            f"Operation: rows mentioning {', '.join(names)} ({coverage}). "
            "These are individual rows, not group averages.",
            shown.round(4).to_markdown(index=False),
        ]
    )
    # Row facts keyed by every text column, so "RUN-008 ... 0.412" can be checked by the report check.
    facts = [
        {"metric": m, "group_by": g, "agg": "row",
         "values": {str(k): sorted({float(v) for v in s.dropna()}) for k, s in shown.groupby(g)[m]}}
        for m in shown.select_dtypes("number").columns
        for g in text_cols
    ]
    return f"rows mentioning {', '.join(names)}", _cap(content), facts
