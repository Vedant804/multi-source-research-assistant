"""Deterministic check of the final report against the computed data results.

The report writer (an LLM) rewrites the fact-checked draft, so it can still change a number, flip a
ranking, drop a group from a table or leave out a document/data discrepancy. This module checks the
finished text in code, against the exact values the data agent computed (evidence["facts"]):

- numbers about a group and metric must match a computed value (allowing for rounding), and a number
  called a mean must be the mean, not a min, max or single run;
- "X has the highest/lowest/best/fastest/slowest <metric>" must agree with the ranking in the data;
- a table that lists groups for a metric must list every group;
- every document/data discrepancy found by the fact checker must still be stated.

When the correct value is unambiguous (group, metric and aggregation all known) it is corrected;
otherwise the problem is only flagged. Sentences that cite documents or web pages ([D#]/[W#]), or that
report what someone claims, are not changed: their numbers may legitimately be the document's figures.
"""
import math
import re
from dataclasses import dataclass

from app.services.data_ops import fmt_num

AGGS = ("mean", "min", "max", "median", "sum")

_CITE = re.compile(r"\[([WDF]\d+)\]")
_NUM = re.compile(r"(?<![\w.\-/])(\d+(?:\.\d+)?)(\s?%)?(?!\w)(?!\.\d)")
_COUNT_AFTER = re.compile(r"^\s*(runs?|rows?|experiments?|models?|groups?|times|folds?|trees|layers|epochs|x\b)", re.I)
_SKIP_BEFORE = re.compile(r"(top|n\s*=|#|table|step|item|exp-?)\s*$", re.I)
_SECONDS_AFTER = re.compile(r"^\s*(s|sec|secs|seconds?)\b", re.I)
_HEDGE_BEFORE = re.compile(
    r"\b(about|approximately|approx\.?|roughly|around|nearly|almost|over|under|more than|less than|close to)\s*$|[~≈]\s*$",
    re.I,
)
# Words that mean the sentence reports someone else's claim (or a negation): never "correct" those.
_ATTRIBUTION = re.compile(
    r"\b(claim\w*|assert\w*|contradict\w*|incorrect\w*|not|never|instead|rather|whereas|although|though|"
    r"however|despite|stated?|states|according|suggest\w*|reported|reports? that|document)\b|n't\b",
    re.I,
)
# "151.4 seconds for MLP": the group right after the number (and its unit) is the one it belongs to.
_FOR_GROUP = re.compile(r"^[\s%)]*(?:[a-z]+\s+){0,2}?(?:for|of|by|from|with)\s+(?:the\s+)?$", re.I)
# Table columns that hold someone else's figures, not the computed data.
_OTHER_SOURCE_HEADER = re.compile(r"\b(report\w*|claim\w*|document\w*|doc|stated|paper|expected|target|source)\b", re.I)
_RESPECTIVELY = re.compile(r"\brespectively\b", re.I)
_CLAUSE_BREAK = re.compile(r"[,;:()]|\b(while|whereas|but|and then)\b", re.I)

_MEAN = r"mean|means|average[sd]?|averaging|avg"
_MIN = r"min|minimum|lowest[- ]single|fastest[- ](?:single|run)"
_MAX = r"max|maximum|peak|highest[- ]single|slowest[- ](?:single|run)"
_AGG_WORD = re.compile(rf"\b(?:(?P<mean>{_MEAN})|(?P<min>{_MIN})|(?P<max>{_MAX})|(?P<median>median)|(?P<sum>total|sum)|(?P<best>best[- ](?:single[- ])?run))\b", re.I)

# "(ranging from 3.1 to 4.4 s per run)", "single-run values reaching up to 0.877": after these words a
# number is a range end or a single row, so the "mean" of an earlier number must not carry over to it.
_UNCONSTRAINED = re.compile(
    r"\b(rang(?:e|es|ing)|spread|between|per[- ]run|single[- ]run|individual|varie[sd]|varying|"
    r"up to|reaching|as (?:low|high) as)\b",
    re.I,
)

_SUPERLATIVE = re.compile(r"\b(highest|greatest|best|strongest|lowest|worst|weakest|fastest|quickest|slowest)\b", re.I)
_ORDINAL_BEFORE = re.compile(r"(second|third|fourth|2nd|3rd|4th)[- ]?\s*$", re.I)
_SUBSET = re.compile(r"\b(among|except|other than|apart from|excluding)\b(?!\s+all\b)", re.I)

_UNITS = {"sec", "secs", "s", "ms", "seconds", "pct", "percent", "usd", "mins", "minutes"}
MAX_ISSUES_BEFORE_FALLBACK = 3


@dataclass
class Issue:
    kind: str  # value | ranking | table | discrepancy
    detail: str  # what was found and why it is wrong
    fixed: bool  # True = corrected in the text, False = only flagged


# ---------------- facts and name matching ----------------
def collect_facts(evidence: list[dict]) -> dict[tuple[str, str, str], dict]:
    """{(group_by, metric, agg): {group: value}} from every data result. Keyed by the grouping column
    too, so per-provider and per-region results are never mixed. agg "row" holds each group's
    individual values (a list), so a single run's figure is recognised as real."""
    facts: dict[tuple[str, str, str], dict] = {}
    for e in evidence:
        for f in e.get("facts") or []:
            facts.setdefault((f.get("group_by", ""), f["metric"], f["agg"]), {}).update(f["values"])
    return facts


def display_name(group: str, as_written: str = "") -> str:
    """'LogisticRegression' -> 'Logistic Regression', unless the report itself writes names in CamelCase."""
    if " " not in as_written and re.search(r"[a-z][A-Z]", as_written):
        return group
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", group)


def _plain(text: str) -> str:
    """Name without citations, formatting, case or punctuation: '**Llama-3.1-8B** [F3]' -> 'llama318b'."""
    return re.sub(r"[^a-z0-9]", "", _CITE.sub("", text).lower())


def _name_pattern(name: str) -> re.Pattern:
    parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name) or [name]
    # Dots too: model names such as "Llama-3.1-8B" or "Qwen2.5-7B".
    return re.compile(r"(?<!\w)" + r"[\s_\-.]*".join(re.escape(p) for p in parts) + r"(?!\w)", re.I)


def _metric_pattern(metric: str) -> re.Pattern:
    words = [w for w in re.split(r"[_\s]+", metric.lower()) if w]
    core = [w for w in words if w not in _UNITS] or words
    alts = {re.escape(metric.lower()), r"[\s_\-]*".join(re.escape(w) for w in core)}
    alts = {a.replace("train", "train(?:ing)?") for a in alts}
    return re.compile(r"(?<!\w)(?:" + "|".join(sorted(alts, key=len, reverse=True)) + r")(?!\w)", re.I)


def _is_time(metric: str) -> bool:
    return bool(re.search(r"time|duration|latency|sec", metric, re.I))


def _lower_is_better(metric: str) -> bool:
    return _is_time(metric) or bool(re.search(r"loss|error|cost|mae|mse|rmse", metric, re.I))


class _Context:
    def __init__(self, facts):
        self.facts = facts
        self.dim: dict[str, str] = {}  # group name -> its grouping column ("AWS" -> "provider")
        for (gb, _, _), vals in facts.items():
            for g in vals:
                self.dim.setdefault(g, gb)
        self.groups = sorted(self.dim, key=len, reverse=True)
        self.metrics = sorted({m for (_, m, _) in facts}, key=len, reverse=True)
        self.group_res = [(g, _name_pattern(g)) for g in self.groups]
        self.metric_res = [(m, _metric_pattern(m)) for m in self.metrics]
        self.time_metric = next((m for m in self.metrics if _is_time(m)), None)

    @staticmethod
    def _find(text: str, patterns) -> list[tuple[int, int, str]]:
        found, taken = [], []
        for name, rx in patterns:  # longest names first, so "Random Forest" beats "Forest"
            for m in rx.finditer(text):
                if not any(m.start() < e and s < m.end() for s, e in taken):
                    taken.append((m.start(), m.end()))
                    found.append((m.start(), m.end(), name))
        return sorted(found)

    def value(self, metric: str, agg: str, group: str):
        return self.facts.get((self.dim.get(group, ""), metric, agg), {}).get(group)

    def series(self, metric: str, agg: str, group: str) -> dict:
        """The values of every group in the same grouping as `group`."""
        return self.facts.get((self.dim.get(group, ""), metric, agg), {})

    def known(self, metric: str, aggs, group: str) -> dict[str, float]:
        return {x: v for x in aggs if (v := self.value(metric, x, group)) is not None}

    def groups_in(self, text):
        return self._find(text, self.group_res)

    def metrics_in(self, text):
        return self._find(text, self.metric_res)


def _mask_citations(text: str) -> str:
    """Blank out [F1]-style citations (same length) so 'F1' is not read as the f1 metric."""
    return _CITE.sub(lambda m: " " * len(m.group()), text)


def _cited_types(text: str) -> set[str]:
    return {c[0] for c in _CITE.findall(text)}


def _is_fraction_pct(pct: bool, true: float) -> bool:
    """'84.4%' about a value stored as 0.844. Values already in percent (99.97) are compared as-is."""
    return pct and abs(true) <= 1.5


def _close(shown: str, true: float, hedged: bool, pct: bool) -> bool:
    x = float(shown)
    d = len(shown.split(".")[1]) if "." in shown else 0
    if _is_fraction_pct(pct, true):
        x, d = x / 100, d + 2
    if hedged:
        return abs(x - true) <= max(0.5 * 10 ** -d, 0.1 * abs(true))
    # Correct if it is the true value rounded, or cut off, to the digits shown (0.8438 -> 0.84 or 0.844).
    # Also allow rounding of the displayed value (results show 4 decimals: 109.6765 -> 109.677).
    shown_unit = 0.05 if abs(true) >= 1000 else 0.00005
    scale = 10 ** d
    return abs(x - true) <= 0.5 / scale + shown_unit + 1e-9 or abs(x - math.trunc(true * scale) / scale) < 1e-9


def _format_like(true: float, pct: bool) -> str:
    return f"{true * 100:.1f}" if _is_fraction_pct(pct, true) else fmt_num(true)


def _matches_known(shown: str, known: dict[str, float], row_values: list[float], hedged: bool, pct: bool) -> bool:
    """True if the number is any of the allowed aggregates, or (when no aggregation was named) any single row."""
    return any(_close(shown, v, hedged, pct) for v in [*known.values(), *row_values])


def _agg_in(window: str, metric: str) -> str | None:
    """The last aggregation word before a number, e.g. 'mean' in 'a mean recall of'."""
    last = None
    for m in _AGG_WORD.finditer(window):
        kind = next(k for k, v in m.groupdict().items() if v)
        if kind == "best":
            kind = "min" if _lower_is_better(metric) else "max"
        last = kind
    return last


def _clauses(text: str) -> list[tuple[int, int]]:
    cuts = [0] + [m.start() for m in _CLAUSE_BREAK.finditer(text)] + [len(text)]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def _clause_of(pos: int, clauses) -> tuple[int, int]:
    return next(((a, b) for a, b in clauses if a <= pos < b), (0, 0))


def _nearest(mentions, pos, lo, hi):
    """Closest mention before pos in [lo, hi); else the closest after it in that range."""
    before = [m for m in mentions if lo <= m[0] and m[1] <= pos]
    if before:
        return before[-1]
    after = [m for m in mentions if pos <= m[0] and m[1] <= hi]
    return after[0] if after else None


# ---------------- sentence checks ----------------
def _check_ranking(sentence: str, ctx: _Context, may_fix: bool) -> tuple[str, list[Issue]]:
    masked = _mask_citations(sentence)
    if _ATTRIBUTION.search(masked) or _SUBSET.search(masked) or _RESPECTIVELY.search(masked):
        return sentence, []
    issues, edits = [], []
    for a, b in _clauses(masked):
        clause = masked[a:b]
        sups = list(_SUPERLATIVE.finditer(clause))
        groups = ctx.groups_in(clause)
        if len(sups) != 1 or len({g for *_, g in groups}) != 1:
            continue
        sup = sups[0]
        if _ORDINAL_BEFORE.search(clause[: sup.start()]):
            continue
        word = sup.group(1).lower()
        metrics = {m for *_, m in ctx.metrics_in(clause)}
        if word in {"fastest", "quickest", "slowest"}:
            metric = ctx.time_metric if (not metrics or metrics == {ctx.time_metric}) else None
        else:
            metric = next(iter(metrics)) if len(metrics) == 1 else None
        if not metric:
            continue
        low = _lower_is_better(metric)
        want_max = {
            "highest": True, "greatest": True, "lowest": False,
            "best": not low, "strongest": not low, "worst": low, "weakest": low,
            "fastest": False, "quickest": False, "slowest": True,
        }[word]
        single = re.search(r"\b(single|individual|run|peak|maximum|minimum)\b", clause, re.I)
        agg = ("max" if want_max else "min") if single else "mean"
        s, e, named = groups[0]
        values = ctx.series(metric, agg, named)
        if not values or len(values) < 2:
            continue
        target = (max if want_max else min)(values.values())
        winners = {g for g, v in values.items() if abs(v - target) < 1e-12}
        if named in winners:
            continue
        expected = sorted(winners)[0]
        written = sentence[a + s : a + e]
        what = f"{word} {'mean ' if agg == 'mean' else ''}{metric}"
        if may_fix and len(winners) == 1:
            edits.append((a + s, a + e, display_name(expected, written)))
            issues.append(Issue("ranking", f"'{written}' was named as having the {what}; the data shows {expected} ({fmt_num(target)})", True))
        else:
            issues.append(Issue("ranking", f"'{written}' is named as having the {what}, but the data shows {expected} ({fmt_num(target)})", False))
    for s, e, new in sorted(edits, reverse=True):
        sentence = sentence[:s] + new + sentence[e:]
    return sentence, issues


def _check_numbers(sentence: str, ctx: _Context, may_fix: bool, guard_attribution: bool) -> tuple[str, list[Issue]]:
    masked = _mask_citations(sentence)
    if _RESPECTIVELY.search(masked) or (guard_attribution and _ATTRIBUTION.search(masked)):
        return sentence, []
    groups, metrics, clauses = ctx.groups_in(masked), ctx.metrics_in(masked), _clauses(masked)
    issues, edits, prev_end, prev_agg = [], [], 0, None
    for m in _NUM.finditer(masked):
        shown, pct = m.group(1), bool(m.group(2))
        before, after = masked[: m.start()], masked[m.end():]
        window_start = max(prev_end, m.start() - 60)
        prev_end = m.end()
        if _COUNT_AFTER.search(after) or _SKIP_BEFORE.search(before[-12:]):
            continue
        if "." not in shown and 1900 <= int(shown) <= 2100:  # a year
            continue
        a, b = _clause_of(m.start(), clauses)
        following = next((x for x in groups if x[0] >= m.end()), None)
        if following and following[0] - m.end() <= 30 and _FOR_GROUP.match(masked[m.end() : following[0]]):
            g = following
        else:
            g = _nearest(groups, m.start(), a, b) or _nearest(groups, m.start(), 0, len(masked))
        if _SECONDS_AFTER.search(after) and ctx.time_metric:
            metric = ctx.time_metric
        else:
            mm = _nearest(metrics, m.start(), a, b) or _nearest(metrics, m.start(), 0, len(masked))
            metric = mm[2] if mm else None
        if not g or not metric:
            continue
        group = g[2]
        # "Mean times range from 3.8 s for A to 151.4 s for B": the aggregation carries along a list.
        window = masked[max(a, window_start) : m.start()]
        agg = _agg_in(window, metric)
        if agg is None:
            agg = None if _UNCONSTRAINED.search(window) else prev_agg
        prev_agg = agg
        hedged = bool(_HEDGE_BEFORE.search(before[-20:]))
        aggs = [agg] if agg else list(AGGS)
        known = ctx.known(metric, aggs, group)
        row_values = [] if agg else (ctx.value(metric, "row", group) or [])
        if not known or _matches_known(shown, known, row_values, hedged, pct):
            continue
        label = f"{agg + ' ' if agg else ''}{metric} for {group}"
        if agg and may_fix:
            new = _format_like(known[agg], pct)
            edits.append((m.start(1), m.end(1), new))
            issues.append(Issue("value", f"{label}: {shown} → {new}", True))
        else:
            options = ", ".join(f"{x} {fmt_num(v)}" for x, v in known.items())
            issues.append(Issue("value", f"{label}: {shown} does not match the data ({options})", False))
    for s, e, new in sorted(edits, reverse=True):
        sentence = sentence[:s] + new + sentence[e:]
    return sentence, issues


def _check_sentence(sentence: str, ctx: _Context) -> tuple[str, list[Issue]]:
    types = _cited_types(sentence)
    if types & {"D", "W"}:
        return sentence, []  # may quote a document or web page; leave it to the fact checker
    sentence, rank_issues = _check_ranking(sentence, ctx, may_fix=True)
    # Uncited sentences may restate a document's claim: their numbers are only checked when no
    # attribution words are present (the ranking check above already skips those).
    sentence, num_issues = _check_numbers(sentence, ctx, may_fix=True, guard_attribution="F" not in types)
    return sentence, rank_issues + num_issues


# ---------------- tables ----------------
def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _join(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _check_table(lines: list[str], context: str, ctx: _Context) -> tuple[list[str], list[Issue]]:
    if len(lines) < 3:
        return lines, []
    # Citations inside the table decide; the surrounding lines only matter for an uncited table.
    own = _cited_types("\n".join(lines))
    if own & {"D", "W"}:
        return lines, []
    around = _cited_types(context)
    may_fix = "F" in own or ("F" in around and not around & {"D", "W"})
    header, rows = _cells(lines[0]), [_cells(l) for l in lines[2:]]
    width = len(header)

    def group_of(cell):
        hits = ctx.groups_in(_mask_citations(cell))
        return hits[0][2] if len(hits) == 1 else None

    counts = [sum(1 for r in rows if i < len(r) and group_of(r[i])) for i in range(width)]
    if not counts or max(counts) == 0:
        return lines, []
    gcol = counts.index(max(counts))

    context_metrics = {m for *_, m in ctx.metrics_in(_mask_citations(context))}
    columns: dict[int, tuple[str, str | None]] = {}  # col -> (metric, agg or None); agg "count" = row counts
    for i, h in enumerate(header):
        if i == gcol:
            continue
        hm = {m for *_, m in ctx.metrics_in(h)}
        if _OTHER_SOURCE_HEADER.search(h):
            continue
        if re.search(r"\b(rows?|runs?|n|count|records?|samples?|observations?|entries|data points|"
                     r"number of|no\. of|experiments?)\b|#", h, re.I) and not hm:
            columns[i] = (None, "count")
            continue
        metric = next(iter(hm)) if len(hm) == 1 else (next(iter(context_metrics)) if len(context_metrics) == 1 else None)
        if metric:
            columns[i] = (metric, _agg_in(h, metric))
    table_metrics = {m for m, _ in columns.values() if m}
    if not table_metrics:
        return lines, []

    issues = []
    out = lines[:2]
    seen_groups = set()
    for r in rows:
        group = group_of(r[gcol]) if gcol < len(r) else None
        if group:
            seen_groups.add(group)
        for i, (metric, agg) in columns.items():
            if not group or i >= len(r) or not metric:
                continue
            cell_cites = "".join(c.group() for c in _CITE.finditer(r[i]))
            m = re.fullmatch(r"(\**)\s*(\d+(?:\.\d+)?)(\s?%)?\s*(\**)", _CITE.sub("", r[i]).strip())
            if not m:
                continue
            shown, pct = m.group(2), bool(m.group(3))
            aggs = [agg] if agg else list(AGGS)
            known = ctx.known(metric, aggs, group)
            row_values = [] if agg else (ctx.value(metric, "row", group) or [])
            if not known or _matches_known(shown, known, row_values, False, pct):
                continue
            label = f"table, {agg + ' ' if agg else ''}{metric} for {group}"
            if agg and may_fix:
                new = _format_like(known[agg], pct)
                r[i] = f"{m.group(1)}{new}{m.group(3) or ''}{m.group(4)}" + (f" {cell_cites}" if cell_cites else "")
                issues.append(Issue("value", f"{label}: {shown} → {new}", True))
            else:
                options = ", ".join(f"{x} {fmt_num(v)}" for x, v in known.items())
                issues.append(Issue("value", f"{label}: {shown} does not match the data ({options})", False))
        out.append(_join(r))

    # Every group that has data for the table's metrics must be listed, but only in a table of
    # averages or totals (one row per group). A table of individual rows (e.g. the worst months) is not
    # expected to list every group.
    aggregate_table = (
        any(agg in {"mean", "median", "sum"} for _, agg in columns.values())
        or bool(re.search(r"\b(mean|average|avg|total|sum|median)\b", " ".join(header), re.I))
    )
    grouped_rows = [group_of(r[gcol]) for r in rows if gcol < len(r) and group_of(r[gcol])]
    if not aggregate_table or len(grouped_rows) != len(set(grouped_rows)) or len(set(grouped_rows)) < 2:
        return out, issues
    # ... of the same grouping as the rows shown (a per-provider table is not missing any regions).
    dims = {ctx.dim[g] for g in seen_groups}
    expected = set()
    for metric in table_metrics:
        for (gb, fm, _), vals in ctx.facts.items():
            if fm == metric and gb in dims:
                expected |= set(vals)
    # Never add a row whose name is already in the table, even if it was written in a form not recognised above.
    written_names = {_plain(r[gcol]) for r in rows if gcol < len(r)}
    missing = sorted(g for g in expected - seen_groups if _plain(g) not in written_names)
    if missing:
        # Copy the table's naming style from a row whose name has a word boundary ("RandomForest" vs "Random Forest").
        written = next(
            (r[gcol] for r in rows if gcol < len(r) and re.search(r"[a-z][A-Z]", group_of(r[gcol]) or "")), ""
        )
        fillable = may_fix and all(agg for _, agg in columns.values()) and len(columns) == width - 1
        for g in missing:
            new_row = [""] * width
            new_row[gcol] = display_name(g, written)
            for i, (metric, agg) in columns.items():
                if agg == "count":
                    v = next((c for tm in table_metrics if (c := ctx.value(tm, "count", g)) is not None), None)
                    new_row[i] = str(int(v)) if v is not None else ""
                else:
                    v = ctx.value(metric, agg, g)
                    new_row[i] = fmt_num(v) if v is not None else ""
            if fillable and all(new_row):
                out.append(_join(new_row))
                issues.append(Issue("table", f"table for {', '.join(sorted(table_metrics))} was missing {g}; row added from the data", True))
            else:
                issues.append(Issue("table", f"table for {', '.join(sorted(table_metrics))} is missing {g}", False))
    return out, issues


# ---------------- whole report ----------------
def _is_table_line(line: str) -> bool:
    return line.lstrip().startswith("|")


def check_report(text: str, data_evidence: list[dict], discrepancies: list[dict] | None = None) -> tuple[str, list[Issue]]:
    """Return the corrected report and the list of problems found (fixed or flagged)."""
    issues: list[Issue] = []
    facts = collect_facts(data_evidence)
    if facts:
        ctx = _Context(facts)
        lines, out, i = text.split("\n"), [], 0
        in_code = False
        while i < len(lines):
            line = lines[i]
            if line.strip().startswith("```"):
                in_code = not in_code
            if in_code or line.lstrip().startswith("#"):
                out.append(line)
                i += 1
                continue
            if _is_table_line(line):
                j = i
                while j < len(lines) and _is_table_line(lines[j]):
                    j += 1
                context = "\n".join(lines[max(0, i - 3) : i] + lines[j : j + 3])
                fixed, found = _check_table(lines[i:j], context, ctx)
                out += fixed
                issues += found
                i = j
                continue
            parts = re.split(r"((?<=[.!?])\s+)", line)
            for k in range(0, len(parts), 2):
                parts[k], found = _check_sentence(parts[k], ctx)
                issues += found
            out.append("".join(parts))
            i += 1
        text = "\n".join(out)

    # Every discrepancy the fact checker found must still be stated, citing the document and the data.
    paragraphs = re.split(r"\n\s*\n", text)
    for d in discrepancies or []:
        doc, data_ids = d.get("document_evidence_id"), d.get("data_evidence_ids") or []
        stated = any(f"[{doc}]" in p and any(f"[{x}]" in p for x in data_ids) for p in paragraphs)
        if not stated:
            issues.append(
                Issue(
                    "discrepancy",
                    f"The uploaded document [{doc}] states: {d.get('document_claim', '').strip()} "
                    f"The data {''.join(f'[{x}]' for x in data_ids)} shows: {d.get('data_finding', '').strip()}",
                    True,
                )
            )
    return text, issues


def counts_toward_fallback(issues: list[Issue]) -> int:
    return sum(1 for i in issues if i.kind != "discrepancy")


def append_check_notes(text: str, issues: list[Issue]) -> str:
    """Add the discrepancies that were missing and a short, plain note on what the data check changed."""
    if not issues:
        return text
    lines = []
    missing = [i for i in issues if i.kind == "discrepancy"]
    if missing:
        lines += ["**Document vs. data discrepancies:**", *[f"- {i.detail}" for i in missing], ""]
    fixed = [i for i in issues if i.fixed and i.kind != "discrepancy"]
    flagged = [i for i in issues if not i.fixed]
    if fixed:
        lines += ["**Corrected to match the uploaded data:**", *[f"- {i.detail}" for i in fixed], ""]
    if flagged:
        lines += ["**Could not be confirmed against the uploaded data:**", *[f"- {i.detail}" for i in flagged], ""]
    block = "\n".join(lines).rstrip() + "\n"

    m = re.search(r"(?im)^##\s+caveats[^\n]*\n", text)
    if not m:
        return text.rstrip() + "\n\n## Caveats & Limitations\n\n" + block
    nxt = re.search(r"(?m)^##\s", text[m.end():])
    end = m.end() + nxt.start() if nxt else len(text)
    return text[:end].rstrip() + "\n\n" + block + ("\n" + text[end:] if nxt else "")
